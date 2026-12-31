use std::cell::LazyCell;
use std::collections::HashMap;

use glam::{DMat3, DQuat, DVec3, Vec3};
use kata_model::standard::core_standard;
use kata_model::{Column, Level, Mesh, Morph, Values, VectorTransform};
use rayon::prelude::*;

use super::around::{centres, morphs};
use super::rings::{INVERTIBLE, Ring, first_rows, rings, rotations};
use crate::surface::shifted;

pub fn curve_edges(mesh: &Mesh) -> impl Iterator<Item = [usize; 2]> {
    let rows: HashMap<_, _> = mesh.point_keys().iter().enumerate().map(|(i, &id)| (id, i)).collect();
    mesh.attributes
        .values()
        .filter_map(|a| a.edges.as_deref())
        .flatten()
        .map(move |pair| pair.map(|id| rows[&id]))
}

#[must_use]
pub fn referenced(mesh: &Mesh) -> Vec<bool> {
    let mut used = vec![false; mesh.positions.len()];
    if mesh.indices.is_empty() {
        for [a, b] in curve_edges(mesh) {
            used[a] = true;
            used[b] = true;
        }
    }
    for &v in mesh.indices.as_flattened() {
        used[v as usize] = true;
    }
    used
}

type Rows = Column<[f32; 3]>;

/// What a move does to the places that offsets such as `hinge` lead to.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Centres {
    /// Nothing: it edits the surface alone.
    Stay,
    /// It moves them as it moves the vertex at such a place, by the same function.
    Move,
}

/// How a move shifts vertices or, along with them, the places that morphs and offsets lead to.
pub type Field<'a> = dyn Fn(&[(usize, Vec3)]) -> Vec<Vec3> + 'a;

/// Turn the differences that a morph makes to normals, whose `bases` are the normals before and after.
pub(super) fn transport(
    mesh: &Mesh,
    before: &[[f32; 3]],
    after: &[[f32; 3]],
    authored: &Rows,
    bases: Option<(&Rows, &Rows)>,
) -> Rows {
    let base = |v: usize| bases.map_or((Vec3::ZERO, Vec3::ZERO), |(was, now)| (was[v].into(), now[v].into()));
    let full: Vec<[f32; 3]> = (0..authored.len())
        .map(|v| (base(v).0 + Vec3::from(authored[v])).to_array())
        .collect();
    rotations(&rings(&mesh.indices, &mesh.point_keys(), Some(&full), before, after))
        .iter()
        .enumerate()
        .map(|(v, turn)| {
            let (was, now) = base(v);
            if turn.is_none() && was == now {
                return authored[v];
            }
            let n = Vec3::from(full[v]);
            (turn.map_or(n, |turn| (turn * n.as_dvec3()).as_vec3()) - now).to_array()
        })
        .collect()
}

/// Bake a position target and transport its authored normals by the corresponding local rotation.
#[must_use]
pub fn morph_target(mesh: &Mesh, positions: Vec<[f32; 3]>) -> Morph {
    let normals = mesh.normals.as_ref().map(|rest| {
        let moved: Rows = shifted(&mesh.positions, &positions).map(|p| p.to_array()).collect();
        let zeros: Rows = vec![[0.; 3]; rest.len()].into();
        transport(mesh, &mesh.positions, &moved, &zeros, Some((rest, rest)))
    });
    Morph {
        positions: positions.into(),
        normals,
    }
}

fn rotate_dir(old: DVec3, new: DVec3, dir: [f32; 3]) -> [f32; 3] {
    if old == new {
        return dir;
    }
    let v = Vec3::from(dir);
    let moved = match (old.try_normalize(), new.try_normalize()) {
        (Some(a), Some(b)) => (DQuat::from_rotation_arc(a, b) * v.as_dvec3()).as_vec3(),
        _ => v,
    };
    if moved == v {
        dir
    } else {
        moved.normalize_or_zero().to_array()
    }
}

fn curve_tangent_sums(mesh: &Mesh, positions: &[[f32; 3]]) -> Vec<DVec3> {
    let mut sums = vec![DVec3::ZERO; positions.len()];
    let rows: HashMap<_, _> = mesh.point_keys().iter().enumerate().map(|(i, &id)| (id, i)).collect();
    // Prefer the canonical directed edge["point"] table so extra undirected edge attributes
    // (stored sorted [min, max]) never cancel descending directed edges.
    if let Some(edges) = mesh.column(Level::Edge, "point").and_then(|a| a.edges.as_deref()) {
        for pair in edges {
            let [a, b] = pair.map(|id| rows[&id]);
            let pa = Vec3::from(positions[a]).as_dvec3();
            let pb = Vec3::from(positions[b]).as_dvec3();
            if let Some(dir) = (pb - pa).try_normalize() {
                sums[a] += dir;
                sums[b] += dir;
            }
        }
        return sums;
    }
    let mut seen = std::collections::BTreeSet::new();
    for [a, b] in curve_edges(mesh) {
        if !seen.insert((a.min(b), a.max(b))) {
            continue;
        }
        let pa = Vec3::from(positions[a]).as_dvec3();
        let pb = Vec3::from(positions[b]).as_dvec3();
        if let Some(dir) = (pb - pa).try_normalize() {
            sums[a] += dir;
            sums[b] += dir;
        }
    }
    sums
}

fn transform_normal_jacobian(jac: DMat3, dir: [f32; 3]) -> Option<[f32; 3]> {
    if jac.determinant().abs() <= INVERTIBLE {
        return None;
    }
    let inv_t = jac.inverse().transpose();
    let v = Vec3::from(dir).as_dvec3();
    let out = inv_t * v;
    out.try_normalize().map(|n| n.as_vec3().to_array())
}

fn transform_tangent_jacobian(jac: DMat3, dir: [f32; 3]) -> Option<[f32; 3]> {
    if jac.determinant().abs() <= INVERTIBLE {
        return None;
    }
    let v = Vec3::from(dir).as_dvec3();
    let out = jac * v;
    out.try_normalize().map(|t| t.as_vec3().to_array())
}

fn transport_normals_jacobian(
    positions: &[[f32; 3]],
    authored: &Rows,
    bases: Option<(&Rows, &Rows)>,
    used: &[bool],
    jacobian: &dyn Fn(usize, Vec3) -> DMat3,
    fallback: &Rows,
) -> Rows {
    authored
        .iter()
        .enumerate()
        .map(|(v, &row)| {
            if !used[v] {
                return row;
            }
            let (base, now) = bases.map_or((Vec3::ZERO, Vec3::ZERO), |(a, b)| (a[v].into(), b[v].into()));
            let n = base + Vec3::from(row);
            let Some(moved_arr) = transform_normal_jacobian(jacobian(v, Vec3::from(positions[v])), n.to_array()) else {
                return fallback[v];
            };
            let moved = Vec3::from(moved_arr);
            if n == moved && base == now {
                row
            } else {
                (moved - now).to_array()
            }
        })
        .collect()
}

fn turn_normals(
    rows: &mut [f32],
    used: &[bool],
    jacobians: Option<&[DMat3]>,
    turn: &dyn Fn(usize, [f32; 3]) -> [f32; 3],
) {
    for (v, row) in rows.as_chunks_mut::<3>().0.iter_mut().enumerate() {
        if used[v] {
            *row = jacobians
                .and_then(|all| transform_normal_jacobian(all[v], *row))
                .unwrap_or_else(|| turn(v, *row));
        }
    }
}

/// Map tangents of three columns, or of four with the handedness last, by the field or else by the ring around each.
fn turn_tangents(rows: &mut [f32], width: usize, rings: &[Option<Ring>], used: &[bool], jacobians: Option<&[DMat3]>) {
    for (v, row) in rows.chunks_exact_mut(width).enumerate() {
        if !used[v] {
            continue;
        }
        let dir = [row[0], row[1], row[2]];
        if let Some((field, xyz)) = jacobians.and_then(|all| Some((all[v], transform_tangent_jacobian(all[v], dir)?))) {
            row[..3].copy_from_slice(&xyz);
            if field.determinant() < 0.0
                && let Some(handedness) = row.get_mut(3)
            {
                *handedness = -*handedness;
            }
        } else if let Some(xyz) = rings[v].and_then(|ring| (ring.map() * Vec3::from(dir).as_dvec3()).try_normalize()) {
            row[..3].copy_from_slice(&xyz.as_vec3().to_array());
        }
    }
}

fn stay(places: &[(usize, Vec3)]) -> Vec<Vec3> {
    vec![Vec3::ZERO; places.len()]
}

/// Take the far end of each offset to where `centre` shifts it. Says whether any offset changed.
fn carry_offsets(mesh: &Mesh, out: &mut Mesh, used: &[bool], centre: &Field<'_>) -> bool {
    let mut changed = false;
    for (name, attr) in &mut out.attributes {
        if core_standard().vector_transform(attr.level, name) != Some(VectorTransform::Offset) {
            continue;
        }
        let Values::F32(values) = &mut attr.values else {
            continue;
        };
        let mut rows = values.to_vec();
        let chunks = rows.as_chunks_mut::<3>().0;
        // A zero offset leads nowhere.
        let places: Vec<_> = (0..used.len())
            .filter(|&v| used[v] && Vec3::from(chunks[v]) != Vec3::ZERO)
            .map(|v| (v, Vec3::from(mesh.positions[v]) + Vec3::from(chunks[v])))
            .collect();
        for (&(v, _), moved) in places.iter().zip(centre(&places)) {
            let shift = moved - (Vec3::from(out.positions[v]) - Vec3::from(mesh.positions[v]));
            if shift != Vec3::ZERO {
                chunks[v] = (Vec3::from(chunks[v]) + shift).to_array();
                changed = true;
            }
        }
        *values = rows.into();
    }
    changed
}

/// Turn the normals and the unit directions of every column with the faces around each point, or a normal on a curve with
/// the line through its point.
pub(super) fn turn_directions(
    mesh: &Mesh,
    out: &mut Mesh,
    used: &[bool],
    jacobian: Option<&dyn Fn(usize, Vec3) -> DMat3>,
) {
    let (before, after) = (&mesh.positions, &out.positions);
    if before == after {
        return;
    }
    let std = core_standard();
    let curves = mesh.indices.is_empty();
    let columns: Vec<_> = out
        .attributes
        .iter_mut()
        .filter_map(|(name, attr)| Some((std.vector_transform(attr.level, name)?, attr)))
        .filter(|(transform, attr)| match transform {
            VectorTransform::Normal => attr.width == 3 && (attr.level == Level::Point || !curves),
            VectorTransform::Tangent => matches!(attr.width, 3 | 4) && !curves,
            VectorTransform::Offset => false,
        })
        .collect();
    if columns.is_empty() && mesh.normals.is_none() {
        return;
    }
    let jacobians: Option<Vec<DMat3>> = jacobian.map(|jacobian| {
        before
            .iter()
            .enumerate()
            .map(|(v, &p)| {
                if used[v] {
                    jacobian(v, Vec3::from(p))
                } else {
                    DMat3::IDENTITY
                }
            })
            .collect()
    });
    let jacobians = jacobians.as_deref();
    let points = mesh.point_keys();
    let around = |sided: Option<&[[f32; 3]]>| rings(&mesh.indices, &points, sided, before, after);
    let beside = around(mesh.normals.as_deref());
    if let Some(normals) = &mesh.normals {
        let mut rows = normals.to_vec();
        turn_normals(rows.as_flattened_mut(), used, jacobians, &turned_by(&beside));
        out.normals = Some(rows.into());
    }
    let line = curves.then(|| [before, after].map(|at| curve_tangent_sums(mesh, at)));
    columns.into_par_iter().for_each(|(transform, attr)| {
        let Values::F32(values) = &mut attr.values else {
            return;
        };
        let mut rows = values.to_vec();
        match (&line, attr.level, transform) {
            (Some([old, new]), ..) => {
                turn_normals(&mut rows, used, jacobians, &|v, row| rotate_dir(old[v], new[v], row));
            }
            // A tangent goes with the normal beside it.
            (None, Level::Corner, VectorTransform::Tangent) => {
                turn_tangents(&mut rows, attr.width, &beside, used, jacobians);
            }
            // Copies of a point hold one point value between them, whichever side they are on.
            (None, _, VectorTransform::Tangent) => {
                turn_tangents(&mut rows, attr.width, &around(None), used, jacobians);
            }
            (None, level, _) => {
                let sided = (level == Level::Corner).then(|| values.as_chunks::<3>().0);
                turn_normals(&mut rows, used, jacobians, &turned_by(&around(sided)));
            }
        }
        *values = rows.into();
    });
}

fn turned_by(rings: &[Option<Ring>]) -> impl Fn(usize, [f32; 3]) -> [f32; 3] {
    let turns = rotations(rings);
    move |v, row| turns[v].map_or(row, |turn| (turn * Vec3::from(row).as_dvec3()).as_vec3().to_array())
}

/// The mesh at new positions, its authored directions turned with the surface.
pub fn moved_to(mesh: &Mesh, positions: Rows) -> Mesh {
    let mut out = Mesh {
        positions,
        ..mesh.clone()
    };
    let used = referenced(mesh);
    turn_directions(mesh, &mut out, &used, None);
    carry_offsets(mesh, &mut out, &used, &stay);
    out
}

#[allow(clippy::too_many_arguments)]
fn transport_morph_normals(
    mesh: &Mesh,
    positions: &Rows,
    normals: Option<&Rows>,
    old_delta: &Rows,
    new_delta: &Rows,
    old_normals: &Rows,
    used: &[bool],
    jacobian: Option<&dyn Fn(usize, Vec3) -> DMat3>,
) -> Rows {
    let targets = |rest: &Rows, delta: &Rows| -> Rows { shifted(rest, delta).map(|p| p.to_array()).collect() };
    let old_targets = targets(&mesh.positions, old_delta);
    let area = transport(
        mesh,
        &old_targets,
        &targets(positions, new_delta),
        old_normals,
        mesh.normals.as_ref().zip(normals),
    );
    jacobian.map_or_else(
        || area.clone(),
        |jac| {
            transport_normals_jacobian(
                &old_targets,
                old_normals,
                mesh.normals.as_ref().zip(normals),
                used,
                jac,
                &area,
            )
        },
    )
}

fn displace_mesh_inner(
    mesh: &Mesh,
    displace: &Field<'_>,
    centres: &Field<'_>,
    jacobian: Option<&dyn Fn(usize, Vec3) -> DMat3>,
) -> Option<Mesh> {
    let used = referenced(mesh);
    let mut shifts = vec![Vec3::ZERO; used.len()];
    let vertices: Vec<_> = (0..used.len())
        .filter(|&v| used[v])
        .map(|v| (v, Vec3::from(mesh.positions[v])))
        .collect();
    for (&(v, _), shift) in vertices.iter().zip(displace(&vertices)) {
        shifts[v] = shift;
    }
    let positions: Rows = mesh
        .positions
        .iter()
        .zip(&shifts)
        .map(|(&p, &d)| {
            if d == Vec3::ZERO {
                p
            } else {
                (Vec3::from(p) + d).to_array()
            }
        })
        .collect();
    let moved = positions != mesh.positions;
    let mut out = Mesh {
        positions,
        ..mesh.clone()
    };
    turn_directions(mesh, &mut out, &used, jacobian);
    let mut changed = moved;
    let morphs = mesh
        .morphs
        .iter()
        .map(|(name, morph)| {
            let mut affected = false;
            let mut deltas = morph.positions.to_vec();
            let places: Vec<_> = (0..used.len())
                .filter(|&v| used[v] && Vec3::from(deltas[v]) != Vec3::ZERO)
                .map(|v| (v, Vec3::from(mesh.positions[v]) + Vec3::from(deltas[v])))
                .collect();
            for (&(v, p), shift) in places.iter().zip(displace(&places)) {
                if shift != shifts[v] {
                    affected = true;
                    deltas[v] = (p + shift - Vec3::from(out.positions[v])).to_array();
                }
            }
            let deltas: Rows = deltas.into();
            if !affected && !moved {
                return (name.clone(), morph.clone());
            }
            changed = true;
            let target_normals = morph.normals.as_ref().map(|old| {
                transport_morph_normals(
                    mesh,
                    &out.positions,
                    out.normals.as_ref(),
                    &morph.positions,
                    &deltas,
                    old,
                    &used,
                    jacobian,
                )
            });
            (
                name.clone(),
                Morph {
                    positions: deltas,
                    normals: target_normals,
                },
            )
        })
        .collect();
    out.morphs = morphs;
    changed |= carry_offsets(mesh, &mut out, &used, centres);
    changed.then_some(out)
}

fn each(displace: &dyn Fn(usize, Vec3) -> Vec3) -> impl Fn(&[(usize, Vec3)]) -> Vec<Vec3> {
    move |places| places.iter().map(|&(v, p)| displace(v, p)).collect()
}

fn displace_mesh_centres(
    mesh: &Mesh,
    centres: Centres,
    displace: &dyn Fn(usize, Vec3) -> Vec3,
    jacobian: Option<&dyn Fn(usize, Vec3) -> DMat3>,
) -> Option<Mesh> {
    let displace = each(displace);
    match centres {
        Centres::Stay => displace_mesh_inner(mesh, &displace, &stay, jacobian),
        Centres::Move => displace_mesh_inner(mesh, &displace, &displace, jacobian),
    }
}

/// Move the vertices with all that is stored on them: directions, morphs and offsets. None when nothing changed.
#[must_use]
pub fn displace_mesh(mesh: &Mesh, centres: Centres, displace: &dyn Fn(usize, Vec3) -> Vec3) -> Option<Mesh> {
    displace_mesh_centres(mesh, centres, displace, None)
}

/// Move the vertices by their shifts, the places that morphs lead to by `field`, and those of offsets by `centres`.
/// `frames` turn the directions, where the motion has its own.
#[must_use]
pub(super) fn displace_with_field(
    mesh: &Mesh,
    shifts: &[Vec3],
    field: &Field<'_>,
    centres: &Field<'_>,
    frames: Option<&[DMat3]>,
) -> Option<Mesh> {
    let displace = |places: &[(usize, Vec3)]| {
        let (mut out, mut far) = (Vec::with_capacity(places.len()), Vec::new());
        for &(v, p) in places {
            if p != Vec3::from(mesh.positions[v]) {
                far.push((out.len(), (v, p)));
            }
            out.push(shifts[v]);
        }
        if !far.is_empty() {
            let (rows, far): (Vec<_>, Vec<_>) = far.into_iter().unzip();
            for (row, shift) in rows.into_iter().zip(field(&far)) {
                out[row] = shift;
            }
        }
        out
    };
    let turn = frames.map(|frames| move |v: usize, _: Vec3| frames[v]);
    let turn = turn.as_ref().map(|turn| turn as &dyn Fn(usize, Vec3) -> DMat3);
    displace_mesh_inner(mesh, &displace, centres, turn)
}

/// Move the vertices by their shifts, where the motion is known only on the surface.
///
/// A morph turns and scales with each part of the surface that it pushes, as a whole. An offset leads to a centre that
/// its points go round together, and all of them take it along.
#[must_use]
pub fn pose_mesh(mesh: &Mesh, shifts: &[Vec3]) -> Option<Mesh> {
    let points = LazyCell::new(|| first_rows(mesh.point_keys().iter().copied()));
    displace_with_field(
        mesh,
        shifts,
        &|places| morphs(mesh, shifts, &points, places),
        &|places| centres(mesh, shifts, places),
        None,
    )
}

/// Displace a mesh using an explicit spatial field and its analytical Jacobian `J(p)` so normals
/// transform via `J^{-T}` and tangents via `J` along the same canonical transport path.
#[must_use]
pub fn displace_mesh_with_jacobian(
    mesh: &Mesh,
    centres: Centres,
    displace: &dyn Fn(usize, Vec3) -> Vec3,
    jacobian: &dyn Fn(usize, Vec3) -> DMat3,
) -> Option<Mesh> {
    displace_mesh_centres(mesh, centres, displace, Some(jacobian))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn authored_normals_follow_target_only_rotation_and_unused_rows_are_untouched() {
        let mesh = Mesh {
            positions: [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 0.]].into(),
            indices: [[0, 1, 2]].into(),
            normals: Some([[1., 0., 0.]; 4].into()),
            morphs: vec![(
                "tilt".into(),
                Morph {
                    positions: [[0., 0., 1.]; 4].into(),
                    normals: Some([[-1., 0., 1.]; 4].into()),
                },
            )],
            ..Mesh::default()
        };
        let out = displace_mesh(&mesh, Centres::Stay, &|_, p| Vec3::Z * p.y * p.z).expect("moved");
        assert_eq!(out.normals, mesh.normals);
        let deltas = out.morphs[0].1.normals.as_ref().expect("normals");
        assert!((Vec3::X + Vec3::from(deltas[0])).abs_diff_eq((Vec3::Z - Vec3::Y).normalize(), 1e-6));
        assert_eq!(deltas[3], [-1., 0., 1.]);
        let shifted = displace_mesh(&mesh, Centres::Stay, &|_, _| Vec3::Y).expect("moved");
        assert_eq!(shifted.positions[3], mesh.positions[3]);
        assert_eq!(shifted.normals, mesh.normals);
        assert_eq!(shifted.morphs, mesh.morphs);
    }

    #[test]
    fn curve_normal_ignores_extra_undirected_edge_attributes_on_descending_ids() {
        use kata_model::{Attribute, Carry};

        // Faceless directed curve with descending point IDs [10, 9, 8] plus an undirected
        // edge["seam"] attribute stored sorted [min, max].
        let mut attributes = std::collections::BTreeMap::new();
        attributes.insert(
            "point".into(),
            Attribute {
                level: Level::Edge,
                carry: Carry::Topology,
                width: 1,
                values: Values::I32(vec![1, 1].into()),
                edges: Some(vec![[10, 9], [9, 8]].into()),
            },
        );
        attributes.insert(
            "seam".into(),
            Attribute {
                level: Level::Edge,
                carry: Carry::EdgeSplit,
                width: 1,
                values: Values::I32(vec![1, 1].into()),
                edges: Some(vec![[9, 10], [8, 9]].into()),
            },
        );
        attributes.insert(
            "curve_normal".into(),
            Attribute {
                level: Level::Point,
                carry: Carry::Linear,
                width: 3,
                values: Values::F32(vec![1., 0., 0., 1., 0., 0., 1., 0., 0.].into()),
                edges: None,
            },
        );
        let mesh = Mesh {
            positions: [[0., 0., 0.], [0., 1., 0.], [0., 2., 0.]].into(),
            indices: vec![].into(),
            point_ids: Some(vec![10, 9, 8].into()),
            attributes,
            ..Mesh::default()
        };
        // Rotate curve 90 deg around Z: (0, y, 0) -> (-y, 0, 0), so curve_normal (1, 0, 0) -> (0, 1, 0).
        let out = displace_mesh(&mesh, Centres::Stay, &|_, p| Vec3::new(-p.y - p.x, p.x - p.y, 0.)).expect("moved");
        let Values::F32(vals) = &out.attributes["curve_normal"].values else {
            panic!("expected f32 curve_normal");
        };
        for chunk in vals.as_chunks::<3>().0 {
            let n = Vec3::from(*chunk);
            assert!(n.abs_diff_eq(Vec3::Y, 1e-5), "expected +Y normal, got {n:?}");
        }
    }

    #[test]
    fn jacobian_reflection_flips_tangent_w_and_singular_jacobian_falls_back_consistently() {
        use kata_model::{Attribute, Carry};

        let mut attributes = std::collections::BTreeMap::new();
        attributes.insert(
            "tangent".into(),
            Attribute {
                level: Level::Corner,
                carry: Carry::Linear,
                width: 4,
                values: Values::F32(vec![1., 0., 0., 1., 1., 0., 0., 1., 1., 0., 0., 1.].into()),
                edges: None,
            },
        );
        let mesh = Mesh {
            positions: [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]].into(),
            indices: [[0, 1, 2]].into(),
            normals: Some([[0., 0., 1.]; 3].into()),
            attributes,
            ..Mesh::default()
        };

        // Pure X reflection: det(J) = -1, N=(0,0,1), T=(1,0,0), w=+1 => B=(0,1,0).
        // Under J: N'=(0,0,1), T'=(-1,0,0), J*B=(0,1,0), N'xT'=(0,-1,0) => w' must flip to -1.
        let refl = DMat3::from_diagonal(DVec3::new(-1.0, 1.0, 1.0));
        let out = displace_mesh_with_jacobian(
            &mesh,
            Centres::Stay,
            &|_, p| Vec3::new(-2.0 * p.x, 0.0, 0.0),
            &|_, _| refl,
        )
        .expect("reflected");
        let n_out = Vec3::from(out.normals.as_ref().expect("normals")[0]);
        let tan = out.attributes["tangent"].as_floats().expect("tangent");
        let t_out = Vec3::new(tan[0], tan[1], tan[2]);
        let w_out = tan[3];
        assert!(n_out.abs_diff_eq(Vec3::Z, 1e-5));
        assert!(t_out.abs_diff_eq(-Vec3::X, 1e-5));
        assert!((w_out + 1.0).abs() < 1e-5, "expected flipped w = -1, got {w_out}");
        let bitangent = n_out.cross(t_out) * w_out;
        assert!(bitangent.abs_diff_eq(Vec3::Y, 1e-5));

        // Singular Jacobian (det == 0) must fall back cleanly without NaN and preserve w.
        let singular = DMat3::from_diagonal(DVec3::new(0.0, 1.0, 1.0));
        let fallback =
            displace_mesh_with_jacobian(&mesh, Centres::Stay, &|_, _| Vec3::new(0.0, 0.0, 0.1), &|_, _| singular)
                .expect("shifted");
        let tan_fb = fallback.attributes["tangent"].as_floats().expect("tangent");
        assert!(tan_fb.iter().all(|v| v.is_finite()));
        assert!((tan_fb[3] - 1.0).abs() < 1e-5);
    }
}
