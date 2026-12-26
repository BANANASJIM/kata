use glam::{DMat3, DQuat, DVec3, Vec3};
use kata_model::standard::core_standard;
use kata_model::{Column, Level, Mesh, Morph, Values, VectorTransform, area_sums_f64};

use crate::surface::shifted;

const JACOBIAN_DET_TOL: f64 = 1e-12;

pub fn curve_edges(mesh: &Mesh) -> impl Iterator<Item = [usize; 2]> {
    let rows: std::collections::HashMap<_, _> = mesh.point_keys().iter().enumerate().map(|(i, &id)| (id, i)).collect();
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

// Rotate authored directions by the change of the local area normal. Keep
// separate indices separate, including split normals on a hard edge.
pub(super) fn transport(
    faces: &[[u32; 3]],
    before: &[[f32; 3]],
    after: &[[f32; 3]],
    authored: &Rows,
    bases: Option<(&Rows, &Rows)>,
) -> Rows {
    turned_rows(
        &area_sums_f64(faces, before),
        &area_sums_f64(faces, after),
        authored,
        bases,
    )
}

fn turned_rows(old: &[DVec3], new: &[DVec3], authored: &Rows, bases: Option<(&Rows, &Rows)>) -> Rows {
    authored
        .iter()
        .enumerate()
        .map(|(v, &row)| {
            let (base, now) = bases.map_or((Vec3::ZERO, Vec3::ZERO), |(a, b)| (a[v].into(), b[v].into()));
            if old[v] == new[v] && base == now {
                return row;
            }
            let n = base + Vec3::from(row);
            let moved = match (old[v].try_normalize(), new[v].try_normalize()) {
                (Some(a), Some(b)) => (DQuat::from_rotation_arc(a, b) * n.as_dvec3()).as_vec3(),
                _ => n,
            };
            if n == moved && base == now {
                row
            } else {
                (moved - now).to_array()
            }
        })
        .collect()
}

/// Bake a position target and transport its authored normals by the corresponding local rotation.
#[must_use]
pub fn morph_target(mesh: &Mesh, positions: Vec<[f32; 3]>) -> Morph {
    let normals = mesh.normals.as_ref().map(|rest| {
        let moved: Rows = shifted(&mesh.positions, &positions).map(|p| p.to_array()).collect();
        let zeros: Rows = vec![[0.; 3]; rest.len()].into();
        transport(&mesh.indices, &mesh.positions, &moved, &zeros, Some((rest, rest)))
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
    let rows: std::collections::HashMap<_, _> = mesh.point_keys().iter().enumerate().map(|(i, &id)| (id, i)).collect();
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
    if jac.determinant().abs() <= JACOBIAN_DET_TOL {
        return None;
    }
    let inv_t = jac.inverse().transpose();
    let v = Vec3::from(dir).as_dvec3();
    let out = inv_t * v;
    out.try_normalize().map(|n| n.as_vec3().to_array())
}

fn transform_tangent_jacobian(jac: DMat3, dir: [f32; 3]) -> Option<[f32; 3]> {
    if jac.determinant().abs() <= JACOBIAN_DET_TOL {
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

fn transport_vec3_column(
    vals: &mut [f32],
    old: &[DVec3],
    new: &[DVec3],
    used: &[bool],
    jacs: Option<&[DMat3]>,
    is_normal: bool,
) {
    for (v, ((chunk, &o), &nw)) in vals.as_chunks_mut::<3>().0.iter_mut().zip(old).zip(new).enumerate() {
        if !used[v] {
            continue;
        }
        let mapped = jacs.and_then(|js| {
            if is_normal {
                transform_normal_jacobian(js[v], *chunk)
            } else {
                transform_tangent_jacobian(js[v], *chunk)
            }
        });
        *chunk = mapped.unwrap_or_else(|| rotate_dir(o, nw, *chunk));
    }
}

fn transport_tangent4_column(vals: &mut [f32], old: &[DVec3], new: &[DVec3], used: &[bool], jacs: Option<&[DMat3]>) {
    for (v, ((chunk, &o), &nw)) in vals.as_chunks_mut::<4>().0.iter_mut().zip(old).zip(new).enumerate() {
        if !used[v] {
            continue;
        }
        let dir = [chunk[0], chunk[1], chunk[2]];
        if let Some(([x, y, z], reflected)) = jacs.and_then(|js| {
            let jac = js[v];
            transform_tangent_jacobian(jac, dir).map(|xyz| (xyz, jac.determinant() < 0.0))
        }) {
            chunk[0] = x;
            chunk[1] = y;
            chunk[2] = z;
            if reflected {
                chunk[3] = -chunk[3];
            }
        } else {
            let [x, y, z] = rotate_dir(o, nw, dir);
            chunk[0] = x;
            chunk[1] = y;
            chunk[2] = z;
        }
    }
}

/// `frames` sums the area normals around each vertex at the given positions.
fn transport_vector_attributes(
    mesh: &Mesh,
    out: &mut Mesh,
    used: &[bool],
    frames: impl Fn(&[[f32; 3]]) -> Vec<DVec3>,
    jacobian: Option<&dyn Fn(usize, Vec3) -> DMat3>,
) {
    let std = core_standard();
    let has_vectors = out
        .attributes
        .iter()
        .any(|(name, attr)| std.vector_transform(attr.level, name).is_some());
    if !has_vectors {
        return;
    }
    let n = out.positions.len();
    let jacs: Option<Vec<DMat3>> = jacobian.map(|jac| {
        mesh.positions
            .iter()
            .enumerate()
            .map(|(v, &p)| {
                if used[v] {
                    jac(v, Vec3::from(p))
                } else {
                    DMat3::IDENTITY
                }
            })
            .collect()
    });
    if out.indices.is_empty() {
        let old_t = curve_tangent_sums(mesh, &mesh.positions);
        let new_t = curve_tangent_sums(out, &out.positions);
        for (name, attr) in &mut out.attributes {
            if attr.level == Level::Point
                && std.vector_transform(attr.level, name) == Some(VectorTransform::Normal)
                && attr.width == 3
                && let Values::F32(vals) = &mut attr.values
                && vals.len() == n * 3
            {
                let mut next = vals.to_vec();
                transport_vec3_column(&mut next, &old_t, &new_t, used, jacs.as_deref(), true);
                *vals = next.into();
            }
        }
        return;
    }
    let old = frames(&mesh.positions);
    let new = frames(&out.positions);
    for (name, attr) in &mut out.attributes {
        let Some(transform) = std.vector_transform(attr.level, name) else {
            continue;
        };
        let Values::F32(vals) = &mut attr.values else {
            continue;
        };
        match transform {
            VectorTransform::Normal if attr.width == 3 && vals.len() == n * 3 => {
                let mut next = vals.to_vec();
                transport_vec3_column(&mut next, &old, &new, used, jacs.as_deref(), true);
                *vals = next.into();
            }
            VectorTransform::Tangent if attr.width == 3 && vals.len() == n * 3 => {
                let mut next = vals.to_vec();
                transport_vec3_column(&mut next, &old, &new, used, jacs.as_deref(), false);
                *vals = next.into();
            }
            VectorTransform::Tangent if attr.width == 4 && vals.len() == n * 4 => {
                let mut next = vals.to_vec();
                transport_tangent4_column(&mut next, &old, &new, used, jacs.as_deref());
                *vals = next.into();
            }
            _ => {}
        }
    }
}

/// The mesh at new positions, its authored directions turned with the surface. UV seam copies turn as one, also when
/// their normals differ in the sign of a zero.
pub fn moved_to(mesh: &Mesh, positions: Rows) -> Mesh {
    let mut first = std::collections::HashMap::new();
    let twins: Vec<u32> = (0_u32..)
        .zip(mesh.point_keys().iter())
        .map(|(v, &point)| {
            let normal = mesh
                .normals
                .as_ref()
                .map(|n| n[v as usize].map(|c| (c + 0.0).to_bits()));
            *first.entry((point, normal)).or_insert(v)
        })
        .collect();
    let welded: Vec<[u32; 3]> = mesh
        .indices
        .iter()
        .map(|face| face.map(|v| twins[v as usize]))
        .collect();
    let frames = |at: &[[f32; 3]]| -> Vec<DVec3> {
        let sums = area_sums_f64(&welded, at);
        twins.iter().map(|&v| sums[v as usize]).collect()
    };
    let normals = mesh
        .normals
        .as_ref()
        .map(|old| turned_rows(&frames(&mesh.positions), &frames(&positions), old, None));
    let mut out = Mesh {
        positions,
        normals,
        ..mesh.clone()
    };
    transport_vector_attributes(mesh, &mut out, &referenced(mesh), frames, None);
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
        &mesh.indices,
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
    displace: &dyn Fn(usize, Vec3) -> Vec3,
    jacobian: Option<&dyn Fn(usize, Vec3) -> DMat3>,
) -> Option<Mesh> {
    let used = referenced(mesh);
    let shifts: Vec<_> = mesh
        .positions
        .iter()
        .enumerate()
        .map(|(v, &p)| if used[v] { displace(v, p.into()) } else { Vec3::ZERO })
        .collect();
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
    let normals = mesh.normals.as_ref().map(|old| {
        if moved {
            let area = transport(&mesh.indices, &mesh.positions, &positions, old, None);
            jacobian.map_or_else(
                || area.clone(),
                |jac| transport_normals_jacobian(&mesh.positions, old, None, &used, jac, &area),
            )
        } else {
            old.clone()
        }
    });
    let mut changed = moved;
    let morphs = mesh
        .morphs
        .iter()
        .map(|(name, morph)| {
            let mut affected = false;
            let deltas: Rows = morph
                .positions
                .iter()
                .enumerate()
                .map(|(v, &row)| {
                    if !used[v] {
                        return row;
                    }
                    let delta = Vec3::from(row);
                    let p = Vec3::from(mesh.positions[v]) + delta;
                    let shift = if delta == Vec3::ZERO { shifts[v] } else { displace(v, p) };
                    if shift == shifts[v] {
                        return row;
                    }
                    affected = true;
                    (p + shift - Vec3::from(positions[v])).to_array()
                })
                .collect();
            if !affected && !moved {
                return (name.clone(), morph.clone());
            }
            changed = true;
            let target_normals = morph.normals.as_ref().map(|old| {
                transport_morph_normals(
                    mesh,
                    &positions,
                    normals.as_ref(),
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
    changed.then(|| {
        let mut out = Mesh {
            positions,
            normals,
            morphs,
            ..mesh.clone()
        };
        if moved {
            let frames = |at: &[[f32; 3]]| area_sums_f64(&mesh.indices, at);
            transport_vector_attributes(mesh, &mut out, &used, frames, jacobian);
        }
        out
    })
}

#[must_use]
pub fn displace_mesh(mesh: &Mesh, displace: &dyn Fn(usize, Vec3) -> Vec3) -> Option<Mesh> {
    displace_mesh_inner(mesh, displace, None)
}

/// Displace a mesh using an explicit spatial field and its analytical Jacobian `J(p)` so normals
/// transform via `J^{-T}` and tangents via `J` along the same canonical transport path.
#[must_use]
pub fn displace_mesh_with_jacobian(
    mesh: &Mesh,
    displace: &dyn Fn(usize, Vec3) -> Vec3,
    jacobian: &dyn Fn(usize, Vec3) -> DMat3,
) -> Option<Mesh> {
    displace_mesh_inner(mesh, displace, Some(jacobian))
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
        let out = displace_mesh(&mesh, &|_, p| Vec3::Z * p.y * p.z).expect("moved");
        assert_eq!(out.normals, mesh.normals);
        let deltas = out.morphs[0].1.normals.as_ref().expect("normals");
        assert!((Vec3::X + Vec3::from(deltas[0])).abs_diff_eq((Vec3::Z - Vec3::Y).normalize(), 1e-6));
        assert_eq!(deltas[3], [-1., 0., 1.]);
        let shifted = displace_mesh(&mesh, &|_, _| Vec3::Y).expect("moved");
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
        let out = displace_mesh(&mesh, &|_, p| Vec3::new(-p.y - p.x, p.x - p.y, 0.)).expect("moved");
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
        let out = displace_mesh_with_jacobian(&mesh, &|_, p| Vec3::new(-2.0 * p.x, 0.0, 0.0), &|_, _| refl)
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
            displace_mesh_with_jacobian(&mesh, &|_, _| Vec3::new(0.0, 0.0, 0.1), &|_, _| singular).expect("shifted");
        let tan_fb = fallback.attributes["tangent"].as_floats().expect("tangent");
        assert!(tan_fb.iter().all(|v| v.is_finite()));
        assert!((tan_fb[3] - 1.0).abs() < 1e-5);
    }
}
