use glam::{DQuat, DVec3, Vec3};
use kata_model::{Column, Level, Mesh, Morph, Values, area_sums_f64};

use crate::surface::shifted;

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
    let old = area_sums_f64(faces, before);
    let new = area_sums_f64(faces, after);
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
    for [a, b] in curve_edges(mesh) {
        let pa = Vec3::from(positions[a]).as_dvec3();
        let pb = Vec3::from(positions[b]).as_dvec3();
        if let Some(dir) = (pb - pa).try_normalize() {
            sums[a] += dir;
            sums[b] += dir;
        }
    }
    sums
}

fn transport_vector_attributes(mesh: &Mesh, out: &mut Mesh) {
    let has_vectors = ["outline_normal", "curve_normal", "shading_normal", "tangent", "TANGENT"]
        .iter()
        .any(|name| out.attributes.contains_key(*name));
    if !has_vectors {
        return;
    }
    let n = out.positions.len();
    if out.indices.is_empty() {
        let old_t = curve_tangent_sums(mesh, &mesh.positions);
        let new_t = curve_tangent_sums(out, &out.positions);
        for name in ["curve_normal", "outline_normal"] {
            if let Some(attr) = out.attributes.get_mut(name)
                && attr.level == Level::Point
                && attr.width == 3
                && let Values::F32(vals) = &mut attr.values
                && vals.len() == n * 3
            {
                let mut next = vals.to_vec();
                for ((chunk, &o), &nw) in next.as_chunks_mut::<3>().0.iter_mut().zip(&old_t).zip(&new_t) {
                    *chunk = rotate_dir(o, nw, *chunk);
                }
                *vals = next.into();
            }
        }
        return;
    }
    let old = area_sums_f64(&mesh.indices, &mesh.positions);
    let new = area_sums_f64(&out.indices, &out.positions);
    for (name, level) in [
        ("outline_normal", Level::Point),
        ("curve_normal", Level::Point),
        ("shading_normal", Level::Corner),
    ] {
        if let Some(attr) = out.attributes.get_mut(name)
            && attr.level == level
            && attr.width == 3
            && let Values::F32(vals) = &mut attr.values
            && vals.len() == n * 3
        {
            let mut next = vals.to_vec();
            for ((chunk, &o), &nw) in next.as_chunks_mut::<3>().0.iter_mut().zip(&old).zip(&new) {
                *chunk = rotate_dir(o, nw, *chunk);
            }
            *vals = next.into();
        }
    }
    for name in ["tangent", "TANGENT"] {
        if let Some(attr) = out.attributes.get_mut(name)
            && matches!(attr.level, Level::Corner | Level::Point)
            && let Values::F32(vals) = &mut attr.values
        {
            if attr.width == 3 && vals.len() == n * 3 {
                let mut next = vals.to_vec();
                for ((chunk, &o), &nw) in next.as_chunks_mut::<3>().0.iter_mut().zip(&old).zip(&new) {
                    *chunk = rotate_dir(o, nw, *chunk);
                }
                *vals = next.into();
            } else if attr.width == 4 && vals.len() == n * 4 {
                let mut next = vals.to_vec();
                for ((chunk, &o), &nw) in next.as_chunks_mut::<4>().0.iter_mut().zip(&old).zip(&new) {
                    let [x, y, z] = rotate_dir(o, nw, [chunk[0], chunk[1], chunk[2]]);
                    chunk[0] = x;
                    chunk[1] = y;
                    chunk[2] = z;
                }
                *vals = next.into();
            }
        }
    }
}

#[must_use]
pub fn displace_mesh(mesh: &Mesh, displace: &dyn Fn(usize, Vec3) -> Vec3) -> Option<Mesh> {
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
            transport(&mesh.indices, &mesh.positions, &positions, old, None)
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
                let targets =
                    |rest: &Rows, delta: &Rows| -> Rows { shifted(rest, delta).map(|p| p.to_array()).collect() };
                transport(
                    &mesh.indices,
                    &targets(&mesh.positions, &morph.positions),
                    &targets(&positions, &deltas),
                    old,
                    mesh.normals.as_ref().zip(normals.as_ref()),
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
            transport_vector_attributes(mesh, &mut out);
        }
        out
    })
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
}
