use glam::{DQuat, Vec3};
use kata_model::{Column, Mesh, Morph, area_sums_f64};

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
    changed.then(|| Mesh {
        positions,
        normals,
        morphs,
        ..mesh.clone()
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
