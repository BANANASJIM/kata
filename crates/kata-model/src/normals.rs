use glam::{DVec3, Vec3};

use crate::Column;

/// Face-area-weighted normal sums, accumulated at `slot(corner)` from the points `point(corner)`.
pub fn area_sums(
    faces: &[[u32; 3]],
    len: usize,
    point: impl Fn(u32) -> Vec3,
    slot: impl Fn(u32) -> usize,
) -> Vec<Vec3> {
    let mut sums = vec![Vec3::ZERO; len];
    for face in faces {
        let [a, b, c] = face.map(&point);
        let area_normal = (b - a).cross(c - a);
        for &corner in face {
            sums[slot(corner)] += area_normal;
        }
    }
    sums
}

/// Unit vertex normals weighted by face area; zero where a vertex has no area.
#[must_use]
pub fn area_normals(points: &[[f32; 3]], faces: &[[u32; 3]]) -> Column<[f32; 3]> {
    area_sums(faces, points.len(), |v| points[v as usize].into(), |v| v as usize)
        .into_iter()
        .map(|sum| sum.normalize_or_zero().to_array())
        .collect()
}

/// `area_sums` in double precision, for transport that compares sums of two states.
#[must_use]
pub fn area_sums_f64(faces: &[[u32; 3]], positions: &[[f32; 3]]) -> Vec<DVec3> {
    let mut sums = vec![DVec3::ZERO; positions.len()];
    for face in faces {
        let [a, b, c] = face.map(|v| Vec3::from(positions[v as usize]).as_dvec3());
        let area_normal = (b - a).cross(c - a);
        for &v in face {
            sums[v as usize] += area_normal;
        }
    }
    sums
}
