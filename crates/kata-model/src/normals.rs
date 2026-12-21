use std::collections::HashMap;

use glam::{DVec3, Vec3};

use crate::{Column, Mesh};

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

fn position_groups(points: &[[f32; 3]]) -> (Vec<usize>, usize) {
    let key = |p: [f32; 3]| p.map(|c| (c + 0.0_f32).to_bits());
    let mut groups: HashMap<[u32; 3], usize> = HashMap::with_capacity(points.len());
    let mut group_of = Vec::with_capacity(points.len());
    for &p in points {
        let next = groups.len();
        group_of.push(*groups.entry(key(p)).or_insert(next));
    }
    (group_of, groups.len())
}

fn accumulate_polygon(
    points: &[[f32; 3]],
    corners: &[u32],
    group_of: &[usize],
    sums: &mut [DVec3],
    mut fallback: Option<&mut [Option<DVec3>]>,
) {
    let k = corners.len();
    if k < 3 {
        return;
    }
    let p0 = Vec3::from(points[corners[0] as usize]).as_dvec3();
    let mut face_cross = DVec3::ZERO;
    for i in 0..k {
        let p_cur = Vec3::from(points[corners[i] as usize]).as_dvec3();
        let p_next = Vec3::from(points[corners[(i + 1) % k] as usize]).as_dvec3();
        face_cross += (p_cur - p0).cross(p_next - p0);
    }
    let Some(face_normal) = face_cross.try_normalize() else {
        return;
    };
    for i in 0..k {
        let prev = corners[(i + k - 1) % k] as usize;
        let cur = corners[i] as usize;
        let next = corners[(i + 1) % k] as usize;
        let p_prev = Vec3::from(points[prev]).as_dvec3();
        let p_cur = Vec3::from(points[cur]).as_dvec3();
        let p_next = Vec3::from(points[next]).as_dvec3();
        let e_next = p_next - p_cur;
        let e_prev = p_prev - p_cur;
        let angle = e_next.cross(e_prev).length().atan2(e_next.dot(e_prev));
        sums[group_of[cur]] += face_normal * angle;
        if let Some(ref mut fb) = fallback {
            fb[cur].get_or_insert(face_normal);
        }
    }
}

/// Angle-weighted smooth unit normals over triangles, welded across equal 3D positions; zero when degenerate.
#[must_use]
pub fn smooth_normals(points: &[[f32; 3]], faces: &[[u32; 3]]) -> Column<[f32; 3]> {
    if points.is_empty() {
        return Column::from([]);
    }
    let (group_of, group_count) = position_groups(points);
    let mut sums = vec![DVec3::ZERO; group_count];
    for face in faces {
        accumulate_polygon(points, face, &group_of, &mut sums, None);
    }
    (0..points.len())
        .map(|v| {
            sums[group_of[v]]
                .try_normalize()
                .map_or(Vec3::ZERO, DVec3::as_vec3)
                .to_array()
        })
        .collect()
}

/// Angle-weighted smooth unit vertex normals over polygons, welded across equal 3D positions.
#[must_use]
pub fn smooth_vertex_normals(mesh: &Mesh) -> Column<[f32; 3]> {
    let n = mesh.positions.len();
    if n == 0 {
        return Column::from([]);
    }
    let (group_of, group_count) = position_groups(&mesh.positions);
    let mut sums = vec![DVec3::ZERO; group_count];
    let mut fallback: Vec<Option<DVec3>> = vec![None; n];
    for poly in mesh.polygons() {
        accumulate_polygon(
            &mesh.positions,
            &poly.corners,
            &group_of,
            &mut sums,
            Some(&mut fallback),
        );
    }
    (0..n)
        .map(|v| {
            sums[group_of[v]]
                .try_normalize()
                .or(fallback[v])
                .map(DVec3::as_vec3)
                .or_else(|| mesh.normals.as_deref().and_then(|ns| Vec3::from(ns[v]).try_normalize()))
                .unwrap_or(Vec3::Z)
                .to_array()
        })
        .collect()
}
