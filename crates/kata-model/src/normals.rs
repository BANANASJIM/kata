use std::collections::HashMap;

use glam::{DVec3, Vec3};

use crate::{Column, Mesh, position_remap};

/// Face-area-weighted normal sums, accumulated at `slot(corner)` from the points `point(corner)`.
pub fn area_sums(
    faces: &[[u32; 3]],
    len: usize,
    point: impl Fn(u32) -> Vec3,
    slot: impl Fn(u32) -> usize,
) -> Vec<Vec3> {
    let mut sums = vec![Vec3::ZERO; len];
    add_areas(&mut sums, faces, point, slot);
    sums
}

fn add_areas(sums: &mut [Vec3], faces: &[[u32; 3]], point: impl Fn(u32) -> Vec3, slot: impl Fn(u32) -> usize) {
    for face in faces {
        let [a, b, c] = face.map(&point);
        let area_normal = (b - a).cross(c - a);
        for &corner in face {
            sums[slot(corner)] += area_normal;
        }
    }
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

/// The place of each point, numbered from zero, and how many places there are.
pub fn position_groups(points: &[[f32; 3]]) -> (Vec<usize>, usize) {
    let mut numbers = vec![0; points.len()];
    let mut count = 0;
    let group_of = position_remap(points)
        .into_iter()
        .enumerate()
        .map(|(i, first)| {
            if i == first as usize {
                numbers[i] = count;
                count += 1;
            }
            numbers[first as usize]
        })
        .collect();
    (group_of, count)
}

const REFLEX_EPS: f64 = 1e-12;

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
        let cross = e_next.cross(e_prev);
        let mut angle = cross.length().atan2(e_next.dot(e_prev));
        if cross.dot(face_normal) < -REFLEX_EPS * e_next.length() * e_prev.length() {
            angle = std::f64::consts::TAU - angle;
        }
        sums[group_of[cur]] += face_normal * angle;
        if let Some(ref mut fb) = fallback {
            fb[cur].get_or_insert(face_normal);
        }
    }
}

/// Angle-weighted smooth unit normals over triangles, welded across equal positions; zero when degenerate.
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

/// Positions in the current pose, the mesh with its polygon topology, and the stored normal per point.
pub type Shaded<'a> = (&'a [[f32; 3]], &'a Mesh, &'a [[f32; 3]]);

/// What `shape_normals` finds for one mesh.
pub struct ShapeNormals {
    pub normals: Column<[f32; 3]>,
    /// The faces as a whole are wound against the mesh's own normals.
    pub against: bool,
}

/// Mean cosine to a mesh's own normals under which it is wound inside out. Two sheets back to back that share their
/// normals, as hair cards do, come to about 0.
const AGAINST: f32 = -0.5;

/// Angle-weighted polygon normals of the shape the points form, over several meshes at once.
///
/// Faces that meet at a position blend where the meshes' own normals there are within `hard_edge_deg` of each other:
/// hard edges stay hard, and points split only for a UV seam or between two meshes stay smooth. A point without a face
/// area keeps its own. A mesh wound against its own normals as a whole keeps their side, so that a renderer, which goes
/// by the winding, lights it from inside and the fault shows.
#[must_use]
pub fn shape_normals(meshes: &[Shaded<'_>], hard_edge_deg: f32) -> Vec<ShapeNormals> {
    let alike = hard_edge_deg.to_radians().cos();
    let everywhere: Vec<_> = meshes.iter().flat_map(|&(points, ..)| points).copied().collect();
    let mut places = position_remap(&everywhere).into_iter();
    let mut at: HashMap<u32, Vec<(Vec3, usize)>> = HashMap::new();
    let mut count = 0;
    let groups: Vec<Vec<usize>> = meshes
        .iter()
        .map(|&(_, _, normals)| {
            let grouped = normals.iter().zip(&mut places).map(|(&n, place)| {
                let facing = Vec3::from(n);
                let sides = at.entry(place).or_default();
                if let Some(&(_, group)) = sides.iter().find(|(side, _)| side.dot(facing) >= alike) {
                    return group;
                }
                sides.push((facing, count));
                count += 1;
                count - 1
            });
            grouped.collect()
        })
        .collect();
    let mut sums = vec![DVec3::ZERO; count];
    for (&(points, mesh, _), group_of) in meshes.iter().zip(&groups) {
        for face in mesh.polygons() {
            accumulate_polygon(points, &face.corners, group_of, &mut sums, None);
        }
    }
    meshes
        .iter()
        .zip(&groups)
        .map(|(&(_, _, normals), group_of)| {
            let mut shaped: Vec<Vec3> = group_of
                .iter()
                .zip(normals)
                .map(|(&group, &own)| {
                    sums[group]
                        .try_normalize()
                        .map_or_else(|| Vec3::from(own), DVec3::as_vec3)
                })
                .collect();
            let over: f32 = shaped
                .iter()
                .zip(normals)
                .map(|(n, &own)| n.dot(own.into()) - AGAINST)
                .sum();
            let against = over < 0.0;
            if against {
                for n in &mut shaped {
                    *n = -*n;
                }
            }
            ShapeNormals {
                normals: shaped.into_iter().map(|n| n.to_array()).collect(),
                against,
            }
        })
        .collect()
}

/// Share of a surface's area that its faces' directions may leave over for it to look closed.
const CLOSED_AREA: f64 = 1e-3;

/// Whether the triangles close, across points split at one position, and all turn to the inside.
#[must_use]
pub fn closed_inside_out(points: &[[f32; 3]], faces: &[[u32; 3]]) -> bool {
    let Some(&first) = faces.first() else {
        return false;
    };
    let at = |v: u32| Vec3::from(points[v as usize]).as_dvec3();
    let origin = at(first[0]);
    let (mut volume, mut left, mut area) = (0., DVec3::ZERO, 0.);
    for face in faces {
        let [a, b, c] = face.map(|v| at(v) - origin);
        let turned = (b - a).cross(c - a);
        volume += a.dot(turned);
        left += turned;
        area += turned.length();
    }
    if volume >= 0. || left.length() > CLOSED_AREA * area {
        return false;
    }
    let (group_of, _) = position_groups(points);
    let mut open: HashMap<[usize; 2], i32> = HashMap::new();
    for face in faces {
        let [a, b, c] = face.map(|v| group_of[v as usize]);
        for [u, v] in [[a, b], [b, c], [c, a]] {
            if u != v {
                *open.entry([u.min(v), u.max(v)]).or_default() += if u < v { 1 } else { -1 };
            }
        }
    }
    open.values().all(|&count| count == 0)
}

/// Angle-weighted smooth unit vertex normals over polygons, welded across equal positions.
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

#[test]
fn reflex_corner_weights_the_full_interior_angle_against_a_vertical_face() {
    let mesh = Mesh {
        positions: vec![
            [0., 0., 0.],
            [4., 0., 0.],
            [4., 1., 0.],
            [1., 1., 0.],
            [1., 4., 0.],
            [0., 4., 0.],
            [4., 1., 2.],
            [1., 1., 2.],
        ]
        .into(),
        indices: vec![[0, 1, 2], [0, 2, 3], [0, 3, 4], [0, 4, 5], [3, 2, 6], [3, 6, 7]].into(),
        polygon_sizes: Some(vec![6, 4].into()),
        ..Mesh::default()
    };
    let expected = Vec3::new(0., -1., 3.).normalize();
    let smooth = smooth_vertex_normals(&mesh);
    let shape = shape_normals(&[(&mesh.positions, &mesh, &smooth)], 60.);
    for normals in [&smooth, &shape[0].normals] {
        assert!(Vec3::from(normals[3]).distance(expected) < 1e-6, "{:?}", normals[3]);
    }
}
