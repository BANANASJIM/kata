//! One sheet in several states: which samples are one point in all of them, and smooth normals for each.
use std::collections::{BTreeMap, HashMap};
use std::iter::once;

use glam::Vec3;

use super::Point;
use crate::mesh::vertex_normals;

/// Positions of every sample per state, beside the rest positions.
pub type States = BTreeMap<String, Vec<Point>>;

/// Samples this close in meters are one point. It absorbs rounding such as sin(2 pi) around a closed ring.
const COINCIDENT: f32 = 1e-7;

/// Gives samples that coincide in every state the same coordinates and returns the first sample of each point.
pub fn merge(rest: &mut [Point], states: &mut States) -> Vec<u32> {
    let mut first = HashMap::new();
    (0_u32..)
        .zip(0..rest.len())
        .map(|(id, i)| {
            let cell: Vec<_> = once(rest[i])
                .chain(states.values().map(|state| state[i]))
                .map(|p| (Vec3::from(p).as_dvec3() / f64::from(COINCIDENT)).round().as_i64vec3())
                .collect();
            let leader = *first.entry(cell).or_insert(id);
            for points in once(&mut *rest).chain(states.values_mut().map(Vec::as_mut_slice)) {
                points[i] = points[leader as usize];
            }
            leader
        })
        .collect()
}

#[must_use]
pub fn flat(points: &[Point], face: [u32; 3]) -> bool {
    let [a, b, c] = face.map(|i| Vec3::from(points[i as usize]));
    let longest = (b - a).length().max((c - b).length()).max((a - c).length());
    (b - a).cross(c - a).length() <= COINCIDENT * longest
}

/// Smooth normals over points that `leader` merges. Samples that only touch in this state stay apart, and a point
/// whose faces are all flat here gets [0, 0, 0].
#[must_use]
pub fn normals(points: &[Point], faces: &[[u32; 3]], leader: &[u32]) -> Vec<Point> {
    let faces: Vec<_> = faces.iter().copied().filter(|&face| !flat(points, face)).collect();
    let mut normals = vertex_normals(&apart(points, leader), &faces).to_vec();
    for &i in faces.as_flattened() {
        normals[leader[i as usize] as usize] = normals[i as usize];
    }
    for (i, &j) in leader.iter().enumerate() {
        normals[i] = normals[j as usize];
    }
    normals
}

/// meshoptimizer joins equal positions, so move each further point at one position to the next float.
fn apart(points: &[Point], leader: &[u32]) -> Vec<Point> {
    let mut places: HashMap<[u32; 3], Vec<u32>> = HashMap::new();
    points
        .iter()
        .zip(leader)
        .map(|(&[x, y, z], &id)| {
            let here = places.entry([x, y, z].map(f32::to_bits)).or_default();
            let rank = here.iter().position(|&known| known == id).unwrap_or_else(|| {
                here.push(id);
                here.len() - 1
            });
            [(0..rank).fold(x, |x, _| x.next_up()), y, z]
        })
        .collect()
}

/// Where one state leaves a point no direction, take it from another, so blends keep a usable normal.
pub fn fill(rest: &mut [Point], states: &mut States) {
    for i in 0..rest.len() {
        let known = once(rest[i])
            .chain(states.values().map(|state| state[i]))
            .find(|&normal| Vec3::from(normal) != Vec3::ZERO)
            .unwrap_or_default();
        for normals in once(&mut *rest).chain(states.values_mut().map(Vec::as_mut_slice)) {
            if Vec3::from(normals[i]) == Vec3::ZERO {
                normals[i] = known;
            }
        }
    }
}
