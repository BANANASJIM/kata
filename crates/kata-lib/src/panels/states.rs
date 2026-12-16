//! One sheet in several states: which samples are one point in all of them, and smooth normals for each.
use std::collections::{BTreeMap, HashMap};
use std::iter::once;

use glam::{IVec3, Vec3};

use super::Point;
use crate::mesh::vertex_normals;

/// Positions of every sample per state, beside the rest positions.
pub type States = BTreeMap<String, Vec<Point>>;

/// The widest one point may be, in meters. It spans several f32 steps at head height, so rounding around a closed
/// ring never leaves a gap.
const COINCIDENT: f32 = 1e-6;

/// Gives samples that coincide in every state the same coordinates and returns the first sample of each point.
///
/// The closest samples join first and no point grows past `COINCIDENT`, so a dense taper keeps its samples.
pub fn merge(rest: &mut [Point], states: &mut States) -> Vec<u32> {
    let mut layers: Vec<_> = once(rest).chain(states.values_mut().map(Vec::as_mut_slice)).collect();
    let equal = identical(&layers);
    let gap = |i: usize, j: usize| {
        let gaps = layers
            .iter()
            .map(|points| Vec3::from(points[i]).distance(points[j].into()));
        gaps.fold(0.0, f32::max)
    };
    let mut pairs = neighbors(layers[0], &equal, gap);
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    let mut group: Vec<_> = (0..equal.len()).collect();
    let mut members: Vec<_> = group.iter().map(|&i| vec![i]).collect();
    for (_, i, j) in pairs {
        let (a, b) = (group[i].min(group[j]), group[i].max(group[j]));
        let fits = |p: usize| members[b].iter().all(|&q| gap(p, q) <= COINCIDENT);
        if a != b && members[a].iter().all(|&p| fits(p)) {
            let joined = std::mem::take(&mut members[b]);
            for &q in &joined {
                group[q] = a;
            }
            members[a].extend(joined);
        }
    }
    let leaders: Vec<_> = equal.into_iter().map(|i| group[i]).collect();
    for points in &mut layers {
        for (i, &leader) in leaders.iter().enumerate() {
            points[i] = points[leader];
        }
    }
    leaders
        .into_iter()
        .map(|i| u32::try_from(i).expect("vertex indices fit u32"))
        .collect()
}

/// The first sample with exactly the same coordinates in every state, so whole rows at a pole cost nothing to pair.
fn identical(layers: &[&mut [Point]]) -> Vec<usize> {
    let mut first = HashMap::new();
    (0..layers[0].len())
        .map(|i| {
            let key: Vec<_> = layers.iter().map(|points| points[i].map(f32::to_bits)).collect();
            *first.entry(key).or_insert(i)
        })
        .collect()
}

/// Pairs of distinct samples within `COINCIDENT` in every state, with their widest gap.
fn neighbors(rest: &[Point], equal: &[usize], gap: impl Fn(usize, usize) -> f32) -> Vec<(f32, usize, usize)> {
    let mut cells: HashMap<IVec3, Vec<usize>> = HashMap::new();
    let mut pairs = Vec::new();
    for (i, &point) in rest.iter().enumerate().filter(|&(i, _)| equal[i] == i) {
        let cell = (Vec3::from(point) / COINCIDENT).floor().as_ivec3();
        for offset in 0..27 {
            let beside = cell + IVec3::new(offset % 3, offset / 3 % 3, offset / 9) - IVec3::ONE;
            for &j in cells.get(&beside).into_iter().flatten() {
                let gap = gap(i, j);
                if gap <= COINCIDENT {
                    pairs.push((gap, j, i));
                }
            }
        }
        cells.entry(cell).or_default().push(i);
    }
    pairs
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
