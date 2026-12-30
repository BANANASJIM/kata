use std::collections::{BTreeMap, HashMap};

use glam::{DVec3, Vec3};
pub use kata_model::position_remap;
use kata_model::{Column, Sets, seam_remap};
use meshopt::generate_normals_decoder;

use crate::{
    bvh::{Aabb, AabbBvh},
    topology::edge_key,
};

#[must_use]
pub fn vertex_normals(positions: &[[f32; 3]], faces: &[[u32; 3]]) -> Column<[f32; 3]> {
    let corners = generate_normals_decoder(Some(faces.as_flattened()), positions, std::f32::consts::PI, 0.0);
    let mut normals = vec![[0.0; 3]; positions.len()];
    for (&vertex, normal) in faces.as_flattened().iter().zip(corners) {
        normals[vertex as usize] = normal;
    }
    normals.into()
}

/// Normals whose cosine is at most this belong to opposite sides of a sheet.
const OPPOSITE: f64 = -0.8;

/// `seam_remap` for cloth: the two sides of a sheet that lies on itself stay apart, and so do points of different
/// `groups`.
pub fn sheet_remap(
    positions: &[[f32; 3]],
    corners: &[u32],
    face_sizes: &[u32],
    groups: Option<&[i32]>,
) -> Result<Vec<u32>, String> {
    if face_sizes.iter().map(|&n| n as usize).sum::<usize>() > corners.len() {
        return Err("faces name more corners than there are".into());
    }
    if let Some(corner) = corners.iter().find(|&&v| v as usize >= positions.len()) {
        return Err(format!("faces name point {corner} of {}", positions.len()));
    }
    let at = |v: u32| Vec3::from(positions[v as usize]).as_dvec3();
    let mut normals = vec![DVec3::ZERO; positions.len()];
    let mut rest = corners;
    for &size in face_sizes {
        let (face, after) = rest.split_at(size as usize);
        rest = after;
        for i in 2..face.len() {
            let fan = [face[0], face[i - 1], face[i]];
            let [a, b, c] = fan.map(at);
            for v in fan {
                normals[v as usize] += (b - a).cross(c - a);
            }
        }
    }
    for normal in &mut normals {
        *normal = normal.normalize_or_zero();
    }
    let mut first = seam_remap(positions);
    let mut sides: HashMap<u32, Vec<usize>> = HashMap::new();
    for (v, first) in first.iter_mut().enumerate() {
        let sides = sides.entry(*first).or_default();
        let same = |&u: &usize| groups.is_none_or(|g| g[u] == g[v]) && normals[u].dot(normals[v]) > OPPOSITE;
        let side = sides.iter().copied().find(same).unwrap_or_else(|| {
            sides.push(v);
            v
        });
        *first = u32::try_from(side).expect("rows fit u32");
    }
    Ok(first)
}

/// The part of the shortest border edge at a border point within which a point of another part is the same point.
const JOINED: f64 = 0.01;

/// The first point at each place, where a border point that nearly meets a point of another part counts as one place too.
///
/// Game models come apart like that where the material changes. An opening within one part, such as closed lips, stays
/// open. The other point need not be on a border: some models close their parts with hidden faces.
#[must_use]
pub fn joined_borders(positions: &[[f32; 3]], faces: &[[u32; 3]]) -> Vec<u32> {
    let first = position_remap(positions);
    let mut part = Sets::new(positions.len());
    let mut edges: HashMap<_, u32> = HashMap::new();
    for face in faces {
        let [a, b, c] = face.map(|v| first[v as usize]);
        if a == b || b == c || c == a {
            continue;
        }
        for (u, v) in [(a, b), (b, c), (c, a)] {
            *edges.entry(edge_key(u, v)).or_default() += 1;
            part.join(u as usize, v as usize);
        }
    }
    let at = |i: u32| Vec3::from(positions[i as usize]).as_dvec3();
    let mut border: BTreeMap<u32, f64> = BTreeMap::new();
    for ((a, b), _) in edges.into_iter().filter(|&(_, count)| count == 1) {
        for i in [a, b] {
            let shortest = border.entry(i).or_insert(f64::INFINITY);
            *shortest = shortest.min(at(a).distance(at(b)));
        }
    }
    let used: Vec<_> = (0..)
        .zip(&first)
        .filter(|&(i, &leader)| i == leader)
        .map(|(i, _)| i)
        .collect();
    let boxes: Vec<_> = used.iter().map(|&i| Aabb::from_points([at(i)])).collect();
    let bvh = AabbBvh::build(&boxes);
    let mut close = Vec::new();
    let mut leader = Sets::new(positions.len());
    for (&i, &edge) in &border {
        let near = edge * JOINED;
        bvh.query(at(i), near, &mut close);
        let other = close
            .iter()
            .map(|&k| used[k])
            .map(|j| (j, at(i).distance(at(j))))
            .filter(|&(j, far)| far <= near.min(border.get(&j).map_or(near, |edge| edge * JOINED)))
            .filter(|&(j, _)| part.root(i as usize) != part.root(j as usize))
            .min_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((j, _)) = other {
            leader.join(i as usize, j as usize);
        }
    }
    let leader = leader.roots();
    first.into_iter().map(|i| leader[i as usize]).collect()
}

/// Simple cycles of singly incident edges after welding. Follow the winding
/// at the first vertex when possible, but never rely on consistent winding
/// to reach the other end of an edge.
#[must_use]
pub fn boundary_loops(positions: &[[f32; 3]], faces: &[[u32; 3]]) -> Vec<Vec<u32>> {
    let first = position_remap(positions);
    let mut edges = HashMap::new();
    for face in faces {
        let [a, b, c] = face.map(|v| first[v as usize]);
        if a == b || b == c || c == a {
            continue;
        }
        for [u, v] in [[a, b], [b, c], [c, a]] {
            edges
                .entry([u.min(v), u.max(v)])
                .and_modify(|edge| *edge = None)
                .or_insert(Some([u, v]));
        }
    }
    let mut neighbors: BTreeMap<u32, Vec<(bool, u32)>> = BTreeMap::new();
    for [a, b] in edges.into_values().flatten() {
        neighbors.entry(a).or_default().push((false, b));
        neighbors.entry(b).or_default().push((true, a));
    }
    let mut loops = Vec::new();
    while let Some((start, adjacent)) = neighbors.pop_first() {
        let &[a, b] = adjacent.as_slice() else { continue };
        let mut chain = vec![start];
        let mut next = a.min(b).1;
        while next != start {
            let Some(adjacent) = neighbors.remove(&next) else { break };
            let &[(_, u), (_, v)] = adjacent.as_slice() else { break };
            let previous = chain[chain.len() - 1];
            chain.push(next);
            next = if u == previous { v } else { u };
        }
        if next == start && chain.len() >= 3 {
            loops.push(chain);
        }
    }
    loops
}

// Express each triangle in an orthonormal frame along its first edge.
// The singular values of posed * inverse(bind) are the principal stretches.
// The sum/difference formula avoids subtracting nearly equal squared metrics.
#[must_use]
pub fn principal_stretches(face: [u32; 3], rest: &[[f32; 3]], posed: &[[f32; 3]]) -> Option<[f64; 2]> {
    let edges = |m: &[[f32; 3]]| {
        let [origin, a, b] = face.map(|j| glam::DVec3::from(m[j as usize].map(f64::from)));
        (a - origin, b - origin)
    };
    let (base, side) = edges(rest);
    let area = base.cross(side).length();
    if area == 0.0 {
        return None;
    }
    let (first, second) = edges(posed);
    let axis = first / base.length();
    let transverse = (second * base.length() - axis * base.dot(side)) / area;
    let trace = axis.length_squared() + transverse.length_squared();
    let twice_det = 2.0 * axis.cross(transverse).length();
    let sum = (trace + twice_det).sqrt();
    let diff = if sum == 0.0 {
        0.0
    } else {
        (axis.length_squared() - transverse.length_squared()).hypot(2.0 * axis.dot(transverse)) / sum
    };
    Some([sum.midpoint(diff), (sum - diff) * 0.5])
}
