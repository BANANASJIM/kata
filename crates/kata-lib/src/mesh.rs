use std::{
    collections::{BTreeMap, HashMap},
    f64::consts::TAU,
};

use glam::Vec3;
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

/// Below this angle, two faces that lie on one another belong to surfaces that touch, not to the two sides of one.
const TOUCHING: f64 = 1e-3;

/// Faces on opposite sides of folded cloth have a normal cosine at or below this value.
const OPPOSITE: f64 = -0.8;

/// Pairs of points that a cut, such as a texture seam, made out of one: the ends of border edges that lie on one another
/// and run opposite ways, as the two sides of a cut do.
///
/// Where surfaces only touch, as closed lips do, they go on around the edge and have no border. If several are cut along
/// one line, a border belongs with the next one through the inside of its own surface.
#[must_use]
pub fn cut_pairs(positions: &[[f32; 3]], faces: &[[u32; 3]], include_opposite: bool) -> Vec<[u32; 2]> {
    let place = seam_remap(positions);
    let sides = || faces.iter().flat_map(|&[a, b, c]| [[a, b, c], [b, c, a], [c, a, b]]);
    let mut uses: HashMap<_, u32> = HashMap::new();
    for [u, v, _] in sides() {
        *uses.entry(edge_key(u, v)).or_default() += 1;
    }
    let mut borders: BTreeMap<[u32; 2], Vec<[u32; 3]>> = BTreeMap::new();
    for side @ [u, v, _] in sides() {
        let ends = [u, v].map(|i| place[i as usize]);
        if uses[&edge_key(u, v)] == 1 && ends[0] != ends[1] {
            borders.entry(ends).or_default().push(side);
        }
    }
    let at = |i: u32| Vec3::from(positions[i as usize]).as_dvec3();
    let mut pairs = Vec::new();
    let mut folded = Vec::new();
    for (&[start, end], sides) in &borders {
        let Some(others) = borders.get(&[end, start]) else {
            continue;
        };
        let axis = (at(end) - at(start)).normalize();
        for &[u, v, w] in sides {
            let across = (at(w) - at(u)).reject_from_normalized(axis);
            let inwards = across.cross(axis);
            // A lining may be closer around the edge than the other bank of this cut.
            // Reversed border directions make the normal angle supplementary to the turn.
            let candidates = others.iter().map(|&[a, b, corner]| {
                let other = at(corner) - at(b);
                let angle = other.dot(inwards).atan2(other.dot(across));
                let opposite = -angle.cos() <= OPPOSITE;
                let turn = if angle < TOUCHING { angle + TAU } else { angle };
                (opposite, turn, [a, b])
            });
            if let Some((opposite, _, [a, b])) =
                candidates.min_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.total_cmp(&b.1)))
            {
                if !opposite || include_opposite {
                    pairs.extend([[u, b], [v, a]]);
                } else {
                    folded.push([[u, b], [v, a]]);
                }
            }
        }
    }
    if !folded.is_empty() {
        follow_folds(&place, &mut pairs, folded);
    }
    pairs
}

/// A pair of facing layers alone is no evidence of a cut. Follow a known cut around a tight fold
/// only where the same two copies already meet, possibly through a third copy at a junction.
fn follow_folds(place: &[u32], pairs: &mut Vec<[u32; 2]>, folded: Vec<[[u32; 2]; 2]>) {
    let mut onward: HashMap<_, Vec<_>> = HashMap::new();
    for [a, b] in folded {
        for [here, there] in [[a, b], [b, a]] {
            if here[0] != here[1] {
                onward.entry(place[here[0] as usize]).or_default().push([here, there]);
            }
        }
    }
    let mut copies = Sets::new(place.len());
    let mut i = 0;
    while i < pairs.len() {
        let [a, b] = pairs[i].map(|v| v as usize);
        i += 1;
        copies.join(a, b);
        if let Some(next) = onward.get_mut(&place[a]) {
            next.retain(|&[[u, v], there]| {
                let met = copies.root(u as usize) == copies.root(v as usize);
                if met {
                    pairs.push(there);
                }
                !met
            });
        }
    }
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
