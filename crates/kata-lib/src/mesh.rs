use std::{
    collections::{BTreeMap, HashMap, HashSet},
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

fn canonical_loop(mut chain: Vec<u32>, boundary_dir: &BTreeMap<(u32, u32), [u32; 2]>) -> Vec<u32> {
    let min_pos = chain.iter().enumerate().min_by_key(|&(_, &v)| v).map_or(0, |(i, _)| i);
    chain.rotate_left(min_pos);
    let start = chain[0];
    let pref = |nbr: u32| -> (bool, u32) {
        let dir = boundary_dir[&edge_key(start, nbr)];
        (dir[0] != start, nbr)
    };
    if pref(chain[chain.len() - 1]) < pref(chain[1]) {
        chain[1..].reverse();
    }
    chain
}

fn decompose_simple_loops(
    cycle: &[(u32, (u32, u32))],
    boundary_dir: &BTreeMap<(u32, u32), [u32; 2]>,
    out: &mut Vec<Vec<u32>>,
) {
    let mut stack: Vec<u32> = Vec::with_capacity(cycle.len());
    let mut pos: HashMap<u32, usize> = HashMap::new();
    for &(v, _) in cycle {
        if let Some(&idx) = pos.get(&v) {
            let simple: Vec<u32> = stack.drain(idx..).collect();
            for &u in &simple {
                pos.remove(&u);
            }
            if simple.len() >= 3 {
                out.push(canonical_loop(simple, boundary_dir));
            }
        }
        pos.insert(v, stack.len());
        stack.push(v);
    }
    if stack.len() >= 3 {
        out.push(canonical_loop(stack, boundary_dir));
    }
}

fn boundary_pairs(
    valid_faces: &[[u32; 3]],
    edge_faces: &HashMap<(u32, u32), Vec<usize>>,
    boundary_face: &HashMap<(u32, u32), usize>,
) -> HashMap<(u32, (u32, u32)), (u32, u32)> {
    let mut adj: HashMap<u32, Vec<(u32, u32)>> = HashMap::new();
    for &key in boundary_face.keys() {
        adj.entry(key.0).or_default().push(key);
        adj.entry(key.1).or_default().push(key);
    }

    let mut pairs = HashMap::new();
    for (v, edges) in adj {
        if let &[e0, e1] = edges.as_slice() {
            pairs.insert((v, e0), e1);
            pairs.insert((v, e1), e0);
            continue;
        }
        if edges.len() <= 2 {
            continue;
        }
        // Only bow-tie vertices (>2 boundary edges) walk manifold triangle fans to split loops.
        for start_key in edges {
            let mut cur_face = boundary_face[&start_key];
            let mut cur_other = if start_key.0 == v { start_key.1 } else { start_key.0 };
            for _ in 0..valid_faces.len() {
                let Some(next_other) = valid_faces[cur_face].into_iter().find(|&x| x != v && x != cur_other) else {
                    break;
                };
                let next_key = edge_key(v, next_other);
                if next_key == start_key {
                    break;
                }
                let inc = &edge_faces[&next_key];
                if inc.len() == 1 {
                    pairs.insert((v, start_key), next_key);
                    break;
                }
                if inc.len() != 2 {
                    break;
                }
                cur_face = if inc[0] == cur_face { inc[1] } else { inc[0] };
                cur_other = next_other;
            }
        }
    }
    pairs
}

/// Simple cycles of singly incident edges after welding.
///
/// Follows the winding at the first vertex when possible without relying on consistent winding across faces, pairs
/// degree-2 boundary vertices directly, and pairs boundary edges across each incident manifold triangle fan at
/// bow-tie vertices (>2 boundary edges).
#[must_use]
pub fn boundary_loops(positions: &[[f32; 3]], faces: &[[u32; 3]]) -> Vec<Vec<u32>> {
    let first = position_remap(positions);
    let mut edge_faces: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    let mut valid_faces: Vec<[u32; 3]> = Vec::new();
    for face in faces {
        let [a, b, c] = face.map(|v| first[v as usize]);
        if a == b || b == c || c == a {
            continue;
        }
        let fi = valid_faces.len();
        valid_faces.push([a, b, c]);
        for [u, v] in [[a, b], [b, c], [c, a]] {
            edge_faces.entry(edge_key(u, v)).or_default().push(fi);
        }
    }
    let mut boundary_dir: BTreeMap<(u32, u32), [u32; 2]> = BTreeMap::new();
    let mut boundary_face: HashMap<(u32, u32), usize> = HashMap::new();
    for (fi, &[a, b, c]) in valid_faces.iter().enumerate() {
        for [u, v] in [[a, b], [b, c], [c, a]] {
            let key = edge_key(u, v);
            if edge_faces[&key].len() == 1 {
                boundary_dir.insert(key, [u, v]);
                boundary_face.insert(key, fi);
            }
        }
    }
    let pairs = boundary_pairs(&valid_faces, &edge_faces, &boundary_face);
    let mut visited: HashSet<(u32, u32)> = HashSet::new();
    let mut loops = Vec::new();
    for (&start_key, &[dir_u, dir_v]) in &boundary_dir {
        if visited.contains(&start_key) {
            continue;
        }
        let mut cycle = Vec::new();
        let mut cur_key = start_key;
        let (mut from, mut to) = (dir_u, dir_v);
        let mut closed = false;
        while visited.insert(cur_key) {
            cycle.push((from, cur_key));
            let Some(&next_key) = pairs.get(&(to, cur_key)) else {
                break;
            };
            if next_key == start_key {
                closed = to == dir_u;
                break;
            }
            if visited.contains(&next_key) {
                break;
            }
            let next_to = if next_key.0 == to { next_key.1 } else { next_key.0 };
            from = to;
            to = next_to;
            cur_key = next_key;
        }
        if closed {
            decompose_simple_loops(&cycle, &boundary_dir, &mut loops);
        }
    }
    loops.sort();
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
