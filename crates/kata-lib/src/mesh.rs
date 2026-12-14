use std::collections::{BTreeMap, HashMap};

use kata_model::Column;
use meshopt::{generate_normals_decoder, generate_position_remap_decoder};

#[must_use]
pub fn vertex_normals(positions: &[[f32; 3]], faces: &[[u32; 3]]) -> Column<[f32; 3]> {
    let corners = generate_normals_decoder(Some(faces.as_flattened()), positions, std::f32::consts::PI, 0.0);
    let mut normals = vec![[0.0; 3]; positions.len()];
    for (&vertex, normal) in faces.as_flattened().iter().zip(corners) {
        normals[vertex as usize] = normal;
    }
    normals.into()
}

#[must_use]
pub fn position_remap(positions: &[[f32; 3]]) -> Vec<u32> {
    generate_position_remap_decoder(positions)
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
