use std::collections::{BTreeMap, HashMap};

use bytemuck::Pod;
use kata_model::{Attribute, Column, Mesh, Morph};
use meshopt::{generate_normals_decoder, generate_position_remap_decoder};
use serde::Serialize;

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

#[derive(Debug, Default, Serialize)]
pub struct Welded {
    pub vertices: [usize; 2],
    pub differing: BTreeMap<String, usize>,
    pub degenerate_faces: usize,
}

#[must_use]
pub fn weld(mesh: &Mesh) -> (Mesh, Column<u32>, Welded) {
    let first = position_remap(&mesh.positions);
    let kept: Vec<usize> = (0..first.len())
        .filter(|&vertex| first[vertex] as usize == vertex)
        .collect();
    let mut slot = vec![0; first.len()];
    for (new, &old) in (0_u32..).zip(&kept) {
        slot[old] = new;
    }
    let remap: Column<u32> = first.iter().map(|&kept| slot[kept as usize]).collect();
    let mut by = Gather {
        first: &first,
        kept: &kept,
        differing: BTreeMap::new(),
    };
    let positions = by.gather("positions", &mesh.positions);
    let normals = mesh.normals.as_ref().map(|c| by.gather("normals", c));
    let uvs = mesh.uvs.as_ref().map(|c| by.gather("uvs", c));
    let joints = mesh.joints.as_ref().map(|c| by.gather("joints", c));
    let weights = mesh.weights.as_ref().map(|c| by.gather("weights", c));
    let point_ids = mesh.point_ids.as_ref().map(|c| by.gather("point_ids", c));
    let morphs = mesh
        .morphs
        .iter()
        .map(|(name, morph)| {
            let morph = Morph {
                positions: by.gather(&format!("morphs.{name}.positions"), &morph.positions),
                normals: morph
                    .normals
                    .as_ref()
                    .map(|c| by.gather(&format!("morphs.{name}.normals"), c)),
            };
            (name.clone(), morph)
        })
        .collect();
    let attributes = mesh
        .attributes
        .iter()
        .map(|(name, attribute)| {
            let rows: Vec<&[f32]> = attribute.values.chunks(attribute.width).collect();
            let rows = by.gather(&format!("attributes.{name}"), &rows);
            let attribute = Attribute {
                width: attribute.width,
                values: rows.iter().flat_map(|row| row.iter().copied()).collect(),
            };
            (name.clone(), attribute)
        })
        .collect();
    let indices: Column<[u32; 3]> = mesh
        .indices
        .iter()
        .map(|face| face.map(|vertex| remap[vertex as usize]))
        .collect();
    let report = Welded {
        vertices: [mesh.positions.len(), kept.len()],
        degenerate_faces: indices.iter().filter(|[a, b, c]| a == b || b == c || a == c).count(),
        differing: by.differing,
    };
    let welded = Mesh {
        positions,
        indices,
        normals,
        uvs,
        joints,
        weights,
        point_ids,
        attributes,
        morphs,
        ..mesh.clone()
    };
    (welded, remap, report)
}

struct Gather<'a> {
    first: &'a [u32],
    kept: &'a [usize],
    differing: BTreeMap<String, usize>,
}

impl Gather<'_> {
    fn gather<T: Copy + Bits>(&mut self, name: &str, values: &[T]) -> Column<T> {
        let count = (0..values.len())
            .filter(|&vertex| values[vertex].bits() != values[self.first[vertex] as usize].bits())
            .count();
        if count > 0 {
            self.differing.insert(name.into(), count);
        }
        self.kept.iter().map(|&vertex| values[vertex]).collect()
    }
}

trait Bits {
    fn bits(&self) -> &[u8];
}

impl<T: Pod, const N: usize> Bits for [T; N] {
    fn bits(&self) -> &[u8] {
        bytemuck::cast_slice(self)
    }
}

impl Bits for u32 {
    fn bits(&self) -> &[u8] {
        bytemuck::bytes_of(self)
    }
}

impl Bits for &[f32] {
    fn bits(&self) -> &[u8] {
        bytemuck::cast_slice(self)
    }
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
