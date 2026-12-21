//! A sweep updates independent sets. Fold stencils also couple the opposite corners.
use super::strain::Strain;
use crate::{graph, hinge, weights::INFLUENCES};
use kata_gpu::compute::index;
use kata_model::Mesh;

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub(super) struct Vertex {
    point: [f32; 3],
    begin: u32,
    split: u32,
    end: u32,
    padding: [u32; 2],
    joints: [u32; 4],
    weights: [f32; 4],
}

pub(super) struct Topology {
    pub vertices: Vec<Vertex>,
    pub faces: Vec<[u32; 4]>,
    pub links: Vec<[u32; 4]>,
    pub groups: Vec<Vec<usize>>,
}

impl Topology {
    pub fn new(mesh: &Mesh, leaders: &[usize], ids: &[usize], spec: Option<&Strain>) -> Self {
        let mut stars = vec![Vec::new(); leaders.len()];
        let mut faces = Vec::new();
        if spec.is_some() {
            for (f, tri) in mesh.indices.iter().enumerate() {
                let mut face = tri.map(|v| index(leaders[v as usize]));
                faces.push([face[0], face[1], face[2], 0]);
                for _ in 0..3 {
                    let [i, j, k] = face;
                    stars[i as usize].push([j, k, index(f), 0]);
                    face.rotate_left(1);
                }
            }
        }
        let splits: Vec<_> = stars.iter().map(Vec::len).collect();
        if spec.is_some_and(|s| s.bending.is_some()) {
            let triangles = faces
                .iter()
                .enumerate()
                .map(|(f, &[a, b, c, _])| (f, [a as usize, b as usize, c as usize]));
            for h in hinge::pairs(triangles) {
                for i in h.points {
                    stars[i].push(h.points.map(index));
                }
            }
        }
        let groups = if spec.is_some() {
            graph::colors(stars.len(), ids.iter().copied(), |i| {
                let (tri, fold) = stars[i].split_at(splits[i]);
                tri.iter()
                    .flat_map(|t| &t[..2])
                    .chain(fold.iter().flatten())
                    .map(|&v| v as usize)
            })
        } else {
            Vec::new()
        };
        let mut links = Vec::new();
        let vertices = mesh
            .positions
            .iter()
            .enumerate()
            .map(|(i, &point)| {
                let begin = index(links.len());
                links.extend_from_slice(&stars[i]);
                Vertex {
                    point,
                    begin,
                    split: begin + index(splits[i]),
                    end: index(links.len()),
                    padding: [0; 2],
                    joints: mesh.joints.as_ref().map_or([0; 4], |j| j.quartet(i, 0).map(u32::from)),
                    weights: mesh.weights.as_ref().map_or([0.; 4], |w| w.quartet(i, 0)),
                }
            })
            .collect();
        Self {
            vertices,
            faces,
            links,
            groups,
        }
    }
}

pub(super) fn supports(candidates: &[u16], seed: Option<&[u16]>, limit: usize) -> Vec<[u32; INFLUENCES]> {
    fn visit(result: &mut Vec<[u32; INFLUENCES]>, ids: &[u32], mut row: [u32; INFLUENCES], depth: usize, limit: usize) {
        for (i, &id) in ids.iter().enumerate() {
            row[depth] = id;
            result.push(row);
            if depth + 1 < limit {
                visit(result, &ids[i + 1..], row, depth + 1, limit);
            }
        }
    }
    let ids: Vec<_> = candidates
        .iter()
        .enumerate()
        .filter(|(_, id)| seed.is_none_or(|s| s.contains(id)))
        .map(|(i, _)| index(i))
        .collect();
    let mut result = Vec::new();
    visit(&mut result, &ids, [u32::MAX; INFLUENCES], 0, limit);
    result
}

impl Vertex {
    pub fn row(&self) -> [u32; 8] {
        let mut row = [0; 8];
        row[..4].copy_from_slice(&self.joints);
        row[4..].copy_from_slice(&self.weights.map(f32::to_bits));
        row
    }
}
