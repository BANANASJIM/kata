use super::{Assembly, Draft, Id, Mesh, arc, edge_key};
use std::collections::BTreeMap;

impl Assembly {
    /// Parameterize by flat arc length so a decoration stays on the same
    /// material point through relaxation, pose changes and resampling.
    pub fn anchors(&self, draft: &Draft, mesh: &Mesh, id: &Id, at: &[f32]) -> Result<Vec<kata_model::Anchor>, String> {
        let side = draft.seams.get(id).map_or(id, |pair| &pair[0]);
        let edges = self
            .edges
            .get(side)
            .ok_or_else(|| format!("no seam or interface {id}"))?;
        let distance = arc(&self.rest, edges);
        let ends = &distance[1..];
        let length = distance[edges.len()];
        let mut faces = BTreeMap::new();
        for (index, &corners) in (0_u32..).zip(mesh.indices.iter()) {
            for [p, q] in [[0, 1], [1, 2], [2, 0]] {
                let (a, b) = (corners[p] as usize, corners[q] as usize);
                faces.entry(edge_key(a, b)).or_insert(index);
            }
        }
        at.iter()
            .map(|&t| {
                if !(0.0..=1.).contains(&t) {
                    return Err(format!("{id}: at must be in [0,1]"));
                }
                let dist = t * length;
                let k = ends.partition_point(|&v| v < dist).min(edges.len() - 1);
                let [i, j] = edges[k];
                let face = *faces
                    .get(&edge_key(i, j))
                    .ok_or_else(|| format!("{id}: missing boundary segment {k}"))?;
                let start = distance[k];
                if ends[k] <= start {
                    return Err(format!("{id}: zero material edge at {k}"));
                }
                let f = if (t - start / length).abs() <= f32::EPSILON {
                    0.
                } else if (t - ends[k] / length).abs() <= f32::EPSILON {
                    1.
                } else {
                    (dist - start) / (ends[k] - start)
                };
                let barycentric = mesh.indices[face as usize].map(|v| {
                    if v as usize == i {
                        1. - f
                    } else if v as usize == j {
                        f
                    } else {
                        0.
                    }
                });
                Ok(kata_model::Anchor { face, barycentric })
            })
            .collect()
    }
}
