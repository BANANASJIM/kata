//! Copy the outer stations onto a lining, with the bordering face as each rim's parent.
mod fold;
use kata_kernel::resample::{Placement, Stencil, resample_shell};
use kata_lib::intersect::{self_intersecting_faces, surface};
use kata_lib::panels::{face_range, thicken};
use kata_model::{Attribute, Level, Mesh, area_normals, element_id};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

fn inner(id: u64) -> u64 {
    element_id(&[id])
}

type Edge = [u64; 2];
type MovedEdges = BTreeMap<Edge, Edge>;

fn sorted(mut edge: Edge) -> Edge {
    edge.sort_unstable();
    edge
}

// Only the two walls inherit lines. A rim diagonal is a new edge even
// though its two endpoints descend from the ends of a marked edge.
fn wall_edges(column: &Attribute, moved: &MovedEdges) -> Attribute {
    let old = column.edges.as_ref().expect("edge column");
    let rows: Vec<_> = (0..old.len()).chain(0..old.len()).collect();
    let edges = old.iter().copied().chain(old.iter().map(|edge| {
        moved
            .get(&sorted(*edge))
            .copied()
            .unwrap_or_else(|| sorted(edge.map(inner)))
    }));
    Attribute {
        edges: Some(edges.collect()),
        values: column.values.select(column.width, &rows),
        ..column.clone()
    }
}

struct Shell {
    positions: Vec<[f32; 3]>,
    indices: Vec<[u32; 3]>,
    parents: Vec<Option<u32>>,
    rows: Vec<u32>,
    ids: Vec<u64>,
}

impl Shell {
    // Keep all shading copies and both sides of a split at the same depth.
    fn fit_lining(&mut self, twin: &[u32]) -> Result<(), String> {
        let n = twin.len();
        loop {
            let target = surface(&self.positions, &self.indices).ok_or("shell needs a surface with triangles")?;
            let hits = self_intersecting_faces(&target, 0.).crossing;
            let points: BTreeSet<_> = hits
                .iter()
                .flatten()
                .flat_map(|&i| self.indices[i as usize])
                .filter(|&v| v as usize >= n)
                .map(|i| twin[self.rows[i as usize] as usize])
                .collect();
            if points.is_empty() {
                return Ok(());
            }
            for (j, &source) in self.rows.iter().enumerate().skip(n) {
                let i = source as usize;
                if !points.contains(&twin[i]) {
                    continue;
                }
                let outer = self.positions[i];
                let inner = self.positions[j];
                let next = std::array::from_fn(|k| outer[k].midpoint(inner[k]));
                let bits = next.map(f32::to_bits);
                if bits == outer.map(f32::to_bits) || bits == inner.map(f32::to_bits) {
                    return Err(format!(
                        "no room for a lining at point {}, inspect the folds and spacing",
                        self.ids[i]
                    ));
                }
                self.positions[j] = next;
            }
        }
    }

    fn stencil(mut self, mesh: &Mesh) -> Result<Stencil, String> {
        let polygon_sizes = mesh.polygon_sizes.as_ref().map(|sizes| {
            let mut output = sizes.to_vec();
            let mut start = mesh.indices.len();
            for &size in sizes.iter() {
                let end = start + size as usize - 2;
                let fan = &mut self.indices[start..end];
                fan.reverse();
                self.parents[start..end].reverse();
                // A bevel can split either end of a shared fan diagonal.
                if fan
                    .windows(2)
                    .all(|pair| pair[0][0] == pair[1][0] && pair[0][2] == pair[1][1])
                {
                    output.push(size);
                } else {
                    output.extend(std::iter::repeat_n(3, fan.len()));
                }
                start = end;
            }
            output.resize(output.len() + self.indices.len() - start, 3);
            output.into()
        });
        // Rim and bevel faces have independent shading corners.
        for face in &mut self.indices[2 * mesh.indices.len()..] {
            for corner in face {
                let i = *corner as usize;
                *corner = u32::try_from(self.rows.len()).map_err(|e| e.to_string())?;
                self.rows.push(self.rows[i]);
                self.ids.push(self.ids[i]);
                self.positions.push(self.positions[i]);
            }
        }
        Ok(Stencil {
            placement: Some(Placement {
                positions: self.positions.into(),
                point_ids: self.ids.into(),
            }),
            rows: self.rows.into_iter().map(|i| vec![(i, 1.)]).collect(),
            indices: self.indices.into(),
            parents: self.parents,
            polygon_sizes,
            ..Stencil::default()
        })
    }
}

pub fn shell(mesh: &Mesh, thickness: f32) -> Result<Mesh, String> {
    if thickness == 0. {
        return Ok(mesh.clone());
    }
    let ids = mesh.point_keys();
    let mut leaders = BTreeMap::new();
    let twin: Vec<_> = (0_u32..)
        .zip(ids.iter())
        .map(|(i, &id)| *leaders.entry(id).or_insert(i))
        .collect();
    let mut positions = mesh.positions.to_vec();
    let mut indices = mesh.indices.to_vec();
    let mut regions = mesh.regions.clone();
    let faces = mesh.face_keys();
    let polygons = mesh.triangle_polygons();
    let parents = thicken(&mut positions, &mut indices, &mut regions, &twin, thickness, |i| {
        faces[polygons[i] as usize]
    })?;
    let rim_end = indices.len();
    let mut shell = Shell {
        positions,
        indices,
        parents,
        rows: (0_u32..).take(ids.len()).cycle().take(2 * ids.len()).collect(),
        ids: ids.iter().copied().chain(ids.iter().copied().map(inner)).collect(),
    };
    let moved = shell.split_folds(mesh, &twin, thickness)?;
    shell.fit_lining(&twin)?;
    let stencil = shell.stencil(mesh)?;
    let mut source = mesh.clone();
    source.attributes.retain(|_, column| column.level != Level::Edge);
    let mut result = resample_shell(&source, stencil, rim_end, area_normals)?.mesh;
    let generated = result.face_ids.as_mut().expect("shell derives face IDs");
    Arc::make_mut(generated)[..faces.len()].copy_from_slice(&faces);
    for key in ["lining", "rim"] {
        result
            .regions
            .insert(key.into(), regions.remove(key).expect("shell region"));
    }
    if result.indices.len() > rim_end {
        let extra = face_range(rim_end, result.indices.len())?;
        let lining = result.regions.get_mut("lining").expect("lining region");
        *lining = lining.iter().chain(extra.iter()).copied().collect();
    }
    for (name, column) in &mesh.attributes {
        if column.level == Level::Edge {
            result.attributes.insert(name.clone(), wall_edges(column, &moved));
        }
    }
    if let (Some(normals), Some(outer)) = (&mut result.normals, &mesh.normals) {
        let original = mesh
            .indices
            .as_flattened()
            .iter()
            .copied()
            .zip(result.indices[..mesh.indices.len()].as_flattened());
        let normals = Arc::make_mut(normals);
        normals[..ids.len()].copy_from_slice(outer);
        for (source, &output) in original {
            normals[output as usize] = outer[source as usize];
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn textured_quad_has_a_separate_lining_and_one_rim_run() {
        let mesh = Mesh {
            positions: [[0., 0., 0.], [2., 0., 0.], [2., 1., 0.], [0., 1., 0.]].into(),
            indices: [[0, 1, 2], [0, 2, 3]].into(),
            polygon_sizes: Some([4].into()),
            uvs: Some([[0., 1.], [1., 1.], [1., 0.], [0., 0.]].into()),
            ..Mesh::default()
        };
        let result = shell(&mesh, 0.125).expect("textured shell");
        let uv = result.uvs.as_ref().expect("UV0");
        assert_eq!(&uv[..4], mesh.uvs.as_deref().expect("front UV0"));
        let lining = &result.indices[2..4];
        assert!(lining.iter().flatten().all(|&v| uv[v as usize][0] > 1.));
        for triangle in result.indices.iter() {
            let [a, b, c] = triangle.map(|v| glam::Vec2::from(uv[v as usize]));
            assert!((b - a).perp_dot(c - a) < 0.);
        }
        let rim = &result.indices[4..];
        let (lo, hi) = rim
            .iter()
            .flatten()
            .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &v| {
                (lo.min(uv[v as usize][0]), hi.max(uv[v as usize][0]))
            });
        assert!((hi - lo - 6.).abs() < f32::EPSILON);
        assert!(result.column(Level::Corner, "uv1").is_some());
    }
}
