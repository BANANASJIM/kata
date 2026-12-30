//! Dirichlet handles on the surface, independent of shading and texture seams.
use crate::harmonic::{ShellGraph, intrinsic_distances};
use crate::shells::{component_maps, components};
use glam::{DVec3, Vec3};
use kata_kernel::fair::push_polygon_weighted_tris;
use kata_lib::laplacian::WeightedTri;
use kata_lib::mesh::position_remap;
use kata_model::Mesh;

fn boundaries(mesh: &Mesh, twins: &[u32], seeds: &[(String, Vec<usize>)]) -> Result<Vec<Option<usize>>, String> {
    if seeds.is_empty() {
        return Err("provide at least one seed group".into());
    }
    let ids = mesh.point_keys();
    let mut owners = vec![None; twins.len()];
    for (k, (name, rows)) in seeds.iter().enumerate() {
        if rows.is_empty() {
            return Err(format!("empty seed group {name:?}"));
        }
        for &i in rows {
            let &v = twins
                .get(i)
                .ok_or_else(|| format!("seed {name:?} row {i} out of range"))?;
            let owner = &mut owners[v as usize];
            if let Some((other, j)) = owner.replace((k, i))
                && other != k
            {
                return Err(format!(
                    "overlapping seeds {:?} (point ID {}) and {name:?} (point ID {})",
                    seeds[other].0, ids[j], ids[i]
                ));
            }
        }
    }
    Ok(owners.into_iter().map(|o| o.map(|(k, _)| k)).collect())
}

#[derive(Default)]
struct Patch {
    stencil: Vec<WeightedTri>,
    surface: Vec<[u32; 3]>,
}

// Average cyclic fans for the Laplacian, but trace exact distances on the actual surface only.
fn patches(mesh: &Mesh, twins: &[u32], shells: &[Vec<usize>], trace: bool) -> Vec<Patch> {
    let (component, local) = component_maps(shells, twins.len());
    let index = |i: u32| local[twins[i as usize] as usize];
    let mut patches: Vec<_> = shells.iter().map(|_| Patch::default()).collect();
    for polygon in mesh.polygons() {
        let patch = &mut patches[component[twins[polygon.corners[0] as usize] as usize]];
        let before = patch.stencil.len();
        if polygon.corners.len() > 3 {
            let corners: Vec<_> = polygon.corners.iter().copied().map(index).collect();
            push_polygon_weighted_tris(&corners, &mut patch.stencil);
        }
        // Keep collapsed faces connected through their remaining edges.
        if patch.stencil.len() == before {
            patch
                .stencil
                .extend(mesh.indices[polygon.triangles.clone()].iter().map(|face| WeightedTri {
                    verts: face.map(index),
                    scale: 1.,
                }));
        }
        if trace {
            // Local vertex indices fit in the same range as the input corner indices.
            #[allow(clippy::cast_possible_truncation)]
            patch.surface.extend(
                mesh.indices[polygon.triangles]
                    .iter()
                    .map(|face| face.map(|v| index(v) as u32)),
            );
        }
    }
    patches
}

fn extend_band(
    points: &[DVec3],
    faces: &[[u32; 3]],
    graph: &ShellGraph,
    labels: &mut [Option<usize>],
    band: f64,
    warnings: &mut Vec<String>,
) {
    let positions: Vec<_> = points.iter().map(DVec3::to_array).collect();
    let seeds: Vec<_> = (0..).zip(labels.iter()).filter_map(|(i, k)| k.map(|_| i)).collect();
    match kata_geodesic::nearest_sources(&positions, faces, &seeds, band) {
        Ok(nearest) => {
            for (i, source) in nearest.into_iter().enumerate() {
                if labels[i].is_none() {
                    labels[i] = labels[source as usize];
                }
            }
        }
        Err(reason) => {
            warnings.push(format!("using surface edge distances for a geodesic band: {reason}"));
            edge_band(points, graph, labels, band);
        }
    }
}

fn edge_band(points: &[DVec3], graph: &ShellGraph, labels: &mut [Option<usize>], band: f64) {
    let mut adj = vec![Vec::new(); labels.len()];
    for &(i, j, _) in graph.edges() {
        adj[i].push(j);
        adj[j].push(i);
    }
    let mut groups = std::collections::BTreeMap::<usize, Vec<usize>>::new();
    for (i, &label) in labels.iter().enumerate() {
        if let Some(k) = label {
            groups.entry(k).or_default().push(i);
        }
    }
    let mut best: Vec<_> = labels
        .iter()
        .map(|k| if k.is_some() { 0. } else { f64::INFINITY })
        .collect();
    for (k, seeds) in groups {
        let distances = intrinsic_distances(points, &adj, |&j| j, &seeds, band);
        for (i, d) in distances.into_iter().enumerate() {
            if d <= band && d < best[i] {
                labels[i] = Some(k);
                best[i] = d;
            }
        }
    }
}

/// Solve each component independently. An unseeded component has all-zero rows (identity deformation).
pub fn geodesic_harmonic_weights(
    mesh: &Mesh,
    seeds: &[(String, Vec<usize>)],
    band: Option<f64>,
    weld: bool,
) -> Result<(Vec<f32>, Vec<String>), String> {
    let n = mesh.positions.len();
    let twins = if weld {
        position_remap(&mesh.positions)
    } else {
        (0..).take(n).collect()
    };
    let owners = boundaries(mesh, &twins, seeds)?;
    let shells = components(mesh, &twins);
    let patches = patches(mesh, &twins, &shells, band.is_some());
    let mut used = vec![false; n];
    let mut warnings = Vec::new();
    let width = seeds.len();
    let mut weights = vec![0.; n * width];
    let mut unseeded = 0;
    for (shell, patch) in shells.into_iter().zip(patches) {
        for &i in &shell {
            used[i] = true;
        }
        let mut labels: Vec<_> = shell.iter().map(|&i| owners[i]).collect();
        let Some(&first) = labels.iter().flatten().next() else {
            unseeded += 1;
            continue;
        };
        if labels.iter().flatten().all(|&k| k == first) {
            for &i in &shell {
                weights[i * width + first] = 1.;
            }
            continue;
        }
        let points: Vec<_> = shell
            .iter()
            .map(|&i| Vec3::from(mesh.positions[i]).as_dvec3())
            .collect();
        let graph = ShellGraph::from_weighted_triangles(&points, patch.stencil);
        if let Some(radius) = band {
            extend_band(&points, &patch.surface, &graph, &mut labels, radius, &mut warnings);
        }
        let mut local = vec![0.; labels.len() * width];
        kata_lib::dirichlet::extend(graph.edges(), &labels, width, &mut local)?;
        for (&i, row) in shell.iter().zip(local.chunks_exact(width)) {
            weights[i * width..(i + 1) * width].copy_from_slice(row);
        }
    }
    for (i, &v) in twins.iter().enumerate() {
        if i == v as usize && !used[i] {
            if let Some(k) = owners[i] {
                weights[i * width + k] = 1.;
            } else {
                unseeded += 1;
            }
        }
    }
    for (i, &v) in twins.iter().enumerate() {
        let start = v as usize * width;
        if v as usize != i {
            weights.copy_within(start..start + width, i * width);
        }
    }
    if unseeded > 0 {
        warnings.push(format!("{unseeded} unseeded component(s) left unchanged"));
    }
    Ok((weights, warnings))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn coincident_seams_connect_but_a_two_millimetre_gap_does_not() {
        let mesh = Mesh {
            positions: vec![
                [0., 0., 0.],
                [1., 0., 0.],
                [0., 1., 0.],
                [1., 0., 0.],
                [0., 1., 0.],
                [1., 1., 0.],
                [0., 0., 0.002],
                [1., 0., 0.002],
                [0., 1., 0.002],
            ]
            .into(),
            indices: vec![[0, 1, 2], [3, 5, 4], [6, 7, 8]].into(),
            ..Mesh::default()
        };
        let seeds = [("start".into(), vec![0]), ("end".into(), vec![5])];
        let (w, warnings) = geodesic_harmonic_weights(&mesh, &seeds, None, true).expect("split quad");
        assert_eq!(&w[0..2], &[1., 0.]);
        assert_eq!(&w[10..12], &[0., 1.]);
        assert_eq!(&w[2..6], &w[6..10]);
        assert!(w[2..6].iter().all(|w| (w - 0.5).abs() < 1e-6));
        assert_eq!(&w[12..], &[0.; 6]);
        assert_eq!(warnings.len(), 1);
    }

    #[test]
    fn flat_and_non_manifold_faces_keep_a_positive_graph() {
        let mesh = Mesh {
            positions: vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., -1., 0.], [0.5, 0., 0.]].into(),
            indices: vec![[0, 1, 2], [1, 0, 3], [0, 1, 4]].into(),
            ..Mesh::default()
        };
        let seeds = [("a".into(), vec![0]), ("b".into(), vec![1])];
        for band in [None, Some(0.25)] {
            let (w, _) = geodesic_harmonic_weights(&mesh, &seeds, band, true).expect("fin");
            assert!(w.iter().all(|w| (0.0..=1.0).contains(w)));
            assert!(
                w.as_chunks::<2>()
                    .0
                    .iter()
                    .all(|pair| (pair[0] + pair[1] - 1.).abs() < 1e-6)
            );
        }
    }
}
