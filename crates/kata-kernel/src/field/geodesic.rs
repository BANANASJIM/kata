use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use glam::Vec3;
use kata_model::Mesh;

use super::referenced;

// Weld exact seam duplicates, then connect edge midpoints across each
// triangle. The graph admits interior chords, including both diagonals
// of a planar square regardless of which diagonal the mesh uses.
pub(super) fn detours(mesh: &Mesh, twins: &[u32], origin: Vec3, faces: Option<&[u32]>) -> Vec<Option<f32>> {
    let used = referenced(mesh);
    let points = &mesh.positions;
    let seeds = faces.map_or_else(
        || {
            (0..used.len())
                .filter(|&v| used[v])
                .min_by(|&a, &b| {
                    Vec3::from(points[a])
                        .distance_squared(origin)
                        .total_cmp(&Vec3::from(points[b]).distance_squared(origin))
                })
                .into_iter()
                .collect::<Vec<_>>()
        },
        |faces| mesh.face_vertices(faces).into_iter().map(|v| v as usize).collect(),
    );
    let distances = distances(
        mesh,
        twins,
        seeds.into_iter().map(|v| (v, Vec3::from(points[v]).distance(origin))),
    );
    twins
        .iter()
        .enumerate()
        .map(|(i, &v)| {
            let d = distances[v as usize];
            if !used[i] || !d.is_finite() {
                return None;
            }
            let direct = Vec3::from(points[i]).distance(origin);
            Some(if direct == 0.0 { 1.0 } else { (d / direct).max(1.0) })
        })
        .collect()
}

pub(super) fn distances(mesh: &Mesh, twins: &[u32], seeds: impl IntoIterator<Item = (usize, f32)>) -> Vec<f32> {
    let mut points: Vec<Vec3> = mesh.positions.iter().copied().map(Vec3::from).collect();
    let mut neighbors = vec![Vec::new(); points.len()];
    let mut midpoints = HashMap::new();
    for face in mesh.indices.iter() {
        let corners = face.map(|v| twins[v as usize] as usize);
        let mids = [(0, 1), (1, 2), (2, 0)].map(|(i, j)| {
            let (a, b) = (corners[i], corners[j]);
            *midpoints.entry((a.min(b), a.max(b))).or_insert_with(|| {
                points.push((points[a] + points[b]) * 0.5);
                neighbors.push(Vec::new());
                points.len() - 1
            })
        });
        for &mid in &mids {
            for &v in corners.iter().chain(&mids) {
                if mid != v {
                    neighbors[mid].push(v);
                    neighbors[v].push(mid);
                }
            }
        }
    }
    let mut queue = BinaryHeap::new();
    let mut distance = vec![f32::INFINITY; points.len()];
    for (v, d) in seeds {
        let v = twins[v] as usize;
        if d < distance[v] {
            distance[v] = d;
            queue.push(Reverse((d.to_bits(), v)));
        }
    }
    while let Some(Reverse((bits, v))) = queue.pop() {
        if bits != distance[v].to_bits() {
            continue;
        }
        for &next in &neighbors[v] {
            let d = distance[v] + points[v].distance(points[next]);
            if d < distance[next] {
                distance[next] = d;
                queue.push(Reverse((d.to_bits(), next)));
            }
        }
    }
    distance
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn skips_unused_rows_crosses_interiors_and_leaves_islands_unreachable() {
        let mesh = Mesh {
            positions: [
                [0., 0., 0.],
                [0., 0., 1.],
                [1., 0., 1.],
                [0., 1., 1.],
                [1., 1., 1.],
                [0., 0., 3.],
                [1., 0., 3.],
                [1., 1., 3.],
            ]
            .into(),
            indices: [[1, 2, 3], [2, 3, 4], [5, 6, 7]].into(),
            ..Mesh::default()
        };
        let twins = [0, 1, 2, 3, 4, 5, 6, 7];
        let d = detours(&mesh, &twins, Vec3::ZERO, None);
        assert_eq!(d[0], None);
        assert_eq!(d[1], Some(1.));
        assert_eq!(d[5], None);
        let d = detours(&mesh, &twins, Vec3::Z, None);
        assert!((d[4].expect("connected") - 1.).abs() < 1e-6);
    }
}
