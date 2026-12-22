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

pub fn distances(mesh: &Mesh, twins: &[u32], seeds: impl IntoIterator<Item = (usize, f32)>) -> Vec<f32> {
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

/// Welded midpoint-subdivided surface graph for radius-bounded multi-source geodesic queries.
pub struct SurfaceGraph {
    points: Vec<Vec3>,
    neighbors: Vec<Vec<usize>>,
    face_mids: HashMap<u32, [usize; 3]>,
    included: Vec<bool>,
}

impl SurfaceGraph {
    /// Build a welded midpoint-subdivided graph over `allowed_faces` (or all faces when `None`).
    #[must_use]
    pub fn new(mesh: &Mesh, twins: &[u32], allowed_faces: Option<&[u32]>) -> Self {
        let n = mesh.positions.len();
        let mut points: Vec<Vec3> = mesh.positions.iter().copied().map(Vec3::from).collect();
        let mut neighbors = vec![Vec::new(); n];
        let mut midpoints: HashMap<(usize, usize), usize> = HashMap::new();
        let mut included = vec![false; n];
        let cap = allowed_faces.map_or(mesh.indices.len(), <[u32]>::len);
        let mut face_mids = HashMap::with_capacity(cap);

        let mut add_face = |face_idx: u32, face: [u32; 3]| {
            if face_mids.contains_key(&face_idx) {
                return;
            }
            for v in face {
                included[v as usize] = true;
            }
            let corners = face.map(|v| twins[v as usize] as usize);
            let mids = [(0, 1), (1, 2), (2, 0)].map(|(i, j)| {
                let (a, b) = (corners[i], corners[j]);
                let key = (a.min(b), a.max(b));
                *midpoints.entry(key).or_insert_with(|| {
                    let mid = points.len();
                    points.push(points[a].midpoint(points[b]));
                    neighbors.push(Vec::new());
                    neighbors[mid].push(a);
                    neighbors[a].push(mid);
                    if a != b {
                        neighbors[mid].push(b);
                        neighbors[b].push(mid);
                    }
                    mid
                })
            });
            face_mids.insert(face_idx, mids);
            for (opp, &mid) in [corners[2], corners[0], corners[1]].into_iter().zip(&mids) {
                if opp != mid {
                    neighbors[opp].push(mid);
                    neighbors[mid].push(opp);
                }
            }
            for (a, b) in [(mids[0], mids[1]), (mids[1], mids[2]), (mids[2], mids[0])] {
                if a != b {
                    neighbors[a].push(b);
                    neighbors[b].push(a);
                }
            }
        };

        if let Some(allowed) = allowed_faces {
            for &face_idx in allowed {
                if let Some(&face) = mesh.indices.get(face_idx as usize) {
                    add_face(face_idx, face);
                }
            }
        } else {
            #[allow(clippy::cast_possible_truncation)]
            for (idx, &face) in mesh.indices.iter().enumerate() {
                add_face(idx as u32, face);
            }
        }

        Self {
            points,
            neighbors,
            face_mids,
            included,
        }
    }

    /// Whether original vertex `v` belongs to at least one included triangle.
    #[must_use]
    pub fn includes(&self, v: usize) -> bool {
        self.included.get(v).copied().unwrap_or(false)
    }

    /// Early-exit multi-source Dijkstra up to `max_dist`, propagating each seed's tag `T`.
    ///
    /// Each seed is `(face_idx, surface_point, tag)`. Corners and edge midpoints of each seeded
    /// triangle receive initial distance `||p_u - surface_point||`.
    #[must_use]
    pub fn bounded_nearest<T: Copy>(
        &self,
        mesh: &Mesh,
        twins: &[u32],
        max_dist: f32,
        seeds: &[(u32, Vec3, T)],
    ) -> Vec<Option<(f32, T)>> {
        let total = self.points.len();
        let mut distance = vec![f32::INFINITY; total];
        let mut tags: Vec<Option<T>> = vec![None; total];
        let mut queue: BinaryHeap<Reverse<(u32, usize)>> = BinaryHeap::new();

        for &(face_idx, q, tag) in seeds {
            let Some(&mids) = self.face_mids.get(&face_idx) else {
                continue;
            };
            let corners = mesh.indices[face_idx as usize].map(|v| twins[v as usize] as usize);
            for u in corners.into_iter().chain(mids) {
                let d0 = self.points[u].distance(q);
                if d0 <= max_dist && d0 < distance[u] {
                    distance[u] = d0;
                    tags[u] = Some(tag);
                    queue.push(Reverse((d0.to_bits(), u)));
                }
            }
        }

        self.finish_bounded(twins, max_dist, distance, tags, queue)
    }

    /// Early-exit multi-source Dijkstra seeded from projected surface segments `(face, p0, p1, tag0, tag1)`.
    ///
    /// Each seeded triangle's corners and edge midpoints receive exact distance to segment `(p0, p1)`
    /// and interpolated tag `lerp_tag(tag0, tag1, t)`.
    #[must_use]
    pub fn bounded_nearest_segments<T: Copy>(
        &self,
        mesh: &Mesh,
        twins: &[u32],
        max_dist: f32,
        seeds: &[(u32, Vec3, Vec3, T, T)],
        lerp_tag: impl Fn(T, T, f32) -> T,
    ) -> Vec<Option<(f32, T)>> {
        let total = self.points.len();
        let mut distance = vec![f32::INFINITY; total];
        let mut tags: Vec<Option<T>> = vec![None; total];
        let mut queue: BinaryHeap<Reverse<(u32, usize)>> = BinaryHeap::new();

        for &(face_idx, a, b, tag_a, tag_b) in seeds {
            let Some(&mids) = self.face_mids.get(&face_idx) else {
                continue;
            };
            let ab = b - a;
            let denom = ab.length_squared();
            let corners = mesh.indices[face_idx as usize].map(|v| twins[v as usize] as usize);
            for u in corners.into_iter().chain(mids) {
                let p = self.points[u];
                let (d0, t) = if denom <= 1e-20 {
                    (p.distance(a), 0.0)
                } else {
                    let t = ((p - a).dot(ab) / denom).clamp(0.0, 1.0);
                    (p.distance(a + ab * t), t)
                };
                if d0 <= max_dist && d0 < distance[u] {
                    distance[u] = d0;
                    tags[u] = Some(lerp_tag(tag_a, tag_b, t));
                    queue.push(Reverse((d0.to_bits(), u)));
                }
            }
        }

        self.finish_bounded(twins, max_dist, distance, tags, queue)
    }

    fn finish_bounded<T: Copy>(
        &self,
        twins: &[u32],
        max_dist: f32,
        mut distance: Vec<f32>,
        mut tags: Vec<Option<T>>,
        mut queue: BinaryHeap<Reverse<(u32, usize)>>,
    ) -> Vec<Option<(f32, T)>> {
        while let Some(Reverse((bits, u))) = queue.pop() {
            let d_u = distance[u];
            if bits != d_u.to_bits() {
                continue;
            }
            if d_u > max_dist {
                break;
            }
            let tag_u = tags[u];
            for &next in &self.neighbors[u] {
                let d_next = d_u + self.points[u].distance(self.points[next]);
                if d_next <= max_dist && d_next < distance[next] {
                    distance[next] = d_next;
                    tags[next] = tag_u;
                    queue.push(Reverse((d_next.to_bits(), next)));
                }
            }
        }

        twins
            .iter()
            .enumerate()
            .map(|(v, &rep)| {
                if !self.included[v] {
                    return None;
                }
                let r = rep as usize;
                let d = distance[r];
                if d <= max_dist { tags[r].map(|t| (d, t)) } else { None }
            })
            .collect()
    }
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

    #[test]
    fn surface_graph_isolates_parallel_sheets_and_region_barriers() {
        // Sheet A at z=0 (faces 0,1) and parallel Sheet B at z=0.002 (face 2), 2 mm apart.
        let mesh = Mesh {
            positions: [
                [0.0, 0.0, 0.0],
                [0.01, 0.0, 0.0],
                [0.0, 0.01, 0.0],
                [0.01, 0.01, 0.0],
                [0.0, 0.0, 0.002],
                [0.01, 0.0, 0.002],
                [0.0, 0.01, 0.002],
            ]
            .into(),
            indices: [[0, 1, 2], [1, 3, 2], [4, 5, 6]].into(),
            ..Mesh::default()
        };
        let twins = [0, 1, 2, 3, 4, 5, 6];
        let graph = SurfaceGraph::new(&mesh, &twins, None);
        let reached = graph.bounded_nearest(&mesh, &twins, 0.02, &[(0, Vec3::ZERO, 7_u32)]);
        assert!(reached[0].is_some());
        assert!(reached[3].is_some());
        assert_eq!(reached[4], None);
        assert_eq!(reached[5], None);
        assert_eq!(reached[6], None);

        // Region barrier restricts graph strictly to face 0: vertex 3 (only in face 1) is excluded.
        let regional = SurfaceGraph::new(&mesh, &twins, Some(&[0]));
        let hit = regional.bounded_nearest(&mesh, &twins, 0.05, &[(0, Vec3::ZERO, 9_u32)]);
        assert!(hit[0].is_some());
        assert!(hit[1].is_some());
        assert!(hit[2].is_some());
        assert_eq!(hit[3], None);
    }
}
