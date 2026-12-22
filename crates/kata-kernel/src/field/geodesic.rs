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

/// Projected surface segment seed with optional endpoint boundary-overshoot offsets.
#[derive(Clone, Copy, Debug)]
pub struct SegmentSeed<T> {
    pub face: u32,
    pub start: Vec3,
    pub end: Vec3,
    pub start_offset: f32,
    pub end_offset: f32,
    pub start_tag: T,
    pub end_tag: T,
}

/// Vertices that are referenced by the mesh and share a welded position with `allowed_faces`.
#[must_use]
pub(super) fn included_vertices(mesh: &Mesh, twins: &[u32], allowed_faces: Option<&[u32]>) -> Vec<bool> {
    let n = mesh.positions.len();
    let used = referenced(mesh);
    let mut rep_included = vec![false; n];
    if let Some(allowed) = allowed_faces {
        for &face_idx in allowed {
            if let Some(&face) = mesh.indices.get(face_idx as usize) {
                for v in face {
                    rep_included[twins[v as usize] as usize] = true;
                }
            }
        }
    } else {
        for &face in mesh.indices.iter() {
            for v in face {
                rep_included[twins[v as usize] as usize] = true;
            }
        }
    }
    (0..n).map(|v| used[v] && rep_included[twins[v] as usize]).collect()
}

/// Minimum of `||p - lerp(a, b, t)|| + lerp(oa, ob, t)` for `t in [0, 1]`, returning `(distance, t)`.
#[must_use]
pub(super) fn closest_on_offset_segment(p: Vec3, a: Vec3, b: Vec3, oa: f32, ob: f32) -> (f32, f32) {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq <= 1e-20 {
        return if oa <= ob {
            (p.distance(a) + oa, 0.0)
        } else {
            (p.distance(b) + ob, 1.0)
        };
    }
    let len = len_sq.sqrt();
    let dir = ab / len;
    let rel = p - a;
    let along = rel.dot(dir);
    let slope = (ob - oa) / len;
    let t = if slope >= 1.0 {
        0.0
    } else if slope <= -1.0 {
        1.0
    } else {
        let perp_sq = along.mul_add(-along, rel.length_squared()).max(0.0);
        let one_minus_s2 = slope.mul_add(-slope, 1.0);
        if perp_sq <= 1e-24 {
            (along / len).clamp(0.0, 1.0)
        } else if one_minus_s2 <= 1e-12 {
            if slope > 0.0 { 0.0 } else { 1.0 }
        } else {
            let shift = slope * perp_sq.sqrt() / one_minus_s2.sqrt();
            ((along - shift) / len).clamp(0.0, 1.0)
        }
    };
    let closest = a + ab * t;
    let offset = t.mul_add(ob - oa, oa);
    (p.distance(closest) + offset, t)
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
        let included = included_vertices(mesh, twins, allowed_faces);
        let cap = allowed_faces.map_or(mesh.indices.len(), <[u32]>::len);
        let mut face_mids = HashMap::with_capacity(cap);

        let mut add_face = |face_idx: u32, face: [u32; 3]| {
            if face_mids.contains_key(&face_idx) {
                return;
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

    /// Whether original vertex `v` is referenced and belongs to the welded vertex set of the graph.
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

    /// Early-exit multi-source Dijkstra seeded from projected surface segments with endpoint offsets.
    ///
    /// Each seeded triangle's corners and edge midpoints receive exact distance to segment `(start, end)`
    /// plus linearly interpolated boundary-overshoot offset, and interpolated tag `lerp_tag(start_tag, end_tag, t)`.
    #[must_use]
    pub fn bounded_nearest_segments<T: Copy>(
        &self,
        mesh: &Mesh,
        twins: &[u32],
        max_dist: f32,
        seeds: &[SegmentSeed<T>],
        lerp_tag: impl Fn(T, T, f32) -> T,
    ) -> Vec<Option<(f32, T)>> {
        let total = self.points.len();
        let mut distance = vec![f32::INFINITY; total];
        let mut tags: Vec<Option<T>> = vec![None; total];
        let mut queue: BinaryHeap<Reverse<(u32, usize)>> = BinaryHeap::new();

        for seed in seeds {
            let Some(&mids) = self.face_mids.get(&seed.face) else {
                continue;
            };
            let corners = mesh.indices[seed.face as usize].map(|v| twins[v as usize] as usize);
            for u in corners.into_iter().chain(mids) {
                let (d0, t) =
                    closest_on_offset_segment(self.points[u], seed.start, seed.end, seed.start_offset, seed.end_offset);
                if d0 <= max_dist && d0 < distance[u] {
                    distance[u] = d0;
                    tags[u] = Some(lerp_tag(seed.start_tag, seed.end_tag, t));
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

    #[test]
    fn surface_graph_welds_seam_twins_and_skips_unreferenced_rows() {
        // Row 0 is unreferenced at [0, 0, 0] (coincident with row 1); seam twins are (2, 4) and (3, 6).
        let mesh = Mesh {
            positions: [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
            ]
            .into(),
            indices: [[1, 2, 3], [6, 4, 5]].into(),
            ..Mesh::default()
        };
        let twins = [0, 0, 2, 3, 2, 5, 3];
        let graph = SurfaceGraph::new(&mesh, &twins, Some(&[0]));
        assert!(!graph.includes(0));
        assert!(graph.includes(1));
        assert!(graph.includes(2));
        assert!(graph.includes(3));
        assert!(graph.includes(4));
        assert!(!graph.includes(5));
        assert!(graph.includes(6));

        let seed = SegmentSeed {
            face: 0,
            start: Vec3::new(0.2, 0.2, 0.0),
            end: Vec3::new(0.5, 0.5, 0.0),
            start_offset: 0.0,
            end_offset: 0.0,
            start_tag: 0.0_f32,
            end_tag: 1.0_f32,
        };
        let reached = graph.bounded_nearest_segments(&mesh, &twins, 2.0, &[seed], |a, b, t| t.mul_add(b - a, a));
        assert_eq!(reached[0], None);
        assert_eq!(reached[5], None);
        assert_eq!(reached[2], reached[4]);
        assert_eq!(reached[3], reached[6]);
        assert!(reached[2].is_some());
        assert!(reached[3].is_some());
    }

    #[test]
    fn closest_on_offset_segment_minimizes_surface_plus_overshoot() {
        let a = Vec3::ZERO;
        let b = Vec3::new(0.0, 0.01, 0.0);
        let p = Vec3::new(0.004, 0.008, 0.0);
        let (dist, t) = closest_on_offset_segment(p, a, b, 0.0, 0.006);
        assert!((t - 0.5).abs() < 1e-5, "got t={t}");
        assert!((dist - 0.008).abs() < 1e-5, "got dist={dist}");

        // Steep overshoot slope clamps to the lower-offset endpoint.
        let (d_steep, t_steep) = closest_on_offset_segment(Vec3::ZERO, a, Vec3::new(0.0, 0.001, 0.0), 0.005, 0.0);
        assert!((t_steep - 1.0).abs() < 1e-6);
        assert!((d_steep - 0.001).abs() < 1e-6);
    }
}
