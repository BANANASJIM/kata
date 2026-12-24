use std::cmp::Reverse;
use std::collections::{BTreeSet, BinaryHeap, HashMap};

use glam::Vec3;
use kata_model::Mesh;

use super::referenced;

const LARGE_NGON_THRESHOLD: usize = 8;

fn seed_vertices_from_faces(mesh: &Mesh, faces: &[u32]) -> Vec<usize> {
    if mesh.polygon_sizes.is_none() {
        return mesh.face_vertices(faces).into_iter().map(|v| v as usize).collect();
    }
    let mut sorted_faces: Vec<usize> = faces.iter().map(|&f| f as usize).collect();
    sorted_faces.sort_unstable();
    sorted_faces.dedup();
    let mut seeds = BTreeSet::new();
    for poly in mesh.polygons() {
        let pos = sorted_faces.partition_point(|&f| f < poly.triangles.start);
        if pos < sorted_faces.len() && sorted_faces[pos] < poly.triangles.end {
            seeds.extend(poly.corners.into_iter().map(|v| v as usize));
        }
    }
    seeds.into_iter().collect()
}

fn add_undirected_edge(neighbors: &mut [Vec<usize>], a: usize, b: usize) {
    if a != b {
        neighbors[a].push(b);
        neighbors[b].push(a);
    }
}

// Weld exact seam duplicates, then connect polygon boundary edge midpoints
// and interior chords across each polygon so distances are independent of
// arbitrary fan-triangulation diagonals on quads and n-gons.
pub(super) fn detours(mesh: &Mesh, twins: &[u32], origin: Vec3, faces: Option<&[u32]>) -> Vec<Option<f32>> {
    let used = referenced(mesh);
    let points = &mesh.positions;
    let seeds = faces.map_or_else(
        || {
            let mut min_d = f32::INFINITY;
            let mut max_coord = 0.0_f32;
            for (v, &is_used) in used.iter().enumerate() {
                if !is_used {
                    continue;
                }
                let p = Vec3::from(points[v]);
                let dist = p.distance(origin);
                if dist < min_d {
                    min_d = dist;
                }
                max_coord = max_coord.max(p.abs().max_element());
            }
            if !min_d.is_finite() {
                return Vec::new();
            }
            let coord_scale = max_coord.max(origin.abs().max_element());
            let tie_tol = 1e-5_f32.mul_add(min_d, 1e-6_f32 * coord_scale);
            (0..used.len())
                .filter(|&v| used[v] && Vec3::from(points[v]).distance(origin) <= min_d + tie_tol)
                .collect::<Vec<_>>()
        },
        |faces| seed_vertices_from_faces(mesh, faces),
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
    for poly in mesh.polygons() {
        let corners: Vec<usize> = poly.corners.iter().map(|&v| twins[v as usize] as usize).collect();
        let k = corners.len();
        if k < 3 {
            continue;
        }
        let mids: Vec<usize> = (0..k)
            .map(|i| {
                let (a, b) = (corners[i], corners[(i + 1) % k]);
                *midpoints.entry((a.min(b), a.max(b))).or_insert_with(|| {
                    points.push((points[a] + points[b]) * 0.5);
                    neighbors.push(Vec::new());
                    points.len() - 1
                })
            })
            .collect();
        if k <= LARGE_NGON_THRESHOLD {
            for &mid in &mids {
                for &corner in &corners {
                    add_undirected_edge(&mut neighbors, mid, corner);
                }
            }
            for i in 0..k {
                for j in (i + 1)..k {
                    add_undirected_edge(&mut neighbors, mids[i], mids[j]);
                }
            }
            if k >= 4 {
                for i in 0..k {
                    for j in (i + 2)..k {
                        if i == 0 && j == k - 1 {
                            continue;
                        }
                        add_undirected_edge(&mut neighbors, corners[i], corners[j]);
                    }
                }
            }
        } else {
            // Keep large n-gon caps O(k) and strictly D_k-symmetric via a centroid hub.
            #[allow(clippy::cast_precision_loss)]
            let center = corners.iter().fold(Vec3::ZERO, |acc, &v| acc + points[v]) / (k as f32);
            let hub = points.len();
            points.push(center);
            neighbors.push(Vec::new());
            for i in 0..k {
                let next = (i + 1) % k;
                add_undirected_edge(&mut neighbors, mids[i], corners[i]);
                add_undirected_edge(&mut neighbors, mids[i], corners[next]);
                add_undirected_edge(&mut neighbors, mids[i], mids[next]);
                add_undirected_edge(&mut neighbors, hub, corners[i]);
                add_undirected_edge(&mut neighbors, hub, mids[i]);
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

    #[test]
    fn detours_on_sheared_quad_mesh_preserve_mirror_symmetry() {
        // Even-column (6x5) curved sheared quad mesh: no midline vertex, and -X quads are wound
        // in reverse order so fan diagonals flip across X = 0.
        let nx = 6_usize;
        let ny = 5_usize;
        let mut positions = Vec::with_capacity(nx * ny);
        for row in 0..ny {
            let row_f = f32::from(u16::try_from(row).expect("small grid"));
            let yf = row_f * 0.015;
            for col in 0..nx {
                let gx = f32::from(u16::try_from(col).expect("small grid")) - 2.5;
                let xf = gx * 0.012;
                let y_sheared = 0.01_f32.mul_add(gx.abs(), yf);
                let z = 0.02_f32.mul_add(0.06_f32.mul_add(-(gx * gx), 1.0), -0.005 * (row_f - 2.0).powi(2));
                positions.push([xf, y_sheared, z]);
            }
        }
        let mut indices = Vec::new();
        let mut polygon_sizes = Vec::new();
        for row in 0..(ny - 1) {
            for col in 0..(nx - 1) {
                let v0 = u32::try_from(row * nx + col).expect("u32");
                let v1 = u32::try_from(row * nx + col + 1).expect("u32");
                let v2 = u32::try_from((row + 1) * nx + col + 1).expect("u32");
                let v3 = u32::try_from((row + 1) * nx + col).expect("u32");
                let quad = if col < nx / 2 {
                    [v3, v2, v1, v0]
                } else {
                    [v0, v1, v2, v3]
                };
                indices.push([quad[0], quad[1], quad[2]]);
                indices.push([quad[0], quad[2], quad[3]]);
                polygon_sizes.push(4_u32);
            }
        }
        let mesh = Mesh {
            positions: positions.into(),
            indices: indices.into(),
            polygon_sizes: Some(polygon_sizes.into()),
            ..Mesh::default()
        };
        let twins: Vec<u32> = (0..(nx * ny)).map(|i| u32::try_from(i).expect("u32")).collect();

        // Midline origin equidistant to mirrored vertices (col=2 and col=3).
        let center_detours = detours(&mesh, &twins, Vec3::new(0.0, 0.035, 0.02), None);
        for row in 0..ny {
            for col in 0..(nx / 2) {
                let l = center_detours[row * nx + col].expect("connected");
                let r = center_detours[row * nx + (nx - 1 - col)].expect("connected");
                assert!(
                    (l - r).abs() < 1e-6,
                    "center detour mismatch at ({col},{row}): {l} vs {r}"
                );
            }
        }

        // Mirrored off-axis origins produce exact mirrored detour fields.
        let pos_detours = detours(&mesh, &twins, Vec3::new(0.02, 0.04, 0.01), None);
        let neg_detours = detours(&mesh, &twins, Vec3::new(-0.02, 0.04, 0.01), None);
        for row in 0..ny {
            for col in 0..nx {
                let a = pos_detours[row * nx + col].expect("connected");
                let b = neg_detours[row * nx + (nx - 1 - col)].expect("connected");
                assert!(
                    (a - b).abs() < 1e-6,
                    "mirrored detour mismatch at ({col},{row}): {a} vs {b}"
                );
            }
        }

        // Face-seeded detours expand to the full enclosing polygon so mirrored flipped-winding
        // quads produce identical detour fields regardless of which fan triangle was hit.
        let pos_quad = 2 * (nx - 1) + 4;
        let neg_quad = 2 * (nx - 1);
        let pos_tri = u32::try_from(pos_quad * 2).expect("u32");
        let neg_tri = u32::try_from(neg_quad * 2 + 1).expect("u32");
        let face_pos = detours(&mesh, &twins, Vec3::new(0.025, 0.045, 0.01), Some(&[pos_tri]));
        let face_neg = detours(&mesh, &twins, Vec3::new(-0.025, 0.045, 0.01), Some(&[neg_tri]));
        for row in 0..ny {
            for col in 0..nx {
                let a = face_pos[row * nx + col].expect("connected");
                let b = face_neg[row * nx + (nx - 1 - col)].expect("connected");
                assert!(
                    (a - b).abs() < 1e-6,
                    "face-seeded detour mismatch at ({col},{row}): {a} vs {b}"
                );
            }
        }
    }

    #[test]
    fn large_ngon_cap_uses_symmetric_hub_with_exact_mirror_symmetry() {
        // Regular 12-gon (> LARGE_NGON_THRESHOLD) symmetric across X = 0.
        let n_sides = 12_usize;
        let mut positions = Vec::with_capacity(n_sides);
        for i in 0..n_sides {
            let angle = (f32::from(u16::try_from(i).expect("small")) + 0.5) * std::f32::consts::TAU
                / f32::from(u16::try_from(n_sides).expect("small"));
            positions.push([angle.cos(), angle.sin(), 0.0]);
        }
        let indices: Vec<[u32; 3]> = (1..(n_sides - 1))
            .map(|i| [0, u32::try_from(i).expect("u32"), u32::try_from(i + 1).expect("u32")])
            .collect();
        let mesh = Mesh {
            positions: positions.into(),
            indices: indices.into(),
            polygon_sizes: Some(vec![u32::try_from(n_sides).expect("u32")].into()),
            ..Mesh::default()
        };
        let twins: Vec<u32> = (0..n_sides).map(|i| u32::try_from(i).expect("u32")).collect();
        let d = detours(&mesh, &twins, Vec3::new(0.0, 1.0, 0.0), None);
        for i in 0..(n_sides / 2) {
            let mirror_i = (n_sides / 2 + n_sides - 1 - i) % n_sides;
            let a = d[i].expect("connected");
            let b = d[mirror_i].expect("connected");
            assert!(
                (a - b).abs() < 1e-6,
                "12-gon hub asymmetry at ({i},{mirror_i}): {a} vs {b}"
            );
        }
    }
}
