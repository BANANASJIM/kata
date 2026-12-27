//! Surface-geodesic multi-source distance computation for chain skinning (`skin.bind_chains(metric="geodesic")`).
//!
//! Computes exact shortest-path surface distances along polygon connectivity (including both quad diagonals so
//! quad meshes stay rotationally and bilaterally symmetric) while never bridging across open slits, disconnected
//! panels, or isolated point groups.

use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};

use glam::DVec3;

const EPS: f64 = 1e-12;
const TIE_EPS: f64 = 1e-12;
const SEAM_WELD_TOL_M: f64 = 1e-6;
const MIN_SEG_SAMPLES: usize = 3;
const MAX_SEG_SAMPLES: usize = 17;

/// Geometry of a single active bone segment along a chain.
#[derive(Clone, Copy, Debug)]
pub struct ChainSegmentGeom {
    pub chain: usize,
    pub a: [f64; 3],
    pub b: [f64; 3],
    pub arc_start: f64,
    pub seg_len: f64,
}

/// Flattened `(n_pts x n_segments)` surface geodesic distances and closest-segment arc positions.
#[derive(Clone, Debug)]
pub struct GeodesicChainDistances {
    pub dists: Vec<f64>,
    pub arcs: Vec<f64>,
    pub n_segments: usize,
}

#[derive(Clone, Copy, Debug)]
struct CoordKey([u64; 3]);

impl CoordKey {
    fn from_pos(p: [f32; 3]) -> Self {
        let canonical = |v: f32| {
            let x = if v == 0.0 { 0.0_f64 } else { f64::from(v) };
            // IEEE-754 order-preserving bit mapping for finite floats.
            let bits = x.to_bits();
            if bits >> 63 != 0 { !bits } else { bits ^ (1_u64 << 63) }
        };
        Self([canonical(p[0]), canonical(p[1]), canonical(p[2])])
    }
}

impl PartialEq for CoordKey {
    fn eq(&self, other: &Self) -> bool {
        self.0 == other.0
    }
}
impl Eq for CoordKey {}
impl PartialOrd for CoordKey {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for CoordKey {
    fn cmp(&self, other: &Self) -> Ordering {
        self.0.cmp(&other.0)
    }
}

#[derive(Clone, Copy, Debug)]
struct HeapEntry {
    dist: f64,
    arc: f64,
    key: CoordKey,
    vertex: usize,
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.dist.to_bits() == other.dist.to_bits()
            && self.arc.to_bits() == other.arc.to_bits()
            && self.key == other.key
    }
}
impl Eq for HeapEntry {}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        // Min-heap ordering: smaller dist, then smaller arc, then canonical coordinate key.
        other
            .dist
            .total_cmp(&self.dist)
            .then_with(|| other.arc.total_cmp(&self.arc))
            .then_with(|| other.key.cmp(&self.key))
    }
}

struct SeedElement {
    vertices: Vec<usize>,
    tris: Vec<[usize; 3]>,
    edges: Vec<[usize; 2]>,
    aabb_min: DVec3,
    aabb_max: DVec3,
}

fn closest_point_on_segment(p: DVec3, a: DVec3, b: DVec3) -> DVec3 {
    let ab = b - a;
    let len2 = ab.length_squared();
    if len2 <= EPS * EPS {
        return a;
    }
    let t = ((p - a).dot(ab) / len2).clamp(0.0, 1.0);
    a + ab * t
}

fn closest_point_on_triangle(point: DVec3, v0: DVec3, v1: DVec3, v2: DVec3) -> DVec3 {
    let ab = v1 - v0;
    let ac = v2 - v0;
    let ap = point - v0;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return v0;
    }

    let bp = point - v1;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return v1;
    }

    let vc = d3.mul_add(-d2, d1 * d4);
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let bary_v = d1 / (d1 - d3);
        return v0 + ab * bary_v;
    }

    let cp = point - v2;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return v2;
    }

    let vb = d1.mul_add(-d6, d5 * d2);
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let bary_w = d2 / (d2 - d6);
        return v0 + ac * bary_w;
    }

    let va = d5.mul_add(-d4, d3 * d6);
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let bary_w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return v1 + (v2 - v1) * bary_w;
    }

    let denom = 1.0 / (va + vb + vc);
    let bary_v = vb * denom;
    let bary_w = vc * denom;
    v0 + ab * bary_v + ac * bary_w
}

fn aabb_dist2(p: DVec3, lo: DVec3, hi: DVec3) -> f64 {
    let clamped = p.clamp(lo, hi);
    (p - clamped).length_squared()
}

fn element_closest_point(elem: &SeedElement, pts: &[DVec3], q: DVec3) -> (f64, DVec3) {
    let mut best_d2 = f64::INFINITY;
    let mut best_p = q;
    if elem.tris.is_empty() {
        for &[i0, i1] in &elem.edges {
            let hit = closest_point_on_segment(q, pts[i0], pts[i1]);
            let d2 = (q - hit).length_squared();
            if d2 < best_d2 {
                best_d2 = d2;
                best_p = hit;
            }
        }
    } else {
        for &[i0, i1, i2] in &elem.tris {
            let hit = closest_point_on_triangle(q, pts[i0], pts[i1], pts[i2]);
            let d2 = (q - hit).length_squared();
            if d2 < best_d2 {
                best_d2 = d2;
                best_p = hit;
            }
        }
    }
    (best_d2, best_p)
}

fn add_undirected(adj: &mut [Vec<(usize, f64)>], u: usize, v: usize, pts: &[DVec3], pg: Option<&[i32]>) {
    if u == v {
        return;
    }
    if let Some(groups) = pg
        && (groups[u] < 0 || groups[u] != groups[v])
    {
        return;
    }
    let w = pts[u].distance(pts[v]);
    adj[u].push((v, w));
    adj[v].push((u, w));
}

type SurfaceGraph = (Vec<Vec<(usize, f64)>>, Vec<SeedElement>, f64);

struct WeldedSurface {
    vert_to_compact: Vec<usize>,
    pts: Vec<DVec3>,
    keys: Vec<CoordKey>,
    point_groups: Option<Vec<i32>>,
}

fn compute_vertex_normals(pts: &[DVec3], corner_points: &[u32], face_sizes: &[u32]) -> Result<Vec<DVec3>, String> {
    let n_pts = pts.len();
    let mut acc = vec![DVec3::ZERO; n_pts];
    let mut cursor = 0_usize;
    for (fi, &sz_raw) in face_sizes.iter().enumerate() {
        let sz = sz_raw as usize;
        if cursor + sz > corner_points.len() {
            return Err(format!("face {fi} corners exceed corner_points length"));
        }
        let slice = &corner_points[cursor..cursor + sz];
        cursor += sz;
        for &raw in slice {
            let idx = raw as usize;
            if idx >= n_pts {
                return Err(format!(
                    "face {fi} references vertex {idx} out of range for {n_pts} points"
                ));
            }
        }
        if sz >= 3 {
            let v0 = slice[0] as usize;
            let a = pts[v0];
            for i in 1..(sz - 1) {
                let v1 = slice[i] as usize;
                let v2 = slice[i + 1] as usize;
                let fn_area = (pts[v1] - a).cross(pts[v2] - a);
                acc[v0] += fn_area;
                acc[v1] += fn_area;
                acc[v2] += fn_area;
            }
        }
    }
    Ok(acc
        .into_iter()
        .map(|n| n.try_normalize().unwrap_or(DVec3::ZERO))
        .collect())
}

/// Deterministically weld coincident UV-seam twins within `SEAM_WELD_TOL_M` (1 micrometer) while
/// preserving explicit `point_groups` boundaries and keeping physical slits (`>= 0.5 mm`) unwelded.
fn weld_uv_seams(
    pts: &[DVec3],
    keys: &[CoordKey],
    corner_points: &[u32],
    face_sizes: &[u32],
    point_groups: Option<&[i32]>,
) -> Result<WeldedSurface, String> {
    let n_pts = pts.len();
    let normals = compute_vertex_normals(pts, corner_points, face_sizes)?;
    let mut order: Vec<usize> = (0..n_pts).collect();
    order.sort_by(|&a, &b| {
        keys[a]
            .cmp(&keys[b])
            .then_with(|| point_groups.map(|pg| pg[a]).cmp(&point_groups.map(|pg| pg[b])))
            .then_with(|| a.cmp(&b))
    });

    let tol2 = SEAM_WELD_TOL_M * SEAM_WELD_TOL_M;
    let inv_cell = 1.0 / SEAM_WELD_TOL_M;
    let cell_of = |p: DVec3| -> (i64, i64, i64) {
        #[allow(clippy::cast_possible_truncation)]
        (
            (p.x * inv_cell).floor() as i64,
            (p.y * inv_cell).floor() as i64,
            (p.z * inv_cell).floor() as i64,
        )
    };

    let mut grid: BTreeMap<(i64, i64, i64), Vec<usize>> = BTreeMap::new();
    let mut compact_pts: Vec<DVec3> = Vec::with_capacity(n_pts);
    let mut compact_keys: Vec<CoordKey> = Vec::with_capacity(n_pts);
    let mut compact_normals: Vec<DVec3> = Vec::with_capacity(n_pts);
    let mut compact_groups: Option<Vec<i32>> = point_groups.map(|_| Vec::with_capacity(n_pts));
    let mut vert_to_compact = vec![0_usize; n_pts];

    for v in order {
        let pv = pts[v];
        let nv = normals[v];
        let gv = point_groups.map(|pg| pg[v]);
        let (cx, cy, cz) = cell_of(pv);
        let mut matched: Option<usize> = None;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(bucket) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                        for &c in bucket {
                            if matched.is_some_and(|best| c >= best) {
                                continue;
                            }
                            if let (Some(g_v), Some(cg)) = (gv, compact_groups.as_ref())
                                && g_v != cg[c]
                            {
                                continue;
                            }
                            if pv.distance_squared(compact_pts[c]) > tol2 {
                                continue;
                            }
                            let nc = compact_normals[c];
                            if nv != DVec3::ZERO && nc != DVec3::ZERO && nv.dot(nc) <= -0.8 {
                                continue;
                            }
                            matched = Some(c);
                        }
                    }
                }
            }
        }
        if let Some(c) = matched {
            vert_to_compact[v] = c;
        } else {
            let c = compact_pts.len();
            compact_pts.push(pv);
            compact_keys.push(keys[v]);
            compact_normals.push(nv);
            if let (Some(g_v), Some(cg)) = (gv, compact_groups.as_mut()) {
                cg.push(g_v);
            }
            grid.entry((cx, cy, cz)).or_default().push(c);
            vert_to_compact[v] = c;
        }
    }

    Ok(WeldedSurface {
        vert_to_compact,
        pts: compact_pts,
        keys: compact_keys,
        point_groups: compact_groups,
    })
}

#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn build_surface_graph(
    pts: &[DVec3],
    keys: &[CoordKey],
    vert_to_compact: &[usize],
    corner_points: &[u32],
    face_sizes: &[u32],
    point_groups: Option<&[i32]>,
) -> Result<SurfaceGraph, String> {
    let n_pts = pts.len();
    let n_raw = vert_to_compact.len();
    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_pts];
    let mut elements = Vec::with_capacity(face_sizes.len());
    let mut edge_len_sum = 0.0_f64;
    let mut edge_count = 0_usize;

    let mut cursor = 0_usize;
    for (fi, &sz_raw) in face_sizes.iter().enumerate() {
        let sz = sz_raw as usize;
        if cursor + sz > corner_points.len() {
            return Err(format!("face {fi} corners exceed corner_points length"));
        }
        let slice = &corner_points[cursor..cursor + sz];
        cursor += sz;
        if sz < 2 {
            continue;
        }
        let mut verts = Vec::with_capacity(sz);
        for &raw in slice {
            let raw_idx = raw as usize;
            if raw_idx >= n_raw {
                return Err(format!(
                    "face {fi} references vertex {raw_idx} out of range for {n_raw} points"
                ));
            }
            let idx = vert_to_compact[raw_idx];
            if verts.last().copied() != Some(idx) {
                verts.push(idx);
            }
        }
        if verts.len() > 1 && verts.first() == verts.last() {
            verts.pop();
        }
        let eff_sz = verts.len();
        if eff_sz < 2 {
            continue;
        }
        let mut lo = DVec3::splat(f64::INFINITY);
        let mut hi = DVec3::splat(f64::NEG_INFINITY);
        for &idx in &verts {
            lo = lo.min(pts[idx]);
            hi = hi.max(pts[idx]);
        }

        // Perimeter edges of every polygon / line element.
        let mut edges = Vec::new();
        if eff_sz == 2 {
            let (u, v) = (verts[0], verts[1]);
            add_undirected(&mut adj, u, v, pts, point_groups);
            edge_len_sum += pts[u].distance(pts[v]);
            edge_count += 1;
            edges.push([u, v]);
        } else {
            for i in 0..eff_sz {
                let u = verts[i];
                let v = verts[(i + 1) % eff_sz];
                add_undirected(&mut adj, u, v, pts, point_groups);
                edge_len_sum += pts[u].distance(pts[v]);
                edge_count += 1;
            }
            // Symmetric interior chords so quad/polygon geodesic paths have zero diagonal bias
            // and remain invariant under cyclic corner rotation and bilateral mirroring.
            if eff_sz <= 8 {
                for i in 0..eff_sz {
                    for j in (i + 2)..eff_sz {
                        if i == 0 && j == eff_sz - 1 {
                            continue;
                        }
                        add_undirected(&mut adj, verts[i], verts[j], pts, point_groups);
                    }
                }
            } else {
                for i in 0..eff_sz {
                    add_undirected(&mut adj, verts[i], verts[(i + 2) % eff_sz], pts, point_groups);
                    add_undirected(&mut adj, verts[i], verts[(i + eff_sz / 2) % eff_sz], pts, point_groups);
                }
            }
        }

        let mut tris = Vec::new();
        if eff_sz == 3 {
            tris.push([verts[0], verts[1], verts[2]]);
        } else if eff_sz == 4 {
            // Both diagonal splits keep closest-point queries invariant to corner start order.
            tris.push([verts[0], verts[1], verts[2]]);
            tris.push([verts[0], verts[2], verts[3]]);
            tris.push([verts[1], verts[2], verts[3]]);
            tris.push([verts[1], verts[3], verts[0]]);
        } else if eff_sz > 4 {
            for i in 1..(eff_sz - 1) {
                tris.push([verts[0], verts[i], verts[i + 1]]);
            }
        }

        elements.push(SeedElement {
            vertices: verts,
            tris,
            edges,
            aabb_min: lo,
            aabb_max: hi,
        });
    }

    for neighbors in &mut adj {
        neighbors.sort_by(|&(ua, wa), &(ub, wb)| keys[ua].cmp(&keys[ub]).then_with(|| wa.total_cmp(&wb)));
        let mut deduped: Vec<(usize, f64)> = Vec::with_capacity(neighbors.len());
        for &(v, w) in neighbors.iter() {
            if let Some(last) = deduped.last_mut()
                && last.0 == v
            {
                if w < last.1 {
                    last.1 = w;
                }
                continue;
            }
            deduped.push((v, w));
        }
        *neighbors = deduped;
    }

    let mean_edge = if edge_count > 0 {
        (edge_len_sum / edge_count as f64).max(1e-5)
    } else {
        1e-2
    };
    Ok((adj, elements, mean_edge))
}

fn element_allowed(elem: &SeedElement, point_groups: Option<&[i32]>, allowed_groups: Option<&[i32]>) -> bool {
    let (Some(pg), Some(cg)) = (point_groups, allowed_groups) else {
        return true;
    };
    elem.vertices.iter().any(|&v| pg[v] >= 0 && cg.contains(&pg[v]))
}

#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn segment_sample_count(seg_len: f64, mean_edge: f64) -> usize {
    if seg_len <= EPS {
        return 1;
    }
    let raw = (seg_len / (0.5 * mean_edge)).ceil() as usize + 1;
    raw.clamp(MIN_SEG_SAMPLES, MAX_SEG_SAMPLES)
}

/// Compute exact surface-geodesic distances and chain arc coordinates from every mesh vertex to every
/// bone segment in `segments`.
///
/// Unreachable vertices (disconnected panels or disallowed groups) receive `f64::INFINITY`.
#[allow(clippy::too_many_lines)]
pub fn compute_chain_distances(
    positions: &[[f32; 3]],
    corner_points: &[u32],
    face_sizes: &[u32],
    segments: &[ChainSegmentGeom],
    point_groups: Option<&[i32]>,
    chain_groups: Option<&[Vec<i32>]>,
) -> Result<GeodesicChainDistances, String> {
    let n_pts = positions.len();
    let n_segs = segments.len();
    if n_pts == 0 || n_segs == 0 {
        return Ok(GeodesicChainDistances {
            dists: vec![f64::INFINITY; n_pts * n_segs],
            arcs: vec![0.0; n_pts * n_segs],
            n_segments: n_segs,
        });
    }
    if face_sizes.is_empty() {
        return Err("metric='geodesic' requires a mesh with faces or connectivity edges".into());
    }
    if point_groups.is_some() != chain_groups.is_some() {
        return Err("point_groups and chain_groups must be provided together".into());
    }
    if let Some(pg) = point_groups
        && pg.len() != n_pts
    {
        return Err(format!(
            "point_groups length ({}) does not match point count ({n_pts})",
            pg.len()
        ));
    }

    let mut pts = Vec::with_capacity(n_pts);
    let mut keys = Vec::with_capacity(n_pts);
    for (i, &p) in positions.iter().enumerate() {
        if !p.iter().all(|v| v.is_finite()) {
            return Err(format!("point {i} has non-finite coordinates"));
        }
        pts.push(DVec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2])));
        keys.push(CoordKey::from_pos(p));
    }

    let welded = weld_uv_seams(&pts, &keys, corner_points, face_sizes, point_groups)?;
    let n_compact = welded.pts.len();
    let compact_pg = welded.point_groups.as_deref();
    let (adj, elements, mean_edge) = build_surface_graph(
        &welded.pts,
        &welded.keys,
        &welded.vert_to_compact,
        corner_points,
        face_sizes,
        compact_pg,
    )?;
    if elements.is_empty() {
        return Err("metric='geodesic' requires at least one valid polygon or edge".into());
    }

    let mut out_dists = vec![f64::INFINITY; n_pts * n_segs];
    let mut out_arcs = vec![0.0_f64; n_pts * n_segs];
    let mut dist = vec![f64::INFINITY; n_compact];
    let mut arc = vec![0.0_f64; n_compact];
    let mut heap = BinaryHeap::new();

    for (si, seg) in segments.iter().enumerate() {
        dist.fill(f64::INFINITY);
        arc.fill(0.0);
        heap.clear();

        let allowed = chain_groups.and_then(|cg| cg.get(seg.chain)).map(Vec::as_slice);
        let a = DVec3::from_array(seg.a);
        let b = DVec3::from_array(seg.b);
        let samples = segment_sample_count(seg.seg_len, mean_edge);

        for m in 0..samples {
            #[allow(clippy::cast_precision_loss)]
            let t = if samples <= 1 {
                0.0
            } else {
                m as f64 / (samples - 1) as f64
            };
            let q = a.lerp(b, t);
            let s_arc = t.mul_add(seg.seg_len, seg.arc_start);

            let mut best_d2 = f64::INFINITY;
            let mut hits: Vec<(usize, DVec3, f64)> = Vec::new();
            for (ei, elem) in elements.iter().enumerate() {
                if !element_allowed(elem, compact_pg, allowed) {
                    continue;
                }
                if aabb_dist2(q, elem.aabb_min, elem.aabb_max) > best_d2 + TIE_EPS {
                    continue;
                }
                let (d2, p_hit) = element_closest_point(elem, &welded.pts, q);
                if d2 + TIE_EPS < best_d2 {
                    best_d2 = d2;
                    hits.clear();
                    hits.push((ei, p_hit, d2));
                } else if (d2 - best_d2).abs() <= TIE_EPS {
                    hits.push((ei, p_hit, d2));
                }
            }

            for (ei, p_hit, _) in hits {
                for &v in &elements[ei].vertices {
                    if let (Some(pg), Some(cg)) = (compact_pg, allowed)
                        && (pg[v] < 0 || !cg.contains(&pg[v]))
                    {
                        continue;
                    }
                    let d_seed = welded.pts[v].distance(p_hit);
                    let better = d_seed + TIE_EPS < dist[v] || ((d_seed - dist[v]).abs() <= TIE_EPS && s_arc < arc[v]);
                    if better {
                        dist[v] = d_seed;
                        arc[v] = s_arc;
                        heap.push(HeapEntry {
                            dist: d_seed,
                            arc: s_arc,
                            key: welded.keys[v],
                            vertex: v,
                        });
                    }
                }
            }
        }

        while let Some(top) = heap.pop() {
            if top.dist > dist[top.vertex] + TIE_EPS {
                continue;
            }
            for &(nb, w) in &adj[top.vertex] {
                let cand = top.dist + w;
                let better = cand + TIE_EPS < dist[nb] || ((cand - dist[nb]).abs() <= TIE_EPS && top.arc < arc[nb]);
                if better {
                    dist[nb] = cand;
                    arc[nb] = top.arc;
                    heap.push(HeapEntry {
                        dist: cand,
                        arc: top.arc,
                        key: welded.keys[nb],
                        vertex: nb,
                    });
                }
            }
        }

        for v in 0..n_pts {
            let cv = welded.vert_to_compact[v];
            out_dists[v * n_segs + si] = dist[cv];
            out_arcs[v * n_segs + si] = arc[cv];
        }
    }

    Ok(GeodesicChainDistances {
        dists: out_dists,
        arcs: out_arcs,
        n_segments: n_segs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn two_slit_panels(gap_m: f32) -> (Vec<[f32; 3]>, Vec<u32>, Vec<u32>) {
        // Two separate rectangular skirt panels separated by a narrow gap_m along X=0.
        // Left panel: x in [+gap/2, +gap/2 + 0.12], Right panel: x in [-gap/2 - 0.12, -gap/2], y in [0.5, 1.0].
        let half = 0.5 * gap_m;
        let nx = 4_usize;
        let ny = 4_usize;
        let mut pts = Vec::new();
        let mut corners = Vec::new();
        let mut sizes = Vec::new();

        for side in [1.0_f32, -1.0_f32] {
            let base = u32::try_from(pts.len()).expect("u32");
            for row in 0..=ny {
                #[allow(clippy::cast_precision_loss)]
                let y = 1.0 - 0.5 * (row as f32) / (ny as f32);
                for col in 0..=nx {
                    #[allow(clippy::cast_precision_loss)]
                    let x = side * (half + 0.12 * (col as f32) / (nx as f32));
                    pts.push([x, y, 0.2]);
                }
            }
            for row in 0..ny {
                for col in 0..nx {
                    let v00 = base + u32::try_from(row * (nx + 1) + col).expect("u32");
                    let v10 = v00 + 1;
                    let v01 = v00 + u32::try_from(nx + 1).expect("u32");
                    let v11 = v01 + 1;
                    corners.extend_from_slice(&[v00, v10, v11, v01]);
                    sizes.push(4);
                }
            }
        }
        (pts, corners, sizes)
    }

    #[test]
    fn slit_panels_keep_cross_slit_geodesic_distance_infinite() {
        let (pts, corners, sizes) = two_slit_panels(0.002); // 2 mm slit gap
        let segs = vec![
            ChainSegmentGeom {
                chain: 0,
                a: [0.06, 1.0, 0.2],
                b: [0.06, 0.5, 0.2],
                arc_start: 0.0,
                seg_len: 0.5,
            },
            ChainSegmentGeom {
                chain: 1,
                a: [-0.06, 1.0, 0.2],
                b: [-0.06, 0.5, 0.2],
                arc_start: 0.0,
                seg_len: 0.5,
            },
        ];
        let res = compute_chain_distances(&pts, &corners, &sizes, &segs, None, None).expect("geodesic");
        for (v, p) in pts.iter().enumerate() {
            let d_left = res.dists[v * 2];
            let d_right = res.dists[v * 2 + 1];
            if p[0] > 0.0 {
                assert!(d_left.is_finite() && d_left < 0.1, "left vert {v}: d_left={d_left}");
                assert!(
                    d_right.is_infinite(),
                    "cross-slit bleed on left vert {v}: d_right={d_right}"
                );
            } else {
                assert!(
                    d_right.is_finite() && d_right < 0.1,
                    "right vert {v}: d_right={d_right}"
                );
                assert!(
                    d_left.is_infinite(),
                    "cross-slit bleed on right vert {v}: d_left={d_left}"
                );
            }
        }
    }

    #[test]
    fn geodesic_distances_are_invariant_to_vertex_and_face_row_permutations() {
        let (pts, corners, sizes) = two_slit_panels(0.002);
        let segs = vec![
            ChainSegmentGeom {
                chain: 0,
                a: [0.06, 1.0, 0.2],
                b: [0.06, 0.5, 0.2],
                arc_start: 0.0,
                seg_len: 0.5,
            },
            ChainSegmentGeom {
                chain: 1,
                a: [-0.06, 1.0, 0.2],
                b: [-0.06, 0.5, 0.2],
                arc_start: 0.0,
                seg_len: 0.5,
            },
        ];
        let orig = compute_chain_distances(&pts, &corners, &sizes, &segs, None, None).expect("orig");

        // Reverse vertex order and reverse face order + cyclically shift quad corners.
        let n = pts.len();
        let perm_pts: Vec<[f32; 3]> = pts.iter().rev().copied().collect();
        let mut perm_corners = Vec::with_capacity(corners.len());
        let mut perm_sizes = Vec::with_capacity(sizes.len());
        let mut face_slices = Vec::new();
        let mut c = 0;
        for &sz in &sizes {
            face_slices.push(&corners[c..c + sz as usize]);
            c += sz as usize;
        }
        for slice in face_slices.into_iter().rev() {
            let sz = slice.len();
            for k in 0..sz {
                let old_v = slice[(k + 1) % sz] as usize;
                perm_corners.push(u32::try_from(n - 1 - old_v).expect("u32"));
            }
            perm_sizes.push(u32::try_from(sz).expect("u32"));
        }

        let permuted = compute_chain_distances(&perm_pts, &perm_corners, &perm_sizes, &segs, None, None).expect("perm");
        for old_v in 0..n {
            let new_v = n - 1 - old_v;
            for si in 0..2 {
                let d0 = orig.dists[old_v * 2 + si];
                let d1 = permuted.dists[new_v * 2 + si];
                if d0.is_infinite() {
                    assert!(d1.is_infinite());
                } else {
                    assert!((d0 - d1).abs() < 1e-12, "dist mismatch at {old_v},{si}: {d0} vs {d1}");
                    let a0 = orig.arcs[old_v * 2 + si];
                    let a1 = permuted.arcs[new_v * 2 + si];
                    assert!((a0 - a1).abs() < 1e-12, "arc mismatch at {old_v},{si}: {a0} vs {a1}");
                }
            }
        }
    }

    #[test]
    fn uv_seam_split_cylinder_welds_coincident_twins_while_half_mm_slit_stays_open() {
        // Closed 16x4 cylinder with a UV seam split at theta=0 / 2pi (exact 0.0 m twin positions).
        let sectors = 16_usize;
        let rings = 4_usize;
        let cols = sectors + 1;
        let mut pts = Vec::with_capacity((rings + 1) * cols);
        for r in 0..=rings {
            #[allow(clippy::cast_precision_loss)]
            let v = r as f64 / rings as f64;
            let y = 0.45_f64.mul_add(-v, 1.0);
            let rad = 0.14;
            for s in 0..cols {
                #[allow(clippy::cast_precision_loss)]
                let theta = if s == sectors {
                    0.0
                } else {
                    std::f64::consts::TAU * (s as f64 / sectors as f64)
                };
                #[allow(clippy::cast_possible_truncation)]
                pts.push([(rad * theta.sin()) as f32, y as f32, (rad * theta.cos()) as f32]);
            }
        }
        let mut corners = Vec::new();
        let mut sizes = Vec::new();
        for r in 0..rings {
            for s in 0..sectors {
                let a = u32::try_from(r * cols + s).expect("u32");
                let b = u32::try_from(r * cols + s + 1).expect("u32");
                let c = u32::try_from((r + 1) * cols + s + 1).expect("u32");
                let d = u32::try_from((r + 1) * cols + s).expect("u32");
                corners.extend_from_slice(&[a, d, c, b]);
                sizes.push(4);
            }
        }
        let ang = 30.0_f64.to_radians();
        let segs = vec![
            ChainSegmentGeom {
                chain: 0,
                a: [0.14 * ang.sin(), 1.0, 0.14 * ang.cos()],
                b: [0.14 * ang.sin(), 0.55, 0.14 * ang.cos()],
                arc_start: 0.0,
                seg_len: 0.45,
            },
            ChainSegmentGeom {
                chain: 1,
                a: [-0.14 * ang.sin(), 1.0, 0.14 * ang.cos()],
                b: [-0.14 * ang.sin(), 0.55, 0.14 * ang.cos()],
                arc_start: 0.0,
                seg_len: 0.45,
            },
        ];
        let res = compute_chain_distances(&pts, &corners, &sizes, &segs, None, None).expect("uv seam geodesic");
        for r in 0..=rings {
            let v0 = r * cols;
            let v16 = r * cols + sectors;
            for si in 0..2 {
                assert_eq!(res.dists[v0 * 2 + si], res.dists[v16 * 2 + si]);
                assert_eq!(res.arcs[v0 * 2 + si], res.arcs[v16 * 2 + si]);
            }
            // Both seam twins sit equidistant between +30 deg and -30 deg chains.
            assert!((res.dists[v0 * 2] - res.dists[v0 * 2 + 1]).abs() < 1e-6);
        }

        // Physical 0.5 mm slit remains strictly unwelded (infinite cross-slit distance).
        let (slit_pts, slit_corners, slit_sizes) = two_slit_panels(0.0005);
        let slit_segs = vec![
            ChainSegmentGeom {
                chain: 0,
                a: [0.06, 1.0, 0.2],
                b: [0.06, 0.5, 0.2],
                arc_start: 0.0,
                seg_len: 0.5,
            },
            ChainSegmentGeom {
                chain: 1,
                a: [-0.06, 1.0, 0.2],
                b: [-0.06, 0.5, 0.2],
                arc_start: 0.0,
                seg_len: 0.5,
            },
        ];
        let slit_res =
            compute_chain_distances(&slit_pts, &slit_corners, &slit_sizes, &slit_segs, None, None).expect("0.5mm slit");
        for (v, p) in slit_pts.iter().enumerate() {
            if p[0] > 0.0 {
                assert!(slit_res.dists[v * 2 + 1].is_infinite());
            } else {
                assert!(slit_res.dists[v * 2].is_infinite());
            }
        }
    }
}
