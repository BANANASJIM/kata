//! Garment/skirt/cape polygon-sheet spring-bone chain extraction (`rig.sheet_chains`).
//!
//! Extracts radial/columnar bone chains from an open polygon sheet mesh and root loop (explicit or
//! auto-detected), strictly respecting open slits and boundaries, with optional bilateral L/R mirror
//! symmetry and clean right-handed local joint frames (`+Y` along drape, `+Z` outward, `+X` tangent).

use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, VecDeque};

use glam::{DMat3, DMat4, DQuat, DVec3};
use kata_kernel::{matrix, world_matrices};
use kata_model::Skeleton;
use serde::Serialize;

use crate::Error;

const EPS: f64 = 1e-12;
const MIDDLE_M: f64 = 5e-3;

/// Configuration for [`sheet_chains`].
#[derive(Clone, Copy, Debug)]
pub struct SheetChainSpec<'a> {
    pub parent: &'a str,
    pub chains: usize,
    pub bones_per_chain: usize,
    pub prefix: &'a str,
    pub mirror: bool,
    pub symmetry_axis: char,
    pub start: f64,
    pub root_vertices: Option<&'a [usize]>,
}

/// Metadata for one extracted sheet spring chain.
#[derive(Clone, Debug, Serialize)]
pub struct SheetChain {
    pub name: String,
    pub joints: Vec<String>,
    pub side: Option<&'static str>,
    pub length_m: f64,
    pub vertex_count: usize,
}

/// Output of [`sheet_chains`]: updated skeleton and per-chain diagnostics.
#[derive(Debug)]
pub struct SheetChainsOutput {
    pub skeleton: Skeleton,
    pub chains: Vec<SheetChain>,
    pub symmetric: bool,
    pub slit_count: usize,
    pub root_vertex_count: usize,
}

#[derive(Clone, Copy, Debug)]
struct CoordKey([u64; 3]);

impl CoordKey {
    fn from_dvec3(p: DVec3) -> Self {
        let map = |x: f64| {
            let v = if x == 0.0 { 0.0 } else { x };
            let bits = v.to_bits();
            if bits >> 63 != 0 { !bits } else { bits ^ (1_u64 << 63) }
        };
        Self([map(p.x), map(p.y), map(p.z)])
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
struct DijkEntry {
    dist: f64,
    seed: usize,
    key: CoordKey,
    vertex: usize,
}

impl PartialEq for DijkEntry {
    fn eq(&self, other: &Self) -> bool {
        self.dist.to_bits() == other.dist.to_bits() && self.seed == other.seed && self.key == other.key
    }
}
impl Eq for DijkEntry {}
impl PartialOrd for DijkEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}
impl Ord for DijkEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .dist
            .total_cmp(&self.dist)
            .then_with(|| other.seed.cmp(&self.seed))
            .then_with(|| other.key.cmp(&self.key))
    }
}

#[allow(clippy::cast_precision_loss)]
const fn usize_to_f64(value: usize) -> f64 {
    value as f64
}

fn axis_index(axis: char) -> Result<usize, Error> {
    match axis.to_ascii_lowercase() {
        'x' => Ok(0),
        'y' => Ok(1),
        'z' => Ok(2),
        _ => Err(Error(format!("symmetry_axis must be 'x', 'y', or 'z'; got {axis:?}"))),
    }
}

const fn secondary_axis(ax: usize) -> usize {
    match ax {
        0 | 1 => 2,
        _ => 0,
    }
}

fn mirror_vec(v: DVec3, ax: usize) -> DVec3 {
    let mut arr = v.to_array();
    arr[ax] = -arr[ax];
    DVec3::from_array(arr)
}

const fn edge_pair(u: usize, v: usize) -> (usize, usize) {
    if u < v { (u, v) } else { (v, u) }
}

struct MeshTopology {
    pts: Vec<DVec3>,
    keys: Vec<CoordKey>,
    normals: Vec<DVec3>,
    adj: Vec<Vec<(usize, f64)>>,
    poly_edges: Vec<(usize, usize)>,
    boundary_edges: BTreeSet<(usize, usize)>,
    components: Vec<Vec<usize>>,
}

#[allow(clippy::too_many_lines)]
fn build_topology(positions: &[[f32; 3]], corner_points: &[u32], face_sizes: &[u32]) -> Result<MeshTopology, Error> {
    if positions.is_empty() {
        return Err(Error("sheet geometry must contain at least one vertex".into()));
    }
    if face_sizes.is_empty() {
        return Err(Error("sheet geometry must contain at least one polygon face".into()));
    }
    let n_pts = positions.len();
    let mut pts = Vec::with_capacity(n_pts);
    let mut keys = Vec::with_capacity(n_pts);
    for (i, &p) in positions.iter().enumerate() {
        if !p.iter().all(|v| v.is_finite()) {
            return Err(Error(format!("sheet point {i} has non-finite coordinates")));
        }
        let d = DVec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2]));
        pts.push(d);
        keys.push(CoordKey::from_dvec3(d));
    }

    let mut edge_counts: BTreeMap<(usize, usize), usize> = BTreeMap::new();
    let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_pts];
    let mut normal_acc = vec![DVec3::ZERO; n_pts];
    let mut used = vec![false; n_pts];

    let mut cursor = 0_usize;
    for (fi, &sz_raw) in face_sizes.iter().enumerate() {
        let sz = sz_raw as usize;
        if cursor + sz > corner_points.len() {
            return Err(Error(format!("face {fi} corners exceed corner_points length")));
        }
        let slice = &corner_points[cursor..cursor + sz];
        cursor += sz;
        if sz < 3 {
            return Err(Error(format!(
                "sheet geometry face {fi} has {sz} corners; expected polygon faces with >= 3 corners"
            )));
        }
        let mut verts = Vec::with_capacity(sz);
        for &raw in slice {
            let idx = raw as usize;
            if idx >= n_pts {
                return Err(Error(format!(
                    "face {fi} references vertex {idx} out of range for {n_pts} points"
                )));
            }
            verts.push(idx);
            used[idx] = true;
        }
        for i in 0..sz {
            let u = verts[i];
            let v = verts[(i + 1) % sz];
            if u != v {
                *edge_counts.entry(edge_pair(u, v)).or_insert(0) += 1;
                let w = pts[u].distance(pts[v]);
                adj[u].push((v, w));
                adj[v].push((u, w));
            }
        }
        if sz <= 8 {
            for i in 0..sz {
                for j in (i + 2)..sz {
                    if i == 0 && j == sz - 1 {
                        continue;
                    }
                    let u = verts[i];
                    let v = verts[j];
                    if u != v {
                        let w = pts[u].distance(pts[v]);
                        adj[u].push((v, w));
                        adj[v].push((u, w));
                    }
                }
            }
        }
        for i in 1..(sz - 1) {
            let a = pts[verts[0]];
            let b = pts[verts[i]];
            let c = pts[verts[i + 1]];
            let fn_area = (b - a).cross(c - a);
            normal_acc[verts[0]] += fn_area;
            normal_acc[verts[i]] += fn_area;
            normal_acc[verts[i + 1]] += fn_area;
        }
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

    let normals: Vec<DVec3> = normal_acc
        .into_iter()
        .map(|n| n.try_normalize().unwrap_or(DVec3::Z))
        .collect();
    let poly_edges: Vec<(usize, usize)> = edge_counts.keys().copied().collect();
    let boundary_edges: BTreeSet<(usize, usize)> = edge_counts
        .into_iter()
        .filter_map(|(e, count)| (count == 1).then_some(e))
        .collect();

    let mut visited = vec![false; n_pts];
    let mut components = Vec::new();
    for start in 0..n_pts {
        if !used[start] || visited[start] {
            continue;
        }
        let mut comp = Vec::new();
        let mut queue = VecDeque::new();
        visited[start] = true;
        queue.push_back(start);
        while let Some(u) = queue.pop_front() {
            comp.push(u);
            for &(nb, _) in &adj[u] {
                if !visited[nb] {
                    visited[nb] = true;
                    queue.push_back(nb);
                }
            }
        }
        comp.sort_by(|&a, &b| keys[a].cmp(&keys[b]).then_with(|| a.cmp(&b)));
        components.push(comp);
    }

    components.sort_by(|a, b| {
        let inv_a = 1.0 / usize_to_f64(a.len());
        let inv_b = 1.0 / usize_to_f64(b.len());
        let ca = a.iter().map(|&v| pts[v]).sum::<DVec3>() * inv_a;
        let cb = b.iter().map(|&v| pts[v]).sum::<DVec3>() * inv_b;
        cb.z.total_cmp(&ca.z)
            .then_with(|| cb.y.total_cmp(&ca.y))
            .then_with(|| cb.x.total_cmp(&ca.x))
            .then_with(|| keys[a[0]].cmp(&keys[b[0]]))
    });

    Ok(MeshTopology {
        pts,
        keys,
        normals,
        adj,
        poly_edges,
        boundary_edges,
        components,
    })
}

#[derive(Clone, Debug)]
struct RootArc {
    vertices: Vec<usize>,
    closed: bool,
    length: f64,
}

fn arc_length(pts: &[DVec3], verts: &[usize], closed: bool) -> f64 {
    if verts.len() < 2 {
        return 0.0;
    }
    let mut len: f64 = verts.windows(2).map(|w| pts[w[0]].distance(pts[w[1]])).sum();
    if closed {
        len += pts[*verts.last().expect("non-empty")].distance(pts[verts[0]]);
    }
    len
}

fn trace_boundary_loops(comp_set: &BTreeSet<usize>, boundary_edges: &BTreeSet<(usize, usize)>) -> Vec<Vec<usize>> {
    let mut badj: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &(u, v) in boundary_edges {
        if comp_set.contains(&u) && comp_set.contains(&v) {
            badj.entry(u).or_default().push(v);
            badj.entry(v).or_default().push(u);
        }
    }
    let mut used_edges = BTreeSet::new();
    let mut loops = Vec::new();

    for (&start, nbs) in &badj {
        for &next in nbs {
            let e = edge_pair(start, next);
            if used_edges.contains(&e) {
                continue;
            }
            used_edges.insert(e);
            let mut path = vec![start, next];
            let mut prev = start;
            let mut curr = next;
            while curr != start {
                let Some(cand) = badj.get(&curr).and_then(|list| {
                    list.iter()
                        .copied()
                        .find(|&nb| nb != prev && !used_edges.contains(&edge_pair(curr, nb)))
                }) else {
                    break;
                };
                used_edges.insert(edge_pair(curr, cand));
                path.push(cand);
                prev = curr;
                curr = cand;
            }
            if path.len() >= 3 && *path.last().expect("non-empty") == start {
                path.pop();
                loops.push(path);
            } else if path.len() >= 2 {
                loops.push(path);
            }
        }
    }
    loops
}

fn extract_arcs_from_vertex_set(topo: &MeshTopology, subset: &BTreeSet<usize>) -> Vec<RootArc> {
    // Prefer boundary edges connecting subset vertices; if none connect a vertex, include interior polygon edges.
    let mut adj: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &u in subset {
        adj.insert(u, Vec::new());
    }
    for &(u, v) in &topo.boundary_edges {
        if subset.contains(&u) && subset.contains(&v) {
            adj.entry(u).or_default().push(v);
            adj.entry(v).or_default().push(u);
        }
    }
    let isolated_exist = adj.values().any(|nbs| nbs.len() < 2);
    if isolated_exist {
        for &(u, v) in &topo.poly_edges {
            if subset.contains(&u) && subset.contains(&v) && !topo.boundary_edges.contains(&(u, v)) {
                adj.entry(u).or_default().push(v);
                adj.entry(v).or_default().push(u);
            }
        }
    }
    for list in adj.values_mut() {
        list.sort_unstable();
        list.dedup();
    }

    let mut visited = BTreeSet::new();
    let mut arcs = Vec::new();

    // First trace open paths starting from degree-1 endpoints.
    let endpoints: Vec<usize> = adj
        .iter()
        .filter_map(|(&u, nbs)| (nbs.len() == 1).then_some(u))
        .collect();
    for start in endpoints {
        if visited.contains(&start) {
            continue;
        }
        let mut chain = vec![start];
        visited.insert(start);
        let mut curr = start;
        while let Some(&next) = adj[&curr].iter().find(|&&nb| !visited.contains(&nb)) {
            visited.insert(next);
            chain.push(next);
            curr = next;
        }
        if chain.len() >= 2 {
            let length = arc_length(&topo.pts, &chain, false);
            arcs.push(RootArc {
                vertices: chain,
                closed: false,
                length,
            });
        }
    }

    // Then trace any remaining closed cycles.
    for &start in subset {
        if visited.contains(&start) {
            continue;
        }
        let mut chain = vec![start];
        visited.insert(start);
        let mut curr = start;
        while let Some(&next) = adj[&curr].iter().find(|&&nb| !visited.contains(&nb)) {
            visited.insert(next);
            chain.push(next);
            curr = next;
        }
        let closed = chain.len() >= 3 && adj[&curr].contains(&start);
        if chain.len() >= 2 {
            let length = arc_length(&topo.pts, &chain, closed);
            arcs.push(RootArc {
                vertices: chain,
                closed,
                length,
            });
        } else {
            arcs.push(RootArc {
                vertices: chain,
                closed: false,
                length: 0.0,
            });
        }
    }
    arcs
}

/// Symmetric 3x3 eigendecomposition via Jacobi rotations, returning `(eigenvalue, eigenvector)` pairs
/// sorted by descending eigenvalue.
#[allow(clippy::many_single_char_names)]
fn symmetric_eigen_3x3(mut a: [[f64; 3]; 3]) -> [(f64, DVec3); 3] {
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..16 {
        let mut max_off = 0.0_f64;
        let mut p = 0_usize;
        let mut q = 1_usize;
        for (i, j) in [(0, 1), (0, 2), (1, 2)] {
            let mag = a[i][j].abs();
            if mag > max_off {
                max_off = mag;
                p = i;
                q = j;
            }
        }
        if max_off <= 1e-15 {
            break;
        }
        let app = a[p][p];
        let aqq = a[q][q];
        let apq = a[p][q];
        let tau = (aqq - app) / (2.0 * apq);
        let t = if tau >= 0.0 {
            1.0 / (tau + tau.hypot(1.0))
        } else {
            -1.0 / (-tau + tau.hypot(1.0))
        };
        let c = 1.0 / t.hypot(1.0);
        let s = t * c;

        a[p][p] = t.mul_add(-apq, app);
        a[q][q] = t.mul_add(apq, aqq);
        a[p][q] = 0.0;
        a[q][p] = 0.0;
        for r in 0..3 {
            if r != p && r != q {
                let arp = a[r][p];
                let arq = a[r][q];
                a[r][p] = c.mul_add(arp, -s * arq);
                a[p][r] = a[r][p];
                a[r][q] = s.mul_add(arp, c * arq);
                a[q][r] = a[r][q];
            }
        }
        for row in &mut v {
            let vp = row[p];
            let vq = row[q];
            row[p] = c.mul_add(vp, -s * vq);
            row[q] = s.mul_add(vp, c * vq);
        }
    }
    let mut pairs = [
        (a[0][0], DVec3::new(v[0][0], v[1][0], v[2][0]).normalize()),
        (a[1][1], DVec3::new(v[0][1], v[1][1], v[2][1]).normalize()),
        (a[2][2], DVec3::new(v[0][2], v[1][2], v[2][2]).normalize()),
    ];
    pairs.sort_by(|x, y| y.0.total_cmp(&x.0));
    pairs
}

fn infer_single_loop_drape_dir(topo: &MeshTopology, comp: &[usize], parent_pos: DVec3) -> DVec3 {
    let comp_center = comp.iter().map(|&v| topo.pts[v]).sum::<DVec3>() / usize_to_f64(comp.len());
    let d_parent = (comp_center - parent_pos).try_normalize().unwrap_or(DVec3::NEG_Y);
    if comp.len() < 3 {
        return d_parent;
    }

    // Check if the component is a near-planar sheet/panel (smallest PCA eigenvalue << middle eigenvalue).
    // For off-axis flat panels (e.g. a side sash at x in [0.05, 0.35] with pelvis at x=0), `comp_center - parent_pos`
    // tilts sideways into the top edge; projecting gravity (-Y) onto the sheet plane recovers the true drape axis.
    let inv_n = 1.0 / usize_to_f64(comp.len());
    let mut cov = [[0.0_f64; 3]; 3];
    for &v in comp {
        let d = topo.pts[v] - comp_center;
        let arr = d.to_array();
        for i in 0..3 {
            for j in 0..3 {
                cov[i][j] = (arr[i] * arr[j]).mul_add(inv_n, cov[i][j]);
            }
        }
    }
    let eig = symmetric_eigen_3x3(cov);
    if eig[1].0 > 1e-8 && eig[2].0 < 0.15 * eig[1].0 {
        let n_plane = eig[2].1;
        let down_in_plane = DVec3::NEG_Y - n_plane * DVec3::NEG_Y.dot(n_plane);
        if down_in_plane.length() > 0.35 {
            let mut dir = down_in_plane.normalize();
            if dir.dot(d_parent) < -0.1 {
                dir = -dir;
            }
            return dir;
        }
        let parent_in_plane = d_parent - n_plane * d_parent.dot(n_plane);
        if let Some(dir) = parent_in_plane.try_normalize() {
            return dir;
        }
    }
    d_parent
}

struct ProximalRun {
    verts: Vec<usize>,
    center: DVec3,
    length: f64,
    outward: f64,
    mean_normal: DVec3,
}

fn summarize_run(topo: &MeshTopology, verts: Vec<usize>, parent_pos: DVec3) -> ProximalRun {
    let inv_n = 1.0 / usize_to_f64(verts.len().max(1));
    let center = verts.iter().map(|&v| topo.pts[v]).sum::<DVec3>() * inv_n;
    let length = arc_length(&topo.pts, &verts, false);
    let outward = loop_outward_score(topo, &verts, parent_pos);
    let mean_normal = verts.iter().map(|&v| topo.normals[v]).sum::<DVec3>() * inv_n;
    ProximalRun {
        verts,
        center,
        length,
        outward,
        mean_normal,
    }
}

fn runs_are_paired_waist_shells(out_run: &ProximalRun, in_run: &ProximalRun, band_tol: f64, parent_pos: DVec3) -> bool {
    if out_run.center.distance(in_run.center) > band_tol {
        return false;
    }
    let max_len = out_run.length.max(in_run.length);
    let min_len = out_run.length.min(in_run.length);
    if max_len > EPS && (min_len / max_len) < 0.7 {
        return false;
    }
    if out_run.outward > 0.15 && in_run.outward < -0.15 {
        return true;
    }
    // Flat-sheet fallback when parent_pos sits in the sheet plane so outward scores cancel near zero:
    // accept opposite-facing planar shells whose mean normals are strongly anti-parallel.
    out_run.outward.abs() <= 0.15
        && in_run.outward.abs() <= 0.15
        && out_run.mean_normal.length() > 0.5
        && in_run.mean_normal.length() > 0.5
        && out_run.mean_normal.dot(in_run.mean_normal) < -0.5
        && out_run.center.distance(parent_pos) + EPS >= in_run.center.distance(parent_pos)
}

fn collect_cyclic_vertex_runs(loop_verts: &[usize], mask: &[bool]) -> Vec<Vec<usize>> {
    let n = loop_verts.len();
    let Some(first_false) = mask.iter().position(|&ok| !ok) else {
        return Vec::new();
    };
    let mut runs = Vec::new();
    let mut cur = Vec::new();
    for step in 1..=n {
        let idx = (first_false + step) % n;
        if mask[idx] {
            cur.push(loop_verts[idx]);
        } else if !cur.is_empty() {
            runs.push(std::mem::take(&mut cur));
        }
    }
    runs
}

fn split_closed_waist_rim_loop(
    topo: &MeshTopology,
    loop_verts: &[usize],
    drape_dir: DVec3,
    parent_pos: DVec3,
    extent: f64,
) -> Option<(RootArc, Vec<usize>)> {
    if loop_verts.len() < 4 {
        return None;
    }
    let inv_n = 1.0 / usize_to_f64(loop_verts.len());
    let loop_center = loop_verts.iter().map(|&v| topo.pts[v]).sum::<DVec3>() * inv_n;

    let mut radial_scores = Vec::with_capacity(loop_verts.len());
    let mut rad_num = 0.0_f64;
    let mut rad_den = 0.0_f64;
    for &v in loop_verts {
        let rel = topo.pts[v] - loop_center;
        let r = rel - drape_dir * rel.dot(drape_dir);
        rad_num += topo.normals[v].dot(r);
        rad_den += r.length();
        radial_scores.push(r.try_normalize().map_or(0.0, |d| topo.normals[v].dot(d)));
    }

    let has_pos_neg = |s: &[f64]| s.iter().any(|&x| x > 0.15) && s.iter().any(|&x| x < -0.15);

    let scores = if has_pos_neg(&radial_scores) {
        radial_scores
    } else if rad_den > EPS && (rad_num / rad_den) < 0.25 {
        // Thin double-walled flat rim (e.g. solidified cape with bridged side rims):
        // score outwardness relative to parent_pos.
        let parent_scores: Vec<f64> = loop_verts
            .iter()
            .map(|&v| {
                (topo.pts[v] - parent_pos)
                    .try_normalize()
                    .map_or(0.0, |d| topo.normals[v].dot(d))
            })
            .collect();
        if has_pos_neg(&parent_scores) {
            parent_scores
        } else {
            return None;
        }
    } else {
        return None;
    };

    let pos_mask: Vec<bool> = scores.iter().map(|&s| s > 0.15).collect();
    let neg_mask: Vec<bool> = scores.iter().map(|&s| s < -0.15).collect();
    let pos_runs = collect_cyclic_vertex_runs(loop_verts, &pos_mask);
    let neg_runs = collect_cyclic_vertex_runs(loop_verts, &neg_mask);

    let best_pos = pos_runs
        .into_iter()
        .filter(|r| r.len() >= 2)
        .map(|r| summarize_run(topo, r, parent_pos))
        .max_by(|a, b| a.length.total_cmp(&b.length))?;
    let best_neg = neg_runs
        .into_iter()
        .filter(|r| r.len() >= 2)
        .map(|r| summarize_run(topo, r, parent_pos))
        .max_by(|a, b| a.length.total_cmp(&b.length))?;

    let band_tol = (0.04_f64).max(0.10 * extent);
    if !runs_are_paired_waist_shells(&best_pos, &best_neg, band_tol, parent_pos) {
        return None;
    }
    Some((
        RootArc {
            vertices: best_pos.verts,
            closed: false,
            length: best_pos.length,
        },
        best_neg.verts,
    ))
}

#[allow(clippy::too_many_lines)]
fn proximal_arc_from_single_loop(
    topo: &MeshTopology,
    comp: &[usize],
    loop_verts: &[usize],
    parent_pos: DVec3,
    extent: f64,
) -> (RootArc, Vec<usize>) {
    let drape_dir = infer_single_loop_drape_dir(topo, comp, parent_pos);
    let proj: Vec<f64> = loop_verts
        .iter()
        .map(|&v| (topo.pts[v] - parent_pos).dot(drape_dir))
        .collect();
    let s_min = proj.iter().copied().fold(f64::INFINITY, f64::min);
    let comp_min = comp
        .iter()
        .map(|&v| (topo.pts[v] - parent_pos).dot(drape_dir))
        .fold(f64::INFINITY, f64::min);
    let comp_max = comp
        .iter()
        .map(|&v| (topo.pts[v] - parent_pos).dot(drape_dir))
        .fold(f64::NEG_INFINITY, f64::max);
    let span = (comp_max - comp_min).max(1e-6);
    let tol = 0.15_f64.mul_add(span, s_min);

    let n = loop_verts.len();
    let edge_ok: Vec<bool> = (0..n)
        .map(|i| {
            let j = (i + 1) % n;
            let u = loop_verts[i];
            let v = loop_verts[j];
            let edir = (topo.pts[v] - topo.pts[u]).try_normalize().unwrap_or(DVec3::X);
            proj[i] <= tol && proj[j] <= tol && edir.dot(drape_dir).abs() < 0.7
        })
        .collect();

    if edge_ok.iter().all(|&ok| ok) {
        if let Some(split) = split_closed_waist_rim_loop(topo, loop_verts, drape_dir, parent_pos, extent) {
            return split;
        }
        let verts = loop_verts.to_vec();
        let length = arc_length(&topo.pts, &verts, true);
        return (
            RootArc {
                vertices: verts,
                closed: true,
                length,
            },
            Vec::new(),
        );
    }

    // Collect all contiguous runs of true edges in the cyclic boolean array.
    let mut runs: Vec<ProximalRun> = Vec::new();
    if let Some(first_false) = edge_ok.iter().position(|&ok| !ok) {
        let mut run_start = 0_usize;
        let mut run_len = 0_usize;
        for step in 1..=n {
            let idx = (first_false + step) % n;
            if edge_ok[idx] {
                if run_len == 0 {
                    run_start = idx;
                }
                run_len += 1;
            } else if run_len > 0 {
                let mut verts = Vec::with_capacity(run_len + 1);
                for k in 0..=run_len {
                    verts.push(loop_verts[(run_start + k) % n]);
                }
                runs.push(summarize_run(topo, verts, parent_pos));
                run_len = 0;
            }
        }
    }

    if runs.len() >= 2 {
        let band_tol = (0.04_f64).max(0.10 * extent);
        let mut order: Vec<usize> = (0..runs.len()).collect();
        order.sort_by(|&a, &b| {
            runs[b]
                .length
                .total_cmp(&runs[a].length)
                .then_with(|| runs[b].outward.total_cmp(&runs[a].outward))
        });
        for &oi in &order {
            let mut inners = Vec::new();
            for &ii in &order {
                if ii != oi && runs_are_paired_waist_shells(&runs[oi], &runs[ii], band_tol, parent_pos) {
                    inners.push(ii);
                }
            }
            if !inners.is_empty() {
                let mut lining = Vec::new();
                for ii in inners {
                    lining.extend(runs[ii].verts.iter().copied());
                }
                let outer = runs.swap_remove(oi);
                return (
                    RootArc {
                        vertices: outer.verts,
                        closed: false,
                        length: outer.length,
                    },
                    lining,
                );
            }
        }
    }

    if let Some(best) = runs.into_iter().max_by(|a, b| a.length.total_cmp(&b.length)) {
        return (
            RootArc {
                vertices: best.verts,
                closed: false,
                length: best.length,
            },
            Vec::new(),
        );
    }

    // Fallback: take vertices within proximal 10% band in loop order.
    let tight = 0.1_f64.mul_add(span, s_min);
    let verts: Vec<usize> = loop_verts
        .iter()
        .zip(proj.iter())
        .filter_map(|(&v, &s)| (s <= tight).then_some(v))
        .collect();
    let length = arc_length(&topo.pts, &verts, false);
    (
        RootArc {
            vertices: verts,
            closed: false,
            length,
        },
        Vec::new(),
    )
}

fn loop_outward_score(topo: &MeshTopology, verts: &[usize], parent_pos: DVec3) -> f64 {
    if verts.is_empty() {
        return 0.0;
    }
    let inv_n = 1.0 / usize_to_f64(verts.len());
    let center = verts.iter().map(|&v| topo.pts[v]).sum::<DVec3>() * inv_n;
    let radial_dot = verts
        .iter()
        .map(|&v| {
            (topo.pts[v] - center)
                .try_normalize()
                .map_or(0.0, |d| topo.normals[v].dot(d))
        })
        .sum::<f64>()
        * inv_n;
    if radial_dot.abs() > 0.15 {
        return radial_dot;
    }
    verts
        .iter()
        .map(|&v| {
            (topo.pts[v] - parent_pos)
                .try_normalize()
                .map_or(0.0, |d| topo.normals[v].dot(d))
        })
        .sum::<f64>()
        * inv_n
}

fn component_extent(topo: &MeshTopology, comp: &[usize]) -> f64 {
    let mut lo = DVec3::splat(f64::INFINITY);
    let mut hi = DVec3::splat(f64::NEG_INFINITY);
    for &v in comp {
        lo = lo.min(topo.pts[v]);
        hi = hi.max(topo.pts[v]);
    }
    (hi - lo).length().max(1e-4)
}

fn loops_are_paired_waist_shells(
    out_center: DVec3,
    out_len: f64,
    out_score: f64,
    in_center: DVec3,
    in_len: f64,
    in_score: f64,
    band_tol: f64,
) -> bool {
    if out_score <= 0.15 || in_score >= -0.15 {
        return false;
    }
    if out_center.distance(in_center) > band_tol {
        return false;
    }
    let max_len = out_len.max(in_len);
    let min_len = out_len.min(in_len);
    max_len <= EPS || (min_len / max_len) >= 0.7
}

struct ResolvedRoots {
    arcs: Vec<RootArc>,
    lining_root_vertices: Vec<usize>,
    excluded_vertices: Vec<bool>,
    slit_count: usize,
}

#[allow(clippy::too_many_lines)]
fn resolve_root_arcs(
    topo: &MeshTopology,
    parent_pos: DVec3,
    explicit_roots: Option<&[usize]>,
) -> Result<ResolvedRoots, Error> {
    let mut arcs = Vec::new();
    let mut lining_root_vertices = Vec::new();
    let mut excluded_vertices = vec![false; topo.pts.len()];
    let mut slit_count = 0_usize;

    if let Some(rv) = explicit_roots {
        if rv.is_empty() {
            return Err(Error("root_loop must select at least one vertex".into()));
        }
        let root_set: BTreeSet<usize> = rv.iter().copied().collect();
        for &v in &root_set {
            if v >= topo.pts.len() {
                return Err(Error(format!(
                    "root_loop vertex {v} out of range for {} vertices",
                    topo.pts.len()
                )));
            }
        }
        for comp in &topo.components {
            let sub: BTreeSet<usize> = comp.iter().copied().filter(|v| root_set.contains(v)).collect();
            if sub.is_empty() {
                continue;
            }
            arcs.extend(extract_arcs_from_vertex_set(topo, &sub));

            // If an explicit root loop lies in the interior of a component (e.g. the frontier loop of a
            // waist face region), exclude any proximal pinned sub-component on the parent-facing side of the
            // loop so centerline stations do not average back upward into the pinned band.
            let root_center = sub.iter().map(|&v| topo.pts[v]).sum::<DVec3>() / usize_to_f64(sub.len());
            let dp_root = sub.iter().map(|&v| topo.pts[v].distance(parent_pos)).sum::<f64>() / usize_to_f64(sub.len());
            let mut seen = BTreeSet::new();
            let mut sub_comps: Vec<(Vec<usize>, DVec3, f64)> = Vec::new();
            for &start in comp {
                if sub.contains(&start) || !seen.insert(start) {
                    continue;
                }
                let mut part = Vec::new();
                let mut queue = VecDeque::new();
                queue.push_back(start);
                while let Some(u) = queue.pop_front() {
                    part.push(u);
                    for &(nb, _) in &topo.adj[u] {
                        if !sub.contains(&nb) && seen.insert(nb) {
                            queue.push_back(nb);
                        }
                    }
                }
                let inv_p = 1.0 / usize_to_f64(part.len());
                let c = part.iter().map(|&v| topo.pts[v]).sum::<DVec3>() * inv_p;
                let dp = part.iter().map(|&v| topo.pts[v].distance(parent_pos)).sum::<f64>() * inv_p;
                sub_comps.push((part, c, dp));
            }
            if sub_comps.len() >= 2 {
                let mut drape_vec = DVec3::ZERO;
                let mut drape_count = 0_usize;
                for (_, c, dp) in &sub_comps {
                    if *dp > dp_root + 1e-4 {
                        drape_vec += *c - root_center;
                        drape_count += 1;
                    }
                }
                if drape_count > 0
                    && let Some(drape_dir) = drape_vec.try_normalize()
                {
                    for (part, c, dp) in &sub_comps {
                        if *dp + 1e-4 < dp_root && (*c - root_center).dot(drape_dir) < 0.0 {
                            for &v in part {
                                excluded_vertices[v] = true;
                            }
                        }
                    }
                }
            }
        }
        if arcs.is_empty() {
            return Err(Error("root_loop vertices do not belong to any polygon face".into()));
        }
    } else {
        struct CompArcCandidate {
            arc: RootArc,
            center: DVec3,
            outward: f64,
            extent: f64,
        }
        let mut candidates: Vec<CompArcCandidate> = Vec::new();

        for comp in &topo.components {
            let comp_set: BTreeSet<usize> = comp.iter().copied().collect();
            let loops = trace_boundary_loops(&comp_set, &topo.boundary_edges);
            if loops.is_empty() {
                return Err(Error(
                    "sheet mesh has no open boundary loop; pass root_loop explicitly".into(),
                ));
            }
            let extent = component_extent(topo, comp);
            if loops.len() == 1 {
                let (arc, lining) = proximal_arc_from_single_loop(topo, comp, &loops[0], parent_pos, extent);
                lining_root_vertices.extend(lining);
                if !arc.closed {
                    slit_count += 1;
                }
                let center =
                    arc.vertices.iter().map(|&v| topo.pts[v]).sum::<DVec3>() / usize_to_f64(arc.vertices.len().max(1));
                let outward = loop_outward_score(topo, &arc.vertices, parent_pos);
                candidates.push(CompArcCandidate {
                    arc,
                    center,
                    outward,
                    extent,
                });
            } else {
                struct LoopInfo {
                    verts: Vec<usize>,
                    mean_dist: f64,
                    mean_y: f64,
                    center: DVec3,
                    length: f64,
                    outward: f64,
                }
                let mut infos: Vec<LoopInfo> = loops
                    .into_iter()
                    .map(|verts| {
                        let inv_l = 1.0 / usize_to_f64(verts.len());
                        let mean_dist = verts.iter().map(|&v| topo.pts[v].distance(parent_pos)).sum::<f64>() * inv_l;
                        let mean_y = verts.iter().map(|&v| topo.pts[v].y).sum::<f64>() * inv_l;
                        let center = verts.iter().map(|&v| topo.pts[v]).sum::<DVec3>() * inv_l;
                        let length = arc_length(&topo.pts, &verts, true);
                        let outward = loop_outward_score(topo, &verts, parent_pos);
                        LoopInfo {
                            verts,
                            mean_dist,
                            mean_y,
                            center,
                            length,
                            outward,
                        }
                    })
                    .collect();
                infos.sort_by(|a, b| {
                    a.mean_dist
                        .total_cmp(&b.mean_dist)
                        .then_with(|| b.mean_y.total_cmp(&a.mean_y))
                });

                let band_tol = (0.04_f64).max(0.10 * extent);
                let best_dist = infos[0].mean_dist;
                let proximal_end = infos
                    .iter()
                    .position(|info| info.mean_dist > best_dist + band_tol)
                    .unwrap_or(infos.len());

                // Detect a paired outer + inner waist band on a hem-connected thickened skirt.
                let mut chosen_outer: Option<usize> = None;
                let mut paired_inner: Vec<usize> = Vec::new();
                for oi in 0..proximal_end {
                    if infos[oi].outward <= 0.15 {
                        continue;
                    }
                    let mut inners = Vec::new();
                    for ii in 0..proximal_end {
                        if ii != oi
                            && loops_are_paired_waist_shells(
                                infos[oi].center,
                                infos[oi].length,
                                infos[oi].outward,
                                infos[ii].center,
                                infos[ii].length,
                                infos[ii].outward,
                                band_tol,
                            )
                        {
                            inners.push(ii);
                        }
                    }
                    if !inners.is_empty() {
                        chosen_outer = Some(oi);
                        paired_inner = inners;
                        break;
                    }
                }

                let pick = chosen_outer.unwrap_or(0);
                for ii in paired_inner {
                    lining_root_vertices.extend(infos[ii].verts.iter().copied());
                }
                let chosen = infos.swap_remove(pick);
                candidates.push(CompArcCandidate {
                    arc: RootArc {
                        vertices: chosen.verts,
                        closed: true,
                        length: chosen.length,
                    },
                    center: chosen.center,
                    outward: chosen.outward,
                    extent,
                });
            }
        }

        // For disconnected two-shell thickened skirts, ignore inward-facing lining shells whenever
        // a paired outward-facing outer shell exists at the same proximal waist band.
        for (i, cand) in candidates.iter().enumerate() {
            let is_paired_lining = cand.outward < -0.15
                && candidates.iter().enumerate().any(|(j, other)| {
                    if i == j {
                        return false;
                    }
                    let band_tol = (0.05_f64).max(0.15 * cand.extent.max(other.extent));
                    loops_are_paired_waist_shells(
                        other.center,
                        other.arc.length,
                        other.outward,
                        cand.center,
                        cand.arc.length,
                        cand.outward,
                        band_tol,
                    )
                });
            if !is_paired_lining {
                arcs.push(cand.arc.clone());
            }
        }
    }

    // Detect partial slits: non-root boundary vertices whose tangent runs along the drape direction.
    if slit_count == 0 {
        let mut all_roots: BTreeSet<usize> = arcs.iter().flat_map(|a| a.vertices.iter().copied()).collect();
        all_roots.extend(lining_root_vertices.iter().copied());
        let non_root_boundary: usize = topo
            .boundary_edges
            .iter()
            .filter(|&&(u, v)| !all_roots.contains(&u) && !all_roots.contains(&v))
            .filter(|&&(u, v)| {
                let d = (topo.pts[v] - topo.pts[u]).try_normalize().unwrap_or(DVec3::X);
                d.y.abs() > 0.5
            })
            .count();
        if non_root_boundary >= 2 {
            slit_count = 1;
        }
    }
    Ok(ResolvedRoots {
        arcs,
        lining_root_vertices,
        excluded_vertices,
        slit_count,
    })
}

#[derive(Clone, Debug)]
struct ChainSeed {
    edge: (usize, usize),
    pos: DVec3,
    side: Option<&'static str>,
    pair_index: Option<usize>,
    order_key: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PolyAnchor {
    Vertex(usize),
    Edge(usize, usize),
}

impl PolyAnchor {
    const fn as_edge(self) -> (usize, usize) {
        match self {
            Self::Vertex(v) => (v, v),
            Self::Edge(u, v) => (u, v),
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct PolyPoint {
    pos: DVec3,
    anchor: PolyAnchor,
}

type SplitLoop = (Vec<PolyPoint>, Vec<PolyPoint>, PolyPoint);

const fn segment_edge(a: PolyAnchor, b: PolyAnchor) -> (usize, usize) {
    match (a, b) {
        (PolyAnchor::Vertex(u), PolyAnchor::Vertex(v)) | (PolyAnchor::Edge(u, v), _) | (_, PolyAnchor::Edge(u, v)) => {
            (u, v)
        }
    }
}

fn sample_polyline_at(poly: &[PolyPoint], frac: f64) -> (DVec3, (usize, usize)) {
    debug_assert!(!poly.is_empty());
    if poly.len() == 1 {
        return (poly[0].pos, poly[0].anchor.as_edge());
    }
    let mut cum = Vec::with_capacity(poly.len());
    cum.push(0.0_f64);
    for w in poly.windows(2) {
        cum.push(*cum.last().expect("non-empty") + w[0].pos.distance(w[1].pos));
    }
    let total = *cum.last().expect("non-empty");
    if total <= EPS {
        return (poly[0].pos, poly[0].anchor.as_edge());
    }
    let target = frac.clamp(0.0, 1.0) * total;
    let mut seg = 0_usize;
    while seg + 2 < poly.len() && cum[seg + 1] < target {
        seg += 1;
    }
    let s0 = cum[seg];
    let s1 = cum[seg + 1];
    let t = if s1 - s0 > EPS {
        ((target - s0) / (s1 - s0)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    if t <= 1e-7
        && let PolyAnchor::Vertex(u) = poly[seg].anchor
    {
        return (poly[seg].pos, (u, u));
    }
    if t >= 1.0 - 1e-7
        && let PolyAnchor::Vertex(v) = poly[seg + 1].anchor
    {
        return (poly[seg + 1].pos, (v, v));
    }
    let pos = poly[seg].pos.lerp(poly[seg + 1].pos, t);
    let edge = segment_edge(poly[seg].anchor, poly[seg + 1].anchor);
    (pos, edge)
}

#[allow(clippy::too_many_lines)]
fn split_closed_loop_by_symmetry(
    topo: &MeshTopology,
    arc: &RootArc,
    ax: usize,
    sec: usize,
    all_roots: &BTreeSet<usize>,
) -> Option<SplitLoop> {
    let count = arc.vertices.len();
    if count < 3 {
        return None;
    }
    // Collect crossings of p[ax] == 0.0 along the loop with exact (edge_idx, t, PolyPoint).
    let mut crossings: Vec<(usize, f64, PolyPoint)> = Vec::new();
    for idx in 0..count {
        let u_idx = arc.vertices[idx];
        let v_idx = arc.vertices[(idx + 1) % count];
        let xu = topo.pts[u_idx][ax];
        let xv = topo.pts[v_idx][ax];
        if xu.abs() <= 1e-7 {
            crossings.push((
                idx,
                0.0,
                PolyPoint {
                    pos: topo.pts[u_idx],
                    anchor: PolyAnchor::Vertex(u_idx),
                },
            ));
        } else if (xu > 0.0 && xv < 0.0) || (xu < 0.0 && xv > 0.0) {
            let frac = xu / (xu - xv);
            let pos = topo.pts[u_idx].lerp(topo.pts[v_idx], frac);
            crossings.push((
                idx,
                frac,
                PolyPoint {
                    pos,
                    anchor: PolyAnchor::Edge(u_idx, v_idx),
                },
            ));
        }
    }
    // Deduplicate crossings that are nearly coincident.
    let mut unique: Vec<(usize, f64, PolyPoint)> = Vec::new();
    for crossing in crossings {
        if !unique.iter().any(|u_c| u_c.2.pos.distance(crossing.2.pos) < 1e-5) {
            unique.push(crossing);
        }
    }
    if unique.len() < 2 {
        return None;
    }
    // Pick the two crossings with highest and lowest coordinate along secondary axis (front vs back).
    let front_idx = unique
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.2.pos[sec].total_cmp(&b.1.2.pos[sec]))?
        .0;
    let back_idx = unique
        .iter()
        .enumerate()
        .filter(|&(i, _)| i != front_idx)
        .min_by(|a, b| a.1.2.pos[sec].total_cmp(&b.1.2.pos[sec]))?
        .0;
    let mut c_start = unique[front_idx];
    let mut c_end = unique[back_idx];

    // If a slit sits near back and not near front, start at back so the center chain (when odd) avoids the slit.
    let slit_score = |c_pos: DVec3| -> usize {
        topo.boundary_edges
            .iter()
            .filter(|&&(u_idx, v_idx)| !all_roots.contains(&u_idx) && !all_roots.contains(&v_idx))
            .filter(|&&(u_idx, v_idx)| {
                let mid = 0.5 * (topo.pts[u_idx] + topo.pts[v_idx]);
                let dx = mid[ax] - c_pos[ax];
                let dz = mid[sec] - c_pos[sec];
                dx.hypot(dz) < 0.08
            })
            .count()
    };
    if slit_score(c_end.2.pos) > slit_score(c_start.2.pos) {
        std::mem::swap(&mut c_start, &mut c_end);
    }

    // Trace the two halves from c_start to c_end along the loop in forward and backward directions.
    let trace_half = |forward: bool| -> Vec<PolyPoint> {
        let mut pts = vec![c_start.2];
        if forward {
            if c_start.0 == c_end.0 && c_end.1 > c_start.1 {
                pts.push(c_end.2);
                return pts;
            }
            let mut curr_edge = c_start.0;
            for _ in 0..=count {
                let next_edge = (curr_edge + 1) % count;
                if next_edge == c_end.0 && c_end.1 == 0.0 {
                    pts.push(c_end.2);
                    break;
                }
                let next_v = arc.vertices[next_edge];
                pts.push(PolyPoint {
                    pos: topo.pts[next_v],
                    anchor: PolyAnchor::Vertex(next_v),
                });
                if next_edge == c_end.0 {
                    pts.push(c_end.2);
                    break;
                }
                curr_edge = next_edge;
            }
        } else {
            if c_start.0 == c_end.0 && c_end.1 < c_start.1 {
                pts.push(c_end.2);
                return pts;
            }
            if c_start.1 > 0.0 {
                let start_v = arc.vertices[c_start.0];
                pts.push(PolyPoint {
                    pos: topo.pts[start_v],
                    anchor: PolyAnchor::Vertex(start_v),
                });
            }
            let mut curr_edge = (c_start.0 + count - 1) % count;
            for _ in 0..=count {
                if curr_edge == c_end.0 {
                    pts.push(c_end.2);
                    break;
                }
                let prev_v = arc.vertices[curr_edge];
                pts.push(PolyPoint {
                    pos: topo.pts[prev_v],
                    anchor: PolyAnchor::Vertex(prev_v),
                });
                curr_edge = (curr_edge + count - 1) % count;
            }
        }
        pts
    };

    let half_a = trace_half(true);
    let half_b = trace_half(false);
    let mean_ax = |h: &[PolyPoint]| h.iter().map(|pt| pt.pos[ax]).sum::<f64>() / usize_to_f64(h.len());
    if mean_ax(&half_a) >= mean_ax(&half_b) {
        Some((half_a, half_b, c_end.2))
    } else {
        Some((half_b, half_a, c_end.2))
    }
}

fn allocate_counts(weights: &[f64], total: usize) -> Vec<usize> {
    let n = weights.len();
    if n == 0 || total == 0 {
        return vec![0; n];
    }
    let w_sum: f64 = weights.iter().sum();
    let norm_w: Vec<f64> = if w_sum > EPS {
        weights.iter().map(|&w| w / w_sum).collect()
    } else {
        vec![1.0 / usize_to_f64(n); n]
    };
    let mut alloc = vec![0_usize; n];
    if total >= n {
        alloc.fill(1);
        let rem = total - n;
        let mut fracs = Vec::with_capacity(n);
        let mut assigned = 0_usize;
        for (i, &w) in norm_w.iter().enumerate() {
            let exact = usize_to_f64(rem) * w;
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let whole = exact.floor() as usize;
            alloc[i] += whole;
            assigned += whole;
            fracs.push((i, exact - usize_to_f64(whole)));
        }
        let mut left = rem - assigned;
        fracs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        for &(i, _) in &fracs {
            if left == 0 {
                break;
            }
            alloc[i] += 1;
            left -= 1;
        }
    } else {
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| norm_w[b].total_cmp(&norm_w[a]).then_with(|| a.cmp(&b)));
        for &i in order.iter().take(total) {
            alloc[i] = 1;
        }
    }
    alloc
}

fn seed_arc_poly(topo: &MeshTopology, arc: &RootArc) -> Vec<PolyPoint> {
    let n = arc.vertices.len();
    let mut poly = Vec::with_capacity(n + usize::from(arc.closed));
    for &u in &arc.vertices {
        poly.push(PolyPoint {
            pos: topo.pts[u],
            anchor: PolyAnchor::Vertex(u),
        });
    }
    if arc.closed && n > 0 {
        let u = arc.vertices[0];
        poly.push(PolyPoint {
            pos: topo.pts[u],
            anchor: PolyAnchor::Vertex(u),
        });
    }
    poly
}

#[allow(clippy::too_many_lines)]
fn place_seeds(topo: &MeshTopology, arcs: &[RootArc], total_chains: usize, mirror: bool, ax: usize) -> Vec<ChainSeed> {
    let sec = secondary_axis(ax);
    let all_roots: BTreeSet<usize> = arcs.iter().flat_map(|a| a.vertices.iter().copied()).collect();
    let weights: Vec<f64> = arcs.iter().map(|a| a.length.max(1e-4)).collect();
    let alloc = allocate_counts(&weights, total_chains);

    let mut seeds = Vec::with_capacity(total_chains);
    let mut next_pair = 0_usize;

    for (arc, &k) in arcs.iter().zip(alloc.iter()) {
        if k == 0 {
            continue;
        }
        let min_ax = arc
            .vertices
            .iter()
            .map(|&v| topo.pts[v][ax])
            .fold(f64::INFINITY, f64::min);
        let max_ax = arc
            .vertices
            .iter()
            .map(|&v| topo.pts[v][ax])
            .fold(f64::NEG_INFINITY, f64::max);
        let spans_sym = mirror && min_ax < -MIDDLE_M && max_ax > MIDDLE_M;

        if spans_sym
            && arc.closed
            && let Some((half_l, half_r, center_pt)) = split_closed_loop_by_symmetry(topo, arc, ax, sec, &all_roots)
        {
            let pairs = k / 2;
            let denom = 0.5 * usize_to_f64(k);
            for i in 0..pairs {
                let frac = (usize_to_f64(i) + 0.5) / denom;
                let (pl, el) = sample_polyline_at(&half_l, frac);
                let (pr, er) = sample_polyline_at(&half_r, frac);
                let pid = next_pair;
                next_pair += 1;
                seeds.push(ChainSeed {
                    edge: el,
                    pos: pl,
                    side: Some("L"),
                    pair_index: Some(pid),
                    order_key: frac,
                });
                seeds.push(ChainSeed {
                    edge: er,
                    pos: pr,
                    side: Some("R"),
                    pair_index: Some(pid),
                    order_key: frac,
                });
            }
            if k % 2 == 1 {
                seeds.push(ChainSeed {
                    edge: center_pt.anchor.as_edge(),
                    pos: center_pt.pos,
                    side: Some("C"),
                    pair_index: None,
                    order_key: 1.0,
                });
            }
            continue;
        }

        if spans_sym && !arc.closed {
            let mut poly = seed_arc_poly(topo, arc);
            // Orient from L (+ax) to R (-ax).
            if poly[0].pos[ax] < poly[poly.len() - 1].pos[ax] {
                poly.reverse();
            }
            let pairs = k / 2;
            for i in 0..pairs {
                let frac_l = (usize_to_f64(i) + 0.5) / usize_to_f64(k);
                let frac_r = 1.0 - frac_l;
                let (pl, el) = sample_polyline_at(&poly, frac_l);
                let (pr, er) = sample_polyline_at(&poly, frac_r);
                let pid = next_pair;
                next_pair += 1;
                seeds.push(ChainSeed {
                    edge: el,
                    pos: pl,
                    side: Some("L"),
                    pair_index: Some(pid),
                    order_key: frac_l,
                });
                seeds.push(ChainSeed {
                    edge: er,
                    pos: pr,
                    side: Some("R"),
                    pair_index: Some(pid),
                    order_key: frac_l,
                });
            }
            if k % 2 == 1 {
                let (pc, ec) = sample_polyline_at(&poly, 0.5);
                seeds.push(ChainSeed {
                    edge: ec,
                    pos: pc,
                    side: Some("C"),
                    pair_index: None,
                    order_key: 0.5,
                });
            }
            continue;
        }

        // Single-sided or unmirrored arc: order front (+sec) to back (-sec).
        let mut poly = seed_arc_poly(topo, arc);
        if !arc.closed && poly[0].pos[sec] < poly[poly.len() - 1].pos[sec] {
            poly.reverse();
        }
        let mean_ax = arc.vertices.iter().map(|&v| topo.pts[v][ax]).sum::<f64>() / usize_to_f64(arc.vertices.len());
        let side = if mirror {
            if mean_ax > MIDDLE_M {
                Some("L")
            } else if mean_ax < -MIDDLE_M {
                Some("R")
            } else {
                Some("C")
            }
        } else {
            None
        };
        for i in 0..k {
            let frac = if arc.closed {
                usize_to_f64(i) / usize_to_f64(k)
            } else {
                (usize_to_f64(i) + 0.5) / usize_to_f64(k)
            };
            let (p, e) = sample_polyline_at(&poly, frac);
            seeds.push(ChainSeed {
                edge: e,
                pos: p,
                side,
                pair_index: None,
                order_key: frac,
            });
        }
    }

    // If mirror=true produced unpaired single-sided L and R arcs (e.g. separate L/R coat-tail panels),
    // pair them by mirrored seed proximity.
    if mirror {
        let unpaired_l: Vec<usize> = seeds
            .iter()
            .enumerate()
            .filter_map(|(i, s)| (s.side == Some("L") && s.pair_index.is_none()).then_some(i))
            .collect();
        let mut free_r: Vec<usize> = seeds
            .iter()
            .enumerate()
            .filter_map(|(i, s)| (s.side == Some("R") && s.pair_index.is_none()).then_some(i))
            .collect();
        for li in unpaired_l {
            let mpos = mirror_vec(seeds[li].pos, ax);
            if let Some((slot, &ri)) = free_r.iter().enumerate().min_by(|a, b| {
                mpos.distance(seeds[*a.1].pos)
                    .total_cmp(&mpos.distance(seeds[*b.1].pos))
            }) && mpos.distance(seeds[ri].pos) < 0.05
            {
                let pid = next_pair;
                next_pair += 1;
                seeds[li].pair_index = Some(pid);
                seeds[ri].pair_index = Some(pid);
                free_r.swap_remove(slot);
            }
        }
    }
    seeds
}

fn dijkstra_from_vertices(
    topo: &MeshTopology,
    sources: &[usize],
    excluded: &[bool],
    block_antiparallel: bool,
) -> Vec<f64> {
    let n = topo.pts.len();
    let mut dist = vec![f64::INFINITY; n];
    let mut heap = BinaryHeap::new();
    for &v in sources {
        if !excluded[v] && dist[v] > 0.0 {
            dist[v] = 0.0;
            heap.push(DijkEntry {
                dist: 0.0,
                seed: 0,
                key: topo.keys[v],
                vertex: v,
            });
        }
    }
    while let Some(top) = heap.pop() {
        if top.dist > dist[top.vertex] + EPS {
            continue;
        }
        for &(nb, w) in &topo.adj[top.vertex] {
            if excluded[nb] {
                continue;
            }
            if block_antiparallel && topo.normals[top.vertex].dot(topo.normals[nb]) < -0.5 {
                continue;
            }
            let cand = top.dist + w;
            if cand + EPS < dist[nb] {
                dist[nb] = cand;
                heap.push(DijkEntry {
                    dist: cand,
                    seed: 0,
                    key: topo.keys[nb],
                    vertex: nb,
                });
            }
        }
    }
    dist
}

fn multi_source_dijkstra_from_roots(topo: &MeshTopology, roots: &ResolvedRoots) -> (Vec<f64>, Vec<bool>) {
    let outer_sources: Vec<usize> = roots.arcs.iter().flat_map(|a| a.vertices.iter().copied()).collect();
    if roots.lining_root_vertices.is_empty() {
        let d_outer = dijkstra_from_vertices(topo, &outer_sources, &roots.excluded_vertices, false);
        let allowed = roots.excluded_vertices.iter().map(|&ex| !ex).collect();
        return (d_outer, allowed);
    }

    // When a paired inner lining is detected, first propagate without crossing anti-parallel hem/rim
    // transitions so rim diagonals on flared skirts cannot leak across shells, then fall back to
    // unblocked distances for any vertex unreachable by either shell (e.g. a sharp 180-deg fold).
    let mut d_outer = dijkstra_from_vertices(topo, &outer_sources, &roots.excluded_vertices, true);
    let d_inner = dijkstra_from_vertices(topo, &roots.lining_root_vertices, &roots.excluded_vertices, true);
    let mut allowed: Vec<bool> = roots.excluded_vertices.iter().map(|&ex| !ex).collect();
    let mut need_fallback = false;
    for v in 0..topo.pts.len() {
        if !allowed[v] {
            continue;
        }
        if !d_outer[v].is_finite() && !d_inner[v].is_finite() {
            need_fallback = true;
        } else if d_inner[v] + EPS < d_outer[v] {
            allowed[v] = false;
            d_outer[v] = f64::INFINITY;
        }
    }
    if need_fallback {
        let d_outer_full = dijkstra_from_vertices(topo, &outer_sources, &roots.excluded_vertices, false);
        let d_inner_full = dijkstra_from_vertices(topo, &roots.lining_root_vertices, &roots.excluded_vertices, false);
        for v in 0..topo.pts.len() {
            if !allowed[v] || d_outer[v].is_finite() {
                continue;
            }
            if d_inner_full[v] + EPS < d_outer_full[v] {
                allowed[v] = false;
            } else {
                d_outer[v] = d_outer_full[v];
            }
        }
    }
    (d_outer, allowed)
}

/// Surface geodesic distance from each seed to every allowed vertex in its component, plus exact
/// tie-shared Voronoi membership weights `(seed_idx, weight)` so equidistant boundary/seam vertices
/// split symmetrically. Seeds starved by coarse root-arc discretization smoothly inherit weighted
/// membership from their enclosing edge's local strip.
#[allow(clippy::too_many_lines)]
fn surface_voronoi_memberships(
    topo: &MeshTopology,
    seeds: &[ChainSeed],
    d_root: &[f64],
    allowed: &[bool],
) -> Vec<Vec<(usize, f64)>> {
    const TIE_TOL_M: f64 = 1e-5;
    let n = topo.pts.len();
    let n_seeds = seeds.len();
    let mut seed_dists: Vec<Vec<f64>> = vec![vec![f64::INFINITY; n]; n_seeds];
    let mut heap = BinaryHeap::new();

    for (si, seed) in seeds.iter().enumerate() {
        heap.clear();
        let dist = &mut seed_dists[si];
        for v in <[usize; 2]>::from(seed.edge) {
            if !allowed[v] {
                continue;
            }
            let d = topo.pts[v].distance(seed.pos);
            if d + EPS < dist[v] {
                dist[v] = d;
                heap.push(DijkEntry {
                    dist: d,
                    seed: si,
                    key: topo.keys[v],
                    vertex: v,
                });
            }
        }
        while let Some(top) = heap.pop() {
            if top.dist > dist[top.vertex] + EPS {
                continue;
            }
            for &(nb, w) in &topo.adj[top.vertex] {
                if !allowed[nb] {
                    continue;
                }
                let cand = top.dist + w;
                if cand + EPS < dist[nb] {
                    dist[nb] = cand;
                    heap.push(DijkEntry {
                        dist: cand,
                        seed: si,
                        key: topo.keys[nb],
                        vertex: nb,
                    });
                }
            }
        }
    }

    let mut per_seed: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n_seeds];
    let mut best_dist = vec![f64::INFINITY; n];
    let mut tied = Vec::new();
    for v in 0..n {
        if !allowed[v] {
            continue;
        }
        let mut best = f64::INFINITY;
        for dist in &seed_dists {
            if dist[v] < best {
                best = dist[v];
            }
        }
        if !best.is_finite() {
            continue;
        }
        best_dist[v] = best;
        tied.clear();
        for (si, dist) in seed_dists.iter().enumerate() {
            if dist[v] <= best + TIE_TOL_M {
                tied.push(si);
            }
        }
        let share = 1.0 / usize_to_f64(tied.len());
        for &si in &tied {
            per_seed[si].push((v, share));
        }
    }

    // Guard against seed starvation when `chains` exceeds the root arc vertex/edge resolution:
    // if a seed owns no vertices with positive drape length, smoothly weight reachable vertices
    // in its component by excess geodesic distance over the local Voronoi envelope.
    for (si, seed) in seeds.iter().enumerate() {
        let d_max = per_seed[si]
            .iter()
            .filter_map(|&(v, _)| d_root[v].is_finite().then_some(d_root[v]))
            .fold(0.0_f64, f64::max);
        if d_max > 1e-6 {
            continue;
        }
        let edge_len = topo.pts[seed.edge.0].distance(topo.pts[seed.edge.1]);
        let sigma = edge_len.max(0.02);
        let inv_s2 = 1.0 / (sigma * sigma);
        let mut fallback = Vec::new();
        for v in 0..n {
            if !allowed[v] || !d_root[v].is_finite() || !seed_dists[si][v].is_finite() || !best_dist[v].is_finite() {
                continue;
            }
            let excess = (seed_dists[si][v] - best_dist[v]).max(0.0);
            if excess <= 2.5 * sigma {
                let w = (-(excess * excess) * inv_s2).exp();
                if w > 1e-4 {
                    fallback.push((v, w));
                }
            }
        }
        if !fallback.is_empty() {
            per_seed[si] = fallback;
        }
    }
    per_seed
}

#[allow(clippy::too_many_lines)]
fn extract_strip_centerline(
    topo: &MeshTopology,
    seed: &ChainSeed,
    members: &[(usize, f64)],
    d_root: &[f64],
    bones_per_chain: usize,
    start: f64,
) -> Result<(Vec<DVec3>, Vec<DVec3>, usize), Error> {
    let owned: Vec<(usize, f64)> = members
        .iter()
        .copied()
        .filter(|&(v, _)| d_root[v].is_finite())
        .collect();
    if owned.is_empty() {
        return Err(Error("sheet chain seed owns no reachable surface vertices".into()));
    }
    let d_max = owned.iter().map(|&(v, _)| d_root[v]).fold(0.0_f64, f64::max);
    if d_max <= 1e-6 {
        return Err(Error("sheet mesh has zero drape length from root loop".into()));
    }

    let mut weight_of = vec![0.0_f64; topo.pts.len()];
    for &(v, w) in &owned {
        weight_of[v] = w;
    }

    // Strip edges where both endpoints belong to this strip (primary) or at least one (fallback).
    let mut inner_edges = Vec::new();
    let mut touch_edges = Vec::new();
    for &(u, v) in &topo.poly_edges {
        let wu = weight_of[u];
        let wv = weight_of[v];
        if wu > 0.0 && wv > 0.0 {
            inner_edges.push((u, v, f64::midpoint(wu, wv)));
        } else if wu > 0.0 || wv > 0.0 {
            touch_edges.push((u, v, wu.max(wv)));
        }
    }

    let n_stations = bones_per_chain + 1;
    let mut stations = Vec::with_capacity(n_stations);
    let mut out_normals = Vec::with_capacity(n_stations);
    let step_d = d_max * (1.0 - start) / usize_to_f64(bones_per_chain);

    for j in 0..n_stations {
        let frac = (1.0 - start).mul_add(usize_to_f64(j) / usize_to_f64(bones_per_chain), start);
        let d_target = d_max * frac;

        if j == 0 && start <= EPS {
            stations.push(seed.pos);
            let n_seed = if seed.edge.0 == seed.edge.1 {
                topo.normals[seed.edge.0]
            } else {
                let d0 = seed.pos.distance(topo.pts[seed.edge.0]);
                let d1 = seed.pos.distance(topo.pts[seed.edge.1]);
                let t = if d0 + d1 > EPS { d0 / (d0 + d1) } else { 0.5 };
                topo.normals[seed.edge.0]
                    .lerp(topo.normals[seed.edge.1], t)
                    .try_normalize()
                    .unwrap_or(DVec3::ZERO)
            };
            out_normals.push(n_seed);
            continue;
        }

        if j == n_stations - 1 {
            let thresh = 0.98 * d_max;
            let mut sum_p = DVec3::ZERO;
            let mut sum_n = DVec3::ZERO;
            let mut w_sum = 0.0_f64;
            for &(v, w) in &owned {
                if d_root[v] >= thresh {
                    sum_p += topo.pts[v] * w;
                    sum_n += topo.normals[v] * w;
                    w_sum += w;
                }
            }
            if w_sum > 0.0 {
                stations.push(sum_p / w_sum);
                let n_out = if sum_n.length() > 1e-4 * w_sum {
                    sum_n.normalize()
                } else {
                    DVec3::ZERO
                };
                out_normals.push(n_out);
                continue;
            }
        }

        let sample_edges = |edges: &[(usize, usize, f64)]| -> Option<(DVec3, DVec3)> {
            let mut sum_p = DVec3::ZERO;
            let mut sum_n = DVec3::ZERO;
            let mut w_sum = 0.0_f64;
            for &(u, v, ew) in edges {
                let du = d_root[u];
                let dv = d_root[v];
                let lo = du.min(dv);
                let hi = du.max(dv);
                if d_target + EPS < lo || d_target > hi + EPS {
                    continue;
                }
                let t = if (dv - du).abs() > EPS {
                    ((d_target - du) / (dv - du)).clamp(0.0, 1.0)
                } else {
                    0.5
                };
                sum_p += topo.pts[u].lerp(topo.pts[v], t) * ew;
                sum_n += topo.normals[u].lerp(topo.normals[v], t) * ew;
                w_sum += ew;
            }
            (w_sum > 0.0).then(|| {
                let n_out = if sum_n.length() > 1e-4 * w_sum {
                    sum_n.normalize()
                } else {
                    DVec3::ZERO
                };
                (sum_p / w_sum, n_out)
            })
        };

        if let Some((p, n)) = sample_edges(&inner_edges).or_else(|| sample_edges(&touch_edges)) {
            stations.push(p);
            out_normals.push(n);
        } else {
            // Smooth Gaussian fallback along d_root for sparse meshes.
            let sigma = (0.5 * step_d).max(1e-4);
            let inv_2s2 = 0.5 / (sigma * sigma);
            let mut w_sum = 0.0_f64;
            let mut sum_p = DVec3::ZERO;
            let mut sum_n = DVec3::ZERO;
            for &(v, vw) in &owned {
                let dd = d_root[v] - d_target;
                let w = vw * (-(dd * dd) * inv_2s2).exp();
                w_sum += w;
                sum_p += topo.pts[v] * w;
                sum_n += topo.normals[v] * w;
            }
            stations.push(sum_p / w_sum.max(EPS));
            let n_out = if sum_n.length() > 1e-4 * w_sum {
                sum_n.normalize()
            } else {
                DVec3::ZERO
            };
            out_normals.push(n_out);
        }
    }

    Ok((stations, out_normals, owned.len()))
}

fn world_rot_of(mat: DMat4) -> DQuat {
    let m3 = DMat3::from_mat4(mat);
    let x = m3.x_axis.try_normalize().unwrap_or(DVec3::X);
    let y = (m3.y_axis - x * m3.y_axis.dot(x)).try_normalize().unwrap_or(DVec3::Y);
    let z = x.cross(y).try_normalize().unwrap_or(DVec3::Z);
    DQuat::from_mat3(&DMat3::from_cols(x, y, z)).normalize()
}

fn build_drape_frames(positions: &[DVec3], out_hints: &[DVec3], parent_pos: DVec3) -> Vec<DQuat> {
    let n = positions.len();
    let mut rots = Vec::with_capacity(n);
    for k in 0..n {
        if k + 1 == n {
            rots.push(*rots.last().unwrap_or(&DQuat::IDENTITY));
            continue;
        }
        let y_w = (positions[k + 1] - positions[k])
            .try_normalize()
            .unwrap_or(DVec3::NEG_Y);
        let hint = out_hints[k];
        let fallback_radial = DVec3::new(positions[k].x - parent_pos.x, 0.0, positions[k].z - parent_pos.z);
        let z_proj = (hint - y_w * hint.dot(y_w))
            .try_normalize()
            .or_else(|| (fallback_radial - y_w * fallback_radial.dot(y_w)).try_normalize())
            .unwrap_or_else(|| y_w.any_orthonormal_vector());
        let x_w = y_w.cross(z_proj).normalize();
        let z_w = x_w.cross(y_w).normalize();
        rots.push(DQuat::from_mat3(&DMat3::from_cols(x_w, y_w, z_w)).normalize());
    }
    rots
}

fn append_oriented_chains(
    skeleton: &Skeleton,
    parent_idx: usize,
    chains: &[(Vec<String>, Vec<DVec3>, Vec<DQuat>)],
) -> Result<Skeleton, Error> {
    let worlds = world_matrices(skeleton);
    let parent_world = matrix(&worlds[parent_idx]).as_dmat4();
    let det = DMat3::from_mat4(parent_world).determinant();
    if !det.is_finite() || det.abs() <= 1e-24 {
        return Err(Error(format!(
            "parent joint {:?} has a singular world transform",
            skeleton.names[parent_idx]
        )));
    }
    let parent_inv = parent_world.inverse();
    let parent_rot = world_rot_of(parent_world);

    let mut taken: BTreeSet<String> = skeleton.names.iter().cloned().collect();
    let mut names = skeleton.names.to_vec();
    let mut parents = skeleton.parents.to_vec();
    let mut translations = skeleton.translations.to_vec();
    let mut rotations = skeleton.rotations.to_vec();
    let mut scales = skeleton.scales.to_vec();
    let mut inverse_binds = skeleton.inverse_binds.to_vec();

    for (joint_names, positions, world_rots) in chains {
        let mut prev_idx = parent_idx;
        let mut prev_world = parent_world;
        let mut prev_inv = parent_inv;
        let mut prev_rot = parent_rot;

        for ((jname, &pos_w), &rot_w) in joint_names.iter().zip(positions.iter()).zip(world_rots.iter()) {
            let new_idx = names.len();
            u16::try_from(new_idx).map_err(|_| Error("joint indices must fit u16".into()))?;
            if !taken.insert(jname.clone()) {
                return Err(Error(format!("joint {jname} already exists; choose a unique prefix")));
            }
            let local_t = prev_inv.transform_point3(pos_w);
            let local_r = (prev_rot.conjugate() * rot_w).normalize();
            let curr_world = prev_world * DMat4::from_rotation_translation(local_r, local_t);
            let curr_inv = curr_world.inverse();

            names.push(jname.clone());
            parents.push(i32::try_from(prev_idx).expect("joint fits i32"));
            translations.push(local_t.as_vec3().to_array());
            rotations.push(local_r.as_quat().to_array());
            scales.push([1.0, 1.0, 1.0]);
            inverse_binds.push(curr_inv.as_mat4().transpose().to_cols_array_2d());

            prev_idx = new_idx;
            prev_world = curr_world;
            prev_inv = curr_inv;
            prev_rot = world_rot_of(curr_world);
        }
    }

    Ok(Skeleton {
        names: names.into(),
        parents: parents.into(),
        translations: translations.into(),
        rotations: rotations.into(),
        scales: scales.into(),
        inverse_binds: inverse_binds.into(),
        bind_reference: None,
    })
}

fn format_chain_name(prefix: &str, side: Option<&str>, index: Option<usize>) -> String {
    let side_part = side.map_or_default(|s| format!(".{s}"));
    let idx_part = index.map_or_default(|k| format!(".{}", k + 1));
    format!("{prefix}{side_part}{idx_part}")
}

/// Extract symmetry-paired radial/columnar spring-bone chains from a polygon garment sheet mesh.
#[allow(clippy::too_many_lines)]
pub fn sheet_chains(
    positions: &[[f32; 3]],
    corner_points: &[u32],
    face_sizes: &[u32],
    skeleton: &Skeleton,
    spec: &SheetChainSpec<'_>,
) -> Result<SheetChainsOutput, Error> {
    if spec.chains == 0 {
        return Err(Error("chains must be at least 1".into()));
    }
    if spec.bones_per_chain == 0 {
        return Err(Error("bones_per_chain must be at least 1".into()));
    }
    if spec.prefix.is_empty() {
        return Err(Error("prefix must be non-empty".into()));
    }
    if !spec.start.is_finite() || !(0.0..1.0).contains(&spec.start) {
        return Err(Error(format!(
            "start must be finite and in [0.0, 1.0); got {}",
            spec.start
        )));
    }
    let ax = axis_index(spec.symmetry_axis)?;
    let parent_idx = skeleton
        .index(spec.parent)
        .ok_or_else(|| Error(format!("unknown parent joint {:?}", spec.parent)))?;

    let worlds = world_matrices(skeleton);
    let pw = worlds[parent_idx];
    let parent_pos = DVec3::new(f64::from(pw[0][3]), f64::from(pw[1][3]), f64::from(pw[2][3]));

    let topo = build_topology(positions, corner_points, face_sizes)?;
    let resolved = resolve_root_arcs(&topo, parent_pos, spec.root_vertices)?;
    let root_vertex_count: usize = resolved
        .arcs
        .iter()
        .flat_map(|a| a.vertices.iter().copied())
        .collect::<BTreeSet<_>>()
        .len();

    let seeds = place_seeds(&topo, &resolved.arcs, spec.chains, spec.mirror, ax);
    if seeds.is_empty() {
        return Err(Error("failed to place any chain seeds on root loop".into()));
    }

    let (d_root, allowed) = multi_source_dijkstra_from_roots(&topo, &resolved);
    let memberships = surface_voronoi_memberships(&topo, &seeds, &d_root, &allowed);
    let slit_count = resolved.slit_count;

    let mut raw_stations: Vec<Vec<DVec3>> = Vec::with_capacity(seeds.len());
    let mut raw_normals: Vec<Vec<DVec3>> = Vec::with_capacity(seeds.len());
    let mut vert_counts: Vec<usize> = Vec::with_capacity(seeds.len());
    for (si, seed) in seeds.iter().enumerate() {
        let (st, nrm, vc) =
            extract_strip_centerline(&topo, seed, &memberships[si], &d_root, spec.bones_per_chain, spec.start)?;
        raw_stations.push(st);
        raw_normals.push(nrm);
        vert_counts.push(vc);
    }

    // Symmetrize matched L/R pairs and center chains when mirror=true.
    let mut symmetric = spec.mirror;
    if spec.mirror {
        let mut by_pair: BTreeMap<usize, (Option<usize>, Option<usize>)> = BTreeMap::new();
        for (i, seed) in seeds.iter().enumerate() {
            if let Some(pid) = seed.pair_index {
                let entry = by_pair.entry(pid).or_insert((None, None));
                if seed.side == Some("L") {
                    entry.0 = Some(i);
                } else if seed.side == Some("R") {
                    entry.1 = Some(i);
                }
            }
        }
        let mut any_pair = false;
        for (li_opt, ri_opt) in by_pair.values() {
            let (Some(li), Some(ri)) = (*li_opt, *ri_opt) else {
                symmetric = false;
                continue;
            };
            any_pair = true;
            let len: f64 = raw_stations[li].windows(2).map(|w| w[0].distance(w[1])).sum();
            let tol = (0.02_f64).max(0.05 * len);
            let max_diff = raw_stations[li]
                .iter()
                .zip(raw_stations[ri].iter())
                .map(|(&pl, &pr)| pl.distance(mirror_vec(pr, ax)))
                .fold(0.0_f64, f64::max);
            if max_diff <= tol {
                for k in 0..raw_stations[li].len() {
                    let avg_p = 0.5 * (raw_stations[li][k] + mirror_vec(raw_stations[ri][k], ax));
                    raw_stations[li][k] = avg_p;
                    raw_stations[ri][k] = mirror_vec(avg_p, ax);
                    let avg_n = (raw_normals[li][k] + mirror_vec(raw_normals[ri][k], ax))
                        .try_normalize()
                        .unwrap_or(raw_normals[li][k]);
                    raw_normals[li][k] = avg_n;
                    raw_normals[ri][k] = mirror_vec(avg_n, ax);
                }
            } else {
                symmetric = false;
            }
        }
        for (i, seed) in seeds.iter().enumerate() {
            if seed.side == Some("C") {
                let len: f64 = raw_stations[i].windows(2).map(|w| w[0].distance(w[1])).sum();
                let tol = (0.01_f64).max(0.05 * len);
                let max_off = raw_stations[i].iter().map(|p| p[ax].abs()).fold(0.0_f64, f64::max);
                if max_off <= tol {
                    for k in 0..raw_stations[i].len() {
                        let mut p = raw_stations[i][k].to_array();
                        p[ax] = 0.0;
                        raw_stations[i][k] = DVec3::from_array(p);
                        let mut n = raw_normals[i][k].to_array();
                        n[ax] = 0.0;
                        raw_normals[i][k] = DVec3::from_array(n).try_normalize().unwrap_or(raw_normals[i][k]);
                    }
                } else {
                    symmetric = false;
                }
            }
        }
        if !any_pair && !seeds.iter().any(|s| s.side == Some("C")) {
            symmetric = false;
        }
    }

    // Order chains deterministically: L.1..L.m, R.1..R.m, C (or unmirrored 1..k).
    let mut indices: Vec<usize> = (0..seeds.len()).collect();
    let side_rank = |side: Option<&str>| match side {
        Some("L") => 0_u8,
        Some("R") => 1_u8,
        Some("C") => 2_u8,
        _ => 3_u8,
    };
    indices.sort_by(|&a, &b| {
        side_rank(seeds[a].side)
            .cmp(&side_rank(seeds[b].side))
            .then_with(|| seeds[a].pair_index.cmp(&seeds[b].pair_index))
            .then_with(|| seeds[a].order_key.total_cmp(&seeds[b].order_key))
            .then_with(|| CoordKey::from_dvec3(seeds[a].pos).cmp(&CoordKey::from_dvec3(seeds[b].pos)))
    });

    let mut side_totals: BTreeMap<Option<&str>, usize> = BTreeMap::new();
    for &i in &indices {
        *side_totals.entry(seeds[i].side).or_insert(0) += 1;
    }
    let mut side_counters: BTreeMap<Option<&str>, usize> = BTreeMap::new();

    let mut oriented_specs = Vec::with_capacity(indices.len());
    let mut out_chains = Vec::with_capacity(indices.len());

    for &i in &indices {
        let side = seeds[i].side;
        let count_on_side = side_totals[&side];
        let local_idx = *side_counters.entry(side).or_insert(0);
        *side_counters.get_mut(&side).expect("present") += 1;
        let idx_opt = (count_on_side > 1).then_some(local_idx);
        let cname = format_chain_name(spec.prefix, side, idx_opt);

        let stations = &raw_stations[i];
        let rots = build_drape_frames(stations, &raw_normals[i], parent_pos);
        let joint_names: Vec<String> = (0..spec.bones_per_chain)
            .map(|b| format!("{cname}.{:02}", b + 1))
            .chain(std::iter::once(format!("{cname}.end")))
            .collect();
        let length_m: f64 = stations.windows(2).map(|w| w[0].distance(w[1])).sum();

        out_chains.push(SheetChain {
            name: cname,
            joints: joint_names.clone(),
            side,
            length_m,
            vertex_count: vert_counts[i],
        });
        oriented_specs.push((joint_names, stations.clone(), rots));
    }

    let out_skeleton = append_oriented_chains(skeleton, parent_idx, &oriented_specs)?;
    Ok(SheetChainsOutput {
        skeleton: out_skeleton,
        chains: out_chains,
        symmetric,
        slit_count,
        root_vertex_count,
    })
}

#[cfg(test)]
mod tests {
    use glam::Mat4;
    use kata_kernel::{matrix, world_matrices};
    use kata_model::Skeleton;

    use super::{SheetChainSpec, sheet_chains};

    fn pelvis_skeleton() -> Skeleton {
        let id = Mat4::IDENTITY.to_cols_array_2d();
        Skeleton {
            names: vec!["root".into(), "pelvis".into()].into(),
            parents: vec![-1, 0].into(),
            translations: vec![[0.0, 0.0, 0.0], [0.0, 1.0, 0.0]].into(),
            rotations: vec![[0.0, 0.0, 0.0, 1.0]; 2].into(),
            scales: vec![[1.0; 3]; 2].into(),
            inverse_binds: vec![
                id,
                Mat4::from_translation(glam::Vec3::new(0.0, -1.0, 0.0))
                    .transpose()
                    .to_cols_array_2d(),
            ]
            .into(),
            bind_reference: None,
        }
    }

    fn skirt_cylinder(sectors: usize, rings: usize, slit_gap_rad: f64) -> (Vec<[f32; 3]>, Vec<u32>, Vec<u32>) {
        // Flared skirt from y=1.0 (r=0.14) down to y=0.55 (r=0.26).
        // When slit_gap_rad > 0, leaves an open vertical slit centered at front (+Z, theta=0).
        let open = slit_gap_rad > 0.0;
        let cols = sectors + usize::from(open);
        let mut pts = Vec::with_capacity((rings + 1) * cols);
        for r in 0..=rings {
            #[allow(clippy::cast_precision_loss)]
            let v = r as f64 / rings as f64;
            let y = 0.45_f64.mul_add(-v, 1.0);
            let rad = 0.12_f64.mul_add(v, 0.14);
            for s in 0..cols {
                #[allow(clippy::cast_precision_loss)]
                let theta = if open {
                    let span = std::f64::consts::TAU - slit_gap_rad;
                    span.mul_add(s as f64 / sectors as f64, 0.5 * slit_gap_rad)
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
                let s_next = if open { s + 1 } else { (s + 1) % sectors };
                let a = u32::try_from(r * cols + s).expect("u32");
                let b = u32::try_from(r * cols + s_next).expect("u32");
                let c = u32::try_from((r + 1) * cols + s_next).expect("u32");
                let d = u32::try_from((r + 1) * cols + s).expect("u32");
                // Outward-facing winding (a -> d -> c -> b).
                corners.extend_from_slice(&[a, d, c, b]);
                sizes.push(4);
            }
        }
        (pts, corners, sizes)
    }

    #[test]
    fn closed_skirt_extracts_exact_symmetric_chains_with_drape_aligned_local_frames() {
        let (pts, corners, sizes) = skirt_cylinder(24, 6, 0.0);
        let skel = pelvis_skeleton();
        let out = sheet_chains(
            &pts,
            &corners,
            &sizes,
            &skel,
            &SheetChainSpec {
                parent: "pelvis",
                chains: 8,
                bones_per_chain: 4,
                prefix: "spring.skirt",
                mirror: true,
                symmetry_axis: 'x',
                start: 0.0,
                root_vertices: None,
            },
        )
        .expect("closed skirt sheet_chains");

        assert!(out.symmetric);
        assert_eq!(out.chains.len(), 8);
        let names: Vec<&str> = out.chains.iter().map(|c| c.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "spring.skirt.L.1",
                "spring.skirt.L.2",
                "spring.skirt.L.3",
                "spring.skirt.L.4",
                "spring.skirt.R.1",
                "spring.skirt.R.2",
                "spring.skirt.R.3",
                "spring.skirt.R.4",
            ]
        );

        let worlds = world_matrices(&out.skeleton);
        for chain in &out.chains {
            assert_eq!(chain.joints.len(), 5, "4 active bones + 1 end leaf");
            assert!(chain.length_m > 0.43, "length={}", chain.length_m);
            // Verify every child bone translates strictly along its parent's local +Y drape axis.
            for pair in chain.joints.windows(2) {
                let p_idx = out.skeleton.index(&pair[0]).expect("p");
                let c_idx = out.skeleton.index(&pair[1]).expect("c");
                assert_eq!(out.skeleton.parents[c_idx], i32::try_from(p_idx).expect("i32"));
                let lt = out.skeleton.translations[c_idx];
                assert!(lt[0].abs() < 1e-4, "local X drift on {}: {lt:?}", pair[1]);
                assert!(lt[1] > 0.05, "local +Y must point down drape on {}: {lt:?}", pair[1]);
                assert!(lt[2].abs() < 1e-4, "local Z drift on {}: {lt:?}", pair[1]);
                // World * inverse_bind == I.
                let w = matrix(&worlds[c_idx]);
                let ib = matrix(&out.skeleton.inverse_binds[c_idx]);
                assert!((w * ib).abs_diff_eq(Mat4::IDENTITY, 1e-4));
            }
        }

        // Exact X=0 mirror symmetry between paired L and R chains.
        for k in 1..=4 {
            for suffix in ["01", "02", "03", "04", "end"] {
                let l_idx = out.skeleton.index(&format!("spring.skirt.L.{k}.{suffix}")).expect("L");
                let r_idx = out.skeleton.index(&format!("spring.skirt.R.{k}.{suffix}")).expect("R");
                let wl = worlds[l_idx];
                let wr = worlds[r_idx];
                assert!((wl[0][3] + wr[0][3]).abs() < 1e-5, "X asymmetry");
                assert!((wl[1][3] - wr[1][3]).abs() < 1e-5, "Y asymmetry");
                assert!((wl[2][3] - wr[2][3]).abs() < 1e-5, "Z asymmetry");
            }
        }
    }

    #[test]
    fn slit_skirt_respects_open_slit_without_bridging() {
        // Front slit with ~2 mm gap on r=0.14 (~0.014 rad).
        let (pts, corners, sizes) = skirt_cylinder(24, 6, 0.015);
        let skel = pelvis_skeleton();
        let out = sheet_chains(
            &pts,
            &corners,
            &sizes,
            &skel,
            &SheetChainSpec {
                parent: "pelvis",
                chains: 6,
                bones_per_chain: 3,
                prefix: "spring.cheongsam",
                mirror: true,
                symmetry_axis: 'x',
                start: 0.0,
                root_vertices: None,
            },
        )
        .expect("slit skirt sheet_chains");

        assert!(out.symmetric);
        assert!(out.slit_count >= 1);
        assert_eq!(out.chains.len(), 6);
        let worlds = world_matrices(&out.skeleton);
        // No chain may sit inside the front slit gap (x ≈ 0, z > 0).
        for chain in &out.chains {
            let side_sign = if chain.side == Some("L") { 1.0_f32 } else { -1.0_f32 };
            for jname in &chain.joints {
                let idx = out.skeleton.index(jname).expect("joint");
                let x = worlds[idx][0][3];
                assert!(
                    side_sign * x > 0.02,
                    "chain {} joint {jname} drifted onto or across the slit: x={x}",
                    chain.name
                );
            }
        }
    }

    fn double_side_slit_skirt(sectors: usize, rings: usize, slit_gap_m: f64) -> (Vec<[f32; 3]>, Vec<u32>, Vec<u32>) {
        // Two symmetric panels (front around +Z, back around -Z) separated by left/right side slits at X = ±r.
        let half_sectors = sectors / 2;
        let slit_rad = slit_gap_m / 0.14;
        let mut pts = Vec::new();
        let mut corners = Vec::new();
        let mut sizes = Vec::new();
        for (start_ang, end_ang) in [
            (
                0.5_f64.mul_add(slit_rad, -std::f64::consts::FRAC_PI_2),
                0.5_f64.mul_add(-slit_rad, std::f64::consts::FRAC_PI_2),
            ),
            (
                0.5_f64.mul_add(slit_rad, std::f64::consts::FRAC_PI_2),
                0.5_f64.mul_add(-slit_rad, 3.0 * std::f64::consts::FRAC_PI_2),
            ),
        ] {
            let base = pts.len();
            let cols = half_sectors + 1;
            for r in 0..=rings {
                #[allow(clippy::cast_precision_loss)]
                let v = r as f64 / rings as f64;
                let y = 0.45_f64.mul_add(-v, 1.0);
                let rad = 0.12_f64.mul_add(v, 0.14);
                for s in 0..cols {
                    #[allow(clippy::cast_precision_loss)]
                    let theta = (end_ang - start_ang).mul_add(s as f64 / half_sectors as f64, start_ang);
                    #[allow(clippy::cast_possible_truncation)]
                    pts.push([(rad * theta.sin()) as f32, y as f32, (rad * theta.cos()) as f32]);
                }
            }
            for r in 0..rings {
                for s in 0..half_sectors {
                    let a = u32::try_from(base + r * cols + s).expect("u32");
                    let b = u32::try_from(base + r * cols + s + 1).expect("u32");
                    let c = u32::try_from(base + (r + 1) * cols + s + 1).expect("u32");
                    let d = u32::try_from(base + (r + 1) * cols + s).expect("u32");
                    corners.extend_from_slice(&[a, d, c, b]);
                    sizes.push(4);
                }
            }
        }
        (pts, corners, sizes)
    }

    fn thickened_skirt(
        sectors: usize,
        rings: usize,
        thickness_m: f64,
        connect_hem: bool,
    ) -> (Vec<[f32; 3]>, Vec<u32>, Vec<u32>) {
        let mut pts = Vec::new();
        let mut corners = Vec::new();
        let mut sizes = Vec::new();
        // Outer shell (r = 0.14 -> 0.26, outward winding).
        for r in 0..=rings {
            #[allow(clippy::cast_precision_loss)]
            let v = r as f64 / rings as f64;
            let y = 0.45_f64.mul_add(-v, 1.0);
            let rad = 0.12_f64.mul_add(v, 0.14);
            for s in 0..sectors {
                #[allow(clippy::cast_precision_loss)]
                let theta = std::f64::consts::TAU * (s as f64 / sectors as f64);
                #[allow(clippy::cast_possible_truncation)]
                pts.push([(rad * theta.sin()) as f32, y as f32, (rad * theta.cos()) as f32]);
            }
        }
        let inner_base = pts.len();
        // Inner lining (r = 0.14 - t -> 0.26 - t, inward winding).
        for r in 0..=rings {
            #[allow(clippy::cast_precision_loss)]
            let v = r as f64 / rings as f64;
            let y = 0.45_f64.mul_add(-v, 1.0);
            let rad = 0.12_f64.mul_add(v, 0.14) - thickness_m;
            for s in 0..sectors {
                #[allow(clippy::cast_precision_loss)]
                let theta = std::f64::consts::TAU * (s as f64 / sectors as f64);
                #[allow(clippy::cast_possible_truncation)]
                pts.push([(rad * theta.sin()) as f32, y as f32, (rad * theta.cos()) as f32]);
            }
        }
        for r in 0..rings {
            for s in 0..sectors {
                let sn = (s + 1) % sectors;
                let a = u32::try_from(r * sectors + s).expect("u32");
                let b = u32::try_from(r * sectors + sn).expect("u32");
                let c = u32::try_from((r + 1) * sectors + sn).expect("u32");
                let d = u32::try_from((r + 1) * sectors + s).expect("u32");
                corners.extend_from_slice(&[a, d, c, b]);
                sizes.push(4);

                let ia = u32::try_from(inner_base + r * sectors + s).expect("u32");
                let ib = u32::try_from(inner_base + r * sectors + sn).expect("u32");
                let ic = u32::try_from(inner_base + (r + 1) * sectors + sn).expect("u32");
                let id = u32::try_from(inner_base + (r + 1) * sectors + s).expect("u32");
                // Reversed winding -> inward-facing normals.
                corners.extend_from_slice(&[ia, ib, ic, id]);
                sizes.push(4);
            }
        }
        if connect_hem {
            for s in 0..sectors {
                let sn = (s + 1) % sectors;
                let oa = u32::try_from(rings * sectors + s).expect("u32");
                let ob = u32::try_from(rings * sectors + sn).expect("u32");
                let ia = u32::try_from(inner_base + rings * sectors + s).expect("u32");
                let ib = u32::try_from(inner_base + rings * sectors + sn).expect("u32");
                corners.extend_from_slice(&[oa, ia, ib, ob]);
                sizes.push(4);
            }
        }
        (pts, corners, sizes)
    }

    fn assert_exact_lr_symmetry(out: &super::SheetChainsOutput) {
        assert!(out.symmetric, "expected symmetric == true");
        let worlds = world_matrices(&out.skeleton);
        let l_chains: Vec<_> = out.chains.iter().filter(|c| c.side == Some("L")).collect();
        let r_chains: Vec<_> = out.chains.iter().filter(|c| c.side == Some("R")).collect();
        assert_eq!(l_chains.len(), r_chains.len());
        assert!(!l_chains.is_empty());
        for (lc, rc) in l_chains.iter().zip(r_chains.iter()) {
            assert_eq!(lc.joints.len(), rc.joints.len());
            for (lj, rj) in lc.joints.iter().zip(rc.joints.iter()) {
                let wl = worlds[out.skeleton.index(lj).expect("L")];
                let wr = worlds[out.skeleton.index(rj).expect("R")];
                let err = ((wl[0][3] + wr[0][3]).hypot(wl[1][3] - wr[1][3])).hypot(wl[2][3] - wr[2][3]);
                assert!(err < 1e-6, "L/R mirror error {err} between {lj} and {rj}");
            }
        }
    }

    #[test]
    fn open_arc_slit_skirts_maintain_exact_bilateral_symmetry() {
        let skel = pelvis_skeleton();

        // 24-sector front-slit, chains=8 (non-vertex-aligned open-arc seeds).
        let (pts24, c24, s24) = skirt_cylinder(24, 6, 0.002 / 0.14);
        let out24 = sheet_chains(
            &pts24,
            &c24,
            &s24,
            &skel,
            &SheetChainSpec {
                parent: "pelvis",
                chains: 8,
                bones_per_chain: 3,
                prefix: "spring.s24",
                mirror: true,
                symmetry_axis: 'x',
                start: 0.0,
                root_vertices: None,
            },
        )
        .expect("24s front slit");
        assert_exact_lr_symmetry(&out24);

        // 20-sector front-slit, chains=6.
        let (pts20, c20, s20) = skirt_cylinder(20, 6, 0.002 / 0.14);
        let out20 = sheet_chains(
            &pts20,
            &c20,
            &s20,
            &skel,
            &SheetChainSpec {
                parent: "pelvis",
                chains: 6,
                bones_per_chain: 3,
                prefix: "spring.s20",
                mirror: true,
                symmetry_axis: 'x',
                start: 0.0,
                root_vertices: None,
            },
        )
        .expect("20s front slit");
        assert_exact_lr_symmetry(&out20);

        // 24-sector symmetric double-side-slit, chains=8.
        let (pts_ds, c_ds, s_ds) = double_side_slit_skirt(24, 6, 0.004);
        let out_ds = sheet_chains(
            &pts_ds,
            &c_ds,
            &s_ds,
            &skel,
            &SheetChainSpec {
                parent: "pelvis",
                chains: 8,
                bones_per_chain: 3,
                prefix: "spring.ds",
                mirror: true,
                symmetry_axis: 'x',
                start: 0.0,
                root_vertices: None,
            },
        )
        .expect("24s double side slit");
        assert_exact_lr_symmetry(&out_ds);
    }

    #[test]
    fn thickened_skirts_stay_on_outer_shell_with_single_pass_length_and_outward_z() {
        let skel = pelvis_skeleton();
        for connect_hem in [true, false] {
            let (pts, corners, sizes) = thickened_skirt(24, 6, 0.003, connect_hem);
            let out = sheet_chains(
                &pts,
                &corners,
                &sizes,
                &skel,
                &SheetChainSpec {
                    parent: "pelvis",
                    chains: 8,
                    bones_per_chain: 4,
                    prefix: "spring.thick",
                    mirror: true,
                    symmetry_axis: 'x',
                    start: 0.0,
                    root_vertices: None,
                },
            )
            .expect("thickened skirt");
            assert_exact_lr_symmetry(&out);
            let worlds = world_matrices(&out.skeleton);
            for chain in &out.chains {
                assert!(
                    (chain.length_m - 0.466).abs() < 0.03,
                    "connect_hem={connect_hem} {}: length_m={}",
                    chain.name,
                    chain.length_m
                );
                let end_idx = out.skeleton.index(chain.joints.last().expect("end")).expect("idx");
                let end_y = worlds[end_idx][1][3];
                assert!(
                    (end_y - 0.55).abs() < 0.02,
                    "connect_hem={connect_hem} {}: end_y={end_y}",
                    chain.name
                );
                for jname in &chain.joints[..chain.joints.len() - 1] {
                    let j = out.skeleton.index(jname).expect("joint");
                    let w = worlds[j];
                    let px = f64::from(w[0][3]);
                    let pz = f64::from(w[2][3]);
                    let r = px.hypot(pz).max(1e-6);
                    let z_axis = [f64::from(w[0][2]), f64::from(w[1][2]), f64::from(w[2][2])];
                    let z_out_dot = f64::mul_add(z_axis[2], pz / r, z_axis[0] * (px / r));
                    assert!(
                        z_out_dot > 0.5,
                        "connect_hem={connect_hem} {jname}: z_out_dot={z_out_dot}"
                    );
                }
            }
        }
    }

    #[test]
    fn off_axis_single_panel_auto_root_loop_succeeds() {
        let skel = pelvis_skeleton();
        let nx = 3_usize;
        let ny = 4_usize;
        let mut pts = Vec::new();
        let mut corners = Vec::new();
        let mut sizes = Vec::new();
        for r in 0..=ny {
            #[allow(clippy::cast_precision_loss)]
            let y = 1.0 - 0.45 * (r as f32) / (ny as f32);
            for c in 0..=nx {
                #[allow(clippy::cast_precision_loss)]
                let x = 0.05 + 0.30 * (c as f32) / (nx as f32);
                pts.push([x, y, 0.10]);
            }
        }
        for r in 0..ny {
            for c in 0..nx {
                let a = u32::try_from(r * (nx + 1) + c).expect("u32");
                let b = a + 1;
                let d = a + u32::try_from(nx + 1).expect("u32");
                let e = d + 1;
                corners.extend_from_slice(&[a, d, e, b]);
                sizes.push(4);
            }
        }
        let out = sheet_chains(
            &pts,
            &corners,
            &sizes,
            &skel,
            &SheetChainSpec {
                parent: "pelvis",
                chains: 4,
                bones_per_chain: 3,
                prefix: "spring.panel",
                mirror: false,
                symmetry_axis: 'x',
                start: 0.0,
                root_vertices: None,
            },
        )
        .expect("off-axis panel");
        assert_eq!(out.chains.len(), 4);
        let worlds = world_matrices(&out.skeleton);
        for chain in &out.chains {
            assert!((chain.length_m - 0.45).abs() < 0.03, "len={}", chain.length_m);
            let end_y = worlds[out.skeleton.index(chain.joints.last().expect("end")).expect("idx")][1][3];
            assert!((end_y - 0.55).abs() < 0.02, "end_y={end_y}");
        }
    }
}
