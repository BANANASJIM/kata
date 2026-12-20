//! Volume-preserving local implicit fairing and uniform 1-ring relaxation on welded meshes.

use glam::{DVec3, Vec3};
use serde::Serialize;

use crate::laplacian::{FreeLaplacian, Vec3PcgScratch, half_cot};

const ACTIVE_WEIGHT_EPS: f64 = 1e-6;
const MAX_COT_WEIGHT: f64 = 1e3;
const MIN_CLOSED_VOLUME: f64 = 1e-12;

/// Smoothing operator used by [`fair_mesh`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum FairMode {
    /// Local implicit cotangent fairing parameterized by `radius_m`.
    #[default]
    Cotangent,
    /// Explicit simultaneous Jacobi uniform 1-ring relaxation parameterized by `relax`.
    Uniform,
}

/// Parameters controlling [`fair_mesh`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FairParams {
    /// Smoothing operator (`Cotangent` implicit or `Uniform` explicit 1-ring relaxation).
    pub mode: FairMode,
    /// Smoothing length scale in meters for `Cotangent` mode (`>= 0.0`). Zero is a no-op.
    pub radius_m: f64,
    /// Per-iteration relaxation factor in `[0.0, 1.0]` for `Uniform` mode. Zero is a no-op.
    pub relax: f64,
    /// Volume preservation factor in `[0.0, 1.0]` (`0.0` = smoothing only, `1.0` = full unshrink).
    pub preserve_volume: f64,
    /// Number of outer fairing iterations (`0` is a no-op).
    pub iterations: usize,
    /// When `true`, open mesh boundary vertices are pinned regardless of weight.
    pub fix_boundary: bool,
}

/// Diagnostics reported by [`fair_mesh`].
///
/// In [`FairMode::Uniform`], `solver_iters` records the explicit relaxation iteration count and
/// `solver_residual` is `0.0` (no linear solve is performed).
#[derive(Clone, Copy, Debug, Default, PartialEq, Serialize)]
pub struct FairStats {
    pub moved: usize,
    pub active: usize,
    pub max_m: f64,
    pub rms_m: f64,
    pub volume_delta_m3: f64,
    pub volume_delta_rel: Option<f64>,
    pub solver_iters: usize,
    pub solver_residual: f64,
}

/// Per-vertex XYZ displacements and solver/volume diagnostics from [`fair_mesh`].
#[derive(Clone, Debug, PartialEq)]
pub struct FairResult {
    pub deltas: Vec<[f32; 3]>,
    pub stats: FairStats,
}

struct LocalPatch {
    patch_verts: Vec<usize>,
    patch_local: Vec<usize>,
    local_tris: Vec<[usize; 3]>,
    local_weight: Vec<f64>,
    local_active: Vec<bool>,
}

fn validate_inputs(
    positions: &[[f32; 3]],
    faces: &[[u32; 3]],
    edges: Option<&[[u32; 2]]>,
    twins: &[u32],
    weights: &[f32],
    params: FairParams,
) -> Result<(), String> {
    if twins.len() != positions.len() {
        return Err(format!(
            "twins has {} entries; positions has {} vertices",
            twins.len(),
            positions.len()
        ));
    }
    if weights.len() != positions.len() {
        return Err(format!(
            "weights has {} entries; positions has {} vertices",
            weights.len(),
            positions.len()
        ));
    }
    if let Some(&bad) = twins.iter().find(|&&t| (t as usize) >= positions.len()) {
        return Err(format!(
            "twins references vertex {bad}; valid vertices are 0..{}",
            positions.len()
        ));
    }
    if let Some(&bad) = faces.iter().flatten().find(|&&v| (v as usize) >= positions.len()) {
        return Err(format!(
            "faces reference vertex {bad}; valid vertices are 0..{}",
            positions.len()
        ));
    }
    if let Some(edge_list) = edges
        && let Some(&bad) = edge_list.iter().flatten().find(|&&v| (v as usize) >= positions.len())
    {
        return Err(format!(
            "edges reference vertex {bad}; valid vertices are 0..{}",
            positions.len()
        ));
    }
    if positions.iter().flatten().any(|coord| !coord.is_finite()) {
        return Err("positions must be finite".into());
    }
    if !params.radius_m.is_finite() || params.radius_m < 0.0 {
        return Err("radius_m must be finite and non-negative".into());
    }
    if !params.relax.is_finite() || !(0.0..=1.0).contains(&params.relax) {
        return Err("relax must be finite and in [0, 1]".into());
    }
    if !params.preserve_volume.is_finite() || !(0.0..=1.0).contains(&params.preserve_volume) {
        return Err("preserve_volume must be finite and in [0, 1]".into());
    }
    if weights.iter().any(|w| !w.is_finite() || !(0.0..=1.0).contains(w)) {
        return Err("weights must be finite and in [0, 1]".into());
    }
    Ok(())
}

fn canonical_weights(twins: &[u32], weights: &[f32]) -> Vec<f64> {
    let mut canon_weight = vec![f64::INFINITY; twins.len()];
    for (&twin, &w) in twins.iter().zip(weights) {
        let canon = twin as usize;
        let wf = f64::from(w);
        if wf < canon_weight[canon] {
            canon_weight[canon] = wf;
        }
    }
    for w in &mut canon_weight {
        if !w.is_finite() {
            *w = 0.0;
        }
    }
    canon_weight
}

fn pin_open_boundaries(patch_tris: &[[usize; 3]], is_active: &mut [bool]) {
    let mut edges: Vec<(usize, usize)> = Vec::with_capacity(patch_tris.len() * 3);
    for &[a, b, c] in patch_tris {
        edges.push((a.min(b), a.max(b)));
        edges.push((b.min(c), b.max(c)));
        edges.push((c.min(a), c.max(a)));
    }
    edges.sort_unstable();
    let mut idx = 0;
    while idx < edges.len() {
        let edge = edges[idx];
        let mut end = idx + 1;
        while end < edges.len() && edges[end] == edge {
            end += 1;
        }
        if end - idx == 1 {
            is_active[edge.0] = false;
            is_active[edge.1] = false;
        }
        idx = end;
    }
}

fn extract_patch(faces: &[[u32; 3]], twins: &[u32], canon_weight: &[f64], fix_boundary: bool) -> Option<LocalPatch> {
    let mut is_active: Vec<bool> = canon_weight.iter().map(|&w| w > ACTIVE_WEIGHT_EPS).collect();
    let mut patch_tris: Vec<[usize; 3]> = Vec::new();
    for face in faces {
        let [a, b, c] = face.map(|v| twins[v as usize] as usize);
        if a == b || b == c || c == a {
            continue;
        }
        if is_active[a] || is_active[b] || is_active[c] {
            patch_tris.push([a, b, c]);
        }
    }
    if patch_tris.is_empty() {
        return None;
    }
    if fix_boundary {
        pin_open_boundaries(&patch_tris, &mut is_active);
        patch_tris.retain(|&[a, b, c]| is_active[a] || is_active[b] || is_active[c]);
        if patch_tris.is_empty() {
            return None;
        }
    }
    let mut patch_verts: Vec<usize> = Vec::with_capacity(patch_tris.len() * 3);
    for &[a, b, c] in &patch_tris {
        patch_verts.push(a);
        patch_verts.push(b);
        patch_verts.push(c);
    }
    patch_verts.sort_unstable();
    patch_verts.dedup();

    let mut patch_local = vec![usize::MAX; twins.len()];
    for (local, &canon) in patch_verts.iter().enumerate() {
        patch_local[canon] = local;
    }
    let local_tris = patch_tris
        .into_iter()
        .map(|[a, b, c]| [patch_local[a], patch_local[b], patch_local[c]])
        .collect();
    let local_weight = patch_verts.iter().map(|&c| canon_weight[c]).collect();
    let local_active = patch_verts.iter().map(|&c| is_active[c]).collect();
    Some(LocalPatch {
        patch_verts,
        patch_local,
        local_tris,
        local_weight,
        local_active,
    })
}

fn push_undirected(buf: &mut Vec<(usize, usize, f64)>, first: usize, second: usize, weight: f64) {
    if first != second {
        buf.push((first.min(second), first.max(second), weight));
    }
}

fn build_cotangent_system(positions: &[DVec3], local_tris: &[[usize; 3]]) -> (Vec<f64>, Vec<(usize, usize, f64)>) {
    let mut areas = vec![0.0_f64; positions.len()];
    let mut raw_edges: Vec<(usize, usize, f64)> = Vec::with_capacity(local_tris.len() * 3);
    for &[la, lb, lc] in local_tris {
        let pa = positions[la];
        let pb = positions[lb];
        let pc = positions[lc];
        let tri_area = 0.5 * (pb - pa).cross(pc - pa).length();
        if tri_area.is_finite() && tri_area > 0.0 {
            let third = tri_area / 3.0;
            areas[la] += third;
            areas[lb] += third;
            areas[lc] += third;
        }
        push_undirected(&mut raw_edges, lb, lc, half_cot(pb - pa, pc - pa));
        push_undirected(&mut raw_edges, lc, la, half_cot(pc - pb, pa - pb));
        push_undirected(&mut raw_edges, la, lb, half_cot(pa - pc, pb - pc));
    }
    raw_edges.sort_by_key(|&(first, second, _)| (first, second));
    let mut edges = Vec::new();
    let mut iter = raw_edges.into_iter();
    if let Some((mut cur_a, mut cur_b, mut acc)) = iter.next() {
        for (next_a, next_b, weight) in iter {
            if next_a == cur_a && next_b == cur_b {
                acc += weight;
            } else {
                let clamped = acc.clamp(0.0, MAX_COT_WEIGHT);
                if clamped > 0.0 {
                    edges.push((cur_a, cur_b, clamped));
                }
                cur_a = next_a;
                cur_b = next_b;
                acc = weight;
            }
        }
        let clamped = acc.clamp(0.0, MAX_COT_WEIGHT);
        if clamped > 0.0 {
            edges.push((cur_a, cur_b, clamped));
        }
    }
    (areas, edges)
}

fn patch_signed_volume(positions: &[DVec3], local_tris: &[[usize; 3]], origin: DVec3) -> f64 {
    let mut vol = 0.0_f64;
    for &[la, lb, lc] in local_tris {
        let pa = positions[la] - origin;
        let pb = positions[lb] - origin;
        let pc = positions[lc] - origin;
        vol += pa.dot(pb.cross(pc)) / 6.0;
    }
    vol
}

fn whole_mesh_closed_volume(positions: &[[f32; 3]], faces: &[[u32; 3]], twins: &[u32]) -> Option<f64> {
    let mut edges: Vec<(usize, usize)> = Vec::with_capacity(faces.len() * 3);
    let mut seen = vec![false; positions.len()];
    let mut centroid = DVec3::ZERO;
    let mut vertex_count = 0_u32;
    let mut valid_tris = 0_usize;
    for face in faces {
        let [a, b, c] = face.map(|v| twins[v as usize] as usize);
        if a == b || b == c || c == a {
            continue;
        }
        valid_tris += 1;
        for v in [a, b, c] {
            if !seen[v] {
                seen[v] = true;
                centroid += Vec3::from(positions[v]).as_dvec3();
                vertex_count = vertex_count.saturating_add(1);
            }
        }
        edges.push((a.min(b), a.max(b)));
        edges.push((b.min(c), b.max(c)));
        edges.push((c.min(a), c.max(a)));
    }
    if valid_tris < 4 || vertex_count == 0 {
        return None;
    }
    edges.sort_unstable();
    let mut idx = 0;
    while idx < edges.len() {
        let edge = edges[idx];
        let mut end = idx + 1;
        while end < edges.len() && edges[end] == edge {
            end += 1;
        }
        if end - idx != 2 {
            return None;
        }
        idx = end;
    }
    centroid /= f64::from(vertex_count);
    let mut vol = 0.0_f64;
    for face in faces {
        let [a, b, c] = face.map(|v| twins[v as usize] as usize);
        if a == b || b == c || c == a {
            continue;
        }
        let pa = Vec3::from(positions[a]).as_dvec3() - centroid;
        let pb = Vec3::from(positions[b]).as_dvec3() - centroid;
        let pc = Vec3::from(positions[c]).as_dvec3() - centroid;
        vol += pa.dot(pb.cross(pc)) / 6.0;
    }
    (vol.is_finite() && vol.abs() > MIN_CLOSED_VOLUME).then_some(vol)
}

fn run_fair_iteration(
    patch: &LocalPatch,
    cur_pos: &mut [DVec3],
    params: FairParams,
    ever_free: &mut [bool],
    total_iters: &mut usize,
    max_residual: &mut f64,
) -> bool {
    let (areas, edges) = build_cotangent_system(cur_pos, &patch.local_tris);
    let radius_sq = params.radius_m * params.radius_m;
    let mut free_of = vec![None; cur_pos.len()];
    let mut free_to_local = Vec::new();
    let mut diag_shift = Vec::new();
    for local in 0..cur_pos.len() {
        if patch.local_active[local] && areas[local] > 0.0 && areas[local].is_finite() {
            let shift = areas[local] / (radius_sq * patch.local_weight[local]);
            if shift.is_finite() && shift > 0.0 {
                free_of[local] = Some(free_to_local.len());
                free_to_local.push(local);
                diag_shift.push(shift);
                ever_free[local] = true;
            }
        }
    }
    let n_free = free_to_local.len();
    if n_free == 0 {
        return false;
    }
    let lap = FreeLaplacian::build(&edges, &free_of, n_free, Some(&diag_shift));
    let mut rhs_smooth = vec![DVec3::ZERO; n_free];
    for (fi, &li) in free_to_local.iter().enumerate() {
        let pos_i = cur_pos[li];
        let mut sum = DVec3::ZERO;
        for (fj, weight) in lap.free_neighbors(fi) {
            sum += (cur_pos[free_to_local[fj]] - pos_i) * weight;
        }
        for (lj, weight) in lap.pin_neighbors(fi) {
            sum += (cur_pos[lj] - pos_i) * weight;
        }
        rhs_smooth[fi] = sum;
    }

    let mut scratch = Vec3PcgScratch::new(n_free);
    let mut dp_smooth = vec![DVec3::ZERO; n_free];
    let first_stats = lap.solve_pcg_vec3(&rhs_smooth, &mut dp_smooth, &mut scratch);
    *total_iters += first_stats.iters;
    *max_residual = max_residual.max(first_stats.rel_residual);

    if params.preserve_volume > 0.0 {
        let rhs_back: Vec<DVec3> = dp_smooth
            .iter()
            .zip(&diag_shift)
            .map(|(&delta, &shift)| delta * shift)
            .collect();
        let mut dp_back = vec![DVec3::ZERO; n_free];
        let second_stats = lap.solve_pcg_vec3(&rhs_back, &mut dp_back, &mut scratch);
        *total_iters += second_stats.iters;
        *max_residual = max_residual.max(second_stats.rel_residual);
        for (fi, &li) in free_to_local.iter().enumerate() {
            cur_pos[li] += dp_smooth[fi] - dp_back[fi] * params.preserve_volume;
        }
    } else {
        for (fi, &li) in free_to_local.iter().enumerate() {
            cur_pos[li] += dp_smooth[fi];
        }
    }
    true
}

fn build_uniform_adjacency(
    num_verts: usize,
    faces: &[[u32; 3]],
    twins: &[u32],
    edges: Option<&[[u32; 2]]>,
) -> (Vec<Vec<usize>>, Vec<bool>) {
    let mut raw: Vec<(usize, usize)> = edges.map_or_else(
        || {
            let mut out = Vec::with_capacity(faces.len() * 3);
            for face in faces {
                let [a, b, c] = face.map(|v| twins[v as usize] as usize);
                if a == b || b == c || c == a {
                    continue;
                }
                out.push((a.min(b), a.max(b)));
                out.push((b.min(c), b.max(c)));
                out.push((c.min(a), c.max(a)));
            }
            out
        },
        |edge_list| {
            let mut out = Vec::with_capacity(edge_list.len());
            for &[a, b] in edge_list {
                let ca = twins[a as usize] as usize;
                let cb = twins[b as usize] as usize;
                if ca != cb {
                    out.push((ca.min(cb), ca.max(cb)));
                }
            }
            out
        },
    );
    raw.sort_unstable();
    let mut is_boundary = vec![false; num_verts];
    let mut adj = vec![Vec::new(); num_verts];
    let mut idx = 0;
    while idx < raw.len() {
        let edge = raw[idx];
        let mut end = idx + 1;
        while end < raw.len() && raw[end] == edge {
            end += 1;
        }
        if end - idx == 1 {
            is_boundary[edge.0] = true;
            is_boundary[edge.1] = true;
        }
        adj[edge.0].push(edge.1);
        adj[edge.1].push(edge.0);
        idx = end;
    }
    (adj, is_boundary)
}

fn mean_neighbor_pos(positions: &[DVec3], neighbors: &[usize]) -> DVec3 {
    let sum = neighbors.iter().fold(DVec3::ZERO, |acc, &n| acc + positions[n]);
    let count = u32::try_from(neighbors.len()).unwrap_or(u32::MAX);
    sum / f64::from(count)
}

fn apply_uniform_step(
    src: &[DVec3],
    dst: &mut [DVec3],
    adj: &[Vec<usize>],
    canon_weight: &[f64],
    is_active: &[bool],
    factor: f64,
) {
    for (u, out) in dst.iter_mut().enumerate() {
        if is_active[u] && !adj[u].is_empty() {
            let avg = mean_neighbor_pos(src, &adj[u]);
            *out = src[u] + (avg - src[u]) * (factor * canon_weight[u]);
        } else {
            *out = src[u];
        }
    }
}

fn volume_deltas(
    positions: &[[f32; 3]],
    faces: &[[u32; 3]],
    twins: &[u32],
    orig_pos: &[DVec3],
    cur_pos: &[DVec3],
    local_tris: &[[usize; 3]],
) -> (f64, Option<f64>) {
    if local_tris.is_empty() {
        return (0.0, None);
    }
    let mut seen = vec![false; orig_pos.len()];
    let mut centroid = DVec3::ZERO;
    let mut count = 0_u32;
    for &tri in local_tris {
        for v in tri {
            if !seen[v] {
                seen[v] = true;
                centroid += orig_pos[v];
                count = count.saturating_add(1);
            }
        }
    }
    if count == 0 {
        return (0.0, None);
    }
    centroid /= f64::from(count);
    let vol_before = patch_signed_volume(orig_pos, local_tris, centroid);
    let vol_after = patch_signed_volume(cur_pos, local_tris, centroid);
    let delta_m3 = vol_after - vol_before;
    let delta_rel = whole_mesh_closed_volume(positions, faces, twins).map(|vol0| delta_m3 / vol0);
    (delta_m3, delta_rel)
}

fn finalize_result(
    twins: &[u32],
    orig_pos: &[DVec3],
    cur_pos: &[DVec3],
    active_delta: impl Fn(usize) -> Option<usize>,
    volume: (f64, Option<f64>),
    solver: (usize, f64),
) -> FairResult {
    let mut deltas = vec![[0.0_f32; 3]; twins.len()];
    let mut active = 0_usize;
    let mut moved = 0_usize;
    let mut moved_u32 = 0_u32;
    let mut max_m = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    for (i, &twin) in twins.iter().enumerate() {
        if let Some(slot) = active_delta(twin as usize) {
            active += 1;
            let delta = cur_pos[slot] - orig_pos[slot];
            let delta_f32 = delta.as_vec3().to_array();
            if delta_f32.iter().any(|&v| v.abs() > 0.0) {
                deltas[i] = delta_f32;
                moved += 1;
                moved_u32 = moved_u32.saturating_add(1);
                let dist_sq = delta.length_squared();
                sum_sq += dist_sq;
                max_m = max_m.max(dist_sq.sqrt());
            }
        }
    }
    let rms_m = if moved_u32 > 0 {
        (sum_sq / f64::from(moved_u32)).sqrt()
    } else {
        0.0
    };
    FairResult {
        deltas,
        stats: FairStats {
            moved,
            active,
            max_m,
            rms_m,
            volume_delta_m3: volume.0,
            volume_delta_rel: volume.1,
            solver_iters: solver.0,
            solver_residual: solver.1,
        },
    }
}

/// Runs explicit simultaneous Jacobi uniform 1-ring relaxation with optional Taubin unshrink.
///
/// Reports `solver_iters` as the outer explicit iteration count and `solver_residual` as `0.0`.
fn fair_uniform(
    positions: &[[f32; 3]],
    faces: &[[u32; 3]],
    edges: Option<&[[u32; 2]]>,
    twins: &[u32],
    canon_weight: &[f64],
    params: FairParams,
) -> FairResult {
    let (adj, is_boundary) = build_uniform_adjacency(positions.len(), faces, twins, edges);
    let is_active: Vec<bool> = (0..positions.len())
        .map(|u| canon_weight[u] > ACTIVE_WEIGHT_EPS && !adj[u].is_empty() && !(params.fix_boundary && is_boundary[u]))
        .collect();
    if !is_active.iter().any(|&a| a) {
        return FairResult {
            deltas: vec![[0.0; 3]; positions.len()],
            stats: FairStats::default(),
        };
    }

    let orig_pos: Vec<DVec3> = positions.iter().map(|&p| Vec3::from(p).as_dvec3()).collect();
    let mut cur_pos = orig_pos.clone();
    let mut mid = orig_pos.clone();
    let mut next = orig_pos.clone();
    // Split shrink+unshrink iterations above relax=0.5 into two substeps so each substep satisfies
    // 0 <= (1 - s*k)(1 + p*s*k) <= 1 over the full normalized Laplacian spectrum k in [0, 2].
    let (substeps, sub_relax) = if params.preserve_volume > 0.0 && params.relax > 0.5 {
        (2_usize, params.relax * 0.5)
    } else {
        (1_usize, params.relax)
    };
    let unshrink = -params.preserve_volume * sub_relax;
    for _ in 0..params.iterations {
        for _ in 0..substeps {
            apply_uniform_step(&cur_pos, &mut mid, &adj, canon_weight, &is_active, sub_relax);
            if params.preserve_volume > 0.0 {
                apply_uniform_step(&mid, &mut next, &adj, canon_weight, &is_active, unshrink);
                std::mem::swap(&mut cur_pos, &mut next);
            } else {
                std::mem::swap(&mut cur_pos, &mut mid);
            }
        }
    }

    let touched_tris: Vec<[usize; 3]> = faces
        .iter()
        .filter_map(|face| {
            let [a, b, c] = face.map(|v| twins[v as usize] as usize);
            (a != b && b != c && c != a && (is_active[a] || is_active[b] || is_active[c])).then_some([a, b, c])
        })
        .collect();
    let volume = volume_deltas(positions, faces, twins, &orig_pos, &cur_pos, &touched_tris);
    finalize_result(
        twins,
        &orig_pos,
        &cur_pos,
        |canon| is_active[canon].then_some(canon),
        volume,
        (params.iterations, 0.0),
    )
}

/// Computes volume-preserving local implicit fairing or uniform 1-ring relaxation deltas.
///
/// `twins` maps each vertex index to its canonical welded representative index (e.g., from position remap).
/// For [`FairMode::Uniform`], `edges` supplies per-face polygon boundary edge pairs `[a, b]` so shared edges
/// appear multiple times for open-boundary incidence detection while avoiding triangulation diagonals; when
/// `None`, triangle edges from `faces` are used.
pub fn fair_mesh(
    positions: &[[f32; 3]],
    faces: &[[u32; 3]],
    twins: &[u32],
    weights: &[f32],
    params: FairParams,
    edges: Option<&[[u32; 2]]>,
) -> Result<FairResult, String> {
    validate_inputs(positions, faces, edges, twins, weights, params)?;
    let noop = match params.mode {
        FairMode::Cotangent => params.radius_m == 0.0,
        FairMode::Uniform => params.relax == 0.0,
    };
    if noop || params.iterations == 0 || positions.is_empty() || (faces.is_empty() && edges.is_none()) {
        return Ok(FairResult {
            deltas: vec![[0.0; 3]; positions.len()],
            stats: FairStats::default(),
        });
    }

    let canon_weight = canonical_weights(twins, weights);
    if params.mode == FairMode::Uniform {
        return Ok(fair_uniform(positions, faces, edges, twins, &canon_weight, params));
    }
    let Some(patch) = extract_patch(faces, twins, &canon_weight, params.fix_boundary) else {
        return Ok(FairResult {
            deltas: vec![[0.0; 3]; positions.len()],
            stats: FairStats::default(),
        });
    };

    let orig_pos: Vec<DVec3> = patch
        .patch_verts
        .iter()
        .map(|&canon| Vec3::from(positions[canon]).as_dvec3())
        .collect();
    let mut cur_pos = orig_pos.clone();
    let mut ever_free = vec![false; orig_pos.len()];
    let mut total_iters = 0_usize;
    let mut max_residual = 0.0_f64;

    for _ in 0..params.iterations {
        if !run_fair_iteration(
            &patch,
            &mut cur_pos,
            params,
            &mut ever_free,
            &mut total_iters,
            &mut max_residual,
        ) {
            break;
        }
    }

    let volume = volume_deltas(positions, faces, twins, &orig_pos, &cur_pos, &patch.local_tris);
    Ok(finalize_result(
        twins,
        &orig_pos,
        &cur_pos,
        |canon| {
            let local = patch.patch_local[canon];
            (local != usize::MAX && ever_free[local]).then_some(local)
        },
        volume,
        (total_iters, max_residual),
    ))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    fn is_zero(delta: [f32; 3]) -> bool {
        delta.iter().all(|&v| v.abs() <= 0.0)
    }

    fn identity_twins(count: usize) -> Vec<u32> {
        (0..count)
            .map(|i| u32::try_from(i).expect("vertex index fits u32"))
            .collect()
    }

    fn make_grid(side: u32, spacing: f32) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
        let mut positions = Vec::new();
        for y in 0..side {
            for x in 0..side {
                let xf = f32::from(u16::try_from(x).expect("small grid")) * spacing;
                let yf = f32::from(u16::try_from(y).expect("small grid")) * spacing;
                positions.push([xf, yf, 0.0]);
            }
        }
        let mut faces = Vec::new();
        for y in 0..(side - 1) {
            for x in 0..(side - 1) {
                let a = y * side + x;
                faces.push([a, a + 1, a + side + 1]);
                faces.push([a, a + side + 1, a + side]);
            }
        }
        (positions, faces)
    }

    fn make_icosphere(subdivisions: usize) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
        let phi = f64::midpoint(1.0, 5.0_f64.sqrt());
        let raw = [
            [-1.0, phi, 0.0],
            [1.0, phi, 0.0],
            [-1.0, -phi, 0.0],
            [1.0, -phi, 0.0],
            [0.0, -1.0, phi],
            [0.0, 1.0, phi],
            [0.0, -1.0, -phi],
            [0.0, 1.0, -phi],
            [phi, 0.0, -1.0],
            [phi, 0.0, 1.0],
            [-phi, 0.0, -1.0],
            [-phi, 0.0, 1.0],
        ];
        let mut verts: Vec<DVec3> = raw.iter().map(|&p| DVec3::from_array(p).normalize()).collect();
        let mut tris: Vec<[u32; 3]> = vec![
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ];
        for face in &mut tris {
            let [a, b, c] = face.map(|i| verts[i as usize]);
            if (a + b + c).dot((b - a).cross(c - a)) < 0.0 {
                face.swap(1, 2);
            }
        }
        for _ in 0..subdivisions {
            let mut midpoints: BTreeMap<(u32, u32), u32> = BTreeMap::new();
            let mut next_tris = Vec::with_capacity(tris.len() * 4);
            let mut split = |u: u32, v: u32, verts: &mut Vec<DVec3>| -> u32 {
                *midpoints.entry((u.min(v), u.max(v))).or_insert_with(|| {
                    let mid = (verts[u as usize] + verts[v as usize]).normalize();
                    let idx = u32::try_from(verts.len()).expect("sphere vertex fits u32");
                    verts.push(mid);
                    idx
                })
            };
            for [a, b, c] in tris {
                let ab = split(a, b, &mut verts);
                let bc = split(b, c, &mut verts);
                let ca = split(c, a, &mut verts);
                next_tris.push([a, ab, ca]);
                next_tris.push([b, bc, ab]);
                next_tris.push([c, ca, bc]);
                next_tris.push([ab, bc, ca]);
            }
            tris = next_tris;
        }
        let positions = verts.into_iter().map(|v| v.as_vec3().to_array()).collect();
        (positions, tris)
    }

    #[test]
    fn removes_high_frequency_bump_on_grid() {
        let (mut positions, faces) = make_grid(7, 0.1);
        let center = 3 * 7 + 3;
        positions[center][2] = 0.05;
        let twins = identity_twins(positions.len());
        let weights = vec![1.0_f32; positions.len()];
        let params = FairParams {
            mode: FairMode::Cotangent,
            radius_m: 0.25,
            relax: 0.5,
            preserve_volume: 0.0,
            iterations: 1,
            fix_boundary: true,
        };
        let res = fair_mesh(&positions, &faces, &twins, &weights, params, None).expect("fair grid");
        let new_z = positions[center][2] + res.deltas[center][2];
        assert!(new_z > 0.0 && new_z < 0.025, "bump should smooth down, got {new_z}");
        assert!(is_zero(res.deltas[0]));
        assert!(is_zero(res.deltas[6]));
        assert!(res.stats.volume_delta_rel.is_none());
        assert!(res.stats.solver_residual < 1e-8);
    }

    #[test]
    fn volume_preservation_prevents_sphere_shrinkage_while_removing_spike() {
        let (positions, faces) = make_icosphere(2);
        let twins = identity_twins(positions.len());
        let weights = vec![1.0_f32; positions.len()];

        let shrink = fair_mesh(
            &positions,
            &faces,
            &twins,
            &weights,
            FairParams {
                mode: FairMode::Cotangent,
                radius_m: 0.25,
                relax: 0.5,
                preserve_volume: 0.0,
                iterations: 2,
                fix_boundary: true,
            },
            None,
        )
        .expect("shrink sphere");
        let preserved = fair_mesh(
            &positions,
            &faces,
            &twins,
            &weights,
            FairParams {
                mode: FairMode::Cotangent,
                radius_m: 0.25,
                relax: 0.5,
                preserve_volume: 1.0,
                iterations: 2,
                fix_boundary: true,
            },
            None,
        )
        .expect("preserved sphere");

        let rel_shrink = shrink.stats.volume_delta_rel.expect("closed sphere");
        let rel_preserved = preserved.stats.volume_delta_rel.expect("closed sphere");
        assert!(
            rel_shrink < -0.1,
            "expected clear shrinkage at preserve_volume=0, got {rel_shrink}"
        );
        assert!(
            rel_preserved.abs() < rel_shrink.abs() * 0.25,
            "preserve_volume=1 should retain volume: {rel_preserved} vs {rel_shrink}"
        );

        let mut spiked = positions;
        let spike_dir = Vec3::from(spiked[0]).normalize();
        spiked[0] = (Vec3::from(spiked[0]) + spike_dir * 0.15).to_array();
        let smoothed_spike = fair_mesh(
            &spiked,
            &faces,
            &twins,
            &weights,
            FairParams {
                mode: FairMode::Cotangent,
                radius_m: 0.25,
                relax: 0.5,
                preserve_volume: 1.0,
                iterations: 2,
                fix_boundary: true,
            },
            None,
        )
        .expect("smooth spiked sphere");
        let final_radius = (Vec3::from(spiked[0]) + Vec3::from(smoothed_spike.deltas[0])).length();
        assert!(
            final_radius < 1.08,
            "spike should be strongly damped even with preserve_volume=1, got r={final_radius}"
        );
    }

    #[test]
    fn uv_seam_weld_does_not_tear_and_respects_min_weight() {
        let (base_pos, base_faces) = make_grid(5, 0.1);
        let mut positions = base_pos;
        let mut twins = identity_twins(positions.len());
        let mut seam_dup = [0_u32; 5];
        for (y, slot) in seam_dup.iter_mut().enumerate() {
            let orig = u32::try_from(y * 5 + 2).expect("small index");
            let dup = u32::try_from(positions.len()).expect("small index");
            positions.push(positions[orig as usize]);
            twins.push(orig);
            *slot = dup;
        }
        let mut faces = Vec::new();
        for mut face in base_faces {
            let touches_right = face.iter().any(|&v| v % 5 > 2);
            if touches_right {
                for corner in &mut face {
                    if *corner % 5 == 2 {
                        *corner = seam_dup[(*corner / 5) as usize];
                    }
                }
            }
            faces.push(face);
        }
        let seam_orig = 2 * 5 + 2;
        let seam_copy = seam_dup[2] as usize;
        positions[seam_orig][2] = 0.05;
        positions[seam_copy][2] = 0.05;

        let params = FairParams {
            mode: FairMode::Cotangent,
            radius_m: 0.2,
            relax: 0.5,
            preserve_volume: 0.6,
            iterations: 1,
            fix_boundary: true,
        };
        let all_one = vec![1.0_f32; positions.len()];
        let welded = fair_mesh(&positions, &faces, &twins, &all_one, params, None).expect("welded seam");
        assert_eq!(
            welded.deltas[seam_orig].map(f32::to_bits),
            welded.deltas[seam_copy].map(f32::to_bits)
        );
        assert!(welded.deltas[seam_orig][2] < -0.01);

        let mut pinned_one_side = all_one;
        pinned_one_side[seam_copy] = 0.0;
        let pinned = fair_mesh(&positions, &faces, &twins, &pinned_one_side, params, None).expect("pinned seam");
        assert!(is_zero(pinned.deltas[seam_orig]));
        assert!(is_zero(pinned.deltas[seam_copy]));
    }

    #[test]
    fn open_boundary_fixed_vs_free() {
        let (mut positions, faces) = make_grid(5, 0.1);
        let border_mid = 2;
        positions[border_mid][2] = 0.05;
        let twins = identity_twins(positions.len());
        let weights = vec![1.0_f32; positions.len()];

        let fixed = fair_mesh(
            &positions,
            &faces,
            &twins,
            &weights,
            FairParams {
                mode: FairMode::Cotangent,
                radius_m: 0.2,
                relax: 0.5,
                preserve_volume: 0.0,
                iterations: 1,
                fix_boundary: true,
            },
            None,
        )
        .expect("fixed boundary");
        assert!(is_zero(fixed.deltas[border_mid]));

        let free = fair_mesh(
            &positions,
            &faces,
            &twins,
            &weights,
            FairParams {
                mode: FairMode::Cotangent,
                radius_m: 0.2,
                relax: 0.5,
                preserve_volume: 0.0,
                iterations: 1,
                fix_boundary: false,
            },
            None,
        )
        .expect("free boundary");
        assert!(free.deltas[border_mid][2] < -0.005);
    }

    #[test]
    fn masked_boundary_pins_zero_weight_vertices() {
        let (mut positions, faces) = make_grid(7, 0.1);
        for (idx, pos) in positions.iter_mut().enumerate() {
            if idx % 2 == 1 {
                pos[2] = 0.02;
            }
        }
        let twins = identity_twins(positions.len());
        let mut weights = vec![0.0_f32; positions.len()];
        for y in 2..=4 {
            for x in 2..=4 {
                weights[y * 7 + x] = 1.0;
            }
        }
        let res = fair_mesh(
            &positions,
            &faces,
            &twins,
            &weights,
            FairParams {
                mode: FairMode::Cotangent,
                radius_m: 0.2,
                relax: 0.5,
                preserve_volume: 0.6,
                iterations: 2,
                fix_boundary: true,
            },
            None,
        )
        .expect("masked fair");
        assert_eq!(res.stats.active, 9);
        assert!(res.stats.moved > 0);
        for (idx, &w) in weights.iter().enumerate() {
            if w <= 0.0 {
                assert!(is_zero(res.deltas[idx]));
            }
        }
    }

    #[test]
    fn zero_weight_zero_radius_and_validation() {
        let (mut positions, faces) = make_grid(5, 0.1);
        positions[12][2] = 0.05;
        let twins = identity_twins(positions.len());
        let ones = vec![1.0_f32; positions.len()];
        let zeros = vec![0.0_f32; positions.len()];

        for (w, radius_m, iterations) in [(&ones, 0.0, 2), (&ones, 0.2, 0), (&zeros, 0.2, 2)] {
            let res = fair_mesh(
                &positions,
                &faces,
                &twins,
                w,
                FairParams {
                    mode: FairMode::Cotangent,
                    radius_m,
                    relax: 0.5,
                    preserve_volume: 0.6,
                    iterations,
                    fix_boundary: true,
                },
                None,
            )
            .expect("no-op fair");
            assert_eq!(res.stats.moved, 0);
            assert!(res.deltas.iter().all(|&d| is_zero(d)));
        }

        assert!(
            fair_mesh(
                &positions,
                &faces,
                &twins,
                &ones,
                FairParams {
                    mode: FairMode::Cotangent,
                    radius_m: -0.1,
                    relax: 0.5,
                    preserve_volume: 0.6,
                    iterations: 1,
                    fix_boundary: true,
                },
                None,
            )
            .is_err()
        );
        assert!(
            fair_mesh(
                &positions,
                &faces,
                &twins,
                &ones,
                FairParams {
                    mode: FairMode::Cotangent,
                    radius_m: 0.1,
                    relax: 0.5,
                    preserve_volume: 1.5,
                    iterations: 1,
                    fix_boundary: true,
                },
                None,
            )
            .is_err()
        );
        let mut nan_w = ones;
        nan_w[0] = f32::NAN;
        assert!(
            fair_mesh(
                &positions,
                &faces,
                &twins,
                &nan_w,
                FairParams {
                    mode: FairMode::Cotangent,
                    radius_m: 0.1,
                    relax: 0.5,
                    preserve_volume: 0.6,
                    iterations: 1,
                    fix_boundary: true,
                },
                None,
            )
            .is_err()
        );
    }

    #[test]
    fn degenerate_triangles_produce_finite_deltas() {
        let (mut positions, mut faces) = make_grid(5, 0.1);
        positions[12][2] = 0.05;
        let base = u32::try_from(positions.len()).expect("small index");
        positions.push([2.0, 0.0, 0.0]);
        positions.push([2.0, 0.0, 0.0]);
        positions.push([2.0, 0.0, 0.0]);
        faces.push([base, base + 1, base + 2]);
        faces.push([0, 1, 2]);
        let twins = identity_twins(positions.len());
        let weights = vec![1.0_f32; positions.len()];
        let res = fair_mesh(
            &positions,
            &faces,
            &twins,
            &weights,
            FairParams {
                mode: FairMode::Cotangent,
                radius_m: 0.2,
                relax: 0.5,
                preserve_volume: 0.6,
                iterations: 2,
                fix_boundary: false,
            },
            None,
        )
        .expect("degenerate safe");
        assert!(res.deltas.iter().flatten().all(|coord| coord.is_finite()));
        assert!(is_zero(res.deltas[base as usize]));
        assert!(is_zero(res.deltas[(base + 1) as usize]));
        assert!(is_zero(res.deltas[(base + 2) as usize]));
    }

    fn make_quad_edges(side: u32) -> Vec<[u32; 2]> {
        let mut edges = Vec::new();
        for y in 0..(side - 1) {
            for x in 0..(side - 1) {
                let a = y * side + x;
                let b = a + 1;
                let c = a + side + 1;
                let d = a + side;
                edges.push([a, b]);
                edges.push([b, c]);
                edges.push([c, d]);
                edges.push([d, a]);
            }
        }
        edges
    }

    #[test]
    fn uniform_quad_grid_uses_only_four_neighbors() {
        let (mut positions, faces) = make_grid(5, 0.1);
        let edges = make_quad_edges(5);
        let center = 2 * 5 + 2;
        let diag = 5 + 1;
        positions[center][2] = 0.08;
        positions[diag][2] = 0.04;
        let twins = identity_twins(positions.len());
        let weights = vec![1.0_f32; positions.len()];
        let params = FairParams {
            mode: FairMode::Uniform,
            radius_m: 0.0,
            relax: 0.5,
            preserve_volume: 0.0,
            iterations: 1,
            fix_boundary: true,
        };

        let quad = fair_mesh(&positions, &faces, &twins, &weights, params, Some(&edges)).expect("uniform quad");
        let quad_z = positions[center][2] + quad.deltas[center][2];
        assert!(
            (quad_z - 0.04).abs() < 1e-6,
            "expected exact 4-neighbor average step to 0.04, got {quad_z}"
        );
        assert!(is_zero(quad.deltas[0]));
        assert_eq!(quad.stats.solver_iters, 1);
        assert!(quad.stats.solver_residual.abs() <= 0.0);

        let tri = fair_mesh(&positions, &faces, &twins, &weights, params, None).expect("uniform tri");
        let tri_z = positions[center][2] + tri.deltas[center][2];
        let expected_tri_z = 0.5_f32.mul_add(0.04 / 6.0 - 0.08, 0.08);
        assert!(
            (tri_z - expected_tri_z).abs() < 1e-6,
            "expected 6-neighbor triangle fallback {expected_tri_z}, got {tri_z}"
        );
        assert!(tri_z > quad_z + 0.002);
    }

    #[test]
    fn uniform_open_boundary_fixed_vs_free() {
        let (mut positions, faces) = make_grid(5, 0.1);
        let edges = make_quad_edges(5);
        let border_mid = 2;
        positions[border_mid][2] = 0.05;
        let twins = identity_twins(positions.len());
        let weights = vec![1.0_f32; positions.len()];

        let fixed = fair_mesh(
            &positions,
            &faces,
            &twins,
            &weights,
            FairParams {
                mode: FairMode::Uniform,
                radius_m: 0.0,
                relax: 0.5,
                preserve_volume: 0.0,
                iterations: 1,
                fix_boundary: true,
            },
            Some(&edges),
        )
        .expect("fixed boundary");
        assert!(is_zero(fixed.deltas[border_mid]));

        let free = fair_mesh(
            &positions,
            &faces,
            &twins,
            &weights,
            FairParams {
                mode: FairMode::Uniform,
                radius_m: 0.0,
                relax: 0.5,
                preserve_volume: 0.0,
                iterations: 1,
                fix_boundary: false,
            },
            Some(&edges),
        )
        .expect("free boundary");
        assert!((free.deltas[border_mid][2] + 0.025).abs() < 1e-6);
        assert!((free.deltas[border_mid][1] - (0.05_f32 / 3.0)).abs() < 1e-6);
    }

    #[test]
    fn uniform_weight_mask_pins_zero_and_scales_partial() {
        let (mut positions, faces) = make_grid(5, 0.1);
        let edges = make_quad_edges(5);
        let center = 2 * 5 + 2;
        positions[center][2] = 0.08;
        let twins = identity_twins(positions.len());
        let mut weights = vec![0.0_f32; positions.len()];
        let params = FairParams {
            mode: FairMode::Uniform,
            radius_m: 0.0,
            relax: 0.5,
            preserve_volume: 0.0,
            iterations: 1,
            fix_boundary: true,
        };

        let pinned = fair_mesh(&positions, &faces, &twins, &weights, params, Some(&edges)).expect("pinned");
        assert_eq!(pinned.stats.moved, 0);
        assert!(is_zero(pinned.deltas[center]));

        weights[center] = 0.25;
        let partial = fair_mesh(&positions, &faces, &twins, &weights, params, Some(&edges)).expect("partial");
        assert_eq!(partial.stats.active, 1);
        assert_eq!(partial.stats.moved, 1);
        assert!((partial.deltas[center][2] + 0.01).abs() < 1e-6);
        for (idx, &d) in partial.deltas.iter().enumerate() {
            if idx != center {
                assert!(is_zero(d));
            }
        }
    }

    #[test]
    fn uniform_uv_seam_twin_welding_stays_bit_identical() {
        let (base_pos, base_faces) = make_grid(5, 0.1);
        let base_edges = make_quad_edges(5);
        let mut positions = base_pos;
        let mut twins = identity_twins(positions.len());
        let mut seam_dup = [0_u32; 5];
        for (y, slot) in seam_dup.iter_mut().enumerate() {
            let orig = u32::try_from(y * 5 + 2).expect("small index");
            let dup = u32::try_from(positions.len()).expect("small index");
            positions.push(positions[orig as usize]);
            twins.push(orig);
            *slot = dup;
        }
        let mut faces = Vec::new();
        for mut face in base_faces {
            if face.iter().any(|&v| v % 5 > 2) {
                for corner in &mut face {
                    if *corner % 5 == 2 {
                        *corner = seam_dup[(*corner / 5) as usize];
                    }
                }
            }
            faces.push(face);
        }
        let mut edges = Vec::new();
        for mut edge in base_edges {
            if edge.iter().any(|&v| v % 5 > 2) {
                for corner in &mut edge {
                    if *corner % 5 == 2 {
                        *corner = seam_dup[(*corner / 5) as usize];
                    }
                }
            }
            edges.push(edge);
        }
        let seam_orig = 2 * 5 + 2;
        let seam_copy = seam_dup[2] as usize;
        positions[seam_orig][2] = 0.05;
        positions[seam_copy][2] = 0.05;

        let params = FairParams {
            mode: FairMode::Uniform,
            radius_m: 0.0,
            relax: 0.5,
            preserve_volume: 0.0,
            iterations: 1,
            fix_boundary: true,
        };
        let all_one = vec![1.0_f32; positions.len()];
        let welded = fair_mesh(&positions, &faces, &twins, &all_one, params, Some(&edges)).expect("welded uniform");
        assert_eq!(
            welded.deltas[seam_orig].map(f32::to_bits),
            welded.deltas[seam_copy].map(f32::to_bits)
        );
        assert!((welded.deltas[seam_orig][2] + 0.025).abs() < 1e-6);

        let mut pinned_one_side = all_one;
        pinned_one_side[seam_copy] = 0.0;
        let pinned =
            fair_mesh(&positions, &faces, &twins, &pinned_one_side, params, Some(&edges)).expect("pinned uniform seam");
        assert!(is_zero(pinned.deltas[seam_orig]));
        assert!(is_zero(pinned.deltas[seam_copy]));
    }

    #[test]
    fn uniform_volume_preservation_reduces_sphere_shrinkage() {
        let (positions, faces) = make_icosphere(2);
        let twins = identity_twins(positions.len());
        let weights = vec![1.0_f32; positions.len()];

        let shrink = fair_mesh(
            &positions,
            &faces,
            &twins,
            &weights,
            FairParams {
                mode: FairMode::Uniform,
                radius_m: 0.0,
                relax: 0.5,
                preserve_volume: 0.0,
                iterations: 2,
                fix_boundary: true,
            },
            None,
        )
        .expect("shrink uniform sphere");
        let preserved = fair_mesh(
            &positions,
            &faces,
            &twins,
            &weights,
            FairParams {
                mode: FairMode::Uniform,
                radius_m: 0.0,
                relax: 0.5,
                preserve_volume: 1.0,
                iterations: 2,
                fix_boundary: true,
            },
            None,
        )
        .expect("preserved uniform sphere");

        let rel_shrink = shrink.stats.volume_delta_rel.expect("closed sphere");
        let rel_preserved = preserved.stats.volume_delta_rel.expect("closed sphere");
        assert!(rel_shrink < -0.1, "expected clear shrinkage, got {rel_shrink}");
        assert!(
            rel_preserved.abs() < rel_shrink.abs() * 0.25,
            "preserve_volume=1 should retain volume: {rel_preserved} vs {rel_shrink}"
        );
    }

    #[test]
    fn uniform_validation_and_noop() {
        let (positions, faces) = make_grid(5, 0.1);
        let edges = make_quad_edges(5);
        let twins = identity_twins(positions.len());
        let ones = vec![1.0_f32; positions.len()];

        let noop = fair_mesh(
            &positions,
            &faces,
            &twins,
            &ones,
            FairParams {
                mode: FairMode::Uniform,
                radius_m: 0.0,
                relax: 0.0,
                preserve_volume: 0.6,
                iterations: 2,
                fix_boundary: true,
            },
            Some(&edges),
        )
        .expect("noop relax");
        assert_eq!(noop.stats.moved, 0);
        assert!(noop.deltas.iter().all(|&d| is_zero(d)));

        for bad_relax in [-0.1, 1.5, f64::NAN, f64::INFINITY] {
            assert!(
                fair_mesh(
                    &positions,
                    &faces,
                    &twins,
                    &ones,
                    FairParams {
                        mode: FairMode::Uniform,
                        radius_m: 0.0,
                        relax: bad_relax,
                        preserve_volume: 0.6,
                        iterations: 1,
                        fix_boundary: true,
                    },
                    Some(&edges),
                )
                .is_err()
            );
        }

        let bad_edges = [[0_u32, 999_u32]];
        assert!(
            fair_mesh(
                &positions,
                &faces,
                &twins,
                &ones,
                FairParams {
                    mode: FairMode::Uniform,
                    radius_m: 0.0,
                    relax: 0.5,
                    preserve_volume: 0.0,
                    iterations: 1,
                    fix_boundary: true,
                },
                Some(&bad_edges),
            )
            .is_err()
        );
    }

    #[test]
    fn uniform_high_relax_with_volume_preservation_stays_stable() {
        let (mut grid_pos, grid_faces) = make_grid(5, 0.1);
        let edges = make_quad_edges(5);
        for y in 1..4 {
            for x in 1..4 {
                grid_pos[y * 5 + x][2] = if (x + y) % 2 == 0 { 0.05 } else { -0.05 };
            }
        }
        let grid_twins = identity_twins(grid_pos.len());
        let grid_w = vec![1.0_f32; grid_pos.len()];

        let (mut spiked, sphere_faces) = make_icosphere(2);
        spiked[0] = (Vec3::from(spiked[0]) * 1.15).to_array();
        let sphere_twins = identity_twins(spiked.len());
        let sphere_w = vec![1.0_f32; spiked.len()];

        for preserve_volume in [0.6, 1.0] {
            let params = FairParams {
                mode: FairMode::Uniform,
                radius_m: 0.0,
                relax: 1.0,
                preserve_volume,
                iterations: 10,
                fix_boundary: true,
            };
            let grid_res =
                fair_mesh(&grid_pos, &grid_faces, &grid_twins, &grid_w, params, Some(&edges)).expect("stable grid");
            assert!(grid_res.deltas.iter().flatten().all(|c| c.is_finite()));
            let max_abs_z = grid_pos
                .iter()
                .zip(&grid_res.deltas)
                .map(|(p, d)| (p[2] + d[2]).abs())
                .fold(0.0_f32, f32::max);
            assert!(
                max_abs_z < 0.05,
                "checkerboard must contract at preserve_volume={preserve_volume}, got {max_abs_z}"
            );

            let sphere_res =
                fair_mesh(&spiked, &sphere_faces, &sphere_twins, &sphere_w, params, None).expect("stable sphere");
            assert!(sphere_res.deltas.iter().flatten().all(|c| c.is_finite()));
            let spike_r = (Vec3::from(spiked[0]) + Vec3::from(sphere_res.deltas[0])).length();
            assert!(
                spike_r < 1.15,
                "spike must damp at preserve_volume={preserve_volume}, got r={spike_r}"
            );
        }
    }
}
