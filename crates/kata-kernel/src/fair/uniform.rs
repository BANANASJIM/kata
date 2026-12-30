use glam::{DVec3, Vec3};
use kata_lib::laplacian::WeightedTri;

use super::{
    ACTIVE_WEIGHT_EPS, FairParams, FairResult, FairStats, finalize_result, push_polygon_weighted_tris, volume_deltas,
};

fn build_uniform_adjacency(num_verts: usize, polys: &[Vec<usize>]) -> (Vec<Vec<usize>>, Vec<bool>) {
    let mut raw: Vec<(usize, usize)> = Vec::new();
    for poly in polys {
        let k = poly.len();
        for i in 0..k {
            let a = poly[i];
            let b = poly[(i + 1) % k];
            if a != b {
                raw.push((a.min(b), a.max(b)));
            }
        }
    }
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

/// Runs explicit simultaneous Jacobi uniform 1-ring relaxation with optional Taubin unshrink.
///
/// Reports `solver_iters` as the outer explicit iteration count and `solver_residual` as `0.0`.
pub(super) fn fair_uniform(
    positions: &[[f32; 3]],
    polys: &[Vec<usize>],
    twins: &[u32],
    canon_weight: &[f64],
    params: FairParams,
) -> FairResult {
    let (adj, is_boundary) = build_uniform_adjacency(positions.len(), polys);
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

    let mut touched_tris: Vec<WeightedTri> = Vec::new();
    for poly in polys {
        if poly.iter().any(|&v| is_active[v]) {
            push_polygon_weighted_tris(poly, &mut touched_tris);
        }
    }
    let volume = volume_deltas(positions, polys, &orig_pos, &cur_pos, &touched_tris);
    finalize_result(
        twins,
        &orig_pos,
        &cur_pos,
        |canon| is_active[canon].then_some(canon),
        volume,
        (params.iterations, 0.0),
    )
}
