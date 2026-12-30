use glam::{DVec3, Vec3};

use kata_lib::laplacian::{FreeLaplacian, Vec3PcgScratch, half_cot};

use super::{
    ACTIVE_WEIGHT_EPS, FairParams, FairResult, FairStats, WeightedTri, finalize_result, push_polygon_weighted_tris,
    volume_deltas,
};

const MAX_COT_WEIGHT: f64 = 1e3;

struct LocalPatch {
    patch_verts: Vec<usize>,
    patch_local: Vec<usize>,
    local_tris: Vec<WeightedTri>,
    local_weight: Vec<f64>,
    local_active: Vec<bool>,
}

fn pin_open_boundaries(patch_polys: &[&[usize]], is_active: &mut [bool]) {
    let mut edges: Vec<(usize, usize)> = Vec::new();
    for poly in patch_polys {
        let k = poly.len();
        for i in 0..k {
            let a = poly[i];
            let b = poly[(i + 1) % k];
            if a != b {
                edges.push((a.min(b), a.max(b)));
            }
        }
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

fn extract_patch(
    polys: &[Vec<usize>],
    num_verts: usize,
    canon_weight: &[f64],
    fix_boundary: bool,
) -> Option<LocalPatch> {
    let mut is_active: Vec<bool> = canon_weight.iter().map(|&w| w > ACTIVE_WEIGHT_EPS).collect();
    let mut patch_polys: Vec<&[usize]> = polys
        .iter()
        .filter(|poly| poly.iter().any(|&v| is_active[v]))
        .map(Vec::as_slice)
        .collect();
    if patch_polys.is_empty() {
        return None;
    }
    if fix_boundary {
        pin_open_boundaries(&patch_polys, &mut is_active);
        patch_polys.retain(|poly| poly.iter().any(|&v| is_active[v]));
        if patch_polys.is_empty() {
            return None;
        }
    }
    let mut patch_verts: Vec<usize> = Vec::with_capacity(patch_polys.len() * 4);
    for poly in &patch_polys {
        patch_verts.extend_from_slice(poly);
    }
    patch_verts.sort_unstable();
    patch_verts.dedup();

    let mut patch_local = vec![usize::MAX; num_verts];
    for (local, &canon) in patch_verts.iter().enumerate() {
        patch_local[canon] = local;
    }
    let mut local_tris = Vec::with_capacity(patch_polys.len() * 2);
    let mut local_poly = Vec::new();
    for poly in patch_polys {
        local_poly.clear();
        local_poly.extend(poly.iter().map(|&canon| patch_local[canon]));
        push_polygon_weighted_tris(&local_poly, &mut local_tris);
    }
    if local_tris.is_empty() {
        return None;
    }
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

fn build_cotangent_system(positions: &[DVec3], local_tris: &[WeightedTri]) -> (Vec<f64>, Vec<(usize, usize, f64)>) {
    let mut areas = vec![0.0_f64; positions.len()];
    let mut raw_edges: Vec<(usize, usize, f64)> = Vec::with_capacity(local_tris.len() * 3);
    for &WeightedTri {
        verts: [la, lb, lc],
        scale,
    } in local_tris
    {
        let pa = positions[la];
        let pb = positions[lb];
        let pc = positions[lc];
        let tri_area = 0.5 * (pb - pa).cross(pc - pa).length();
        if tri_area.is_finite() && tri_area > 0.0 {
            let third = scale * (tri_area / 3.0);
            areas[la] += third;
            areas[lb] += third;
            areas[lc] += third;
        }
        push_undirected(&mut raw_edges, lb, lc, scale * half_cot(pb - pa, pc - pa));
        push_undirected(&mut raw_edges, lc, la, scale * half_cot(pc - pb, pa - pb));
        push_undirected(&mut raw_edges, la, lb, scale * half_cot(pa - pc, pb - pc));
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

pub(super) fn fair_cotangent(
    positions: &[[f32; 3]],
    polys: &[Vec<usize>],
    twins: &[u32],
    canon_weight: &[f64],
    params: FairParams,
) -> FairResult {
    let Some(patch) = extract_patch(polys, twins.len(), canon_weight, params.fix_boundary) else {
        return FairResult {
            deltas: vec![[0.0; 3]; positions.len()],
            stats: FairStats::default(),
        };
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

    let volume = volume_deltas(positions, polys, &orig_pos, &cur_pos, &patch.local_tris);
    finalize_result(
        twins,
        &orig_pos,
        &cur_pos,
        |canon| {
            let local = patch.patch_local[canon];
            (local != usize::MAX && ever_free[local]).then_some(local)
        },
        volume,
        (total_iters, max_residual),
    )
}
