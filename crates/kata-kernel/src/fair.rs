//! Volume-preserving local implicit mesh fairing on welded triangle meshes.

use glam::{DVec3, Vec3};
use serde::Serialize;

use crate::laplacian::{FreeLaplacian, Vec3PcgScratch, half_cot};

const ACTIVE_WEIGHT_EPS: f64 = 1e-6;
const MAX_COT_WEIGHT: f64 = 1e3;
const MIN_CLOSED_VOLUME: f64 = 1e-12;

/// Parameters controlling [`fair_mesh`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FairParams {
    /// Smoothing length scale in meters (`>= 0.0`). Zero is a no-op.
    pub radius_m: f64,
    /// Volume preservation factor in `[0.0, 1.0]` (`0.0` = implicit smoothing, `1.0` = full unshrink).
    pub preserve_volume: f64,
    /// Number of outer implicit fairing iterations (`0` is a no-op).
    pub iterations: usize,
    /// When `true`, open mesh boundary vertices are pinned regardless of weight.
    pub fix_boundary: bool,
}

/// Diagnostics reported by [`fair_mesh`].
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
    if positions.iter().flatten().any(|coord| !coord.is_finite()) {
        return Err("positions must be finite".into());
    }
    if !params.radius_m.is_finite() || params.radius_m < 0.0 {
        return Err("radius_m must be finite and non-negative".into());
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

/// Computes volume-preserving local implicit fairing deltas on a triangle mesh.
///
/// `twins` maps each vertex index to its canonical welded representative index (e.g., from position remap).
pub fn fair_mesh(
    positions: &[[f32; 3]],
    faces: &[[u32; 3]],
    twins: &[u32],
    weights: &[f32],
    params: FairParams,
) -> Result<FairResult, String> {
    validate_inputs(positions, faces, twins, weights, params)?;
    if params.radius_m == 0.0 || params.iterations == 0 || positions.is_empty() || faces.is_empty() {
        return Ok(FairResult {
            deltas: vec![[0.0; 3]; positions.len()],
            stats: FairStats::default(),
        });
    }

    let canon_weight = canonical_weights(twins, weights);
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

    let patch_count = u32::try_from(orig_pos.len()).unwrap_or(u32::MAX);
    let centroid = orig_pos.iter().copied().sum::<DVec3>() / f64::from(patch_count);
    let vol_before = patch_signed_volume(&orig_pos, &patch.local_tris, centroid);
    let vol_after = patch_signed_volume(&cur_pos, &patch.local_tris, centroid);
    let volume_delta_m3 = vol_after - vol_before;
    let volume_delta_rel = whole_mesh_closed_volume(positions, faces, twins).map(|vol0| volume_delta_m3 / vol0);

    let mut deltas = vec![[0.0_f32; 3]; positions.len()];
    let mut active = 0_usize;
    let mut moved = 0_usize;
    let mut moved_u32 = 0_u32;
    let mut max_m = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    for (i, &twin) in twins.iter().enumerate() {
        let local = patch.patch_local[twin as usize];
        if local != usize::MAX && ever_free[local] {
            active += 1;
            let delta = cur_pos[local] - orig_pos[local];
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

    Ok(FairResult {
        deltas,
        stats: FairStats {
            moved,
            active,
            max_m,
            rms_m,
            volume_delta_m3,
            volume_delta_rel,
            solver_iters: total_iters,
            solver_residual: max_residual,
        },
    })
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
            radius_m: 0.25,
            preserve_volume: 0.0,
            iterations: 1,
            fix_boundary: true,
        };
        let res = fair_mesh(&positions, &faces, &twins, &weights, params).expect("fair grid");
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
                radius_m: 0.25,
                preserve_volume: 0.0,
                iterations: 2,
                fix_boundary: true,
            },
        )
        .expect("shrink sphere");
        let preserved = fair_mesh(
            &positions,
            &faces,
            &twins,
            &weights,
            FairParams {
                radius_m: 0.25,
                preserve_volume: 1.0,
                iterations: 2,
                fix_boundary: true,
            },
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
                radius_m: 0.25,
                preserve_volume: 1.0,
                iterations: 2,
                fix_boundary: true,
            },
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
            radius_m: 0.2,
            preserve_volume: 0.6,
            iterations: 1,
            fix_boundary: true,
        };
        let all_one = vec![1.0_f32; positions.len()];
        let welded = fair_mesh(&positions, &faces, &twins, &all_one, params).expect("welded seam");
        assert_eq!(
            welded.deltas[seam_orig].map(f32::to_bits),
            welded.deltas[seam_copy].map(f32::to_bits)
        );
        assert!(welded.deltas[seam_orig][2] < -0.01);

        let mut pinned_one_side = all_one;
        pinned_one_side[seam_copy] = 0.0;
        let pinned = fair_mesh(&positions, &faces, &twins, &pinned_one_side, params).expect("pinned seam");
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
                radius_m: 0.2,
                preserve_volume: 0.0,
                iterations: 1,
                fix_boundary: true,
            },
        )
        .expect("fixed boundary");
        assert!(is_zero(fixed.deltas[border_mid]));

        let free = fair_mesh(
            &positions,
            &faces,
            &twins,
            &weights,
            FairParams {
                radius_m: 0.2,
                preserve_volume: 0.0,
                iterations: 1,
                fix_boundary: false,
            },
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
                radius_m: 0.2,
                preserve_volume: 0.6,
                iterations: 2,
                fix_boundary: true,
            },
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
                    radius_m,
                    preserve_volume: 0.6,
                    iterations,
                    fix_boundary: true,
                },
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
                    radius_m: -0.1,
                    preserve_volume: 0.6,
                    iterations: 1,
                    fix_boundary: true,
                },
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
                    radius_m: 0.1,
                    preserve_volume: 1.5,
                    iterations: 1,
                    fix_boundary: true,
                },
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
                    radius_m: 0.1,
                    preserve_volume: 0.6,
                    iterations: 1,
                    fix_boundary: true,
                },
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
                radius_m: 0.2,
                preserve_volume: 0.6,
                iterations: 2,
                fix_boundary: false,
            },
        )
        .expect("degenerate safe");
        assert!(res.deltas.iter().flatten().all(|coord| coord.is_finite()));
        assert!(is_zero(res.deltas[base as usize]));
        assert!(is_zero(res.deltas[(base + 1) as usize]));
        assert!(is_zero(res.deltas[(base + 2) as usize]));
    }
}
