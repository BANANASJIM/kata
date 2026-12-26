//! Confidence-gated harmonic cotangent-Laplacian skin weight transfer.
//!
//! Filters closest-surface correspondences by bounding-box distance ratio and normal
//! alignment, solves harmonic (`L w = 0`) cotangent-Laplacian inpainting from confident
//! vertices (with graph-Laplacian fallback on non-manifold edges, guaranteeing the `[0, 1]`
//! discrete maximum principle), and packs strictly non-negative top-k unit rows.

use std::collections::{BTreeMap, BTreeSet, VecDeque};

use glam::{DVec3, Vec3};
use kata_kernel::laplacian::{FreeLaplacian, PcgScratch, half_cot};
use kata_kernel::weights::{self, Weights};
use kata_lib::mesh::position_remap;
use kata_lib::project::Projector;
use kata_model::Mesh;

const NORMAL_EPS: f64 = 1e-12;
const MIN_COT_FACTOR: f64 = 1e-6;

#[derive(Clone, Copy, Debug)]
pub struct RobustTransferParams {
    pub limit: usize,
    pub max_distance_ratio: f64,
    pub max_normal_angle_deg: f64,
}

impl Default for RobustTransferParams {
    fn default() -> Self {
        Self {
            limit: weights::INFLUENCES,
            max_distance_ratio: 0.05,
            max_normal_angle_deg: 30.0,
        }
    }
}

#[derive(Debug)]
pub struct RobustTransferResult {
    pub rows: Vec<Weights>,
    pub confident_vertices: usize,
    pub inpainted_vertices: usize,
    pub fallback_vertices: usize,
    pub confidence_ratio: f64,
    pub distances: Vec<f32>,
    pub max_inpaint_residual: f64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum VertexStatus {
    Confident,
    Inpainted,
    Fallback,
}

fn validate_params(source: &Mesh, params: &RobustTransferParams) -> Result<(), String> {
    if source.joints.is_none() || source.weights.is_none() {
        return Err("weight transfer needs source joints and weights".into());
    }
    if !(1..=weights::INFLUENCES).contains(&params.limit) {
        return Err(format!(
            "limit must be in 1..={}, got {}",
            weights::INFLUENCES,
            params.limit
        ));
    }
    if !params.max_distance_ratio.is_finite() || params.max_distance_ratio < 0.0 {
        return Err(format!(
            "max_distance_ratio must be finite and >= 0, got {}",
            params.max_distance_ratio
        ));
    }
    if !params.max_normal_angle_deg.is_finite() || !(0.0..=180.0).contains(&params.max_normal_angle_deg) {
        return Err(format!(
            "max_normal_angle_deg must be finite in [0, 180], got {}",
            params.max_normal_angle_deg
        ));
    }
    Ok(())
}

fn canonical_map(positions: &[[f32; 3]]) -> (Vec<usize>, Vec<[f32; 3]>) {
    let twins = position_remap(positions);
    let mut canon_of = vec![0_usize; positions.len()];
    let mut rep_positions = Vec::new();
    let mut twin_to_canon: BTreeMap<u32, usize> = BTreeMap::new();
    for (v, &t) in twins.iter().enumerate() {
        let cid = *twin_to_canon.entry(t).or_insert_with(|| {
            let next = rep_positions.len();
            rep_positions.push(positions[t as usize]);
            next
        });
        canon_of[v] = cid;
    }
    (canon_of, rep_positions)
}

fn area_weighted_vertex_normals(
    positions: &[[f32; 3]],
    canon_of: &[usize],
    n_canon: usize,
    triangles: &[[u32; 3]],
) -> Vec<DVec3> {
    let mut accum = vec![DVec3::ZERO; n_canon];
    for &[a, b, c] in triangles {
        let pa = Vec3::from(positions[a as usize]).as_dvec3();
        let pb = Vec3::from(positions[b as usize]).as_dvec3();
        let pc = Vec3::from(positions[c as usize]).as_dvec3();
        let n = (pb - pa).cross(pc - pa);
        if n.length_squared() > NORMAL_EPS * NORMAL_EPS {
            accum[canon_of[a as usize]] += n;
            accum[canon_of[b as usize]] += n;
            accum[canon_of[c as usize]] += n;
        }
    }
    accum
        .into_iter()
        .map(|n| n.try_normalize().unwrap_or(DVec3::ZERO))
        .collect()
}

fn bbox_diagonal(positions: &[[f32; 3]]) -> f64 {
    let mut min_p = DVec3::splat(f64::INFINITY);
    let mut max_p = DVec3::splat(f64::NEG_INFINITY);
    for &p in positions {
        let v = Vec3::from(p).as_dvec3();
        min_p = min_p.min(v);
        max_p = max_p.max(v);
    }
    if min_p.is_finite() && max_p.is_finite() {
        (max_p - min_p).length()
    } else {
        0.0
    }
}

fn build_laplacian_edges(
    canon_pos: &[[f32; 3]],
    canon_of: &[usize],
    target_triangles: &[[u32; 3]],
) -> Vec<(usize, usize, f64)> {
    let mut edge_stats: BTreeMap<(usize, usize), (usize, f64)> = BTreeMap::new();
    for &[a, b, c] in target_triangles {
        let [ca, cb, cc] = [canon_of[a as usize], canon_of[b as usize], canon_of[c as usize]];
        if ca == cb || cb == cc || cc == ca {
            continue;
        }
        let pa = Vec3::from(canon_pos[ca]).as_dvec3();
        let pb = Vec3::from(canon_pos[cb]).as_dvec3();
        let pc = Vec3::from(canon_pos[cc]).as_dvec3();
        let tri_edges = [
            (cb, cc, half_cot(pb - pa, pc - pa)),
            (cc, ca, half_cot(pc - pb, pa - pb)),
            (ca, cb, half_cot(pa - pc, pb - pc)),
        ];
        for (u, v, cot) in tri_edges {
            let key = if u < v { (u, v) } else { (v, u) };
            let entry = edge_stats.entry(key).or_insert((0, 0.0));
            entry.0 += 1;
            entry.1 += cot;
        }
    }
    let mut pos_sum = 0.0_f64;
    let mut pos_count = 0_usize;
    for &(count, cot) in edge_stats.values() {
        if count <= 2 && cot > 0.0 && cot.is_finite() {
            pos_sum += cot;
            pos_count += 1;
        }
    }
    #[allow(clippy::cast_precision_loss)]
    let fallback_w = if pos_count > 0 {
        (pos_sum / pos_count as f64).max(1e-6)
    } else {
        1.0
    };
    let min_w = MIN_COT_FACTOR * fallback_w;
    edge_stats
        .into_iter()
        .map(|((u, v), (count, cot))| {
            let weight = if count <= 2 && cot.is_finite() {
                cot.max(min_w)
            } else {
                fallback_w
            };
            (u, v, weight)
        })
        .collect()
}

fn connected_components(n_canon: usize, edges: &[(usize, usize, f64)]) -> Vec<Vec<usize>> {
    let mut adj = vec![Vec::new(); n_canon];
    for &(u, v, _) in edges {
        adj[u].push(v);
        adj[v].push(u);
    }
    let mut visited = vec![false; n_canon];
    let mut comps = Vec::new();
    let mut queue = VecDeque::new();
    for seed in 0..n_canon {
        if visited[seed] {
            continue;
        }
        visited[seed] = true;
        queue.push_back(seed);
        let mut comp = Vec::new();
        while let Some(u) = queue.pop_front() {
            comp.push(u);
            for &v in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    queue.push_back(v);
                }
            }
        }
        comp.sort_unstable();
        comps.push(comp);
    }
    comps
}

struct ConfidenceEval {
    closest_weights: Vec<Vec<(u16, f64)>>,
    is_confident: Vec<bool>,
    distances: Vec<f32>,
}

#[allow(clippy::too_many_arguments)]
fn evaluate_confidence(
    source: &Mesh,
    selected_source_tris: &[[u32; 3]],
    projector: &Projector,
    tgt_canon_pos: &[[f32; 3]],
    tgt_vnormals: &[DVec3],
    has_target_faces: bool,
    diag: f64,
    params: &RobustTransferParams,
) -> Result<ConfidenceEval, String> {
    let (src_canon_of, src_canon_pos) = canonical_map(&source.positions);
    let src_vnormals = area_weighted_vertex_normals(
        &source.positions,
        &src_canon_of,
        src_canon_pos.len(),
        selected_source_tris,
    );
    let max_distance = params.max_distance_ratio * diag;
    let min_normal_dot = params.max_normal_angle_deg.to_radians().cos();

    let mut closest_weights = Vec::with_capacity(tgt_canon_pos.len());
    let mut distances = Vec::with_capacity(tgt_canon_pos.len());
    let mut is_confident = vec![false; tgt_canon_pos.len()];

    for (c, &pos) in tgt_canon_pos.iter().enumerate() {
        let hit = projector.closest(pos);
        let raw = weights::interpolate(source, hit.anchor)?;
        let norm_w: Vec<(u16, f64)> = weights::normalized(raw.into_iter())
            .into_iter()
            .map(|(j, w)| (j, f64::from(w)))
            .collect();

        let face = source.indices[hit.anchor.face as usize];
        let bary = hit.anchor.barycentric;
        let interp_src_n = src_vnormals[src_canon_of[face[0] as usize]] * f64::from(bary[0])
            + src_vnormals[src_canon_of[face[1] as usize]] * f64::from(bary[1])
            + src_vnormals[src_canon_of[face[2] as usize]] * f64::from(bary[2]);
        let src_n = interp_src_n.try_normalize().or_else(|| {
            let p0 = Vec3::from(source.positions[face[0] as usize]).as_dvec3();
            let p1 = Vec3::from(source.positions[face[1] as usize]).as_dvec3();
            let p2 = Vec3::from(source.positions[face[2] as usize]).as_dvec3();
            (p1 - p0).cross(p2 - p0).try_normalize()
        });

        distances.push(hit.distance);
        let dist_ok = f64::from(hit.distance) <= max_distance + 1e-12;
        let normal_ok = if !has_target_faces {
            true
        } else if let (Some(nt), Some(ns)) = (tgt_vnormals[c].try_normalize(), src_n) {
            nt.dot(ns) >= min_normal_dot - 1e-12
        } else {
            params.max_normal_angle_deg >= 180.0 - 1e-9
        };
        is_confident[c] = dist_ok && normal_ok && !norm_w.is_empty();
        closest_weights.push(norm_w);
    }

    Ok(ConfidenceEval {
        closest_weights,
        is_confident,
        distances,
    })
}

fn inpaint_component(
    comp: &[usize],
    edges: &[(usize, usize, f64)],
    eval: &ConfidenceEval,
    canon_weights: &mut [Vec<(u16, f64)>],
    status: &mut [VertexStatus],
) -> f64 {
    let mut local_of = BTreeMap::new();
    let mut free_of = Vec::with_capacity(comp.len());
    let mut free_globals = Vec::new();
    let mut active_joints = BTreeSet::new();
    let mut n_conf = 0_usize;

    for (local_idx, &global_c) in comp.iter().enumerate() {
        local_of.insert(global_c, local_idx);
        if eval.is_confident[global_c] {
            n_conf += 1;
            free_of.push(None);
            for &(j, w) in &eval.closest_weights[global_c] {
                if w > 0.0 {
                    active_joints.insert(j);
                }
            }
        } else {
            free_of.push(Some(free_globals.len()));
            free_globals.push(global_c);
        }
    }

    if n_conf == 0 {
        for &global_c in comp {
            canon_weights[global_c].clone_from(&eval.closest_weights[global_c]);
            status[global_c] = VertexStatus::Fallback;
        }
        return 0.0;
    }

    for &global_c in comp {
        if eval.is_confident[global_c] {
            canon_weights[global_c].clone_from(&eval.closest_weights[global_c]);
            status[global_c] = VertexStatus::Confident;
        } else {
            status[global_c] = VertexStatus::Inpainted;
        }
    }

    let n_free = free_globals.len();
    if n_free == 0 {
        return 0.0;
    }

    let mut local_edges: Vec<(usize, usize, f64)> = edges
        .iter()
        .map(|&(u, v, w)| {
            let (lu, lv) = (local_of[&u], local_of[&v]);
            if lu < lv { (lu, lv, w) } else { (lv, lu, w) }
        })
        .collect();
    local_edges.sort_unstable_by_key(|&(u, v, _)| (u, v));

    let lap = FreeLaplacian::build(&local_edges, &free_of, n_free, None);
    let mut scratch = PcgScratch::new(n_free);
    let mut boundary = vec![0.0_f64; comp.len()];
    let mut rhs = vec![0.0_f64; n_free];
    let mut sol = vec![0.0_f64; n_free];
    let mut max_residual = 0.0_f64;

    for joint in active_joints {
        boundary.fill(0.0);
        for (local_idx, &global_c) in comp.iter().enumerate() {
            if eval.is_confident[global_c]
                && let Some(&(_, w)) = eval.closest_weights[global_c].iter().find(|&&(j, _)| j == joint)
            {
                boundary[local_idx] = w;
            }
        }
        for (row, rhs_slot) in rhs.iter_mut().enumerate() {
            *rhs_slot = lap
                .pin_neighbors(row)
                .fold(0.0_f64, |acc, (pin, w)| w.mul_add(boundary[pin], acc));
        }
        let pcg = lap.solve_pcg(&rhs, &mut sol, &mut scratch);
        if !pcg.rel_residual.is_finite() {
            continue;
        }
        max_residual = max_residual.max(pcg.rel_residual);
        for (free_row, &val) in sol.iter().enumerate() {
            if val > 1e-12 && val.is_finite() {
                canon_weights[free_globals[free_row]].push((joint, val));
            }
        }
    }
    for &global_c in &free_globals {
        let sum: f64 = canon_weights[global_c].iter().map(|&(_, w)| w).sum();
        if canon_weights[global_c].is_empty() || sum <= 0.0 || !sum.is_finite() {
            canon_weights[global_c].clone_from(&eval.closest_weights[global_c]);
            status[global_c] = VertexStatus::Fallback;
        } else {
            for (_, w) in &mut canon_weights[global_c] {
                *w /= sum;
            }
        }
    }
    max_residual
}

fn pack_transfer_rows(
    tgt_canon_of: &[usize],
    status: &[VertexStatus],
    canon_weights: &[Vec<(u16, f64)>],
    eval: &ConfidenceEval,
    limit: usize,
    max_inpaint_residual: f64,
) -> Result<RobustTransferResult, String> {
    let mut rows = Vec::with_capacity(tgt_canon_of.len());
    let mut confident_vertices = 0_usize;
    let mut inpainted_vertices = 0_usize;
    let mut fallback_vertices = 0_usize;
    for &c in tgt_canon_of {
        match status[c] {
            VertexStatus::Confident => confident_vertices += 1,
            VertexStatus::Inpainted => inpainted_vertices += 1,
            VertexStatus::Fallback => fallback_vertices += 1,
        }
        let source_row = if canon_weights[c].is_empty() {
            &eval.closest_weights[c]
        } else {
            &canon_weights[c]
        };
        #[allow(clippy::cast_possible_truncation)]
        let packed = weights::pack_row(source_row.iter().map(|&(j, w)| (j, w.max(0.0) as f32)), limit)
            .map_err(|e| e.to_string())?;
        rows.push(packed);
    }
    #[allow(clippy::cast_precision_loss)]
    let confidence_ratio = confident_vertices as f64 / tgt_canon_of.len() as f64;
    Ok(RobustTransferResult {
        rows,
        confident_vertices,
        inpainted_vertices,
        fallback_vertices,
        confidence_ratio,
        distances: tgt_canon_of.iter().map(|&c| eval.distances[c]).collect(),
        max_inpaint_residual,
    })
}

/// Transfers skin weights from `source` to a target mesh using confidence gating and harmonic
/// (`L w = 0`) cotangent-Laplacian inpainting (with graph-Laplacian fallback on non-manifold edges).
pub fn robust_transfer_weights(
    source: &Mesh,
    source_faces: &[u32],
    target_positions: &[[f32; 3]],
    target_triangles: &[[u32; 3]],
    params: &RobustTransferParams,
) -> Result<RobustTransferResult, String> {
    validate_params(source, params)?;
    if target_positions.is_empty() {
        return Ok(RobustTransferResult {
            rows: Vec::new(),
            confident_vertices: 0,
            inpainted_vertices: 0,
            fallback_vertices: 0,
            confidence_ratio: 1.0,
            distances: Vec::new(),
            max_inpaint_residual: 0.0,
        });
    }

    let selected_source_tris: Vec<[u32; 3]> = source_faces
        .iter()
        .map(|&idx| {
            source
                .indices
                .get(idx as usize)
                .copied()
                .ok_or_else(|| format!("invalid source triangle index {idx}"))
        })
        .collect::<Result<_, _>>()?;
    let projector = Projector::from_triangles(
        &source.positions,
        selected_source_tris.clone(),
        Some(source_faces.to_vec().into()),
    )?;

    let (tgt_canon_of, tgt_canon_pos) = canonical_map(target_positions);
    let n_canon = tgt_canon_pos.len();
    for &[a, b, c] in target_triangles {
        if a as usize >= target_positions.len()
            || b as usize >= target_positions.len()
            || c as usize >= target_positions.len()
        {
            return Err(format!("target triangle [{a}, {b}, {c}] out of bounds"));
        }
    }
    let tgt_vnormals = area_weighted_vertex_normals(target_positions, &tgt_canon_of, n_canon, target_triangles);
    let eval = evaluate_confidence(
        source,
        &selected_source_tris,
        &projector,
        &tgt_canon_pos,
        &tgt_vnormals,
        !target_triangles.is_empty(),
        bbox_diagonal(target_positions),
        params,
    )?;

    let edges = build_laplacian_edges(&tgt_canon_pos, &tgt_canon_of, target_triangles);
    let comps = connected_components(n_canon, &edges);
    let mut comp_of = vec![0_usize; n_canon];
    for (ci, comp) in comps.iter().enumerate() {
        for &c in comp {
            comp_of[c] = ci;
        }
    }
    let mut comp_edges: Vec<Vec<(usize, usize, f64)>> = vec![Vec::new(); comps.len()];
    for &(u, v, w) in &edges {
        let ci = comp_of[u];
        if comp_of[v] == ci {
            comp_edges[ci].push((u, v, w));
        }
    }

    let mut canon_weights: Vec<Vec<(u16, f64)>> = vec![Vec::new(); n_canon];
    let mut status = vec![VertexStatus::Fallback; n_canon];
    let mut max_inpaint_residual = 0.0_f64;
    for (ci, comp) in comps.iter().enumerate() {
        let residual = inpaint_component(comp, &comp_edges[ci], &eval, &mut canon_weights, &mut status);
        max_inpaint_residual = max_inpaint_residual.max(residual);
    }

    pack_transfer_rows(
        &tgt_canon_of,
        &status,
        &canon_weights,
        &eval,
        params.limit,
        max_inpaint_residual,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use kata_model::skin_columns;

    fn cylinder_mesh(
        cx: f32,
        radius: f32,
        y0: f32,
        y1: f32,
        rings: usize,
        segs: usize,
    ) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
        let mut pos = Vec::new();
        let mut tris = Vec::new();
        for r in 0..=rings {
            #[allow(clippy::cast_precision_loss)]
            let t = r as f32 / rings as f32;
            let y = t.mul_add(y1 - y0, y0);
            for s in 0..segs {
                #[allow(clippy::cast_precision_loss)]
                let a = std::f32::consts::TAU * s as f32 / segs as f32;
                pos.push([radius.mul_add(a.cos(), cx), y, radius * a.sin()]);
            }
        }
        for r in 0..rings {
            for s in 0..segs {
                let sn = (s + 1) % segs;
                let a = u32::try_from(r * segs + s).expect("u32");
                let b = u32::try_from(r * segs + sn).expect("u32");
                let c = u32::try_from((r + 1) * segs + sn).expect("u32");
                let d = u32::try_from((r + 1) * segs + s).expect("u32");
                tris.push([a, d, c]);
                tris.push([a, c, b]);
            }
        }
        (pos, tris)
    }

    #[test]
    fn robust_transfer_prevents_cross_leg_bleed_and_inpaints_smoothly() {
        let (p_pelvis, t_pelvis) = cylinder_mesh(0.0, 0.20, 0.70, 1.00, 3, 24);
        let (p_left, t_left) = cylinder_mesh(-0.12, 0.06, 0.0, 0.65, 6, 16);
        let (p_right, t_right) = cylinder_mesh(0.12, 0.06, 0.0, 0.65, 6, 16);

        let mut src_pos = Vec::new();
        let mut src_tris = Vec::new();
        let mut src_rows = Vec::new();

        let base_l = u32::try_from(p_pelvis.len()).expect("u32");
        src_pos.extend(&p_pelvis);
        src_tris.extend(&t_pelvis);
        src_rows.extend(std::iter::repeat_n(vec![(0_u16, 1.0_f32)], p_pelvis.len()));

        let base_r = u32::try_from(src_pos.len() + p_left.len()).expect("u32");
        src_pos.extend(&p_left);
        src_tris.extend(t_left.iter().map(|t| t.map(|v| v + base_l)));
        src_rows.extend(std::iter::repeat_n(vec![(1_u16, 1.0_f32)], p_left.len()));

        src_pos.extend(&p_right);
        src_tris.extend(t_right.iter().map(|t| t.map(|v| v + base_r)));
        src_rows.extend(std::iter::repeat_n(vec![(2_u16, 1.0_f32)], p_right.len()));

        let (joints, weights) = skin_columns(src_rows, 4);
        let source = Mesh {
            positions: src_pos.into(),
            indices: src_tris.into(),
            joints: Some(joints),
            weights: Some(weights),
            ..Mesh::default()
        };

        let rings = 8;
        let segs = 24;
        let mut skirt_pos = Vec::new();
        let mut skirt_tris = Vec::new();
        for r in 0..=rings {
            #[allow(clippy::cast_precision_loss)]
            let t = r as f32 / rings as f32;
            let y = t.mul_add(0.95 - 0.25, 0.25);
            let rad = if y >= 0.72 {
                0.205
            } else {
                (0.72 - y).mul_add(0.32, 0.205)
            };
            for s in 0..segs {
                #[allow(clippy::cast_precision_loss)]
                let a = std::f32::consts::TAU * s as f32 / segs as f32;
                skirt_pos.push([rad * a.cos(), y, rad * a.sin()]);
            }
        }
        for r in 0..rings {
            for s in 0..segs {
                let sn = (s + 1) % segs;
                let a = u32::try_from(r * segs + s).expect("u32");
                let b = u32::try_from(r * segs + sn).expect("u32");
                let c = u32::try_from((r + 1) * segs + sn).expect("u32");
                let d = u32::try_from((r + 1) * segs + s).expect("u32");
                skirt_tris.push([a, d, c]);
                skirt_tris.push([a, c, b]);
            }
        }

        let all_faces: Vec<u32> = (0..u32::try_from(source.indices.len()).expect("u32")).collect();
        let result = robust_transfer_weights(
            &source,
            &all_faces,
            &skirt_pos,
            &skirt_tris,
            &RobustTransferParams {
                limit: 4,
                max_distance_ratio: 0.05,
                max_normal_angle_deg: 30.0,
            },
        )
        .expect("robust transfer");

        assert!(result.confident_vertices > 0);
        assert!(result.inpainted_vertices > 0);
        assert_eq!(result.fallback_vertices, 0);
        assert!(result.confidence_ratio > 0.0 && result.confidence_ratio < 1.0);
        assert!(result.max_inpaint_residual < 1e-6);

        for row in &result.rows {
            let sum: f32 = row.weights.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5, "unit sum violated: {sum}");
            assert!(row.weights.iter().all(|&w| w >= 0.0));
            let leg_weight: f32 = row
                .joints
                .iter()
                .zip(&row.weights)
                .filter(|&(&j, _)| j == 1 || j == 2)
                .map(|(_, &w)| w)
                .sum();
            assert!(leg_weight < 1e-5, "unexpected leg bleed: {leg_weight}");
        }
    }

    #[test]
    fn robust_transfer_handles_non_manifold_edge_fallback() {
        let src_pos = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.5, 1.0, 0.0]];
        let src_tris = vec![[0, 1, 2]];
        let (joints, weights) = skin_columns(vec![vec![(0, 1.0)], vec![(1, 1.0)], vec![(0, 0.5), (1, 0.5)]], 4);
        let source = Mesh {
            positions: src_pos.into(),
            indices: src_tris.into(),
            joints: Some(joints),
            weights: Some(weights),
            ..Mesh::default()
        };

        let tgt_pos = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.5, 1.0, 0.0],
            [0.5, 0.5, 0.6],
            [0.5, 0.5, -0.6],
        ];
        let tgt_tris = vec![[0, 1, 2], [0, 1, 3], [0, 1, 4]];
        let result = robust_transfer_weights(&source, &[0], &tgt_pos, &tgt_tris, &RobustTransferParams::default())
            .expect("non-manifold robust transfer");
        assert_eq!(result.distances, [0., 0., 0., 0.6, 0.6]);
        assert!(result.confident_vertices >= 2);
        assert!(result.inpainted_vertices >= 1);
        for row in &result.rows {
            let sum: f32 = row.weights.iter().sum();
            assert!((sum - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn inpaint_component_marks_unsolved_free_vertex_as_fallback() {
        // Component with one confident vertex (0) and one unlinked free vertex (1):
        // PCG RHS is zero -> empty solution -> vertex 1 must be marked Fallback, not Inpainted.
        let eval = ConfidenceEval {
            closest_weights: vec![vec![(0_u16, 1.0)], vec![(1_u16, 1.0)]],
            is_confident: vec![true, false],
            distances: vec![0., 0.1],
        };
        let mut canon_weights = vec![Vec::new(); 2];
        let mut status = vec![VertexStatus::Fallback; 2];
        let residual = inpaint_component(&[0, 1], &[], &eval, &mut canon_weights, &mut status);
        assert!(residual.is_finite());
        assert!(status[0] == VertexStatus::Confident);
        assert!(status[1] == VertexStatus::Fallback);
        assert_eq!(canon_weights[1], vec![(1_u16, 1.0)]);
    }
}
