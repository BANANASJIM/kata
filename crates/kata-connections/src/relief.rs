//! Multi-group smooth-min envelope relief with blended membrane and thin-plate screened biharmonic filtering.

use crate::clearance::{canonical_weights, restore_frozen_vertices};
use crate::{FIELD_TOOLS, labels};
use glam::{DVec3, Vec3};
use kata_kernel::field::{DEFAULT_GAP, Transport, displace_mesh_arrays};
use kata_kernel::fit::rows_by_id;
use kata_kernel::fold::{MeshFolds, Policy};
use kata_kernel::laplacian::{FreeLaplacian, half_cot};
use kata_lib::clearance::ObstacleSet;
use kata_model::Mesh;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

const MAX_COT_WEIGHT: f64 = 1e3;
const SMOOTH_MIN_TOP_K: usize = 2;
const DEFAULT_SILHOUETTE_RATIO: f64 = 4.0;

/// Per-group parameters for one obstacle layer in [`apply`].
#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReliefGroupConfig {
    pub thickness_m: f64,
    pub reach_m: f64,
    pub blend_m: f64,
    pub smooth_radius_m: f64,
    pub bending_weight: f64,
    pub relief_strength: f64,
    pub preserve_silhouette: f64,
    pub silhouette_radius_m: Option<f64>,
    pub inward_scale: f64,
    pub weight: f64,
}

/// One obstacle layer pairing obstacle meshes with its relief parameters.
pub struct ReliefGroup<'a> {
    pub obstacles: Vec<&'a Mesh>,
    pub config: ReliefGroupConfig,
}

/// Global displacement caps, clearance guard, and rest-shape options for [`apply`].
#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub max_outward_m: Option<f64>,
    pub max_inward_m: Option<f64>,
    pub min_clearance_m: Option<f64>,
    pub update_rest: bool,
}

/// Diagnostic summary returned by [`apply`].
#[derive(Debug, Serialize)]
pub struct ReliefReport {
    pub groups_evaluated: usize,
    pub obstacles_checked: usize,
    pub sampled_points: usize,
    pub moved_points: usize,
    pub max_outward_m: f64,
    pub max_inward_m: f64,
    pub rms_shift_m: f64,
    pub clearance_clamped: usize,
    pub penetrating_after: usize,
    pub solver_iters: usize,
    pub solver_residual: f64,
    pub folds: MeshFolds,
    pub warnings: Vec<String>,
}

fn filter_coefficients(cfg: ReliefGroupConfig) -> (f64, f64, Option<f64>) {
    let r = cfg.smooth_radius_m;
    let r2 = r * r;
    let beta = cfg.bending_weight;
    let alpha1 = if r == 0.0 {
        0.0
    } else {
        (-0.5_f64).mul_add(beta, 1.0) * r2
    };
    let alpha2 = if beta == 0.0 || r == 0.0 {
        0.0
    } else {
        0.5 * beta * r2 * r2
    };
    let alpha_base = (cfg.preserve_silhouette > 0.0).then(|| {
        let r_base = cfg.silhouette_radius_m.unwrap_or(DEFAULT_SILHOUETTE_RATIO * r);
        r_base * r_base
    });
    (alpha1, alpha2, alpha_base)
}

fn validate_group_config(idx: usize, cfg: ReliefGroupConfig) -> Result<(), String> {
    if !cfg.thickness_m.is_finite() || cfg.thickness_m < 0.0 {
        return Err(format!("groups[{idx}].thickness_m must be finite and non-negative"));
    }
    if !cfg.reach_m.is_finite() || cfg.reach_m <= 0.0 || cfg.reach_m < cfg.thickness_m {
        return Err(format!(
            "groups[{idx}].reach_m must be finite, positive, and >= thickness_m"
        ));
    }
    if !cfg.blend_m.is_finite() || cfg.blend_m < 0.0 {
        return Err(format!("groups[{idx}].blend_m must be finite and non-negative"));
    }
    if !cfg.smooth_radius_m.is_finite() || cfg.smooth_radius_m < 0.0 {
        return Err(format!("groups[{idx}].smooth_radius_m must be finite and non-negative"));
    }
    if !cfg.bending_weight.is_finite() || !(0.0..=1.0).contains(&cfg.bending_weight) {
        return Err(format!("groups[{idx}].bending_weight must be finite and in [0, 1]"));
    }
    if !cfg.relief_strength.is_finite() || cfg.relief_strength < 0.0 {
        return Err(format!("groups[{idx}].relief_strength must be finite and non-negative"));
    }
    if !cfg.preserve_silhouette.is_finite() || !(0.0..=1.0).contains(&cfg.preserve_silhouette) {
        return Err(format!(
            "groups[{idx}].preserve_silhouette must be finite and in [0, 1]"
        ));
    }
    if let Some(sr) = cfg.silhouette_radius_m
        && (!sr.is_finite() || sr <= 0.0)
    {
        return Err(format!("groups[{idx}].silhouette_radius_m must be finite and positive"));
    }
    if cfg.preserve_silhouette > 0.0 && cfg.smooth_radius_m == 0.0 && cfg.silhouette_radius_m.is_none() {
        return Err(format!(
            "groups[{idx}].preserve_silhouette > 0 with smooth_radius_m == 0 requires an explicit silhouette_radius_m (or set preserve_silhouette = 0)"
        ));
    }
    let (alpha1, alpha2, alpha_base) = filter_coefficients(cfg);
    if !alpha1.is_finite() || !alpha2.is_finite() {
        return Err(format!(
            "groups[{idx}].smooth_radius_m is too large; filter coefficients overflow finite f64"
        ));
    }
    if alpha_base.is_some_and(|ab| !ab.is_finite()) {
        return Err(format!(
            "groups[{idx}].silhouette_radius_m is too large; filter coefficient overflows finite f64"
        ));
    }
    if !cfg.inward_scale.is_finite() || cfg.inward_scale < 0.0 {
        return Err(format!("groups[{idx}].inward_scale must be finite and non-negative"));
    }
    if !cfg.weight.is_finite() || cfg.weight < 0.0 {
        return Err(format!("groups[{idx}].weight must be finite and non-negative"));
    }
    Ok(())
}

fn validate_inputs(
    mesh: &Mesh,
    groups: &[ReliefGroup<'_>],
    weights: Option<&[f64]>,
    opts: Options,
) -> Result<(), String> {
    if groups.is_empty() {
        return Err("envelope_relief requires at least one obstacle group".into());
    }
    for (idx, group) in groups.iter().enumerate() {
        validate_group_config(idx, group.config)?;
    }
    if let Some(cap) = opts.max_outward_m
        && (!cap.is_finite() || cap < 0.0)
    {
        return Err("max_outward_m must be finite and non-negative".into());
    }
    if let Some(cap) = opts.max_inward_m
        && (!cap.is_finite() || cap < 0.0)
    {
        return Err("max_inward_m must be finite and non-negative".into());
    }
    if let Some(clear) = opts.min_clearance_m
        && (!clear.is_finite() || clear < 0.0)
    {
        return Err("min_clearance_m must be finite and non-negative".into());
    }
    if mesh.positions.iter().flatten().any(|coord| !coord.is_finite()) {
        return Err("mesh positions must be finite".into());
    }
    if let Some(ws) = weights {
        if ws.len() != mesh.positions.len() {
            return Err(format!(
                "weights length {} does not match mesh vertex count {}",
                ws.len(),
                mesh.positions.len()
            ));
        }
        if !ws.iter().all(|&w| w.is_finite() && (0.0..=1.0).contains(&w)) {
            return Err("weights must be finite and in [0, 1]".into());
        }
    }
    Ok(())
}

fn push_undirected(buf: &mut Vec<(usize, usize, f64)>, first: usize, second: usize, weight: f64) {
    if first != second {
        buf.push((first.min(second), first.max(second), weight));
    }
}

struct SurfaceOperator {
    normals: Vec<DVec3>,
    free_of: Vec<Option<usize>>,
    free_to_canon: Vec<usize>,
    mass: Vec<f64>,
    lap: FreeLaplacian,
}

fn build_surface_operator(positions: &[DVec3], faces: &[[u32; 3]], twins: &[u32]) -> SurfaceOperator {
    let n = positions.len();
    let mut areas = vec![0.0_f64; n];
    let mut normal_accum = vec![DVec3::ZERO; n];
    let mut raw_edges: Vec<(usize, usize, f64)> = Vec::with_capacity(faces.len() * 3);

    for face in faces {
        let [a, b, c] = face.map(|idx| twins[idx as usize] as usize);
        if a == b || b == c || c == a {
            continue;
        }
        let pa = positions[a];
        let pb = positions[b];
        let pc = positions[c];
        let cross = (pb - pa).cross(pc - pa);
        let tri_area = 0.5 * cross.length();
        if tri_area.is_finite() && tri_area > 0.0 {
            let third = tri_area / 3.0;
            areas[a] += third;
            areas[b] += third;
            areas[c] += third;
            normal_accum[a] += cross;
            normal_accum[b] += cross;
            normal_accum[c] += cross;
        }
        push_undirected(&mut raw_edges, b, c, half_cot(pb - pa, pc - pa));
        push_undirected(&mut raw_edges, c, a, half_cot(pc - pb, pa - pb));
        push_undirected(&mut raw_edges, a, b, half_cot(pa - pc, pb - pc));
    }

    let normals: Vec<DVec3> = normal_accum
        .into_iter()
        .map(|sum| sum.try_normalize().unwrap_or(DVec3::ZERO))
        .collect();

    let mut free_of = vec![None; n];
    let mut free_to_canon = Vec::new();
    let mut mass = Vec::new();
    for (u, &area) in areas.iter().enumerate() {
        if twins[u] as usize == u && area > 0.0 && area.is_finite() {
            free_of[u] = Some(free_to_canon.len());
            free_to_canon.push(u);
            mass.push(area);
        }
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

    let lap = FreeLaplacian::build(&edges, &free_of, free_to_canon.len(), None);
    SurfaceOperator {
        normals,
        free_of,
        free_to_canon,
        mass,
        lap,
    }
}

fn raw_height_offset(signed_dist: f64, thickness_m: f64, reach_m: f64) -> f64 {
    if signed_dist <= thickness_m {
        return thickness_m - signed_dist;
    }
    if reach_m <= thickness_m || signed_dist >= reach_m {
        return 0.0;
    }
    let inward_cap = reach_m - thickness_m;
    let u = ((signed_dist - thickness_m) / inward_cap).clamp(0.0, 1.0);
    // Smoothstep taper joins C^1 continuously with the outward branch at u = 0 and vanishes with zero slope at u = 1.
    let one_minus = 1.0 - u;
    let taper = one_minus * one_minus * 2.0_f64.mul_add(u, 1.0);
    -inward_cap * u.tanh() * taper
}

fn evaluate_group(
    mesh_positions: &[[f32; 3]],
    op: &SurfaceOperator,
    obs_set: &ObstacleSet,
    cfg: ReliefGroupConfig,
    query_active: &[bool],
    ever_sampled: &mut [bool],
    total_scalar: &mut [f64],
) -> (usize, f64) {
    let n_free = op.free_to_canon.len();
    let dists =
        obs_set.smooth_min_signed_distances(mesh_positions, query_active, cfg.reach_m, cfg.blend_m, SMOOTH_MIN_TOP_K);

    let mut h_raw = vec![0.0_f64; n_free];
    let mut any_nonzero = false;
    for (fi, &canon_u) in op.free_to_canon.iter().enumerate() {
        if let Some(d_raw) = dists[canon_u] {
            ever_sampled[canon_u] = true;
            let h = raw_height_offset(d_raw, cfg.thickness_m, cfg.reach_m);
            if h != 0.0 {
                h_raw[fi] = h;
                any_nonzero = true;
            }
        }
    }
    if !any_nonzero || cfg.relief_strength == 0.0 || cfg.weight == 0.0 {
        return (0, 0.0);
    }

    let (alpha1, alpha2, alpha_base) = filter_coefficients(cfg);

    let rhs: Vec<f64> = op.mass.iter().zip(&h_raw).map(|(&m, &h)| m * h).collect();
    let mut h_smooth = vec![0.0_f64; n_free];
    let stats_smooth = op
        .lap
        .solve_screened_biharmonic(&op.mass, alpha1, alpha2, &rhs, &mut h_smooth);
    let mut solver_iters = stats_smooth.iters;
    let mut solver_residual = stats_smooth.rel_residual;

    let h_filtered = if let Some(alpha_b) = alpha_base {
        let rhs_base: Vec<f64> = op.mass.iter().zip(&h_smooth).map(|(&m, &h)| m * h).collect();
        let mut h_base = vec![0.0_f64; n_free];
        let stats_base = op
            .lap
            .solve_screened_biharmonic(&op.mass, alpha_b, 0.0, &rhs_base, &mut h_base);
        solver_iters += stats_base.iters;
        solver_residual = solver_residual.max(stats_base.rel_residual);
        h_smooth
            .iter()
            .zip(&h_base)
            .map(|(&hs, &hb)| (-cfg.preserve_silhouette).mul_add(hb, hs))
            .collect()
    } else {
        h_smooth
    };

    for (dst, &h) in total_scalar.iter_mut().zip(&h_filtered) {
        let amp = if h >= 0.0 {
            cfg.relief_strength * h
        } else {
            cfg.relief_strength * cfg.inward_scale * h
        };
        *dst = cfg.weight.mul_add(amp, *dst);
    }

    (solver_iters, solver_residual)
}

const fn empty_report(groups_evaluated: usize, obstacles_checked: usize) -> ReliefReport {
    ReliefReport {
        groups_evaluated,
        obstacles_checked,
        sampled_points: 0,
        moved_points: 0,
        max_outward_m: 0.0,
        max_inward_m: 0.0,
        rms_shift_m: 0.0,
        clearance_clamped: 0,
        penetrating_after: 0,
        solver_iters: 0,
        solver_residual: 0.0,
        folds: MeshFolds {
            triangles: 0,
            inverted: 0,
            collapsed: 0,
            faces: BTreeMap::new(),
            kinds: BTreeMap::new(),
        },
        warnings: Vec::new(),
    }
}

struct ShiftSummary {
    shifts: Vec<[f32; 3]>,
    moved_points: usize,
    max_outward_m: f64,
    max_inward_m: f64,
    rms_shift_m: f64,
}

fn summarize_shifts(
    twins: &[u32],
    frozen: &[bool],
    keys: &[u64],
    normals: &[DVec3],
    canon_disp: &[DVec3],
    active_guard: &[bool],
) -> ShiftSummary {
    let mut moved_ids = BTreeSet::new();
    let shifts: Vec<[f32; 3]> = twins
        .iter()
        .zip(frozen)
        .zip(keys.iter())
        .map(|((&twin, &is_frozen), &key)| {
            if is_frozen {
                return [0.0; 3];
            }
            let shift = canon_disp[twin as usize].as_vec3().to_array();
            if shift.iter().any(|&c| c.to_bits() != 0) {
                moved_ids.insert(key);
            }
            shift
        })
        .collect();

    let mut max_outward_m = 0.0_f64;
    let mut max_inward_m = 0.0_f64;
    let mut sum_sq = 0.0_f64;
    let mut active_count = 0_u32;
    for ((&disp, &normal), &is_active) in canon_disp.iter().zip(normals).zip(active_guard) {
        if !is_active {
            continue;
        }
        active_count += 1;
        let signed = disp.dot(normal);
        if signed > 0.0 {
            max_outward_m = max_outward_m.max(signed);
        } else {
            max_inward_m = max_inward_m.max(-signed);
        }
        sum_sq += disp.length_squared();
    }
    let rms_shift_m = if active_count > 0 {
        (sum_sq / f64::from(active_count)).sqrt()
    } else {
        0.0
    };
    ShiftSummary {
        shifts,
        moved_points: moved_ids.len(),
        max_outward_m,
        max_inward_m,
        rms_shift_m,
    }
}

#[derive(Clone, Copy)]
struct ReliefStats {
    groups_evaluated: usize,
    obstacles_checked: usize,
    sampled_points: usize,
    clearance_clamped: usize,
    solver_iters: usize,
    solver_residual: f64,
}

struct AuditContext<'a> {
    mesh: &'a Mesh,
    positions: &'a [DVec3],
    frozen: &'a [bool],
    active_guard: &'a [bool],
    all_obstacles: &'a ObstacleSet,
}

fn transport_and_audit(
    ctx: &AuditContext<'_>,
    summary: &ShiftSummary,
    stats: ReliefStats,
    opts: Options,
) -> Result<(Mesh, ReliefReport), String> {
    let check_clearance = opts.min_clearance_m.unwrap_or(0.0);
    if summary.moved_points == 0 {
        let (penetrating_after, _) = ctx
            .all_obstacles
            .audit_points(ctx.positions, ctx.active_guard, check_clearance);
        return Ok((
            ctx.mesh.clone(),
            ReliefReport {
                groups_evaluated: stats.groups_evaluated,
                obstacles_checked: stats.obstacles_checked,
                sampled_points: stats.sampled_points,
                moved_points: 0,
                max_outward_m: 0.0,
                max_inward_m: 0.0,
                rms_shift_m: 0.0,
                clearance_clamped: stats.clearance_clamped,
                penetrating_after,
                solver_iters: stats.solver_iters,
                solver_residual: stats.solver_residual,
                folds: MeshFolds::default(),
                warnings: Vec::new(),
            },
        ));
    }

    let mut working = ctx.mesh.clone();
    let saved_rest = (!opts.update_rest).then(|| working.attributes.remove("rest")).flatten();
    let (mut out, mesh_report) = displace_mesh_arrays(
        &working,
        &summary.shifts,
        Transport::Surface,
        Policy::default(),
        DEFAULT_GAP,
        FIELD_TOOLS,
    )
    .map_err(|e| e.to_string())?;
    restore_frozen_vertices(&mut out, ctx.mesh, ctx.frozen);
    if let Some(rest) = saved_rest {
        out.attributes.insert("rest".into(), rest);
    }

    let after_pos: Vec<DVec3> = out.positions.iter().map(|&p| Vec3::from(p).as_dvec3()).collect();
    let (penetrating_after, _) = ctx
        .all_obstacles
        .audit_points(&after_pos, ctx.active_guard, check_clearance);
    let mut warnings = mesh_report.warnings;
    if opts.min_clearance_m.is_some() && penetrating_after > 0 {
        warnings.push(format!(
            "envelope_relief left {penetrating_after} active vertex(es) penetrating obstacles"
        ));
    }

    Ok((
        out,
        ReliefReport {
            groups_evaluated: stats.groups_evaluated,
            obstacles_checked: stats.obstacles_checked,
            sampled_points: stats.sampled_points,
            moved_points: summary.moved_points,
            max_outward_m: summary.max_outward_m,
            max_inward_m: summary.max_inward_m,
            rms_shift_m: summary.rms_shift_m,
            clearance_clamped: stats.clearance_clamped,
            penetrating_after,
            solver_iters: stats.solver_iters,
            solver_residual: stats.solver_residual,
            folds: mesh_report.folds,
            warnings,
        },
    ))
}

fn build_canonical_displacements(
    op: &SurfaceOperator,
    canon_w: &[f64],
    total_scalar: &[f64],
    positions: &[DVec3],
    all_obstacles: &ObstacleSet,
    active_guard: &[bool],
    opts: Options,
) -> (Vec<DVec3>, usize) {
    let mut canon_disp = vec![DVec3::ZERO; positions.len()];
    for (fi, &canon_u) in op.free_to_canon.iter().enumerate() {
        let w = canon_w[canon_u];
        if w <= 0.0 {
            continue;
        }
        let mut s = total_scalar[fi];
        if let Some(max_out) = opts.max_outward_m {
            s = s.min(max_out);
        }
        if let Some(max_in) = opts.max_inward_m {
            s = s.max(-max_in);
        }
        canon_disp[canon_u] = op.normals[canon_u] * (s * w);
    }

    let mut clearance_clamped = 0_usize;
    if let Some(min_clear) = opts.min_clearance_m {
        let cand_pos: Vec<DVec3> = positions.iter().zip(&canon_disp).map(|(&p, &d)| p + d).collect();
        let pushes = all_obstacles.resolve_points(&cand_pos, active_guard, min_clear);
        for (u, &push) in pushes.iter().enumerate() {
            if active_guard[u] && push.length_squared() > 0.0 {
                canon_disp[u] += push * canon_w[u];
                clearance_clamped += 1;
            }
        }
    }
    (canon_disp, clearance_clamped)
}

/// Transfers smooth band-passed envelope relief from one or more grouped obstacle layers onto `mesh`.
pub fn apply(
    mesh: &Mesh,
    groups: &[ReliefGroup<'_>],
    weights: Option<&[f64]>,
    opts: Options,
) -> Result<(Mesh, ReliefReport), String> {
    validate_inputs(mesh, groups, weights, opts)?;

    let mut group_sets = Vec::with_capacity(groups.len());
    let mut obstacles_checked = 0_usize;
    for group in groups {
        let obs_set = ObstacleSet::new(&group.obstacles)?;
        obstacles_checked += obs_set.len();
        group_sets.push((obs_set, group.config));
    }
    let groups_evaluated = group_sets.len();

    if obstacles_checked == 0 || mesh.positions.is_empty() || mesh.indices.is_empty() {
        return Ok((mesh.clone(), empty_report(groups_evaluated, obstacles_checked)));
    }

    let lookup = rows_by_id(mesh);
    let (twins, _) = labels(&[], mesh, &lookup)?;
    let canon_w = canonical_weights(&twins, weights);
    let positions: Vec<DVec3> = mesh.positions.iter().map(|&p| Vec3::from(p).as_dvec3()).collect();
    let op = build_surface_operator(&positions, &mesh.indices, &twins);
    let n_free = op.free_to_canon.len();
    if n_free == 0 {
        return Ok((mesh.clone(), empty_report(groups_evaluated, obstacles_checked)));
    }

    let query_active: Vec<bool> = op.free_of.iter().map(Option::is_some).collect();
    let mut ever_sampled = vec![false; twins.len()];
    let mut total_scalar = vec![0.0_f64; n_free];
    let mut solver_iters = 0_usize;
    let mut solver_residual = 0.0_f64;

    for (obs_set, cfg) in &group_sets {
        if obs_set.is_empty() {
            continue;
        }
        let (iters, residual) = evaluate_group(
            &mesh.positions,
            &op,
            obs_set,
            *cfg,
            &query_active,
            &mut ever_sampled,
            &mut total_scalar,
        );
        solver_iters += iters;
        solver_residual = solver_residual.max(residual);
    }

    let sampled_points = ever_sampled
        .iter()
        .zip(&canon_w)
        .filter(|&(&sampled, &w)| sampled && w > 0.0)
        .count();

    let combined_obstacles = if group_sets.len() == 1 {
        None
    } else {
        let all_refs: Vec<&Mesh> = groups.iter().flat_map(|g| g.obstacles.iter().copied()).collect();
        Some(ObstacleSet::new(&all_refs)?)
    };
    let all_obstacles = combined_obstacles.as_ref().unwrap_or(&group_sets[0].0);
    let active_guard: Vec<bool> = twins
        .iter()
        .zip(&canon_w)
        .zip(&op.free_of)
        .enumerate()
        .map(|(u, ((&twin, &w), free))| twin as usize == u && w > 0.0 && free.is_some())
        .collect();
    let (canon_disp, clearance_clamped) = build_canonical_displacements(
        &op,
        &canon_w,
        &total_scalar,
        &positions,
        all_obstacles,
        &active_guard,
        opts,
    );

    let frozen: Vec<bool> = twins.iter().map(|&twin| canon_w[twin as usize] <= 0.0).collect();
    let keys = mesh.point_keys();
    let summary = summarize_shifts(&twins, &frozen, &keys, &op.normals, &canon_disp, &active_guard);
    let stats = ReliefStats {
        groups_evaluated,
        obstacles_checked,
        sampled_points,
        clearance_clamped,
        solver_iters,
        solver_residual,
    };
    let ctx = AuditContext {
        mesh,
        positions: &positions,
        frozen: &frozen,
        active_guard: &active_guard,
        all_obstacles,
    };
    transport_and_audit(&ctx, &summary, stats, opts)
}

#[cfg(test)]
mod tests {
    use super::*;
    use kata_model::{Attribute, Carry, Level, Morph, Values};

    fn plane_grid(nx: usize, ny: usize, x_range: [f64; 2], y_range: [f64; 2], z_pos: f64) -> Mesh {
        let mut positions = Vec::with_capacity(nx * ny);
        for row_y in 0..ny {
            let tv = f64::from(u32::try_from(row_y).expect("row_y")) / f64::from(u32::try_from(ny - 1).expect("ny"));
            let py = tv.mul_add(y_range[1] - y_range[0], y_range[0]);
            for col_x in 0..nx {
                let tu =
                    f64::from(u32::try_from(col_x).expect("col_x")) / f64::from(u32::try_from(nx - 1).expect("nx"));
                let px = tu.mul_add(x_range[1] - x_range[0], x_range[0]);
                positions.push(DVec3::new(px, py, z_pos).as_vec3().to_array());
            }
        }
        let mut indices = Vec::new();
        for row_y in 0..(ny - 1) {
            for col_x in 0..(nx - 1) {
                let i00 = u32::try_from(row_y * nx + col_x).expect("i00");
                let i10 = i00 + 1;
                let i01 = u32::try_from((row_y + 1) * nx + col_x).expect("i01");
                let i11 = i01 + 1;
                indices.push([i00, i10, i11]);
                indices.push([i00, i11, i01]);
            }
        }
        let normals = vec![[0.0_f32, 0.0, 1.0]; positions.len()];
        Mesh {
            point_ids: Some((0..).take(positions.len()).collect()),
            face_ids: Some((0..).take(indices.len()).collect()),
            positions: positions.into(),
            normals: Some(normals.into()),
            indices: indices.into(),
            ..Mesh::default()
        }
    }

    fn box_mesh(min: DVec3, max: DVec3) -> Mesh {
        let corners = [
            DVec3::new(min.x, min.y, min.z),
            DVec3::new(max.x, min.y, min.z),
            DVec3::new(max.x, max.y, min.z),
            DVec3::new(min.x, max.y, min.z),
            DVec3::new(min.x, min.y, max.z),
            DVec3::new(max.x, min.y, max.z),
            DVec3::new(max.x, max.y, max.z),
            DVec3::new(min.x, max.y, max.z),
        ];
        let positions: Vec<[f32; 3]> = corners.iter().map(|p| p.as_vec3().to_array()).collect();
        let indices: Vec<[u32; 3]> = vec![
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ];
        Mesh {
            point_ids: Some((0..8).collect()),
            face_ids: Some((0..12).collect()),
            positions: positions.into(),
            indices: indices.into(),
            ..Mesh::default()
        }
    }

    fn default_group_cfg() -> ReliefGroupConfig {
        ReliefGroupConfig {
            thickness_m: 0.006,
            reach_m: 0.025,
            blend_m: 0.008,
            smooth_radius_m: 0.016,
            bending_weight: 0.35,
            relief_strength: 0.6,
            preserve_silhouette: 1.0,
            silhouette_radius_m: None,
            inward_scale: 0.5,
            weight: 1.0,
        }
    }

    #[test]
    fn biharmonic_bridges_gap_smoothly_and_reduces_ridge_cusp_curvature() {
        let sheet = plane_grid(25, 25, [-0.08, 0.08], [-0.08, 0.08], 0.0);
        // Two parallel ridge bars separated by a narrow 8 mm gap along X.
        let bar_l = box_mesh(DVec3::new(-0.04, -0.05, -0.03), DVec3::new(-0.004, 0.05, -0.001));
        let bar_r = box_mesh(DVec3::new(0.004, -0.05, -0.03), DVec3::new(0.04, 0.05, -0.001));

        let opts = Options {
            max_outward_m: Some(0.01),
            max_inward_m: Some(0.01),
            min_clearance_m: None,
            update_rest: false,
        };
        let cfg_membrane = ReliefGroupConfig {
            bending_weight: 0.0,
            preserve_silhouette: 0.0,
            smooth_radius_m: 0.012,
            ..default_group_cfg()
        };
        let cfg_biharmonic = ReliefGroupConfig {
            bending_weight: 0.8,
            ..cfg_membrane
        };

        let (out_mem, rep_mem) = apply(
            &sheet,
            &[ReliefGroup {
                obstacles: vec![&bar_l, &bar_r],
                config: cfg_membrane,
            }],
            None,
            opts,
        )
        .expect("membrane");
        let (out_bih, rep_bih) = apply(
            &sheet,
            &[ReliefGroup {
                obstacles: vec![&bar_l, &bar_r],
                config: cfg_biharmonic,
            }],
            None,
            opts,
        )
        .expect("biharmonic");

        assert!(rep_mem.solver_residual < 1e-8);
        assert!(rep_bih.solver_residual < 1e-8);
        assert!(rep_bih.max_outward_m > 0.001);

        // Measure discrete second-difference curvature along the central X scanline (row_y = 12).
        let peak_second_diff = |m: &Mesh| -> f64 {
            let row = 12 * 25;
            (1..24)
                .map(|c| {
                    let z0 = f64::from(m.positions[row + c - 1][2]);
                    let z1 = f64::from(m.positions[row + c][2]);
                    let z2 = f64::from(m.positions[row + c + 1][2]);
                    2.0_f64.mul_add(-z1, z0 + z2).abs()
                })
                .fold(0.0_f64, f64::max)
        };
        assert!(
            peak_second_diff(&out_bih) < peak_second_diff(&out_mem),
            "biharmonic peak curvature {} should be lower than membrane {}",
            peak_second_diff(&out_bih),
            peak_second_diff(&out_mem)
        );
    }

    #[test]
    fn preserve_silhouette_cancels_uniform_offset_while_retaining_local_ridge() {
        let sheet = plane_grid(17, 17, [-0.08, 0.08], [-0.08, 0.08], 0.0);
        // Uniform slab spanning the entire sheet at constant distance 2 mm below z=0.
        let slab = box_mesh(DVec3::new(-0.2, -0.2, -0.05), DVec3::new(0.2, 0.2, -0.002));
        let opts = Options {
            max_outward_m: Some(0.01),
            max_inward_m: Some(0.01),
            min_clearance_m: None,
            update_rest: false,
        };

        let (out_inflate, rep_inflate) = apply(
            &sheet,
            &[ReliefGroup {
                obstacles: vec![&slab],
                config: ReliefGroupConfig {
                    preserve_silhouette: 0.0,
                    ..default_group_cfg()
                },
            }],
            None,
            opts,
        )
        .expect("inflate");
        let (out_preserve, rep_preserve) = apply(
            &sheet,
            &[ReliefGroup {
                obstacles: vec![&slab],
                config: ReliefGroupConfig {
                    preserve_silhouette: 1.0,
                    ..default_group_cfg()
                },
            }],
            None,
            opts,
        )
        .expect("preserve");

        assert!(rep_inflate.max_outward_m > 0.002);
        assert!(out_inflate.positions.iter().all(|p| f64::from(p[2]) > 0.002));
        assert!(
            rep_preserve.max_outward_m < 1e-6 && rep_preserve.max_inward_m < 1e-6,
            "uniform slab should cancel under preserve_silhouette=1: {:?}",
            (rep_preserve.max_outward_m, rep_preserve.max_inward_m)
        );
        assert!(out_preserve.positions.iter().all(|p| f64::from(p[2]).abs() < 1e-6));
    }

    #[test]
    fn zero_weight_vertices_freeze_bit_for_bit_and_clearance_guard_prevents_penetration() {
        let mut sheet = plane_grid(13, 13, [-0.06, 0.06], [-0.06, 0.06], 0.0);
        let n = sheet.positions.len();
        sheet.morphs.push((
            "shape_a".into(),
            Morph {
                positions: vec![[0.0, 0.0, 0.01]; n].into(),
                normals: None,
            },
        ));
        sheet.attributes.insert(
            "rest".into(),
            Attribute {
                level: Level::Point,
                carry: Carry::Linear,
                width: 3,
                values: Values::F32(sheet.positions.as_flattened().into()),
                edges: None,
            },
        );

        // Obstacle poking slightly ABOVE z=0 (z=+0.002) at center to exercise clearance guard.
        let obstacle = box_mesh(DVec3::new(-0.02, -0.02, -0.04), DVec3::new(0.02, 0.02, 0.002));
        let mut weights = vec![1.0_f64; n];
        for (w, p) in weights.iter_mut().zip(sheet.positions.iter()) {
            if p[0] <= -0.04 {
                *w = 0.0;
            }
        }

        let opts = Options {
            max_outward_m: Some(0.001),
            max_inward_m: Some(0.004),
            min_clearance_m: Some(0.002),
            update_rest: false,
        };
        let (out, rep) = apply(
            &sheet,
            &[ReliefGroup {
                obstacles: vec![&obstacle],
                config: default_group_cfg(),
            }],
            Some(&weights),
            opts,
        )
        .expect("apply");

        assert!(rep.clearance_clamped > 0);
        assert_eq!(rep.penetrating_after, 0);
        let center_z = f64::from(out.positions[6 * 13 + 6][2]);
        assert!(center_z >= 0.0039, "center_z = {center_z}");

        let orig_normals = sheet.normals.as_deref().expect("orig normals");
        let out_normals = out.normals.as_deref().expect("out normals");
        for (i, &w) in weights.iter().enumerate() {
            if w == 0.0 {
                assert_eq!(out.positions[i].map(f32::to_bits), sheet.positions[i].map(f32::to_bits));
                assert_eq!(out_normals[i].map(f32::to_bits), orig_normals[i].map(f32::to_bits));
                assert_eq!(
                    out.morphs[0].1.positions[i].map(f32::to_bits),
                    sheet.morphs[0].1.positions[i].map(f32::to_bits)
                );
            }
        }
    }

    #[test]
    fn zero_smooth_radius_with_preserve_silhouette_requires_explicit_silhouette_radius() {
        let sheet = plane_grid(13, 13, [-0.06, 0.06], [-0.06, 0.06], 0.0);
        let slab = box_mesh(DVec3::new(-0.2, -0.2, -0.05), DVec3::new(0.2, 0.2, -0.002));
        let opts = Options {
            max_outward_m: Some(0.01),
            max_inward_m: Some(0.01),
            min_clearance_m: None,
            update_rest: false,
        };

        let err = apply(
            &sheet,
            &[ReliefGroup {
                obstacles: vec![&slab],
                config: ReliefGroupConfig {
                    smooth_radius_m: 0.0,
                    preserve_silhouette: 1.0,
                    silhouette_radius_m: None,
                    ..default_group_cfg()
                },
            }],
            None,
            opts,
        )
        .expect_err("must reject smooth_radius_m == 0 with preserve_silhouette > 0 and no silhouette_radius_m");
        assert!(err.contains("silhouette_radius_m"), "err = {err}");

        // Explicit silhouette_radius_m works cleanly even when smooth_radius_m == 0.
        let (_, rep) = apply(
            &sheet,
            &[ReliefGroup {
                obstacles: vec![&slab],
                config: ReliefGroupConfig {
                    smooth_radius_m: 0.0,
                    preserve_silhouette: 1.0,
                    silhouette_radius_m: Some(0.05),
                    ..default_group_cfg()
                },
            }],
            None,
            opts,
        )
        .expect("explicit silhouette_radius_m succeeds");
        assert!(rep.max_outward_m < 1e-6 && rep.max_inward_m < 1e-6);
    }

    #[test]
    fn tiny_smooth_radius_recovers_raw_relief_and_extreme_radius_is_rejected() {
        let sheet = plane_grid(13, 13, [-0.06, 0.06], [-0.06, 0.06], 0.0);
        let slab = box_mesh(DVec3::new(-0.2, -0.2, -0.05), DVec3::new(0.2, 0.2, -0.002));
        let opts = Options {
            max_outward_m: Some(0.01),
            max_inward_m: Some(0.01),
            min_clearance_m: None,
            update_rest: false,
        };

        let (out_zero, _) = apply(
            &sheet,
            &[ReliefGroup {
                obstacles: vec![&slab],
                config: ReliefGroupConfig {
                    smooth_radius_m: 0.0,
                    preserve_silhouette: 0.0,
                    ..default_group_cfg()
                },
            }],
            None,
            opts,
        )
        .expect("zero radius");

        let (out_tiny, rep_tiny) = apply(
            &sheet,
            &[ReliefGroup {
                obstacles: vec![&slab],
                config: ReliefGroupConfig {
                    smooth_radius_m: 1e-40,
                    preserve_silhouette: 0.0,
                    ..default_group_cfg()
                },
            }],
            None,
            opts,
        )
        .expect("tiny radius");
        assert!(
            rep_tiny.max_outward_m > 0.002,
            "max_outward = {}",
            rep_tiny.max_outward_m
        );
        for (p_zero, p_tiny) in out_zero.positions.iter().zip(out_tiny.positions.iter()) {
            assert!((f64::from(p_zero[2]) - f64::from(p_tiny[2])).abs() < 1e-6);
        }

        let overflow_err = apply(
            &sheet,
            &[ReliefGroup {
                obstacles: vec![&slab],
                config: ReliefGroupConfig {
                    smooth_radius_m: 1e80,
                    preserve_silhouette: 0.0,
                    ..default_group_cfg()
                },
            }],
            None,
            opts,
        )
        .expect_err("1e80 radius overflows alpha2 and must be rejected");
        assert!(overflow_err.contains("overflow"), "err = {overflow_err}");
    }

    #[test]
    fn raw_height_offset_vanishes_c1_continuously_for_narrow_inward_band() {
        let thickness = 0.006;
        let reach = thickness + 1e-5;
        assert_eq!(raw_height_offset(reach, thickness, reach), 0.0);
        assert_eq!(raw_height_offset(reach + 1e-6, thickness, reach), 0.0);
        // Approaches 0 with zero slope at d = reach_m.
        let eps = 1e-8;
        let near_reach = raw_height_offset(reach - eps, thickness, reach);
        assert!(near_reach.abs() < 1e-9, "near_reach = {near_reach}");
        assert!((near_reach / eps).abs() < 1e-2, "slope at reach = {}", near_reach / eps);
        // C^1 join with slope -1 at d = thickness_m.
        let near_thick = raw_height_offset(thickness + eps, thickness, reach);
        assert!(
            ((near_thick / eps) + 1.0).abs() < 1e-3,
            "slope at thickness = {}",
            near_thick / eps
        );
        // Degenerate reach == thickness returns 0 for d > thickness.
        assert_eq!(raw_height_offset(thickness + 1e-6, thickness, thickness), 0.0);
    }
}
