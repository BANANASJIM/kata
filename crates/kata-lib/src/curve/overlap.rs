//! Deterministic BVH-accelerated layered PBD curve-to-curve overlap clearance solver.

use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::f64::consts::FRAC_PI_2;

use glam::DVec3;
use kata_model::{Mesh, Values};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::bvh::{Aabb, AabbBvh};
use crate::signed_surface::SignedSurface;

use super::rmf::{RmfFrame, compute_vertex_rmf, transport_graph_normals, transport_normal_across_tangent};
use super::{CurveGraph, rotated_section_axes, section_support_radius, smoothstep, stable_orthogonal};

const MIN_LEN_SQ: f64 = 1e-24;
const MTV_REFINE_ITERS: usize = 6;

const fn default_min_clearance_m() -> f64 {
    0.001
}
const fn default_min_surface_clearance_m() -> f64 {
    0.002
}
fn default_radius_mode() -> String {
    "thickness".to_owned()
}
const fn default_iterations() -> usize {
    24
}
const fn default_stiffness() -> f64 {
    0.75
}
const fn default_root_pin_u() -> f64 {
    0.15
}
const fn default_true() -> bool {
    true
}
const fn default_convergence_tol_m() -> f64 {
    1e-5
}
fn default_transport() -> String {
    "rmf".to_owned()
}

/// Parameters for [`curve_resolve_overlap`].
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ResolveOverlapSpec {
    #[serde(default = "default_min_clearance_m")]
    pub min_clearance_m: f64,
    #[serde(default = "default_min_surface_clearance_m")]
    pub min_surface_clearance_m: f64,
    #[serde(default)]
    pub layer_order: Vec<String>,
    #[serde(default)]
    pub layer_attr: Option<String>,
    #[serde(default = "default_radius_mode")]
    pub radius_mode: String,
    #[serde(default = "default_iterations")]
    pub iterations: usize,
    #[serde(default = "default_stiffness")]
    pub stiffness: f64,
    #[serde(default = "default_root_pin_u")]
    pub root_pin_u: f64,
    #[serde(default)]
    pub root_fade_u: f64,
    #[serde(default = "default_true")]
    pub pin_root: bool,
    #[serde(default = "default_true")]
    pub preserve_length: bool,
    #[serde(default)]
    pub max_push_m: Option<f64>,
    #[serde(default = "default_convergence_tol_m")]
    pub convergence_tol_m: f64,
    #[serde(default = "default_transport")]
    pub transport: String,
}

/// Structured convergence receipt returned by [`curve_resolve_overlap`].
#[derive(Clone, Debug, Serialize)]
pub struct ResolveOverlapReport {
    pub vertices: usize,
    pub edges: usize,
    pub overlaps_before: usize,
    pub overlaps_after: usize,
    pub max_penetration_before_m: f64,
    pub max_penetration_after_m: f64,
    pub max_push_m: f64,
    pub min_surface_clearance_m: Option<f64>,
    pub iterations: usize,
    pub converged: bool,
    pub transport: String,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RadiusMode {
    Thickness,
    Width,
    Anisotropic,
}

fn parse_radius_mode(mode: &str) -> Result<RadiusMode, String> {
    match mode {
        "thickness" => Ok(RadiusMode::Thickness),
        "width" => Ok(RadiusMode::Width),
        "anisotropic" => Ok(RadiusMode::Anisotropic),
        other => Err(format!(
            "radius_mode must be 'thickness', 'width', or 'anisotropic', got {other:?}"
        )),
    }
}

fn validate_spec(spec: &ResolveOverlapSpec) -> Result<RadiusMode, String> {
    let mode = parse_radius_mode(&spec.radius_mode)?;
    if !spec.min_clearance_m.is_finite() || spec.min_clearance_m < 0.0 {
        return Err(format!(
            "min_clearance_m must be finite and nonnegative, got {}",
            spec.min_clearance_m
        ));
    }
    if !spec.min_surface_clearance_m.is_finite() || spec.min_surface_clearance_m < 0.0 {
        return Err(format!(
            "min_surface_clearance_m must be finite and nonnegative, got {}",
            spec.min_surface_clearance_m
        ));
    }
    if spec.iterations == 0 {
        return Err("iterations must be at least 1".into());
    }
    if !spec.stiffness.is_finite() || spec.stiffness <= 0.0 || spec.stiffness > 1.0 {
        return Err(format!("stiffness must be in (0, 1], got {}", spec.stiffness));
    }
    if !spec.root_pin_u.is_finite() || !(0.0..=1.0).contains(&spec.root_pin_u) {
        return Err(format!("root_pin_u must be in [0, 1], got {}", spec.root_pin_u));
    }
    if !spec.root_fade_u.is_finite() || !(0.0..=1.0).contains(&spec.root_fade_u) {
        return Err(format!("root_fade_u must be in [0, 1], got {}", spec.root_fade_u));
    }
    if let Some(limit) = spec.max_push_m
        && (!limit.is_finite() || limit <= 0.0)
    {
        return Err(format!("max_push_m must be finite and positive, got {limit}"));
    }
    if !spec.convergence_tol_m.is_finite() || spec.convergence_tol_m < 0.0 {
        return Err(format!(
            "convergence_tol_m must be finite and nonnegative, got {}",
            spec.convergence_tol_m
        ));
    }
    if !matches!(spec.transport.as_str(), "rmf" | "none") {
        return Err(format!("transport must be 'rmf' or 'none', got {:?}", spec.transport));
    }
    Ok(mode)
}

/// Closest parameters `(s, t)` on segments `(p0, p1)` and `(q0, q1)` (Ericson, Real-Time Collision Detection 5.1.9).
#[allow(clippy::similar_names)]
fn closest_segment_params(p0: DVec3, p1: DVec3, q0: DVec3, q1: DVec3) -> (f64, f64) {
    let dir_a = p1 - p0;
    let dir_b = q1 - q0;
    let offset = p0 - q0;
    let len_a_sq = dir_a.length_squared();
    let len_b_sq = dir_b.length_squared();
    let dot_b_off = dir_b.dot(offset);

    if len_a_sq <= MIN_LEN_SQ && len_b_sq <= MIN_LEN_SQ {
        return (0.0, 0.0);
    }
    if len_a_sq <= MIN_LEN_SQ {
        return (0.0, (dot_b_off / len_b_sq).clamp(0.0, 1.0));
    }
    let dot_a_off = dir_a.dot(offset);
    if len_b_sq <= MIN_LEN_SQ {
        return ((-dot_a_off / len_a_sq).clamp(0.0, 1.0), 0.0);
    }

    let dot_ab = dir_a.dot(dir_b);
    let denom = dot_ab.mul_add(-dot_ab, len_a_sq * len_b_sq);
    let mut param_a = if denom > MIN_LEN_SQ {
        dot_a_off.mul_add(-len_b_sq, dot_ab * dot_b_off) / denom
    } else {
        0.0
    };
    param_a = param_a.clamp(0.0, 1.0);

    let mut param_b = dot_ab.mul_add(param_a, dot_b_off) / len_b_sq;
    if param_b < 0.0 {
        param_b = 0.0;
        param_a = (-dot_a_off / len_a_sq).clamp(0.0, 1.0);
    } else if param_b > 1.0 {
        param_b = 1.0;
        param_a = ((dot_ab - dot_a_off) / len_a_sq).clamp(0.0, 1.0);
    }
    (param_a, param_b)
}

/// Computes tree metadata: per-vertex root id, parent vertex, and depth from root.
fn tree_ancestry(graph: &CurveGraph) -> (Vec<usize>, Vec<Option<usize>>, Vec<usize>) {
    let n = graph.positions.len();
    let mut root_id = vec![0_usize; n];
    let mut parent = vec![None; n];
    let mut depth = vec![0_usize; n];
    let mut stack: Vec<(usize, usize, Option<usize>, usize)> = graph
        .roots
        .iter()
        .enumerate()
        .map(|(ri, &r)| (r, ri, None, 0))
        .collect();
    while let Some((u, ri, p, d)) = stack.pop() {
        root_id[u] = ri;
        parent[u] = p;
        depth[u] = d;
        for &v in graph.out_children(u) {
            stack.push((v, ri, Some(u), d + 1));
        }
    }
    (root_id, parent, depth)
}

/// Lowest common ancestor of two vertices in the same directed tree.
const fn tree_lca(mut a: usize, mut b: usize, parent: &[Option<usize>], depth: &[usize]) -> usize {
    while depth[a] > depth[b] {
        let Some(p) = parent[a] else { break };
        a = p;
    }
    while depth[b] > depth[a] {
        let Some(p) = parent[b] else { break };
        b = p;
    }
    while a != b {
        let (Some(pa), Some(pb)) = (parent[a], parent[b]) else {
            break;
        };
        a = pa;
        b = pb;
    }
    a
}

/// Exact intrinsic arc-length distance along a curve tree between points on edges `(ua, va)` and `(ub, vb)`
/// at root-relative arc coordinates `s_a in [s_root[ua], s_root[va]]` and `s_b in [s_root[ub], s_root[vb]]`.
fn tree_arc_distance(
    va: usize,
    vb: usize,
    s_a: f64,
    s_b: f64,
    parent: &[Option<usize>],
    depth: &[usize],
    s_root: &[f64],
) -> f64 {
    let j = tree_lca(va, vb, parent, depth);
    if j == va {
        (s_b - s_a).max(0.0)
    } else if j == vb {
        (s_a - s_b).max(0.0)
    } else {
        ((s_a - s_root[j]) + (s_b - s_root[j])).max(0.0)
    }
}

/// Assigns each edge a priority rank (smaller rank = outer, immovable against inner layers).
///
/// Raises an error on any unknown region name or attribute value rather than silently ignoring typos.
fn compute_edge_ranks(
    graph: &CurveGraph,
    layer_order: &[String],
    layer_attr: Option<&str>,
) -> Result<Vec<usize>, String> {
    let default_rank = layer_order.len();
    let mut ranks = vec![default_rank; graph.edges.len()];
    if layer_order.is_empty() {
        return Ok(ranks);
    }

    if let Some(attr_name) = layer_attr {
        let edge_vals: Vec<i32> = if let Some(attr) = graph.extra_edge_attrs.get(attr_name) {
            if attr.width != 1 {
                return Err(format!(
                    "layer_attr {attr_name:?} must have width 1, got {}",
                    attr.width
                ));
            }
            match &attr.values {
                Values::I32(vals) => vals.to_vec(),
                Values::F32(_) => return Err(format!("layer_attr {attr_name:?} must hold integer values")),
            }
        } else if let Some(attr) = graph.extra_point_attrs.get(attr_name) {
            if attr.width != 1 {
                return Err(format!(
                    "layer_attr {attr_name:?} must have width 1, got {}",
                    attr.width
                ));
            }
            match &attr.values {
                Values::I32(vals) => graph.edges.iter().map(|&[u, _]| vals[u]).collect(),
                Values::F32(_) => return Err(format!("layer_attr {attr_name:?} must hold integer values")),
            }
        } else {
            return Err(format!(
                "unknown layer_attr {attr_name:?} on curve point or edge attributes"
            ));
        };

        let mut present: Vec<i32> = edge_vals.clone();
        present.sort_unstable();
        present.dedup();

        for (rank, raw_val) in layer_order.iter().enumerate() {
            let target: i32 = raw_val.parse().map_err(|_| {
                format!("layer_order entry {raw_val:?} must be an integer for layer_attr {attr_name:?}")
            })?;
            if !present.contains(&target) {
                return Err(format!(
                    "unknown value {target} in layer_order for layer_attr {attr_name:?}; available values: {present:?}"
                ));
            }
            for (ei, &val) in edge_vals.iter().enumerate() {
                if val == target && rank < ranks[ei] {
                    ranks[ei] = rank;
                }
            }
        }
        return Ok(ranks);
    }

    for (rank, raw_name) in layer_order.iter().enumerate() {
        let region_key = if raw_name.starts_with("region/") {
            raw_name.clone()
        } else {
            format!("region/{raw_name}")
        };
        let Some(mask) = graph.edge_regions.get(&region_key) else {
            let mut available: Vec<&str> = graph
                .edge_regions
                .keys()
                .map(|k| k.strip_prefix("region/").unwrap_or(k.as_str()))
                .collect();
            available.sort_unstable();
            return Err(format!(
                "unknown region {raw_name:?} in layer_order; available edge regions: {available:?}"
            ));
        };
        for (ei, &active) in mask.iter().enumerate() {
            if active && rank < ranks[ei] {
                ranks[ei] = rank;
            }
        }
    }
    Ok(ranks)
}

#[derive(Clone, Copy)]
struct EllipsoidSection {
    r: DVec3,
    s: DVec3,
    t: DVec3,
    a: f64, // half_thickness along r
    b: f64, // half_width along s
    c: f64, // endcap radius min(a, b) along t
}

impl EllipsoidSection {
    fn new(half_w: f64, half_th: f64, tangent: DVec3, normal: DVec3, twist_deg: f64) -> Self {
        let tang = tangent.try_normalize().unwrap_or(DVec3::NEG_Y);
        let (nrm, binrm) = rotated_section_axes(tang, normal, twist_deg);
        let semi_a = half_th.max(0.0);
        let semi_b = half_w.max(0.0);
        Self {
            r: nrm,
            s: binrm,
            t: tang,
            a: semi_a,
            b: semi_b,
            c: semi_a.min(semi_b),
        }
    }

    #[inline]
    fn support(&self, u: DVec3) -> f64 {
        let ur = u.dot(self.r);
        let us = u.dot(self.s);
        let ut = u.dot(self.t);
        (self.a * ur)
            .mul_add(
                self.a * ur,
                (self.b * us).mul_add(self.b * us, (self.c * ut) * (self.c * ut)),
            )
            .sqrt()
    }

    #[inline]
    fn support_and_grad(&self, u: DVec3) -> (f64, DVec3) {
        let ur = u.dot(self.r);
        let us = u.dot(self.s);
        let ut = u.dot(self.t);
        let h = (self.a * ur)
            .mul_add(
                self.a * ur,
                (self.b * us).mul_add(self.b * us, (self.c * ut) * (self.c * ut)),
            )
            .sqrt();
        if h <= 1e-15 {
            return (0.0, DVec3::ZERO);
        }
        let inv_h = 1.0 / h;
        let grad =
            (self.r * (self.a * self.a * ur) + self.s * (self.b * self.b * us) + self.t * (self.c * self.c * ut))
                * inv_h;
        (h, grad)
    }
}

/// Finds the exact minimum-translation-vector `(dir, pen, r_a, r_b)` separating two twisted elliptical sections
/// via Minkowski-sum support minimization `min_{||n||=1} ((h_A(n) + h_B(n) + clearance) * scale - delta . n)`.
///
/// Returns `None` as soon as a separating axis with `pen <= tol` is discovered (e.g. shingled side-by-side ribbons).
#[allow(clippy::too_many_arguments, clippy::too_many_lines, clippy::similar_names)]
fn anisotropic_mtv(
    sec_a: EllipsoidSection,
    sec_b: EllipsoidSection,
    delta: DVec3,
    clearance: f64,
    scale: f64,
    tol: f64,
    ra_rank: usize,
    rb_rank: usize,
    coherent_tie_sign: f64,
) -> Option<(DVec3, f64, f64, f64)> {
    let eval = |n: DVec3| -> (f64, f64, f64) {
        let ha = sec_a.support(n);
        let hb = sec_b.support(n);
        let pen = (ha + hb + clearance).mul_add(scale, -delta.dot(n));
        (pen, ha, hb)
    };

    // Preferred fallback direction for coincident or nearly coplanar ribbons:
    // outer layer pushes inner behind `-r_outer`; same-rank ribbons shingle coherently along `coherent_tie_sign * r`.
    let default_dir = match ra_rank.cmp(&rb_rank) {
        Ordering::Less => -sec_a.r,
        Ordering::Greater => sec_b.r,
        Ordering::Equal => sec_a.r * coherent_tie_sign,
    };

    let mut candidates = [DVec3::ZERO; 12];
    let mut count = 0_usize;
    let mut push_cand = |v: DVec3| {
        if let Some(u) = v.try_normalize()
            && count < candidates.len()
        {
            candidates[count] = u;
            count += 1;
        }
    };
    push_cand(delta);
    push_cand(default_dir);
    push_cand(sec_a.r);
    push_cand(-sec_a.r);
    push_cand(sec_b.r);
    push_cand(-sec_b.r);
    push_cand(sec_a.s);
    push_cand(-sec_a.s);
    push_cand(sec_b.s);
    push_cand(-sec_b.s);
    push_cand(sec_a.r + sec_b.r);
    push_cand(sec_a.s + sec_b.s);

    let mut best_n = default_dir;
    let (mut best_pen, mut best_ha, mut best_hb) = eval(best_n);
    if best_pen <= tol {
        return None;
    }

    for &cand in &candidates[..count] {
        let ha_c = sec_a.support(cand);
        let hb_c = sec_b.support(cand);
        let proj = delta.dot(cand);
        // When centerlines are nearly coplanar along `cand`, break ±cand symmetry coherently using the
        // tree-pair shingle sign so adjacent stations never zig-zag across each other like a zipper.
        let oriented = if proj.abs() <= 0.25 * (ha_c + hb_c) {
            let align = cand.dot(default_dir);
            if align < -1e-12 {
                -cand
            } else if align > 1e-12 {
                cand
            } else if proj < -1e-12 {
                -cand
            } else {
                cand
            }
        } else if proj < 0.0 {
            -cand
        } else {
            cand
        };
        let (p, ha, hb) = eval(oriented);
        if p <= tol {
            return None;
        }
        if p < best_pen {
            best_pen = p;
            best_n = oriented;
            best_ha = ha;
            best_hb = hb;
        }
    }

    // Refine on the unit sphere S^2 via damped Riemannian gradient descent on `pen(n)`.
    for _ in 0..MTV_REFINE_ITERS {
        let (ha, ga) = sec_a.support_and_grad(best_n);
        let (hb, gb) = sec_b.support_and_grad(best_n);
        let grad = (ga + gb) * scale - delta;
        let tang_grad = grad - best_n * grad.dot(best_n);
        let g_norm = tang_grad.length();
        if g_norm <= 1e-10 {
            break;
        }
        let mut step = 1.0 / scale.mul_add((ha + hb).max(1e-5), g_norm);
        let mut improved = false;
        for _ in 0..5 {
            if let Some(next_n) = (best_n - tang_grad * step).try_normalize() {
                let (p, nha, nhb) = eval(next_n);
                if p <= tol {
                    return None;
                }
                if p < best_pen - 1e-12 {
                    best_pen = p;
                    best_n = next_n;
                    best_ha = nha;
                    best_hb = nhb;
                    improved = true;
                    break;
                }
            }
            step *= 0.5;
        }
        if !improved {
            break;
        }
    }

    // Layer-priority anti-piercing tuck: if an inner strand has poked into the front belly of an outer ribbon,
    // push it inward behind the outer ribbon (`-r_outer`) rather than popping it further out the front face.
    if ra_rank < rb_rank && delta.dot(sec_a.s).abs() < sec_a.b + sec_b.a && best_n.dot(sec_a.r) > 0.0 {
        let tuck = -sec_a.r;
        let (p, ha, hb) = eval(tuck);
        if p > tol {
            return Some((tuck, p, ha, hb));
        }
    } else if rb_rank < ra_rank && delta.dot(sec_b.s).abs() < sec_b.b + sec_a.a && best_n.dot(sec_b.r) < 0.0 {
        // Outer B pushes inner A along `-dir = -r_b`, i.e., `dir = +r_b`.
        let tuck = sec_b.r;
        let (p, ha, hb) = eval(tuck);
        if p > tol {
            return Some((tuck, p, ha, hb));
        }
    } else if ra_rank == rb_rank
        && sec_a.r.dot(sec_b.r) > 0.5
        && delta.dot(sec_a.s).abs() < sec_a.b + sec_b.b
        && best_n.dot(default_dir) < -0.5
    {
        // Same-rank shingling consistency: prevent parallel ribbons from flipping front/back mid-shaft.
        let (p, ha, hb) = eval(default_dir);
        if p > tol {
            return Some((default_dir, p, ha, hb));
        }
    }

    Some((best_n, best_pen, best_ha, best_hb))
}

struct ContactCorrection {
    ua: usize,
    va: usize,
    ub: usize,
    vb: usize,
    d_ua: DVec3,
    d_va: DVec3,
    d_ub: DVec3,
    d_vb: DVec3,
    pen: f64,
}

struct SolverContext<'a> {
    edges: &'a [[usize; 2]],
    widths: &'a [f32],
    thicknesses: &'a [f32],
    twists: &'a [f32],
    edge_ranks: &'a [usize],
    mobility: &'a [f64],
    u_norm: &'a [f64],
    s_root: &'a [f64],
    root_id: &'a [usize],
    parent: &'a [Option<usize>],
    depth: &'a [usize],
    shingle_signs: &'a BTreeMap<(usize, usize), f64>,
    backing: Option<&'a SignedSurface>,
    has_input_normals: bool,
    mode: RadiusMode,
    min_clearance_m: f64,
    min_surface_clearance_m: f64,
    root_fade_u: f64,
    convergence_tol_m: f64,
}

impl SolverContext<'_> {
    fn edge_max_radius(&self, ei: usize) -> f64 {
        let [u, v] = self.edges[ei];
        let th = f64::from(self.thicknesses[u].max(self.thicknesses[v]));
        let w = f64::from(self.widths[u].max(self.widths[v]));
        match self.mode {
            RadiusMode::Thickness => 0.5 * th,
            RadiusMode::Width => 0.5 * w,
            RadiusMode::Anisotropic => 0.5 * th.max(w),
        }
    }

    #[allow(clippy::similar_names, clippy::too_many_lines)]
    fn evaluate_pair(
        &self,
        ea_idx: usize,
        eb_idx: usize,
        positions: &[DVec3],
        normals: &[DVec3],
    ) -> Option<ContactCorrection> {
        let [ua, va] = self.edges[ea_idx];
        let [ub, vb] = self.edges[eb_idx];
        // Fast-path skip for edges sharing an endpoint vertex.
        if ua == ub || ua == vb || va == ub || va == vb {
            return None;
        }
        let (p0, p1) = (positions[ua], positions[va]);
        let (q0, q1) = (positions[ub], positions[vb]);
        let (s, t) = closest_segment_params(p0, p1, q0, q1);

        let mob_a = (self.mobility[va] - self.mobility[ua]).mul_add(s, self.mobility[ua]);
        let mob_b = (self.mobility[vb] - self.mobility[ub]).mul_add(t, self.mobility[ub]);
        let ra_rank = self.edge_ranks[ea_idx];
        let rb_rank = self.edge_ranks[eb_idx];

        // Scale target clearance by the movable side's root-pin mobility so convergent roots do not deadlock.
        let mut clearance_scale = match ra_rank.cmp(&rb_rank) {
            Ordering::Less => mob_b,
            Ordering::Greater => mob_a,
            Ordering::Equal => mob_a.max(mob_b),
        };
        if self.root_fade_u > 1e-12 {
            let u_a = (self.u_norm[va] - self.u_norm[ua]).mul_add(s, self.u_norm[ua]);
            let u_b = (self.u_norm[vb] - self.u_norm[ub]).mul_add(t, self.u_norm[ub]);
            // Only fade when BOTH endpoints sit buried inside the top canopy; any exposed mid/tip stays at 1.0.
            let u_max = u_a.max(u_b);
            if u_max < self.root_fade_u {
                clearance_scale *= smoothstep(0.0, self.root_fade_u, u_max);
            }
        }
        if clearance_scale <= 1e-9 {
            return None;
        }

        let ca = p0.lerp(p1, s);
        let cb = q0.lerp(q1, t);
        let delta = cb - ca;
        let dist = delta.length();

        let ta = (p1 - p0).try_normalize().unwrap_or(DVec3::NEG_Y);
        let tb = (q1 - q0).try_normalize().unwrap_or(DVec3::NEG_Y);
        let na = normals[ua]
            .lerp(normals[va], s)
            .try_normalize()
            .unwrap_or_else(|| stable_orthogonal(ta));
        let nb = normals[ub]
            .lerp(normals[vb], t)
            .try_normalize()
            .unwrap_or_else(|| stable_orthogonal(tb));

        let th_a = (f64::from(self.thicknesses[va]) - f64::from(self.thicknesses[ua]))
            .mul_add(s, f64::from(self.thicknesses[ua]));
        let w_a = (f64::from(self.widths[va]) - f64::from(self.widths[ua])).mul_add(s, f64::from(self.widths[ua]));
        let tw_a = (f64::from(self.twists[va]) - f64::from(self.twists[ua])).mul_add(s, f64::from(self.twists[ua]));
        let th_b = (f64::from(self.thicknesses[vb]) - f64::from(self.thicknesses[ub]))
            .mul_add(t, f64::from(self.thicknesses[ub]));
        let w_b = (f64::from(self.widths[vb]) - f64::from(self.widths[ub])).mul_add(t, f64::from(self.widths[ub]));
        let tw_b = (f64::from(self.twists[vb]) - f64::from(self.twists[ub])).mul_add(t, f64::from(self.twists[ub]));

        let (dir, pen, r_a, r_b) = match self.mode {
            RadiusMode::Thickness | RadiusMode::Width => {
                let (r_a, r_b) = if self.mode == RadiusMode::Thickness {
                    (0.5 * th_a, 0.5 * th_b)
                } else {
                    (0.5 * w_a, 0.5 * w_b)
                };
                let target_dist = (r_a + r_b + self.min_clearance_m) * clearance_scale;
                let base_pen = target_dist - dist;
                if base_pen <= self.convergence_tol_m {
                    return None;
                }
                let (ra_rot, _) = rotated_section_axes(ta, na, tw_a);
                let (rb_rot, _) = rotated_section_axes(tb, nb, tw_b);
                let (dir, pen) = if dist > 1e-12 {
                    if ra_rank < rb_rank && delta.dot(ra_rot) > 0.0 {
                        let tuck = -ra_rot;
                        let tuck_pen = target_dist - delta.dot(tuck);
                        (tuck, tuck_pen)
                    } else if rb_rank < ra_rank && delta.dot(rb_rot) < 0.0 {
                        let tuck = rb_rot;
                        let tuck_pen = target_dist - delta.dot(tuck);
                        (tuck, tuck_pen)
                    } else {
                        (delta / dist, base_pen)
                    }
                } else if ra_rank < rb_rank {
                    (-ra_rot, base_pen)
                } else if rb_rank < ra_rank {
                    (rb_rot, base_pen)
                } else {
                    (ra_rot, base_pen)
                };
                (dir, pen, r_a, r_b)
            }
            RadiusMode::Anisotropic => {
                let sec_a = EllipsoidSection::new(0.5 * w_a, 0.5 * th_a, ta, na, tw_a);
                let sec_b = EllipsoidSection::new(0.5 * w_b, 0.5 * th_b, tb, nb, tw_b);
                let ra = self.root_id[ua];
                let rb = self.root_id[ub];
                let canon = if ra <= rb { (ra, rb) } else { (rb, ra) };
                let base_sign = self.shingle_signs.get(&canon).copied().unwrap_or(1.0);
                let coherent_tie_sign = if ra <= rb { base_sign } else { -base_sign };
                anisotropic_mtv(
                    sec_a,
                    sec_b,
                    delta,
                    self.min_clearance_m,
                    clearance_scale,
                    self.convergence_tol_m,
                    ra_rank,
                    rb_rank,
                    coherent_tie_sign,
                )?
            }
        };

        // Arc-length same-tree adjacency: two points on the same curve separated by less than pi/2 * (r_a + r_b + c)
        // belong to the same local tube neighborhood (including curved bends) and cannot be in genuine self-contact.
        if self.root_id[ua] == self.root_id[ub] {
            let s_a = (self.s_root[va] - self.s_root[ua]).mul_add(s, self.s_root[ua]);
            let s_b = (self.s_root[vb] - self.s_root[ub]).mul_add(t, self.s_root[ub]);
            let arc_dist = tree_arc_distance(va, vb, s_a, s_b, self.parent, self.depth, self.s_root);
            if arc_dist < FRAC_PI_2 * (r_a + r_b + self.min_clearance_m) {
                return None;
            }
        }

        // Layer priority split: outer (smaller rank) pushes inner cleanly; equal rank splits 50/50.
        // When a backing surface pins `inner` at `min_surface_clearance_m`, let `outer` yield outward
        // for the unabsorbable portion of the inward push so tight 2-tier pinches never deadlock.
        let (share_a, share_b) = match ra_rank.cmp(&rb_rank) {
            Ordering::Less => {
                let mut s_out = 0.0_f64;
                let mut s_in = 1.0_f64;
                if let Some(surf) = self.backing
                    && mob_a > 1e-9
                    && let Some((sd_in, _, n_s)) = backing_clearance(surf, cb, self.has_input_normals.then_some(nb))
                {
                    let surf_r_in = match self.mode {
                        RadiusMode::Thickness => 0.5 * th_b,
                        RadiusMode::Width => 0.5 * w_b,
                        RadiusMode::Anisotropic => section_support_radius(0.5 * w_b, 0.5 * th_b, tb, nb, tw_b, n_s),
                    };
                    let headroom = sd_in - (self.min_surface_clearance_m + surf_r_in);
                    let inward_comp = (-dir).dot(n_s);
                    if inward_comp > 1e-3 && pen > 1e-12 {
                        let absorbable = headroom.max(0.0) / inward_comp;
                        if absorbable < pen {
                            s_in = (absorbable / pen).clamp(0.0, 1.0);
                            s_out = 1.0 - s_in;
                        }
                    }
                }
                (s_out, s_in)
            }
            Ordering::Greater => {
                let mut s_in = 1.0_f64;
                let mut s_out = 0.0_f64;
                if let Some(surf) = self.backing
                    && mob_b > 1e-9
                    && let Some((sd_in, _, n_s)) = backing_clearance(surf, ca, self.has_input_normals.then_some(na))
                {
                    let surf_r_in = match self.mode {
                        RadiusMode::Thickness => 0.5 * th_a,
                        RadiusMode::Width => 0.5 * w_a,
                        RadiusMode::Anisotropic => section_support_radius(0.5 * w_a, 0.5 * th_a, ta, na, tw_a, n_s),
                    };
                    let headroom = sd_in - (self.min_surface_clearance_m + surf_r_in);
                    let inward_comp = dir.dot(n_s);
                    if inward_comp > 1e-3 && pen > 1e-12 {
                        let absorbable = headroom.max(0.0) / inward_comp;
                        if absorbable < pen {
                            s_in = (absorbable / pen).clamp(0.0, 1.0);
                            s_out = 1.0 - s_in;
                        }
                    }
                }
                (s_in, s_out)
            }
            Ordering::Equal => {
                let sum = mob_a + mob_b;
                (mob_a / sum, mob_b / sum)
            }
        };

        let disp_a = -dir * (pen * share_a);
        let disp_b = dir * (pen * share_b);

        let (d_ua, d_va) = distribute_segment_shift(disp_a, s, self.mobility[ua], self.mobility[va]);
        let (d_ub, d_vb) = distribute_segment_shift(disp_b, t, self.mobility[ub], self.mobility[vb]);

        Some(ContactCorrection {
            ua,
            va,
            ub,
            vb,
            d_ua,
            d_va,
            d_ub,
            d_vb,
            pen,
        })
    }

    #[allow(clippy::similar_names)]
    fn compute_shingle_signs(&self, positions: &[DVec3], normals: &[DVec3]) -> BTreeMap<(usize, usize), f64> {
        let mut sums: BTreeMap<(usize, usize), f64> = BTreeMap::new();
        if self.mode != RadiusMode::Anisotropic {
            return sums;
        }
        let e_count = self.edges.len();
        let aabbs: Vec<Aabb> = (0..e_count)
            .map(|ei| {
                let [u, v] = self.edges[ei];
                let pad = 0.5f64.mul_add(self.min_clearance_m, self.edge_max_radius(ei)).max(0.0);
                Aabb::from_points([positions[u], positions[v]]).padded(pad)
            })
            .collect();
        let bvh = AabbBvh::build(&aabbs);
        let mut candidates = Vec::new();
        for ea_idx in 0..e_count {
            let [ua, va] = self.edges[ea_idx];
            let ra = self.root_id[ua];
            let rank_a = self.edge_ranks[ea_idx];
            candidates.clear();
            bvh.query_aabb(aabbs[ea_idx], &mut candidates);
            for &eb_idx in &candidates {
                if eb_idx <= ea_idx || self.edge_ranks[eb_idx] != rank_a {
                    continue;
                }
                let [ub, vb] = self.edges[eb_idx];
                let rb = self.root_id[ub];
                if ra == rb {
                    continue;
                }
                let (p0, p1) = (positions[ua], positions[va]);
                let (q0, q1) = (positions[ub], positions[vb]);
                let (s, t) = closest_segment_params(p0, p1, q0, q1);
                let ca = p0.lerp(p1, s);
                let cb = q0.lerp(q1, t);
                let ta = (p1 - p0).try_normalize().unwrap_or(DVec3::NEG_Y);
                let tb = (q1 - q0).try_normalize().unwrap_or(DVec3::NEG_Y);
                let na = normals[ua]
                    .lerp(normals[va], s)
                    .try_normalize()
                    .unwrap_or_else(|| stable_orthogonal(ta));
                let nb = normals[ub]
                    .lerp(normals[vb], t)
                    .try_normalize()
                    .unwrap_or_else(|| stable_orthogonal(tb));
                let tw_a =
                    (f64::from(self.twists[va]) - f64::from(self.twists[ua])).mul_add(s, f64::from(self.twists[ua]));
                let tw_b =
                    (f64::from(self.twists[vb]) - f64::from(self.twists[ub])).mul_add(t, f64::from(self.twists[ub]));
                let (ra_rot, _) = rotated_section_axes(ta, na, tw_a);
                let (rb_rot, _) = rotated_section_axes(tb, nb, tw_b);
                if ra_rot.dot(rb_rot) <= 0.0 {
                    continue;
                }
                let Some(r_avg) = (ra_rot + rb_rot).try_normalize() else {
                    continue;
                };
                let (canon, signed) = if ra < rb {
                    ((ra, rb), (cb - ca).dot(r_avg))
                } else {
                    ((rb, ra), (ca - cb).dot(r_avg))
                };
                *sums.entry(canon).or_insert(0.0) += signed;
            }
        }
        sums.into_iter()
            .map(|(k, v)| (k, if v >= 0.0 { 1.0 } else { -1.0 }))
            .collect()
    }

    fn detect_contacts(&self, positions: &[DVec3], normals: &[DVec3]) -> Vec<ContactCorrection> {
        let e_count = self.edges.len();
        let aabbs: Vec<Aabb> = (0..e_count)
            .map(|ei| {
                let [u, v] = self.edges[ei];
                let pad = 0.5f64.mul_add(self.min_clearance_m, self.edge_max_radius(ei)).max(0.0);
                Aabb::from_points([positions[u], positions[v]]).padded(pad)
            })
            .collect();
        let bvh = AabbBvh::build(&aabbs);

        // Parallel per-edge BVH query followed by deterministic ordering by `(ea_idx, eb_idx)`.
        let per_edge: Vec<Vec<ContactCorrection>> = (0..e_count)
            .into_par_iter()
            .map(|ea_idx| {
                let mut candidates = Vec::new();
                bvh.query_aabb(aabbs[ea_idx], &mut candidates);
                candidates.sort_unstable();
                let mut local = Vec::new();
                for eb_idx in candidates {
                    if eb_idx <= ea_idx {
                        continue;
                    }
                    if let Some(contact) = self.evaluate_pair(ea_idx, eb_idx, positions, normals) {
                        local.push(contact);
                    }
                }
                local
            })
            .collect();

        let total: usize = per_edge.iter().map(Vec::len).sum();
        let mut out = Vec::with_capacity(total);
        for chunk in per_edge {
            out.extend(chunk);
        }
        out
    }
}

fn distribute_segment_shift(shift: DVec3, param: f64, mob_u: f64, mob_v: f64) -> (DVec3, DVec3) {
    if shift.length_squared() <= MIN_LEN_SQ {
        return (DVec3::ZERO, DVec3::ZERO);
    }
    let wu = 1.0 - param;
    let wv = param;
    let denom = (wu * wu).mul_add(mob_u, wv * wv * mob_v);
    if denom <= 1e-12 {
        return (DVec3::ZERO, DVec3::ZERO);
    }
    (shift * (wu * mob_u / denom), shift * (wv * mob_v / denom))
}

fn measure_overlaps(contacts: &[ContactCorrection]) -> (usize, f64) {
    let max_pen = contacts.iter().map(|c| c.pen).fold(0.0_f64, f64::max);
    (contacts.len(), max_pen)
}

/// Projects `cand` on sphere `S(p_u, rest)` into the intersection with ball `B(orig_v, limit)` when it exceeds `limit`.
fn project_sphere_ball(p_u: DVec3, cand: DVec3, rest: f64, orig_v: DVec3, limit: f64) -> DVec3 {
    let offset = cand - orig_v;
    if offset.length_squared() <= limit * limit {
        return cand;
    }
    let to_orig = orig_v - p_u;
    let dist = to_orig.length();
    if dist <= 1e-12 || dist >= rest + limit || dist <= (rest - limit).abs() {
        return offset.try_normalize().map_or(orig_v, |dir| orig_v + dir * limit);
    }
    let axis = to_orig / dist;
    let axial = dist.mul_add(dist, rest.mul_add(rest, -(limit * limit))) / (2.0 * dist);
    let radial = axial.mul_add(-axial, rest * rest).max(0.0).sqrt();
    let cand_rel = cand - p_u;
    let perp = cand_rel - axis * cand_rel.dot(axis);
    let radial_dir = perp.try_normalize().unwrap_or_else(|| stable_orthogonal(axis));
    let projected = p_u + axis * axial + radial_dir * radial;
    let final_off = projected - orig_v;
    let final_mag = final_off.length();
    if final_mag > limit && final_mag > 1e-12 {
        orig_v + final_off * (limit / final_mag)
    } else {
        projected
    }
}

fn backing_clearance(backing: &SignedSurface, p: DVec3, outward_ref: Option<DVec3>) -> Option<(f64, DVec3, DVec3)> {
    let Some(ref_dir) = outward_ref.and_then(DVec3::try_normalize) else {
        return backing.signed_clearance(p);
    };
    backing.signed_clearance_aligned(p, ref_dir, f64::INFINITY)
}

#[allow(clippy::too_many_arguments)]
fn vertex_backing_clearance(
    backing: &SignedSurface,
    p: DVec3,
    outward_ref: Option<DVec3>,
    graph: &CurveGraph,
    v: usize,
    tangent: DVec3,
    normal: DVec3,
    mode: RadiusMode,
    min_surface_clearance_m: f64,
) -> Option<(f64, DVec3, DVec3, f64)> {
    let (mut sd, mut foot, mut n_s) = backing_clearance(backing, p, outward_ref)?;
    let mut surf_r = vertex_surface_support(graph, v, tangent, normal, n_s, mode);
    let mut h_min = min_surface_clearance_m + surf_r;
    if sd >= 0.0
        && sd < h_min
        && backing.is_closed()
        && let Some(ref_dir) = outward_ref.and_then(DVec3::try_normalize)
        && n_s.dot(ref_dir) < -0.1
    {
        let probe = foot - n_s * 1e-4;
        if let Some((_, exit_foot, exit_n)) = backing.signed_clearance_aligned(probe, ref_dir, f64::INFINITY)
            && exit_n.dot(ref_dir) > 0.0
        {
            sd = -p.distance(exit_foot);
            foot = exit_foot;
            n_s = exit_n;
            surf_r = vertex_surface_support(graph, v, tangent, normal, n_s, mode);
            h_min = min_surface_clearance_m + surf_r;
        }
    }
    Some((sd, foot, n_s, h_min))
}

fn vertex_surface_support(
    graph: &CurveGraph,
    v: usize,
    tangent: DVec3,
    normal: DVec3,
    surf_n: DVec3,
    mode: RadiusMode,
) -> f64 {
    let half_th = 0.5 * f64::from(graph.thicknesses[v]);
    let half_w = 0.5 * f64::from(graph.widths[v]);
    match mode {
        RadiusMode::Thickness => half_th,
        RadiusMode::Width => half_w,
        RadiusMode::Anisotropic => {
            section_support_radius(half_w, half_th, tangent, normal, f64::from(graph.twists[v]), surf_n)
        }
    }
}

/// Projects `cand` on sphere `|q - p_u| = rest` above the backing surface height floor `h_min`.
#[allow(clippy::too_many_arguments)]
fn project_sphere_above_surface(
    p_u: DVec3,
    cand: DVec3,
    rest: f64,
    backing: &SignedSurface,
    outward_ref: Option<DVec3>,
    graph: &CurveGraph,
    v: usize,
    tangent: DVec3,
    normal: DVec3,
    mode: RadiusMode,
    min_surface_clearance_m: f64,
) -> DVec3 {
    let Some((sd_q, foot_q, n_q, h_min)) = vertex_backing_clearance(
        backing,
        cand,
        outward_ref,
        graph,
        v,
        tangent,
        normal,
        mode,
        min_surface_clearance_m,
    ) else {
        return cand;
    };
    if sd_q >= h_min {
        return cand;
    }
    let plane_h = (cand - foot_q).dot(n_q);
    if plane_h < h_min {
        let du = (p_u - foot_q).dot(n_q) - h_min;
        if du <= -rest {
            return p_u + n_q * rest;
        }
        if du < rest {
            let circle_center = p_u - n_q * du;
            let radius = du.mul_add(-du, rest * rest).max(0.0).sqrt();
            let rel = cand - circle_center;
            let tang = rel - n_q * rel.dot(n_q);
            let dir = tang.try_normalize().unwrap_or_else(|| stable_orthogonal(n_q));
            return circle_center + dir * radius;
        }
    }
    // On non-convex overhangs (`du >= rest` or tilted smooth normals where `cand` is already on the `+n_q`
    // side of the tangent plane), lift strictly outward along `+n_q` rather than flipping to `-n_q`.
    let pushed = cand + n_q * (h_min - sd_q);
    let dir = (pushed - p_u).try_normalize().unwrap_or_else(|| stable_orthogonal(n_q));
    p_u + dir * rest
}

/// Resolves curve-to-curve overlaps with deterministic BVH PBD clearance and optional backing surface support.
///
/// Accounts for rotated anisotropic ribbons (`curve_width`, `curve_thickness`, `curve_twist`), layer priority,
/// arc-length same-tree adjacency, root pinning/fading, and arc-length preservation.
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
pub fn curve_resolve_overlap(
    mesh: &Mesh,
    surface: Option<&Mesh>,
    spec: &ResolveOverlapSpec,
) -> Result<(Mesh, ResolveOverlapReport), String> {
    let mode = validate_spec(spec)?;

    let backing = if let Some(surf_mesh) = surface {
        if surf_mesh.positions.is_empty() || surf_mesh.indices.is_empty() {
            return Err("backing surface mesh must contain triangles".into());
        }
        Some(
            SignedSurface::from_obstacle_cached(surf_mesh, 0.0)?
                .ok_or_else(|| "backing surface mesh must contain triangles".to_owned())?
                .0,
        )
    } else {
        None
    };

    let mut graph = CurveGraph::from_mesh(mesh)?;
    let n = graph.positions.len();
    let e_count = graph.edges.len();
    let orig_positions = graph.positions.clone();
    let rest_lengths = graph.edge_lengths();
    let (s_root, u_norm) = graph.vertex_arc_parameters();
    let orig_frames: Vec<RmfFrame> = compute_vertex_rmf(&graph);
    let had_input_normals = graph.has_normals;
    if !graph.has_normals {
        for (i, frame) in orig_frames.iter().enumerate() {
            graph.normals[i] = frame.normal;
        }
        graph.has_normals = true;
    }

    let (root_id, parent, depth) = tree_ancestry(&graph);
    let topo_order = graph.topological_order();
    let edge_ranks = compute_edge_ranks(&graph, &spec.layer_order, spec.layer_attr.as_deref())?;
    let mobility: Vec<f64> = (0..n)
        .map(|i| {
            if !spec.pin_root {
                1.0
            } else if u_norm[i] <= 1e-12 {
                0.0
            } else if spec.root_pin_u <= 1e-12 {
                1.0
            } else {
                smoothstep(0.0, spec.root_pin_u, u_norm[i])
            }
        })
        .collect();

    let empty_signs = BTreeMap::new();
    let init_ctx = SolverContext {
        edges: &graph.edges,
        widths: &graph.widths,
        thicknesses: &graph.thicknesses,
        twists: &graph.twists,
        edge_ranks: &edge_ranks,
        mobility: &mobility,
        u_norm: &u_norm,
        s_root: &s_root,
        root_id: &root_id,
        parent: &parent,
        depth: &depth,
        shingle_signs: &empty_signs,
        backing: backing.as_deref(),
        has_input_normals: had_input_normals,
        mode,
        min_clearance_m: spec.min_clearance_m,
        min_surface_clearance_m: spec.min_surface_clearance_m,
        root_fade_u: spec.root_fade_u,
        convergence_tol_m: spec.convergence_tol_m,
    };

    let mut positions = graph.positions.clone();
    let orig_normals = graph.normals.clone();
    let mut normals = orig_normals.clone();
    let shingle_signs = init_ctx.compute_shingle_signs(&positions, &normals);
    let ctx = SolverContext {
        shingle_signs: &shingle_signs,
        ..init_ctx
    };
    let mut tangents: Vec<DVec3> = orig_frames.iter().map(|f| f.tangent).collect();
    let initial_contacts = ctx.detect_contacts(&positions, &normals);
    let (overlaps_before, max_pen_before) = measure_overlaps(&initial_contacts);

    let enforce_surface_positions = |pos: &mut [DVec3], nrms: &[DVec3], tangs: &[DVec3]| -> bool {
        let Some(surf) = backing.as_deref() else {
            return false;
        };
        let mut pushed = false;
        for v in 0..n {
            if spec.pin_root && graph.in_deg[v] == 0 {
                continue;
            }
            let outward_ref = had_input_normals.then_some(nrms[v]);
            let Some((sd, foot, n_s, h_min)) = vertex_backing_clearance(
                surf,
                pos[v],
                outward_ref,
                &graph,
                v,
                tangs[v],
                nrms[v],
                mode,
                spec.min_surface_clearance_m,
            ) else {
                continue;
            };
            if sd < h_min - 1e-9 {
                let mut next_p = foot + n_s * h_min;
                if let Some(limit) = spec.max_push_m {
                    let off = next_p - orig_positions[v];
                    let mag = off.length();
                    if mag > limit {
                        next_p = orig_positions[v] + off * (limit / mag);
                    }
                }
                if next_p.distance_squared(pos[v]) > MIN_LEN_SQ {
                    pos[v] = next_p;
                    pushed = true;
                }
            }
        }
        pushed
    };

    let has_surface_penetration = |pos: &[DVec3], nrms: &[DVec3], tangs: &[DVec3]| -> bool {
        let Some(surf) = backing.as_deref() else {
            return false;
        };
        for v in 0..n {
            if spec.pin_root && graph.in_deg[v] == 0 {
                continue;
            }
            let outward_ref = had_input_normals.then_some(nrms[v]);
            let Some((sd, _, _, h_min)) = vertex_backing_clearance(
                surf,
                pos[v],
                outward_ref,
                &graph,
                v,
                tangs[v],
                nrms[v],
                mode,
                spec.min_surface_clearance_m,
            ) else {
                continue;
            };
            if sd < h_min - spec.convergence_tol_m {
                return true;
            }
        }
        false
    };

    let mut contacts = initial_contacts;
    let mut iterations_done = 0_usize;
    let mut delta_sum = vec![DVec3::ZERO; n];
    let mut delta_count = vec![0_usize; n];
    let mut total_moved = false;

    while iterations_done < spec.iterations
        && (!contacts.is_empty() || has_surface_penetration(&positions, &normals, &tangents))
    {
        iterations_done += 1;
        delta_sum.fill(DVec3::ZERO);
        delta_count.fill(0);

        let mut add = |v: usize, d: DVec3| {
            if d.length_squared() > MIN_LEN_SQ {
                delta_sum[v] += d;
                delta_count[v] += 1;
            }
        };
        for c in &contacts {
            add(c.ua, c.d_ua);
            add(c.va, c.d_va);
            add(c.ub, c.d_ub);
            add(c.vb, c.d_vb);
        }

        let mut any_moved = false;
        for v in 0..n {
            if delta_count[v] == 0 {
                continue;
            }
            let avg = delta_sum[v] / (delta_count[v] as f64);
            let mut next_p = positions[v] + avg * spec.stiffness;
            if let Some(limit) = spec.max_push_m {
                let offset = next_p - orig_positions[v];
                let mag = offset.length();
                if mag > limit {
                    next_p = orig_positions[v] + offset * (limit / mag);
                }
            }
            if next_p.distance_squared(positions[v]) > MIN_LEN_SQ {
                positions[v] = next_p;
                any_moved = true;
            }
        }

        if enforce_surface_positions(&mut positions, &normals, &tangents) {
            any_moved = true;
        }

        if spec.preserve_length && any_moved {
            for &u in &topo_order {
                let p_u = positions[u];
                for (&v, &eid) in graph.out_children(u).iter().zip(graph.out_edges_of(u).iter()) {
                    let rest = rest_lengths[eid];
                    if rest <= 1e-9 {
                        positions[v] = p_u;
                        continue;
                    }
                    let dir = positions[v] - p_u;
                    let mut cand = dir.try_normalize().map_or(positions[v], |unit| p_u + unit * rest);
                    if let Some(surf) = backing.as_deref() {
                        let outward_ref = had_input_normals.then_some(normals[v]);
                        cand = project_sphere_above_surface(
                            p_u,
                            cand,
                            rest,
                            surf,
                            outward_ref,
                            &graph,
                            v,
                            tangents[v],
                            normals[v],
                            mode,
                            spec.min_surface_clearance_m,
                        );
                        cand = project_sphere_above_surface(
                            p_u,
                            cand,
                            rest,
                            surf,
                            outward_ref,
                            &graph,
                            v,
                            tangents[v],
                            normals[v],
                            mode,
                            spec.min_surface_clearance_m,
                        );
                    }
                    if let Some(limit) = spec.max_push_m {
                        cand = project_sphere_ball(p_u, cand, rest, orig_positions[v], limit);
                    }
                    positions[v] = cand;
                }
            }
        }

        if any_moved {
            total_moved = true;
            // Recompute centered vertex tangents and transport each vertex's original normal cleanly
            // without accumulating drift across PBD iterations.
            let mut tan_accum = vec![DVec3::ZERO; n];
            for &[u, v] in &graph.edges {
                if let Some(t) = (positions[v] - positions[u]).try_normalize() {
                    tan_accum[u] += t;
                    tan_accum[v] += t;
                }
            }
            for i in 0..n {
                if let Some(t) = tan_accum[i].try_normalize() {
                    tangents[i] = t;
                    if mode == RadiusMode::Anisotropic {
                        normals[i] = transport_normal_across_tangent(orig_frames[i].tangent, orig_normals[i], t);
                    }
                }
            }
        }

        contacts = ctx.detect_contacts(&positions, &normals);
        if !any_moved {
            break;
        }
    }

    graph.positions = positions;
    if spec.transport == "rmf" && (total_moved || !had_input_normals) {
        transport_graph_normals(&mut graph, &orig_frames);
    }

    let min_surface_clearance_m = backing.as_deref().and_then(|surf| {
        let final_frames = compute_vertex_rmf(&graph);
        let mut min_clr = f64::INFINITY;
        for v in 0..n {
            if spec.pin_root && graph.in_deg[v] == 0 {
                continue;
            }
            let outward_ref = had_input_normals.then_some(graph.normals[v]);
            let Some((sd, _, _, h_min)) = vertex_backing_clearance(
                surf,
                graph.positions[v],
                outward_ref,
                &graph,
                v,
                final_frames[v].tangent,
                graph.normals[v],
                mode,
                spec.min_surface_clearance_m,
            ) else {
                continue;
            };
            let surf_r = h_min - spec.min_surface_clearance_m;
            min_clr = min_clr.min(sd - surf_r);
        }
        min_clr.is_finite().then_some(min_clr)
    });

    let (overlaps_after, max_pen_after) = measure_overlaps(&contacts);
    let max_push = orig_positions
        .iter()
        .zip(&graph.positions)
        .map(|(a, b)| a.distance(*b))
        .fold(0.0_f64, f64::max);
    let surface_converged =
        min_surface_clearance_m.is_none_or(|c| c >= spec.min_surface_clearance_m - spec.convergence_tol_m);

    let report = ResolveOverlapReport {
        vertices: n,
        edges: e_count,
        overlaps_before,
        overlaps_after,
        max_penetration_before_m: max_pen_before,
        max_penetration_after_m: max_pen_after,
        max_push_m: max_push,
        min_surface_clearance_m,
        iterations: iterations_done,
        converged: overlaps_after == 0 && surface_converged,
        transport: spec.transport.clone(),
    };
    Ok((graph.to_mesh()?, report))
}
