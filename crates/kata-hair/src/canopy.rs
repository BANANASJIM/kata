//! Continuous sculpted upper-crown canopy shell with manifold `split_u` detachment into individual locks,
//! curved parting-seam (`root_seam`) crowns, and per-seam / longitudinal `flute_depth` sculpting.

use std::collections::BTreeMap;

use glam::DVec3;
use kata_lib::curve::rmf::{RmfFrame, resolve_graph_frames};
use kata_lib::curve::{CurveGraph, Segment, to_f32};
use kata_model::{Mesh, Values};
use serde::{Deserialize, Serialize};

use crate::builder::{
    CardBuilder, PolyCorner, collect_discrete_int_columns, map_v0, read_curve_root_uv, split_cap_v_ranges,
    subset_discrete_ints,
};
use crate::section::{SectionProfile, TipMode};
use crate::{
    BranchState, CardsSpec, SweepContext, compute_uv_slots, edge_regions, morph_lerp, parse_uv_density,
    parse_uv_layout, root_uv_lerp, rotated_frame, segment_edge_at_u, strand_physical_dims, sweep_segment,
};

const MIN_LEN: f64 = 1e-9;
const CROTCH_V_FRAC: f64 = 0.05;
const CROTCH_V_GAP_FRAC: f64 = 0.025;
const CROWN_CAP_V_FRAC: f64 = 0.04;
const END_CAP_V_FRAC: f64 = 0.22;
const END_CAP_V_GAP_FRAC: f64 = 0.06;
/// Bank roots closer to `root_seam` than this share of `seam_depth_m` leave the crown shoulders no width to roll over.
const ROOT_CLEARANCE_DEPTH_FRAC: f64 = 0.25;
const MIN_ROOT_CLEARANCE_M: f64 = 1e-3;

const fn default_split_u() -> f64 {
    0.30
}
const fn default_flute_depth() -> f64 {
    0.25
}
fn default_section() -> String {
    "crescent".to_owned()
}
fn default_tip() -> String {
    "welded_point".to_owned()
}
const fn default_true() -> bool {
    true
}
const fn default_width_scale() -> f64 {
    1.0
}
const fn default_thickness_scale() -> f64 {
    1.0
}
const fn default_root_thickness_floor() -> f64 {
    0.01
}
const fn default_uv_pad() -> f64 {
    0.005
}
fn default_uv_layout() -> String {
    "atlas_rows".to_owned()
}
fn default_uv_density() -> String {
    "area".to_owned()
}
const fn default_uv_slots() -> usize {
    8
}

/// Parameters for [`canopy`].
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CanopySpec {
    #[serde(default = "default_split_u")]
    pub split_u: f64,
    #[serde(default)]
    pub split_u_per_strand: Option<Vec<f64>>,
    #[serde(default)]
    pub wrap: bool,
    #[serde(default = "default_flute_depth")]
    pub flute_depth: f64,
    #[serde(default)]
    pub flute_depth_values: Option<Vec<f64>>,
    #[serde(default)]
    pub flute_depth_profile: Option<Vec<f64>>,
    #[serde(default)]
    pub flute_depth_per_seam: Option<Vec<Vec<f64>>>,
    #[serde(default)]
    pub flute_depth_overrides: Option<BTreeMap<usize, Vec<f64>>>,
    #[serde(default)]
    pub bank_per_strand: Option<Vec<i32>>,
    #[serde(default)]
    pub bank_attr: Option<String>,
    #[serde(default)]
    pub seam_depth_m: Option<f64>,
    #[serde(default = "default_section")]
    pub section: String,
    #[serde(default)]
    pub custom_section: Option<Vec<[f64; 2]>>,
    #[serde(default = "default_true")]
    pub custom_closed: bool,
    #[serde(default = "default_tip")]
    pub tip: String,
    #[serde(default = "default_width_scale")]
    pub width_scale: f64,
    #[serde(default = "default_thickness_scale")]
    pub thickness_scale: f64,
    #[serde(default = "default_root_thickness_floor")]
    pub root_thickness_floor: f64,
    #[serde(default = "default_uv_pad")]
    pub uv_pad: f64,
    #[serde(default = "default_uv_layout")]
    pub uv_layout: String,
    #[serde(default = "default_uv_density")]
    pub uv_density: String,
    #[serde(default = "default_uv_slots")]
    pub uv_slots: usize,
    #[serde(default = "default_true")]
    pub cap_roots: bool,
}

/// Report returned by [`canopy`].
#[derive(Clone, Debug, Serialize)]
pub struct CanopyReport {
    pub strands: usize,
    pub seams_welded: usize,
    pub splits: usize,
    pub wrap: bool,
    pub parted: bool,
    pub section: String,
    pub tip: String,
    pub uv_layout: String,
    pub uv_density: String,
    pub polygons: usize,
    pub outer_faces: usize,
    pub inner_faces: usize,
    pub min_uv_width_px_at_1k: f64,
    pub min_uv1_width_px_at_1k: f64,
    pub warnings: Vec<String>,
}

struct SampledStation {
    pos: DVec3,
    t: DVec3,
    r: DVec3,
    s: DVec3,
    hw: f64,
    hth: f64,
    morphs: Vec<[f32; 3]>,
    root_uv: [f32; 2],
}

#[derive(Clone)]
struct StrandStationRing {
    /// Length `R + 1`: `outer[0]` is left boundary, `outer[R]` is right boundary.
    outer: Vec<u64>,
    /// Length `M - R + 1` for closed sections (empty for open): `inner[0]` is right boundary, `inner[M - R]` is left.
    inner: Vec<u64>,
    s: DVec3,
    t: DVec3,
}

struct StrandCanopyUv {
    u0_range: [f64; 2],
    v0_body_range: [f64; 2],
    v0_crown_top: f64,
    uv1_outer_u: [f64; 2],
    uv1_inner_u: [f64; 2],
    uv1_outer_body_v: [f64; 2],
    uv1_outer_crown_top: f64,
    uv1_outer_crotch_v: [f64; 2],
    uv1_inner_body_v: [f64; 2],
    uv1_inner_crotch_v: [f64; 2],
    uv1_root_cap_v: [f64; 2],
    uv1_tip_cap_v: [f64; 2],
}

struct DetachedHandoff {
    strand_idx: usize,
    start_ring: Vec<u64>,
    start_v: f64,
    start_s: DVec3,
    start_t: DVec3,
    detach_width_blend: Option<(f64, f64, f64, f64)>,
}

struct PartingPolyline {
    pts: Vec<DVec3>,
    normals: Option<Vec<DVec3>>,
    tau: Vec<f64>,
    total_len: f64,
}

impl PartingPolyline {
    fn from_mesh(mesh: &Mesh) -> Result<Self, String> {
        let graph = CurveGraph::from_mesh(mesh).map_err(|e| format!("invalid root_seam curve: {e}"))?;
        let chains = graph
            .unbranched_chains()
            .map_err(|e| format!("root_seam must be a single unbranched curve: {e}"))?;
        if chains.len() != 1 || chains[0].vertices.len() < 2 {
            return Err(format!(
                "root_seam must be a single open curve with at least 2 points; got {} chain(s)",
                chains.len()
            ));
        }
        let verts = &chains[0].vertices;
        let pts: Vec<DVec3> = verts.iter().map(|&v| graph.positions[v]).collect();
        let normals = if graph.has_normals {
            Some(verts.iter().map(|&v| graph.normals[v]).collect())
        } else {
            None
        };
        let mut s = Vec::with_capacity(pts.len());
        s.push(0.0_f64);
        for pair in pts.windows(2) {
            s.push(s[s.len() - 1] + pair[0].distance(pair[1]));
        }
        let total_len = s[s.len() - 1];
        if !total_len.is_finite() || total_len <= 1e-6 {
            return Err("root_seam curve must have non-zero arc length".into());
        }
        let tau = s.into_iter().map(|v| (v / total_len).clamp(0.0, 1.0)).collect();
        Ok(Self {
            pts,
            normals,
            tau,
            total_len,
        })
    }

    fn sample(&self, t_raw: f64) -> (DVec3, DVec3, Option<DVec3>) {
        let t = t_raw.clamp(0.0, 1.0);
        let n = self.pts.len();
        let mut lo = 0_usize;
        for i in 0..(n - 1) {
            if self.tau[i + 1] >= t || i + 1 == n - 1 {
                lo = i;
                break;
            }
        }
        let hi = (lo + 1).min(n - 1);
        let dt = self.tau[hi] - self.tau[lo];
        let alpha = if dt > MIN_LEN {
            ((t - self.tau[lo]) / dt).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let pos = self.pts[lo].lerp(self.pts[hi], alpha);
        let tan = (self.pts[hi] - self.pts[lo])
            .try_normalize()
            .unwrap_or_else(|| (self.pts[n - 1] - self.pts[0]).try_normalize().unwrap_or(DVec3::Z));
        let nrm = self
            .normals
            .as_ref()
            .map(|ns| ns[lo].lerp(ns[hi], alpha).try_normalize().unwrap_or(ns[lo]));
        (pos, tan, nrm)
    }

    fn project(&self, p: DVec3) -> (f64, DVec3, DVec3) {
        let mut best_d2 = f64::INFINITY;
        let mut best_tau = 0.0_f64;
        let mut best_pos = self.pts[0];
        let mut best_dir = (self.pts[1] - self.pts[0]).try_normalize().unwrap_or(DVec3::Z);
        for i in 0..(self.pts.len() - 1) {
            let a = self.pts[i];
            let b = self.pts[i + 1];
            let ab = b - a;
            let len_sq = ab.length_squared();
            let alpha = if len_sq > 1e-20 {
                ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let q = a + ab * alpha;
            let d2 = p.distance_squared(q);
            if d2 < best_d2 {
                best_d2 = d2;
                best_tau = (self.tau[i + 1] - self.tau[i]).mul_add(alpha, self.tau[i]);
                best_pos = q;
                best_dir = ab.try_normalize().unwrap_or(best_dir);
            }
        }
        (best_tau, best_pos, best_dir)
    }
}

struct PartingLayout {
    polyline: PartingPolyline,
    n_right: usize,
    n_left: usize,
    right_taus: Vec<f64>,
    left_taus: Vec<f64>,
}

#[inline]
fn smoothstep01(t: f64) -> f64 {
    let c = t.clamp(0.0, 1.0);
    c * c * 2.0f64.mul_add(-c, 3.0)
}

#[inline]
fn cosine_flute_weight(x_norm: f64) -> f64 {
    f64::midpoint(1.0, (std::f64::consts::PI * x_norm.clamp(-1.0, 1.0)).cos())
}

/// Evaluates a normal-projected cubic Hermite dome arc between `(p_a, n_a)` and `(p_b, n_b)` at `t in [0, 1]`.
///
/// Reduces identically to linear interpolation on flat fans (`n_a == n_b` perpendicular to `p_b - p_a`) while
/// tracking curved crown domes to fourth order without chord-sagitta faceting.
fn hermite_dome_point(p_a: DVec3, n_a: DVec3, p_b: DVec3, n_b: DVec3, t: f64) -> DVec3 {
    let tc = t.clamp(0.0, 1.0);
    let d = p_b - p_a;
    let len = d.length();
    if len <= MIN_LEN || n_a.dot(n_b) <= 0.0 {
        return p_a.lerp(p_b, tc);
    }
    let max_proj = 0.45 * len;
    let da = d.dot(n_a).clamp(-max_proj, max_proj);
    let db = d.dot(n_b).clamp(-max_proj, max_proj);
    let t_a = d - n_a * da;
    let t_b = d - n_b * db;
    let t2 = tc * tc;
    let t3 = t2 * tc;
    let h00 = 2.0f64.mul_add(t3, (-3.0f64).mul_add(t2, 1.0));
    let h10 = (-2.0f64).mul_add(t2, t3 + tc);
    let h01 = (-2.0f64).mul_add(t3, 3.0 * t2);
    let h11 = t3 - t2;
    p_a * h00 + t_a * h10 + p_b * h01 + t_b * h11
}

#[allow(clippy::cast_precision_loss)]
fn sample_profile(profile: &[f64], t: f64) -> f64 {
    let n = profile.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return profile[0];
    }
    let tc = t.clamp(0.0, 1.0) * ((n - 1) as f64);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let idx = (tc.floor() as usize).min(n - 2);
    let frac = smoothstep01(tc - (idx as f64));
    (profile[idx + 1] - profile[idx]).mul_add(frac, profile[idx])
}

fn validate_flute_values(vals: &[f64], label: &str) -> Result<(), String> {
    if vals.is_empty() {
        return Err(format!("{label} must not be empty"));
    }
    for &v in vals {
        if !v.is_finite() || !(0.0..=1.0).contains(&v) {
            return Err(format!("{label} values must be finite and in [0, 1], got {v}"));
        }
    }
    Ok(())
}

fn resolve_seam_flute_profiles(spec: &CanopySpec, n_seams: usize) -> Result<Vec<Vec<f64>>, String> {
    if !spec.flute_depth.is_finite() || !(0.0..=1.0).contains(&spec.flute_depth) {
        return Err("flute_depth must be finite and in [0, 1]".into());
    }
    if let Some(per) = &spec.flute_depth_per_seam {
        if per.len() != n_seams {
            return Err(format!(
                "flute_depth per-seam sequence length {} must match seam count {n_seams}",
                per.len()
            ));
        }
        for (i, prof) in per.iter().enumerate() {
            validate_flute_values(prof, &format!("flute_depth[{i}]"))?;
        }
        return Ok(per.clone());
    }
    let default_prof = if let Some(prof) = &spec.flute_depth_profile {
        validate_flute_values(prof, "flute_depth profile")?;
        prof.clone()
    } else {
        vec![spec.flute_depth]
    };
    if let Some(overrides) = &spec.flute_depth_overrides {
        let mut profiles = vec![default_prof; n_seams];
        for (&seam_i, prof) in overrides {
            if seam_i >= n_seams {
                return Err(format!(
                    "flute_depth seam index {seam_i} out of range for {n_seams} seam(s)"
                ));
            }
            validate_flute_values(prof, &format!("flute_depth[{seam_i}]"))?;
            profiles[seam_i].clone_from(prof);
        }
        return Ok(profiles);
    }
    if let Some(vals) = &spec.flute_depth_values {
        validate_flute_values(vals, "flute_depth")?;
        if vals.len() == n_seams {
            return Ok(vals.iter().map(|&v| vec![v]).collect());
        }
        return Ok(vec![vals.clone(); n_seams]);
    }
    Ok(vec![default_prof; n_seams])
}

#[allow(clippy::too_many_arguments)]
fn sample_root_segment(
    graph: &CurveGraph,
    seg: &Segment,
    frames: &[RmfFrame],
    u_norm: &[f64],
    root_uvs: Option<&[[f32; 2]]>,
    section: &SectionProfile,
    spec: &CardsSpec,
    u_target: f64,
) -> SampledStation {
    let n = seg.vertices.len();
    let mut lo = 0_usize;
    for i in 0..(n - 1) {
        if u_norm[seg.vertices[i + 1]] >= u_target || i + 1 == n - 1 {
            lo = i;
            break;
        }
    }
    let hi = (lo + 1).min(n - 1);
    let va = seg.vertices[lo];
    let vb = seg.vertices[hi];
    let ua = u_norm[va];
    let ub = u_norm[vb];
    let alpha = if (ub - ua).abs() > MIN_LEN {
        ((u_target - ua) / (ub - ua)).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let pos = graph.positions[va].lerp(graph.positions[vb], alpha);
    let fa = frames[lo];
    let fb = frames[hi];
    let t = fa.tangent.lerp(fb.tangent, alpha).try_normalize().unwrap_or(fa.tangent);
    let r_raw = fa.normal.lerp(fb.normal, alpha);
    let r_proj = r_raw - t * r_raw.dot(t);
    let r_base = r_proj.try_normalize().unwrap_or(fa.normal);
    let s_base = r_base.cross(t).try_normalize().unwrap_or(fa.binormal);
    let twist = f64::from(graph.twists[vb] - graph.twists[va]).mul_add(alpha, f64::from(graph.twists[va]));
    let (t_rot, r_rot, s_rot) = rotated_frame(
        RmfFrame {
            tangent: t,
            normal: r_base,
            binormal: s_base,
        },
        to_f32(twist),
    );

    let w_val = f64::from(graph.widths[vb] - graph.widths[va]).mul_add(alpha, f64::from(graph.widths[va]));
    let th_val =
        f64::from(graph.thicknesses[vb] - graph.thicknesses[va]).mul_add(alpha, f64::from(graph.thicknesses[va]));
    let hw = (0.5 * w_val * spec.width_scale).max(1e-4);
    let raw_hth = 0.5 * th_val * spec.thickness_scale;
    let root_floor = hw * spec.root_thickness_floor * (1.0 - u_target.clamp(0.0, 1.0));
    let hth = if section.closed {
        raw_hth.max(root_floor).max(1e-4)
    } else {
        raw_hth.max(0.0)
    };
    let morphs = morph_lerp(graph, va, vb, alpha);
    let root_uv = root_uv_lerp(root_uvs, va, vb, alpha);

    SampledStation {
        pos,
        t: t_rot,
        r: r_rot,
        s: s_rot,
        hw,
        hth,
        morphs,
        root_uv,
    }
}

fn avg_morphs(a: &[[f32; 3]], b: &[[f32; 3]]) -> Vec<[f32; 3]> {
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            [
                f32::midpoint(x[0], y[0]),
                f32::midpoint(x[1], y[1]),
                f32::midpoint(x[2], y[2]),
            ]
        })
        .collect()
}

#[allow(clippy::fn_params_excessive_bools)]
fn build_canopy_uv_bands(
    slot: &crate::StrandUvSlot,
    has_seam_crotch: bool,
    has_root_cap: bool,
    has_tip_cap: bool,
    has_crown_dome_cap: bool,
) -> StrandCanopyUv {
    let dv0 = (slot.v0_range[1] - slot.v0_range[0]).max(0.0);
    let v0_crown_top = slot.v0_range[0];
    let v0_body_lo = if has_crown_dome_cap {
        dv0.mul_add(CROWN_CAP_V_FRAC, slot.v0_range[0])
    } else {
        slot.v0_range[0]
    };

    let dv1 = (slot.uv1_v_range[1] - slot.uv1_v_range[0]).max(0.0);
    let outer_crotch_h = dv1 * CROTCH_V_FRAC;
    let outer_crotch_gap = dv1 * CROTCH_V_GAP_FRAC;
    let uv1_outer_crotch_v = [slot.uv1_v_range[1] - outer_crotch_h, slot.uv1_v_range[1]];
    let outer_body_hi = if has_seam_crotch {
        slot.uv1_v_range[1] - outer_crotch_h - outer_crotch_gap
    } else {
        slot.uv1_v_range[1]
    };
    let uv1_outer_crown_top = slot.uv1_v_range[0];
    let outer_body_lo = if has_crown_dome_cap {
        dv1.mul_add(CROWN_CAP_V_FRAC, slot.uv1_v_range[0])
    } else {
        slot.uv1_v_range[0]
    };

    let (inner_body_0, uv1_root_cap_v, uv1_tip_cap_v) = split_cap_v_ranges(slot.uv1_v_range, has_root_cap, has_tip_cap);
    let inner_dv = (inner_body_0[1] - inner_body_0[0]).max(0.0);
    let inner_crotch_h = inner_dv * CROTCH_V_FRAC;
    let inner_crotch_gap = inner_dv * CROTCH_V_GAP_FRAC;
    let uv1_inner_crotch_v = [inner_body_0[1] - inner_crotch_h, inner_body_0[1]];
    let inner_body_hi = if has_seam_crotch {
        inner_body_0[1] - inner_crotch_h - inner_crotch_gap
    } else {
        inner_body_0[1]
    };

    StrandCanopyUv {
        u0_range: slot.u0_range,
        v0_body_range: [v0_body_lo, slot.v0_range[1]],
        v0_crown_top,
        uv1_outer_u: slot.uv1_outer_u,
        uv1_inner_u: slot.uv1_inner_u,
        uv1_outer_body_v: [outer_body_lo, outer_body_hi],
        uv1_outer_crown_top,
        uv1_outer_crotch_v,
        uv1_inner_body_v: [inner_body_0[0], inner_body_hi],
        uv1_inner_crotch_v,
        uv1_root_cap_v,
        uv1_tip_cap_v,
    }
}

/// Emits the watertight root cap at `u = 0` for an open-fan canopy (`wrap = false`, `section.closed`).
#[allow(clippy::too_many_arguments, clippy::too_many_lines, clippy::similar_names)]
fn cap_open_canopy_roots(
    builder: &mut CardBuilder,
    section: &SectionProfile,
    rings_0: &[StrandStationRing],
    uv_bands: &[StrandCanopyUv],
    root_regions: &[Vec<usize>],
    strand_int_attrs: &[Vec<i32>],
    orig_strand_indices: &[i32],
) {
    let n_strands = rings_0.len();
    let m = section.vertices.len();
    let r_idx = section.right_edge;
    let inner_edges = m - r_idx;
    let cap_group = builder.alloc_group();

    let u_o: Vec<f64> = (0..=r_idx).map(|j| section.vertices[j].u_s).collect();
    let u_i: Vec<f64> = (0..=inner_edges)
        .map(|k| {
            let sec_j = (r_idx + inner_edges - k) % m;
            section.vertices[sec_j].u_s
        })
        .collect();

    for si in 0..n_strands {
        builder.set_active_int_attrs(strand_int_attrs[si].clone());
        let uv = &uv_bands[si];
        let ring = &rings_0[si];
        let regions = &root_regions[si];
        let strand_id = orig_strand_indices[si];

        let dv0 = (uv.v0_body_range[1] - uv.v0_body_range[0]).max(0.0);
        let v0_cap = [uv.v0_body_range[0], dv0.mul_add(CROWN_CAP_V_FRAC, uv.v0_body_range[0])];
        let du0 = uv.u0_range[1] - uv.u0_range[0];
        let du1 = uv.uv1_inner_u[1] - uv.uv1_inner_u[0];
        let cap_tu = -ring.s;
        let cap_tv = ring.t.cross(ring.s);

        let outer_pts = &ring.outer;
        let inner_lr: Vec<u64> = ring.inner.iter().copied().rev().collect();

        // Top-left V-down: `is_top_row = true` sits at smaller V (`v_cap[0]`), `false` at larger V (`v_cap[1]`).
        let mk_c = |pid: u64, u_s_val: f64, is_top_row: bool| -> PolyCorner {
            let u_cap = 1.0 - u_s_val;
            let v0 = to_f32(if is_top_row { v0_cap[0] } else { v0_cap[1] });
            let v1 = to_f32(if is_top_row {
                uv.uv1_root_cap_v[0]
            } else {
                uv.uv1_root_cap_v[1]
            });
            PolyCorner {
                point_id: pid,
                smooth_group: cap_group,
                uv0: [to_f32(du0.mul_add(u_cap, uv.u0_range[0])), v0],
                uv1: [to_f32(du1.mul_add(u_cap, uv.uv1_inner_u[0])), v1],
                tangent_u: cap_tu,
                tangent_v: cap_tv,
                flow: [0.0, -1.0],
            }
        };

        let left_pinched = si == 0;
        let right_pinched = si + 1 == n_strands;
        let (mut a, mut b) = if left_pinched {
            builder.push_tri(
                [
                    mk_c(outer_pts[0], 0.0, false),
                    mk_c(outer_pts[1], u_o[1], true),
                    mk_c(inner_lr[1], u_i[1], false),
                ],
                regions,
                false,
                strand_id,
            );
            (1_usize, 1_usize)
        } else {
            (0_usize, 0_usize)
        };

        let end_a = if right_pinched { r_idx - 1 } else { r_idx };
        let end_b = if right_pinched { inner_edges - 1 } else { inner_edges };

        while a < end_a || b < end_b {
            let next_a_u = u_o.get(a + 1).copied().unwrap_or(f64::INFINITY);
            let next_b_u = u_i.get(b + 1).copied().unwrap_or(f64::INFINITY);
            let take_a = a < end_a && (b == end_b || next_a_u <= next_b_u);
            if take_a {
                builder.push_tri(
                    [
                        mk_c(outer_pts[a], u_o[a], true),
                        mk_c(outer_pts[a + 1], u_o[a + 1], true),
                        mk_c(inner_lr[b], u_i[b], false),
                    ],
                    regions,
                    false,
                    strand_id,
                );
                a += 1;
            } else {
                builder.push_tri(
                    [
                        mk_c(inner_lr[b + 1], u_i[b + 1], false),
                        mk_c(inner_lr[b], u_i[b], false),
                        mk_c(outer_pts[a], u_o[a], true),
                    ],
                    regions,
                    false,
                    strand_id,
                );
                b += 1;
            }
        }

        if right_pinched {
            builder.push_tri(
                [
                    mk_c(outer_pts[end_a], u_o[end_a], true),
                    mk_c(outer_pts[r_idx], 1.0, false),
                    mk_c(inner_lr[end_b], u_i[end_b], false),
                ],
                regions,
                false,
                strand_id,
            );
        }
    }
}

/// Emits the closed 360-degree dome crown apex cap (`wrap = true`, `section.closed`) on outer and inner shells.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::similar_names
)]
fn cap_wrapped_crown_dome(
    builder: &mut CardBuilder,
    section: &SectionProfile,
    rings_0: &[StrandStationRing],
    stations_0: &[SampledStation],
    uv_bands: &[StrandCanopyUv],
    root_regions: &[Vec<usize>],
    strand_int_attrs: &[Vec<i32>],
    orig_strand_indices: &[i32],
    canopy_outer_group: u32,
    canopy_inner_group: u32,
) {
    let n_strands = rings_0.len();
    let m = section.vertices.len();
    let r_idx = section.right_edge;
    let inner_edges = m - r_idx;

    let mut out_sum = DVec3::ZERO;
    let mut out_cnt = 0_usize;
    let mut in_sum = DVec3::ZERO;
    let mut in_cnt = 0_usize;
    let mut r_sum = DVec3::ZERO;
    let mut hth_sum = 0.0_f64;
    let mut uv_sum = [0.0_f64; 2];
    let morph_len = stations_0[0].morphs.len();
    let mut morph_sum = vec![[0.0_f64; 3]; morph_len];

    for (ring, st) in rings_0.iter().zip(stations_0) {
        for &pid in &ring.outer[..r_idx] {
            out_sum += builder.point(pid);
            out_cnt += 1;
        }
        for &pid in &ring.inner[..inner_edges] {
            in_sum += builder.point(pid);
            in_cnt += 1;
        }
        r_sum += st.r;
        hth_sum += st.hth;
        uv_sum[0] += f64::from(st.root_uv[0]);
        uv_sum[1] += f64::from(st.root_uv[1]);
        for (dst, src) in morph_sum.iter_mut().zip(&st.morphs) {
            dst[0] += f64::from(src[0]);
            dst[1] += f64::from(src[1]);
            dst[2] += f64::from(src[2]);
        }
    }

    let out_centroid = out_sum / (out_cnt.max(1) as f64);
    let in_centroid = in_sum / (in_cnt.max(1) as f64);
    let mean_radius: f64 = rings_0
        .iter()
        .map(|ring| builder.point(ring.outer[0]).distance(out_centroid))
        .sum::<f64>()
        / (n_strands as f64);
    let mean_hth = hth_sum / (n_strands as f64);
    let r_avg = r_sum
        .try_normalize()
        .or_else(|| (out_centroid - in_centroid).try_normalize())
        .unwrap_or(DVec3::Y);
    let dome_lift = (0.08 * mean_radius).max(0.5 * mean_hth);
    let crown_out_pos = out_centroid + r_avg * dome_lift;
    let crown_in_pos = in_centroid;

    let inv_n = 1.0 / (n_strands as f64);
    let avg_root_uv = [to_f32(uv_sum[0] * inv_n), to_f32(uv_sum[1] * inv_n)];
    let avg_morph: Vec<[f32; 3]> = morph_sum
        .iter()
        .map(|m_acc| {
            [
                to_f32(m_acc[0] * inv_n),
                to_f32(m_acc[1] * inv_n),
                to_f32(m_acc[2] * inv_n),
            ]
        })
        .collect();
    builder.set_active_root_uv(avg_root_uv);
    let p_crown_out = builder.alloc_point(crown_out_pos, 0.0, &avg_morph);
    let p_crown_in = builder.alloc_point(crown_in_pos, 0.0, &avg_morph);

    // Insert a smooth concentric mid-ring halfway from the crown apex to `rings_0` with parabolic dome lift
    // (0.75 * dome_lift = 0.5 * dome_lift + 0.25 * dome_lift) so the zenith cap is a smooth hemisphere rather than a cone.
    let mut mid_seam_out = Vec::with_capacity(n_strands);
    let mut mid_seam_in = Vec::with_capacity(n_strands);
    for si in 0..n_strands {
        let st = &stations_0[si];
        let p0_o = builder.point(rings_0[si].outer[0]);
        let p0_i = builder.point(rings_0[si].inner[inner_edges]);
        let pm_o = crown_out_pos.lerp(p0_o, 0.5) + r_avg * (0.25 * dome_lift);
        let pm_i = crown_in_pos.lerp(p0_i, 0.5);
        builder.set_active_root_uv([
            f32::midpoint(avg_root_uv[0], st.root_uv[0]),
            f32::midpoint(avg_root_uv[1], st.root_uv[1]),
        ]);
        let m_mid = avg_morphs(&avg_morph, &st.morphs);
        mid_seam_out.push(builder.alloc_point(pm_o, 0.0, &m_mid));
        mid_seam_in.push(builder.alloc_point(pm_i, 0.0, &m_mid));
    }

    for si in 0..n_strands {
        builder.set_active_int_attrs(strand_int_attrs[si].clone());
        let uv = &uv_bands[si];
        let ring = &rings_0[si];
        let st = &stations_0[si];
        let regions = &root_regions[si];
        let strand_id = orig_strand_indices[si];
        let du0 = uv.u0_range[1] - uv.u0_range[0];
        let du1_o = uv.uv1_outer_u[1] - uv.uv1_outer_u[0];
        let du1_i = uv.uv1_inner_u[1] - uv.uv1_inner_u[0];

        let v0_top = to_f32(uv.v0_crown_top);
        let v0_bot = map_v0(uv.v0_body_range, 0.0);
        let v0_mid = f32::midpoint(v0_top, v0_bot);
        let v1_o_top = to_f32(uv.uv1_outer_crown_top);
        let v1_o_bot = map_v0(uv.uv1_outer_body_v, 0.0);
        let v1_o_mid = f32::midpoint(v1_o_top, v1_o_bot);
        let v1_i_top = to_f32(uv.uv1_root_cap_v[0]);
        let v1_i_bot = to_f32(uv.uv1_root_cap_v[1]);
        let v1_i_mid = f32::midpoint(v1_i_top, v1_i_bot);
        let u0_mid = to_f32(f64::midpoint(uv.u0_range[0], uv.u0_range[1]));
        let u1_o_mid = to_f32(f64::midpoint(uv.uv1_outer_u[0], uv.uv1_outer_u[1]));
        let u1_i_mid = to_f32(f64::midpoint(uv.uv1_inner_u[0], uv.uv1_inner_u[1]));

        builder.set_active_root_uv([
            f32::midpoint(avg_root_uv[0], st.root_uv[0]),
            f32::midpoint(avg_root_uv[1], st.root_uv[1]),
        ]);
        let m_mid = avg_morphs(&avg_morph, &st.morphs);
        let nxt = (si + 1) % n_strands;

        let mut mid_out = Vec::with_capacity(r_idx + 1);
        mid_out.push(mid_seam_out[si]);
        for &pid in ring.outer.iter().take(r_idx).skip(1) {
            let p_j = builder.point(pid);
            let pm = crown_out_pos.lerp(p_j, 0.5) + r_avg * (0.25 * dome_lift);
            mid_out.push(builder.alloc_point(pm, 0.0, &m_mid));
        }
        mid_out.push(mid_seam_out[nxt]);

        let mut mid_in = Vec::with_capacity(inner_edges + 1);
        mid_in.push(mid_seam_in[nxt]);
        for &pid in ring.inner.iter().take(inner_edges).skip(1) {
            let p_j = builder.point(pid);
            let pm = crown_in_pos.lerp(p_j, 0.5);
            mid_in.push(builder.alloc_point(pm, 0.0, &m_mid));
        }
        mid_in.push(mid_seam_in[si]);

        for j in 0..r_idx {
            let us0 = section.vertices[j].u_s;
            let us1 = section.vertices[j + 1].u_s;
            let u0_0 = to_f32(du0.mul_add(us0, uv.u0_range[0]));
            let u0_1 = to_f32(du0.mul_add(us1, uv.u0_range[0]));
            let u1_0 = to_f32(du1_o.mul_add(us0, uv.uv1_outer_u[0]));
            let u1_1 = to_f32(du1_o.mul_add(us1, uv.uv1_outer_u[0]));
            let c_apex = PolyCorner {
                point_id: p_crown_out,
                smooth_group: canopy_outer_group,
                uv0: [u0_mid, v0_top],
                uv1: [u1_o_mid, v1_o_top],
                tangent_u: ring.s,
                tangent_v: -ring.t,
                flow: [0.0, -1.0],
            };
            let cm0 = PolyCorner {
                point_id: mid_out[j],
                smooth_group: canopy_outer_group,
                uv0: [u0_0, v0_mid],
                uv1: [u1_0, v1_o_mid],
                tangent_u: ring.s,
                tangent_v: -ring.t,
                flow: [0.0, -1.0],
            };
            let cm1 = PolyCorner {
                point_id: mid_out[j + 1],
                smooth_group: canopy_outer_group,
                uv0: [u0_1, v0_mid],
                uv1: [u1_1, v1_o_mid],
                tangent_u: ring.s,
                tangent_v: -ring.t,
                flow: [0.0, -1.0],
            };
            let cb0 = PolyCorner {
                point_id: ring.outer[j],
                smooth_group: canopy_outer_group,
                uv0: [u0_0, v0_bot],
                uv1: [u1_0, v1_o_bot],
                tangent_u: ring.s,
                tangent_v: -ring.t,
                flow: [0.0, -1.0],
            };
            let cb1 = PolyCorner {
                point_id: ring.outer[j + 1],
                smooth_group: canopy_outer_group,
                uv0: [u0_1, v0_bot],
                uv1: [u1_1, v1_o_bot],
                tangent_u: ring.s,
                tangent_v: -ring.t,
                flow: [0.0, -1.0],
            };
            builder.push_tri([c_apex, cm0, cm1], regions, true, strand_id);
            builder.push_quad([cm0, cb0, cb1, cm1], regions, true, strand_id);
        }

        for j in 0..inner_edges {
            let sec_j = r_idx + j;
            let sec_j1 = (sec_j + 1) % m;
            let us0 = 1.0 - section.vertices[sec_j].u_s;
            let us1 = 1.0 - section.vertices[sec_j1].u_s;
            let u0_0 = to_f32(du0.mul_add(us0, uv.u0_range[0]));
            let u0_1 = to_f32(du0.mul_add(us1, uv.u0_range[0]));
            let u1_0 = to_f32(du1_i.mul_add(us0, uv.uv1_inner_u[0]));
            let u1_1 = to_f32(du1_i.mul_add(us1, uv.uv1_inner_u[0]));
            let c_apex = PolyCorner {
                point_id: p_crown_in,
                smooth_group: canopy_inner_group,
                uv0: [u0_mid, v0_top],
                uv1: [u1_i_mid, v1_i_top],
                tangent_u: -ring.s,
                tangent_v: -ring.t,
                flow: [0.0, -1.0],
            };
            let cm0 = PolyCorner {
                point_id: mid_in[j],
                smooth_group: canopy_inner_group,
                uv0: [u0_0, v0_mid],
                uv1: [u1_0, v1_i_mid],
                tangent_u: -ring.s,
                tangent_v: -ring.t,
                flow: [0.0, -1.0],
            };
            let cm1 = PolyCorner {
                point_id: mid_in[j + 1],
                smooth_group: canopy_inner_group,
                uv0: [u0_1, v0_mid],
                uv1: [u1_1, v1_i_mid],
                tangent_u: -ring.s,
                tangent_v: -ring.t,
                flow: [0.0, -1.0],
            };
            let cb0 = PolyCorner {
                point_id: ring.inner[j],
                smooth_group: canopy_inner_group,
                uv0: [u0_0, v0_bot],
                uv1: [u1_0, v1_i_bot],
                tangent_u: -ring.s,
                tangent_v: -ring.t,
                flow: [0.0, -1.0],
            };
            let cb1 = PolyCorner {
                point_id: ring.inner[j + 1],
                smooth_group: canopy_inner_group,
                uv0: [u0_1, v0_bot],
                uv1: [u1_1, v1_i_bot],
                tangent_u: -ring.s,
                tangent_v: -ring.t,
                flow: [0.0, -1.0],
            };
            builder.push_tri([c_apex, cm0, cm1], regions, false, strand_id);
            builder.push_quad([cm0, cb0, cb1, cm1], regions, false, strand_id);
        }
    }
}

/// Builds strictly monotone per-strand `tau` boundary intervals covering `[0, 1]`.
#[allow(clippy::cast_precision_loss)]
fn build_monotone_bounds(taus_asc: &[f64]) -> Vec<f64> {
    let n = taus_asc.len();
    let mut bounds = Vec::with_capacity(n + 1);
    bounds.push(0.0_f64);
    for k in 1..n {
        bounds.push(f64::midpoint(taus_asc[k - 1], taus_asc[k]).clamp(0.0, 1.0));
    }
    bounds.push(1.0_f64);
    let min_step = (1e-3 / (n as f64)).min(0.25 / (n as f64));
    for k in 1..n {
        let lo = bounds[k - 1] + min_step;
        let hi = ((n - k) as f64).mul_add(-min_step, 1.0);
        bounds[k] = bounds[k].clamp(lo, hi);
    }
    bounds
}

/// Emits a zero-flip, zero-overlap monotone 2-pointer triangle strip between `top` (`v_top`) and `bot` (`v_bot > v_top`).
///
/// When `wrap_start` / `wrap_end` is set (shared wrapped corner between opposing parted banks), prevents emitting
/// interior diagonals `(bot[0], top[1])` or `(bot[end_b], top[end_a - 1])` that would collide across banks.
#[allow(clippy::too_many_arguments, clippy::similar_names)]
fn emit_monotone_strip(
    builder: &mut CardBuilder,
    top_pids: &[u64],
    top_u: &[f64],
    bot_pids: &[u64],
    bot_u: &[f64],
    u0_range: [f64; 2],
    v0_top: f32,
    v0_bot: f32,
    u1_range: [f64; 2],
    v1_top: f32,
    v1_bot: f32,
    tangent_u: DVec3,
    tangent_v: DVec3,
    smooth_group: u32,
    regions: &[usize],
    is_outer: bool,
    strand_id: i32,
    wrap_ends: (bool, bool),
) {
    let (wrap_start, wrap_end) = wrap_ends;
    let du0 = u0_range[1] - u0_range[0];
    let du1 = u1_range[1] - u1_range[0];
    let mk_top = |idx: usize| PolyCorner {
        point_id: top_pids[idx],
        smooth_group,
        uv0: [to_f32(du0.mul_add(top_u[idx], u0_range[0])), v0_top],
        uv1: [to_f32(du1.mul_add(top_u[idx], u1_range[0])), v1_top],
        tangent_u,
        tangent_v,
        flow: [0.0, -1.0],
    };
    let mk_bot = |idx: usize| PolyCorner {
        point_id: bot_pids[idx],
        smooth_group,
        uv0: [to_f32(du0.mul_add(bot_u[idx], u0_range[0])), v0_bot],
        uv1: [to_f32(du1.mul_add(bot_u[idx], u1_range[0])), v1_bot],
        tangent_u,
        tangent_v,
        flow: [0.0, -1.0],
    };

    let end_a = top_pids.len() - 1;
    let end_b = bot_pids.len() - 1;
    let mut a = 0_usize;
    let mut b = 0_usize;
    while a < end_a || b < end_b {
        let next_a = top_u.get(a + 1).copied().unwrap_or(f64::INFINITY);
        let next_b = bot_u.get(b + 1).copied().unwrap_or(f64::INFINITY);
        let take_b = if b == end_b {
            false
        } else if wrap_start && a == 0 && b == 0 {
            true
        } else if wrap_end && b + 1 == end_b && a < end_a {
            false
        } else {
            a == end_a || next_b <= next_a
        };
        if take_b {
            builder.push_tri([mk_top(a), mk_bot(b), mk_bot(b + 1)], regions, is_outer, strand_id);
            b += 1;
        } else {
            builder.push_tri([mk_top(a), mk_bot(b), mk_top(a + 1)], regions, is_outer, strand_id);
            a += 1;
        }
    }
}

/// Reports bank roots so close to `root_seam` that both shoulder rings of the recessed parting fold into a slot.
///
/// Clearance ignores height along `seam_normal_at`, because a root straight above or below the seam still collapses.
fn root_clearance_warning(
    polyline: &PartingPolyline,
    stations_0: &[SampledStation],
    orig_strand_indices: &[i32],
    seam_depth_m: f64,
    seam_normal_at: impl Fn(f64) -> DVec3,
) -> Option<String> {
    if seam_depth_m <= 0.0 {
        return None;
    }
    let required = (ROOT_CLEARANCE_DEPTH_FRAC * seam_depth_m).max(MIN_ROOT_CLEARANCE_M);
    let mut strands = Vec::new();
    let mut min_clearance = f64::INFINITY;
    for (st, &strand) in stations_0.iter().zip(orig_strand_indices) {
        let (tau, nearest, _) = polyline.project(st.pos);
        let clearance = (st.pos - nearest).reject_from(seam_normal_at(tau)).length();
        if clearance < required {
            strands.push(strand);
            min_clearance = min_clearance.min(clearance);
        }
    }
    if strands.is_empty() {
        return None;
    }
    strands.sort_unstable();
    Some(format!(
        "parted crown shoulders collapse into a vertical slot: bank guide roots of strands {strands:?} sit as close as \
         {:.2} mm sideways to root_seam, below the {:.2} mm needed for seam_depth_m {seam_depth_m}; move those roots \
         away from root_seam",
        min_clearance * 1e3,
        required * 1e3,
    ))
}

/// Welds two opposing guide banks along a shared recessed `root_seam` curve with smooth crown shoulders.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::similar_names
)]
fn cap_parted_crown_seam(
    builder: &mut CardBuilder,
    section: &SectionProfile,
    parting: &PartingLayout,
    rings_0: &[StrandStationRing],
    stations_0: &[SampledStation],
    uv_bands: &[StrandCanopyUv],
    root_regions: &[Vec<usize>],
    strand_int_attrs: &[Vec<i32>],
    orig_strand_indices: &[i32],
    wrap: bool,
    cap_roots: bool,
    seam_depth_m: Option<f64>,
    root_flute_avg: f64,
    max_outer_y: f64,
    min_inner_y: f64,
    canopy_outer_group: u32,
    canopy_inner_group: u32,
) -> Option<String> {
    let n_r = parting.n_right;
    let n_l = parting.n_left;
    let n_strands = n_r + n_l;
    let m = section.vertices.len();
    let r_idx = section.right_edge;
    let inner_edges = if section.closed { m - r_idx } else { 0 };

    let b_r = build_monotone_bounds(&parting.right_taus);
    let left_asc: Vec<f64> = parting.left_taus.iter().copied().rev().collect();
    let mut b_l = build_monotone_bounds(&left_asc);
    b_l.reverse(); // Descending from 1.0 down to 0.0 matching Left-bank +s order.

    // Build sorted deduplicated spine `tau_s` containing all `root_seam` vertices and all bank boundaries.
    let mut raw_taus = parting.polyline.tau.clone();
    raw_taus.extend_from_slice(&b_r);
    raw_taus.extend_from_slice(&b_l);
    raw_taus.sort_by(f64::total_cmp);
    let mut tau_s: Vec<f64> = Vec::with_capacity(raw_taus.len());
    for t in raw_taus {
        if tau_s.last().is_none_or(|&prev| (t - prev).abs() > 1e-7) {
            tau_s.push(t.clamp(0.0, 1.0));
        }
    }
    if let Some(first) = tau_s.first_mut() {
        *first = 0.0;
    }
    if let Some(last) = tau_s.last_mut() {
        *last = 1.0;
    }

    let snap_idx = |t: f64| -> usize {
        tau_s
            .iter()
            .enumerate()
            .min_by(|(_, a), (_, b)| (*a - t).abs().total_cmp(&(*b - t).abs()))
            .map_or(0, |(i, _)| i)
    };
    let b_r_idx: Vec<usize> = b_r.iter().map(|&t| snap_idx(t)).collect();
    let b_l_idx: Vec<usize> = b_l.iter().map(|&t| snap_idx(t)).collect();

    // Helper to blend nearest Right-bank and Left-bank station parameters at arc parameter `t`.
    let nearest_in_bank = |t: f64, start: usize, len: usize, taus: &[f64]| -> usize {
        let mut best_k = 0_usize;
        let mut best_d = f64::INFINITY;
        for (k, &tk) in taus.iter().enumerate().take(len) {
            let d = (tk - t).abs();
            if d < best_d {
                best_d = d;
                best_k = k;
            }
        }
        start + best_k
    };

    let mut seam_out_pids = Vec::with_capacity(tau_s.len());
    let mut seam_in_pids = Vec::with_capacity(if section.closed { tau_s.len() } else { 0 });
    let mut seam_normals = Vec::with_capacity(tau_s.len());
    let mut seam_hths = Vec::with_capacity(tau_s.len());
    let mut seam_morphs = Vec::with_capacity(tau_s.len());
    let mut seam_root_uvs = Vec::with_capacity(tau_s.len());
    let last_s = tau_s.len() - 1;
    let front_anchor_out = builder.point(rings_0[0].outer[0]);
    let back_anchor_out = builder.point(rings_0[n_r - 1].outer[r_idx]);

    for (p, &t) in tau_s.iter().enumerate() {
        let (mut q_pos, t_seam, seam_nrm) = parting.polyline.sample(t);
        let ir = nearest_in_bank(t, 0, n_r, &parting.right_taus);
        let il = nearest_in_bank(t, n_r, n_l, &parting.left_taus);
        let sr = &stations_0[ir];
        let sl = &stations_0[il];

        let bank_n = (sr.r + sl.r).try_normalize().unwrap_or(sr.r);
        let n_seam = seam_nrm.map_or(bank_n, |sn| {
            let aligned = if sn.dot(bank_n) < 0.0 { -sn } else { sn };
            (aligned + bank_n).try_normalize().unwrap_or(bank_n)
        });
        let hth_avg = f64::midpoint(sr.hth, sl.hth);
        let h_out = seam_depth_m.map_or(max_outer_y * (1.0 - root_flute_avg) * hth_avg, |depth_m| {
            let raw = max_outer_y.mul_add(hth_avg, -depth_m);
            if section.closed {
                raw.max(min_inner_y.mul_add(hth_avg, 0.15 * hth_avg))
            } else {
                raw
            }
        });
        let mut pos_out = q_pos + n_seam * h_out;
        if wrap {
            if p == 0 && pos_out.distance(front_anchor_out) < 1e-4 {
                q_pos += t_seam * (0.005 * parting.polyline.total_len);
                pos_out = q_pos + n_seam * h_out;
            } else if p == last_s && pos_out.distance(back_anchor_out) < 1e-4 {
                q_pos -= t_seam * (0.005 * parting.polyline.total_len);
                pos_out = q_pos + n_seam * h_out;
            }
        }
        let m_avg = avg_morphs(&sr.morphs, &sl.morphs);
        let ruv_avg = [
            f32::midpoint(sr.root_uv[0], sl.root_uv[0]),
            f32::midpoint(sr.root_uv[1], sl.root_uv[1]),
        ];
        builder.set_active_root_uv(ruv_avg);
        seam_out_pids.push(builder.alloc_point(pos_out, 0.0, &m_avg));
        if section.closed {
            seam_in_pids.push(builder.alloc_point(q_pos + n_seam * (min_inner_y * hth_avg), 0.0, &m_avg));
        }
        seam_normals.push(n_seam);
        seam_hths.push(hth_avg);
        seam_morphs.push(m_avg);
        seam_root_uvs.push(ruv_avg);
    }

    let u_outer_bot: Vec<f64> = (0..=r_idx).map(|j| section.vertices[j].u_s).collect();
    let u_inner_bot: Vec<f64> = (0..=inner_edges)
        .map(|j| {
            let sec_j = (r_idx + j) % m;
            1.0 - section.vertices[sec_j].u_s
        })
        .collect();

    let need_open_end_caps = !wrap && section.closed && cap_roots;

    // Build a smooth C1 bank-shoulder ring halfway between `seam_out_pids` and `rings_0` so the parting valley
    // rolls smoothly over rounded crown shoulders instead of forming a sharp V-cleft crease.
    let seam_out_pts: Vec<DVec3> = seam_out_pids.iter().map(|&pid| builder.point(pid)).collect();
    let seam_in_pts: Vec<DVec3> = seam_in_pids.iter().map(|&pid| builder.point(pid)).collect();
    let sample_seam_at_tau = |t_val: f64| -> (DVec3, Option<DVec3>, DVec3, f64) {
        let mut lo = 0_usize;
        for p in 0..last_s {
            if tau_s[p + 1] >= t_val || p + 1 == last_s {
                lo = p;
                break;
            }
        }
        let hi = (lo + 1).min(last_s);
        let dt = tau_s[hi] - tau_s[lo];
        let alpha = if dt > MIN_LEN {
            ((t_val - tau_s[lo]) / dt).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let p_o = seam_out_pts[lo].lerp(seam_out_pts[hi], alpha);
        let p_i = section.closed.then(|| seam_in_pts[lo].lerp(seam_in_pts[hi], alpha));
        let n_s = seam_normals[lo]
            .lerp(seam_normals[hi], alpha)
            .try_normalize()
            .unwrap_or(seam_normals[lo]);
        let hth_s = (seam_hths[hi] - seam_hths[lo]).mul_add(alpha, seam_hths[lo]);
        (p_o, p_i, n_s, hth_s)
    };
    let clearance_warning = seam_depth_m.and_then(|depth_m| {
        root_clearance_warning(&parting.polyline, stations_0, orig_strand_indices, depth_m, |tau| {
            sample_seam_at_tau(tau).2
        })
    });

    // Pre-allocate two smooth C1 bank-shoulder rings (t = 0.28 valley fillet, t = 0.68 crown shoulder)
    // so both the parting trough and crown shoulder curve smoothly without sharp V-cleft creases.
    let alloc_shoulder_pair = |builder: &mut CardBuilder,
                               p_so: DVec3,
                               p_si_opt: Option<DVec3>,
                               n_s: DVec3,
                               p_ro: DVec3,
                               p_ri_opt: Option<DVec3>,
                               n_r: DVec3,
                               hth_ref: f64,
                               morphs: &[[f32; 3]]|
     -> ([u64; 2], [u64; 2]) {
        let mut out_pair = [0_u64; 2];
        let mut in_pair = [0_u64; 2];
        let n_mid = (n_s + n_r).try_normalize().unwrap_or(n_s);
        let min_gap = 0.15 * hth_ref;
        for (idx, t_ring) in [0.28_f64, 0.68_f64].into_iter().enumerate() {
            let sh_o = hermite_dome_point(p_so, n_s, p_ro, n_r, t_ring);
            out_pair[idx] = builder.alloc_point(sh_o, 0.0, morphs);
            if let (Some(p_si), Some(p_ri)) = (p_si_opt, p_ri_opt) {
                let mut sh_i = hermite_dome_point(p_si, n_s, p_ri, n_r, t_ring);
                let gap = (sh_o - sh_i).dot(n_mid);
                if gap < min_gap {
                    sh_i -= n_mid * (min_gap - gap);
                }
                in_pair[idx] = builder.alloc_point(sh_i, 0.0, morphs);
            }
        }
        (out_pair, in_pair)
    };

    let mut right_seam_sh_out: Vec<[u64; 2]> = Vec::with_capacity(n_r.saturating_sub(1));
    let mut right_seam_sh_in: Vec<[u64; 2]> =
        Vec::with_capacity(if section.closed { n_r.saturating_sub(1) } else { 0 });
    for k in 0..n_r.saturating_sub(1) {
        let p_idx = b_r_idx[k + 1];
        let n_r_avg = (stations_0[k].r + stations_0[k + 1].r)
            .try_normalize()
            .unwrap_or(stations_0[k].r);
        let m_mid = avg_morphs(&seam_morphs[p_idx], &stations_0[k].morphs);
        builder.set_active_root_uv([
            f32::midpoint(seam_root_uvs[p_idx][0], stations_0[k].root_uv[0]),
            f32::midpoint(seam_root_uvs[p_idx][1], stations_0[k].root_uv[1]),
        ]);
        let (op, ip) = alloc_shoulder_pair(
            builder,
            seam_out_pts[p_idx],
            section.closed.then(|| seam_in_pts[p_idx]),
            seam_normals[p_idx],
            builder.point(rings_0[k].outer[r_idx]),
            section.closed.then(|| builder.point(rings_0[k].inner[0])),
            n_r_avg,
            seam_hths[p_idx],
            &m_mid,
        );
        right_seam_sh_out.push(op);
        if section.closed {
            right_seam_sh_in.push(ip);
        }
    }

    let mut left_seam_sh_out: Vec<[u64; 2]> = Vec::with_capacity(n_l.saturating_sub(1));
    let mut left_seam_sh_in: Vec<[u64; 2]> = Vec::with_capacity(if section.closed { n_l.saturating_sub(1) } else { 0 });
    for k in 0..n_l.saturating_sub(1) {
        let p_idx = b_l_idx[k + 1];
        let si = n_r + k;
        let n_l_avg = (stations_0[si].r + stations_0[si + 1].r)
            .try_normalize()
            .unwrap_or(stations_0[si].r);
        let m_mid = avg_morphs(&seam_morphs[p_idx], &stations_0[si].morphs);
        builder.set_active_root_uv([
            f32::midpoint(seam_root_uvs[p_idx][0], stations_0[si].root_uv[0]),
            f32::midpoint(seam_root_uvs[p_idx][1], stations_0[si].root_uv[1]),
        ]);
        let (op, ip) = alloc_shoulder_pair(
            builder,
            seam_out_pts[p_idx],
            section.closed.then(|| seam_in_pts[p_idx]),
            seam_normals[p_idx],
            builder.point(rings_0[si].outer[r_idx]),
            section.closed.then(|| builder.point(rings_0[si].inner[0])),
            n_l_avg,
            seam_hths[p_idx],
            &m_mid,
        );
        left_seam_sh_out.push(op);
        if section.closed {
            left_seam_sh_in.push(ip);
        }
    }

    // End shoulder vertex pairs at tau = 0 (front) and tau = 1 (back).
    let (sh_front_r_o, sh_front_r_i, sh_front_l_o, sh_front_l_i, sh_back_r_o, sh_back_r_i, sh_back_l_o, sh_back_l_i) =
        if wrap {
            let n_f = (stations_0[0].r + stations_0[n_strands - 1].r)
                .try_normalize()
                .unwrap_or(stations_0[0].r);
            builder.set_active_root_uv(seam_root_uvs[0]);
            let (sh_front_out, sh_front_in) = alloc_shoulder_pair(
                builder,
                seam_out_pts[0],
                section.closed.then(|| seam_in_pts[0]),
                seam_normals[0],
                builder.point(rings_0[0].outer[0]),
                section.closed.then(|| builder.point(rings_0[0].inner[inner_edges])),
                n_f,
                seam_hths[0],
                &seam_morphs[0],
            );

            let n_b = (stations_0[n_r - 1].r + stations_0[n_r].r)
                .try_normalize()
                .unwrap_or(stations_0[n_r - 1].r);
            builder.set_active_root_uv(seam_root_uvs[last_s]);
            let (sh_back_out, sh_back_in) = alloc_shoulder_pair(
                builder,
                seam_out_pts[last_s],
                section.closed.then(|| seam_in_pts[last_s]),
                seam_normals[last_s],
                builder.point(rings_0[n_r - 1].outer[r_idx]),
                section.closed.then(|| builder.point(rings_0[n_r - 1].inner[0])),
                n_b,
                seam_hths[last_s],
                &seam_morphs[last_s],
            );
            (
                sh_front_out,
                sh_front_in,
                sh_front_out,
                sh_front_in,
                sh_back_out,
                sh_back_in,
                sh_back_out,
                sh_back_in,
            )
        } else {
            // Open parted banks: free outer/inner rim meets at shared rim vertices along the free side edge.
            let mk_free = |builder: &mut CardBuilder, p_seam_idx: usize, si: usize, ring_pid: u64| -> [u64; 2] {
                let p_s = if section.closed {
                    (seam_out_pts[p_seam_idx] + seam_in_pts[p_seam_idx]) * 0.5
                } else {
                    seam_out_pts[p_seam_idx]
                };
                let p_r = builder.point(ring_pid);
                builder.set_active_root_uv(seam_root_uvs[p_seam_idx]);
                [
                    builder.alloc_point(
                        hermite_dome_point(p_s, seam_normals[p_seam_idx], p_r, stations_0[si].r, 0.28),
                        0.0,
                        &seam_morphs[p_seam_idx],
                    ),
                    builder.alloc_point(
                        hermite_dome_point(p_s, seam_normals[p_seam_idx], p_r, stations_0[si].r, 0.68),
                        0.0,
                        &seam_morphs[p_seam_idx],
                    ),
                ]
            };
            let sh_fr = mk_free(builder, 0, 0, rings_0[0].outer[0]);
            let sh_fl = mk_free(builder, 0, n_strands - 1, rings_0[n_strands - 1].outer[r_idx]);
            let sh_br = mk_free(builder, last_s, n_r - 1, rings_0[n_r - 1].outer[r_idx]);
            let sh_bl = mk_free(builder, last_s, n_r, rings_0[n_r].outer[0]);
            (sh_fr, sh_fr, sh_fl, sh_fl, sh_br, sh_br, sh_bl, sh_bl)
        };

    for si in 0..n_strands {
        builder.set_active_int_attrs(strand_int_attrs[si].clone());
        let uv = &uv_bands[si];
        let ring = &rings_0[si];
        let st = &stations_0[si];
        let regions = &root_regions[si];
        let strand_id = orig_strand_indices[si];

        let (top_out_pids, top_out_u, top_in_pids, top_in_u, t_start_o, t_end_o) = if si < n_r {
            let p_lo = b_r_idx[si];
            let p_hi = b_r_idx[si + 1];
            let t_lo = tau_s[p_lo];
            let t_hi = tau_s[p_hi];
            let span = (t_hi - t_lo).max(1e-9);
            let out_p = seam_out_pids[p_lo..=p_hi].to_vec();
            let out_u: Vec<f64> = (p_lo..=p_hi)
                .map(|p| ((tau_s[p] - t_lo) / span).clamp(0.0, 1.0))
                .collect();
            let in_p = if section.closed {
                seam_in_pids[p_lo..=p_hi].iter().copied().rev().collect()
            } else {
                Vec::new()
            };
            let in_u: Vec<f64> = out_u.iter().rev().map(|&u| 1.0 - u).collect();
            (out_p, out_u, in_p, in_u, t_lo, t_hi)
        } else {
            let li = si - n_r;
            let p_hi = b_l_idx[li];
            let p_lo = b_l_idx[li + 1];
            let t_lo = tau_s[p_lo];
            let t_hi = tau_s[p_hi];
            let span = (t_hi - t_lo).max(1e-9);
            let out_p: Vec<u64> = seam_out_pids[p_lo..=p_hi].iter().copied().rev().collect();
            let out_u: Vec<f64> = (p_lo..=p_hi)
                .rev()
                .map(|p| ((t_hi - tau_s[p]) / span).clamp(0.0, 1.0))
                .collect();
            let in_p = if section.closed {
                seam_in_pids[p_lo..=p_hi].to_vec()
            } else {
                Vec::new()
            };
            let in_u: Vec<f64> = (p_lo..=p_hi)
                .map(|p| ((tau_s[p] - t_lo) / span).clamp(0.0, 1.0))
                .collect();
            (out_p, out_u, in_p, in_u, t_hi, t_lo)
        };

        let (sh_o_left, sh_o_right, sh_i_right, sh_i_left) = if si < n_r {
            let ol = if si == 0 {
                sh_front_r_o
            } else {
                right_seam_sh_out[si - 1]
            };
            let or = if si + 1 == n_r {
                sh_back_r_o
            } else {
                right_seam_sh_out[si]
            };
            let ir = if section.closed {
                if si + 1 == n_r {
                    sh_back_r_i
                } else {
                    right_seam_sh_in[si]
                }
            } else {
                [0; 2]
            };
            let il = if section.closed {
                if si == 0 {
                    sh_front_r_i
                } else {
                    right_seam_sh_in[si - 1]
                }
            } else {
                [0; 2]
            };
            (ol, or, ir, il)
        } else {
            let li = si - n_r;
            let ol = if li == 0 { sh_back_l_o } else { left_seam_sh_out[li - 1] };
            let or = if li + 1 == n_l {
                sh_front_l_o
            } else {
                left_seam_sh_out[li]
            };
            let ir = if section.closed {
                if li + 1 == n_l {
                    sh_front_l_i
                } else {
                    left_seam_sh_in[li]
                }
            } else {
                [0; 2]
            };
            let il = if section.closed {
                if li == 0 { sh_back_l_i } else { left_seam_sh_in[li - 1] }
            } else {
                [0; 2]
            };
            (ol, or, ir, il)
        };

        builder.set_active_root_uv(st.root_uv);
        let mut sh_outer_0 = Vec::with_capacity(r_idx + 1);
        let mut sh_outer_1 = Vec::with_capacity(r_idx + 1);
        sh_outer_0.push(sh_o_left[0]);
        sh_outer_1.push(sh_o_left[1]);
        for (j, &u_bot) in u_outer_bot.iter().enumerate().take(r_idx).skip(1) {
            let t_j = (t_end_o - t_start_o).mul_add(u_bot, t_start_o);
            let (p_so, _, n_s, _) = sample_seam_at_tau(t_j);
            let p_ro = builder.point(ring.outer[j]);
            sh_outer_0.push(builder.alloc_point(hermite_dome_point(p_so, n_s, p_ro, st.r, 0.28), 0.0, &st.morphs));
            sh_outer_1.push(builder.alloc_point(hermite_dome_point(p_so, n_s, p_ro, st.r, 0.68), 0.0, &st.morphs));
        }
        sh_outer_0.push(sh_o_right[0]);
        sh_outer_1.push(sh_o_right[1]);

        let mut sh_inner_0 = Vec::with_capacity(if section.closed { inner_edges + 1 } else { 0 });
        let mut sh_inner_1 = Vec::with_capacity(if section.closed { inner_edges + 1 } else { 0 });
        if section.closed {
            sh_inner_0.push(sh_i_right[0]);
            sh_inner_1.push(sh_i_right[1]);
            for (j, &u_bot) in u_inner_bot.iter().enumerate().take(inner_edges).skip(1) {
                let u_o_equiv = 1.0 - u_bot;
                let t_j = (t_end_o - t_start_o).mul_add(u_o_equiv, t_start_o);
                let (p_so, p_si_opt, n_s, hth_s) = sample_seam_at_tau(t_j);
                let p_si = p_si_opt.unwrap_or(p_so);
                let p_ri = builder.point(ring.inner[j]);
                let p_ro_ref = builder.point(ring.outer[r_idx / 2]);
                let n_mid = (n_s + st.r).try_normalize().unwrap_or(st.r);
                let min_gap = 0.15 * hth_s;
                for (dst, t_ring) in [(&mut sh_inner_0, 0.28_f64), (&mut sh_inner_1, 0.68_f64)] {
                    let mut sh_pos = hermite_dome_point(p_si, n_s, p_ri, st.r, t_ring);
                    let ref_o = hermite_dome_point(p_so, n_s, p_ro_ref, st.r, t_ring);
                    let gap = (ref_o - sh_pos).dot(n_mid);
                    if gap < min_gap {
                        sh_pos -= n_mid * (min_gap - gap);
                    }
                    dst.push(builder.alloc_point(sh_pos, 0.0, &st.morphs));
                }
            }
            sh_inner_0.push(sh_i_left[0]);
            sh_inner_1.push(sh_i_left[1]);
        }

        let v0_top = to_f32(uv.v0_crown_top);
        let v0_bot = map_v0(uv.v0_body_range, 0.0);
        let v0_m0 = to_f32((uv.v0_body_range[0] - uv.v0_crown_top).mul_add(0.30, uv.v0_crown_top));
        let v0_m1 = to_f32((uv.v0_body_range[0] - uv.v0_crown_top).mul_add(0.68, uv.v0_crown_top));
        let v1_o_top = to_f32(uv.uv1_outer_crown_top);
        let v1_o_bot = map_v0(uv.uv1_outer_body_v, 0.0);
        let v1_o_m0 = to_f32((uv.uv1_outer_body_v[0] - uv.uv1_outer_crown_top).mul_add(0.30, uv.uv1_outer_crown_top));
        let v1_o_m1 = to_f32((uv.uv1_outer_body_v[0] - uv.uv1_outer_crown_top).mul_add(0.68, uv.uv1_outer_crown_top));
        let out_wrap_start = wrap && (si == 0 || si == n_r);
        let out_wrap_end = wrap && (si == n_r - 1 || si == n_strands - 1);

        emit_monotone_strip(
            builder,
            &top_out_pids,
            &top_out_u,
            &sh_outer_0,
            &u_outer_bot,
            uv.u0_range,
            v0_top,
            v0_m0,
            uv.uv1_outer_u,
            v1_o_top,
            v1_o_m0,
            ring.s,
            -ring.t,
            canopy_outer_group,
            regions,
            true,
            strand_id,
            (out_wrap_start, out_wrap_end),
        );
        let du0 = uv.u0_range[1] - uv.u0_range[0];
        let du1_o = uv.uv1_outer_u[1] - uv.uv1_outer_u[0];
        for (top_row, bot_row, va0, vb0, va1, vb1) in [
            (&sh_outer_0, &sh_outer_1, v0_m0, v0_m1, v1_o_m0, v1_o_m1),
            (&sh_outer_1, &ring.outer, v0_m1, v0_bot, v1_o_m1, v1_o_bot),
        ] {
            for j in 0..r_idx {
                let us0 = u_outer_bot[j];
                let us1 = u_outer_bot[j + 1];
                let u0_0 = to_f32(du0.mul_add(us0, uv.u0_range[0]));
                let u0_1 = to_f32(du0.mul_add(us1, uv.u0_range[0]));
                let u1_0 = to_f32(du1_o.mul_add(us0, uv.uv1_outer_u[0]));
                let u1_1 = to_f32(du1_o.mul_add(us1, uv.uv1_outer_u[0]));
                builder.push_quad(
                    [
                        PolyCorner {
                            point_id: top_row[j],
                            smooth_group: canopy_outer_group,
                            uv0: [u0_0, va0],
                            uv1: [u1_0, va1],
                            tangent_u: ring.s,
                            tangent_v: -ring.t,
                            flow: [0.0, -1.0],
                        },
                        PolyCorner {
                            point_id: bot_row[j],
                            smooth_group: canopy_outer_group,
                            uv0: [u0_0, vb0],
                            uv1: [u1_0, vb1],
                            tangent_u: ring.s,
                            tangent_v: -ring.t,
                            flow: [0.0, -1.0],
                        },
                        PolyCorner {
                            point_id: bot_row[j + 1],
                            smooth_group: canopy_outer_group,
                            uv0: [u0_1, vb0],
                            uv1: [u1_1, vb1],
                            tangent_u: ring.s,
                            tangent_v: -ring.t,
                            flow: [0.0, -1.0],
                        },
                        PolyCorner {
                            point_id: top_row[j + 1],
                            smooth_group: canopy_outer_group,
                            uv0: [u0_1, va0],
                            uv1: [u1_1, va1],
                            tangent_u: ring.s,
                            tangent_v: -ring.t,
                            flow: [0.0, -1.0],
                        },
                    ],
                    regions,
                    true,
                    strand_id,
                );
            }
        }

        if section.closed {
            // Reserve top sub-strip of `uv1_root_cap_v` on strands `0` and `n_r - 1` when open end-caps are emitted.
            let cap_dv = (uv.uv1_root_cap_v[1] - uv.uv1_root_cap_v[0]).max(0.0);
            let inner_v1_lo = if need_open_end_caps && (si == 0 || si == n_r - 1) {
                cap_dv.mul_add(END_CAP_V_FRAC + END_CAP_V_GAP_FRAC, uv.uv1_root_cap_v[0])
            } else {
                uv.uv1_root_cap_v[0]
            };
            let v1_i_top = to_f32(inner_v1_lo);
            let v1_i_bot = to_f32(uv.uv1_root_cap_v[1]);
            let v1_i_m0 = to_f32((uv.uv1_root_cap_v[1] - inner_v1_lo).mul_add(0.30, inner_v1_lo));
            let v1_i_m1 = to_f32((uv.uv1_root_cap_v[1] - inner_v1_lo).mul_add(0.68, inner_v1_lo));
            // Inner strip reverses left/right relative to outer, swapping wrapped start/end ends.
            let in_wrap_start = wrap && (si == n_r - 1 || si == n_strands - 1);
            let in_wrap_end = wrap && (si == 0 || si == n_r);
            emit_monotone_strip(
                builder,
                &top_in_pids,
                &top_in_u,
                &sh_inner_0,
                &u_inner_bot,
                uv.u0_range,
                v0_top,
                v0_m0,
                uv.uv1_inner_u,
                v1_i_top,
                v1_i_m0,
                -ring.s,
                -ring.t,
                canopy_inner_group,
                regions,
                false,
                strand_id,
                (in_wrap_start, in_wrap_end),
            );
            let du1_i = uv.uv1_inner_u[1] - uv.uv1_inner_u[0];
            for (top_row, bot_row, va0, vb0, va1, vb1) in [
                (&sh_inner_0, &sh_inner_1, v0_m0, v0_m1, v1_i_m0, v1_i_m1),
                (&sh_inner_1, &ring.inner, v0_m1, v0_bot, v1_i_m1, v1_i_bot),
            ] {
                for j in 0..inner_edges {
                    let us0 = u_inner_bot[j];
                    let us1 = u_inner_bot[j + 1];
                    let u0_0 = to_f32(du0.mul_add(us0, uv.u0_range[0]));
                    let u0_1 = to_f32(du0.mul_add(us1, uv.u0_range[0]));
                    let u1_0 = to_f32(du1_i.mul_add(us0, uv.uv1_inner_u[0]));
                    let u1_1 = to_f32(du1_i.mul_add(us1, uv.uv1_inner_u[0]));
                    builder.push_quad(
                        [
                            PolyCorner {
                                point_id: top_row[j],
                                smooth_group: canopy_inner_group,
                                uv0: [u0_0, va0],
                                uv1: [u1_0, va1],
                                tangent_u: -ring.s,
                                tangent_v: -ring.t,
                                flow: [0.0, -1.0],
                            },
                            PolyCorner {
                                point_id: bot_row[j],
                                smooth_group: canopy_inner_group,
                                uv0: [u0_0, vb0],
                                uv1: [u1_0, vb1],
                                tangent_u: -ring.s,
                                tangent_v: -ring.t,
                                flow: [0.0, -1.0],
                            },
                            PolyCorner {
                                point_id: bot_row[j + 1],
                                smooth_group: canopy_inner_group,
                                uv0: [u0_1, vb0],
                                uv1: [u1_1, vb1],
                                tangent_u: -ring.s,
                                tangent_v: -ring.t,
                                flow: [0.0, -1.0],
                            },
                            PolyCorner {
                                point_id: top_row[j + 1],
                                smooth_group: canopy_inner_group,
                                uv0: [u0_1, va0],
                                uv1: [u1_1, va1],
                                tangent_u: -ring.s,
                                tangent_v: -ring.t,
                                flow: [0.0, -1.0],
                            },
                        ],
                        regions,
                        false,
                        strand_id,
                    );
                }
            }
        }
    }

    if need_open_end_caps {
        let end_cap_group = builder.alloc_group();
        let emit_end_quad = |builder: &mut CardBuilder,
                             si: usize,
                             pids: [u64; 4],
                             u1_sub: [f64; 2],
                             fallback_tu: DVec3,
                             fallback_tv: DVec3| {
            builder.set_active_int_attrs(strand_int_attrs[si].clone());
            let uv = &uv_bands[si];
            let regions = &root_regions[si];
            let strand_id = orig_strand_indices[si];
            let cap_dv = (uv.uv1_root_cap_v[1] - uv.uv1_root_cap_v[0]).max(0.0);
            let v1_lo = to_f32(uv.uv1_root_cap_v[0]);
            let v1_hi = to_f32(cap_dv.mul_add(END_CAP_V_FRAC, uv.uv1_root_cap_v[0]));
            let v0_lo = to_f32(uv.v0_crown_top);
            let v0_hi = map_v0(uv.v0_body_range, 0.0);
            let u0_lo = to_f32(uv.u0_range[0]);
            let u0_hi = to_f32(uv.u0_range[1]);
            let u1_lo = to_f32(u1_sub[0]);
            let u1_hi = to_f32(u1_sub[1]);
            // Quad [c0, c1, c2, c3] mapped to [(u_lo, v_lo), (u_lo, v_hi), (u_hi, v_hi), (u_hi, v_lo)] -> det < 0.
            // OpenGL/glTF TBN: T = +dP/du (c0 -> c3), B = -dP/dv (c1 -> c0).
            let tu = (builder.point(pids[3]) - builder.point(pids[0]))
                .try_normalize()
                .unwrap_or(fallback_tu);
            let tv = (builder.point(pids[0]) - builder.point(pids[1]))
                .try_normalize()
                .unwrap_or(fallback_tv);
            builder.push_quad(
                [
                    PolyCorner {
                        point_id: pids[0],
                        smooth_group: end_cap_group,
                        uv0: [u0_lo, v0_lo],
                        uv1: [u1_lo, v1_lo],
                        tangent_u: tu,
                        tangent_v: tv,
                        flow: [0.0, -1.0],
                    },
                    PolyCorner {
                        point_id: pids[1],
                        smooth_group: end_cap_group,
                        uv0: [u0_lo, v0_hi],
                        uv1: [u1_lo, v1_hi],
                        tangent_u: tu,
                        tangent_v: tv,
                        flow: [0.0, -1.0],
                    },
                    PolyCorner {
                        point_id: pids[2],
                        smooth_group: end_cap_group,
                        uv0: [u0_hi, v0_hi],
                        uv1: [u1_hi, v1_hi],
                        tangent_u: tu,
                        tangent_v: tv,
                        flow: [0.0, -1.0],
                    },
                    PolyCorner {
                        point_id: pids[3],
                        smooth_group: end_cap_group,
                        uv0: [u0_hi, v0_lo],
                        uv1: [u1_hi, v1_lo],
                        tangent_u: tu,
                        tangent_v: tv,
                        flow: [0.0, -1.0],
                    },
                ],
                regions,
                false,
                strand_id,
            );
        };

        let (u1_front, u1_back) = if n_r == 1 {
            let u_lo = uv_bands[0].uv1_inner_u[0];
            let u_hi = uv_bands[0].uv1_inner_u[1];
            let mid = f64::midpoint(u_lo, u_hi);
            let gap = (u_hi - u_lo) * 0.04;
            ([u_lo, mid - gap], [mid + gap, u_hi])
        } else {
            (uv_bands[0].uv1_inner_u, uv_bands[n_r - 1].uv1_inner_u)
        };

        // tau = 0 end cap: cancels cycle S_out[0] -> sh_front_r_o[0] -> S_in[0] -> sh_front_l_o[0] -> S_out[0].
        emit_end_quad(
            builder,
            0,
            [seam_out_pids[0], sh_front_l_o[0], seam_in_pids[0], sh_front_r_o[0]],
            u1_front,
            stations_0[0].t,
            stations_0[0].r,
        );
        // tau = 1 end cap: cancels cycle sh_back_r_o[0] -> S_out[M] -> sh_back_l_o[0] -> S_in[M] -> sh_back_r_o[0].
        emit_end_quad(
            builder,
            n_r - 1,
            [
                seam_out_pids[last_s],
                sh_back_r_o[0],
                seam_in_pids[last_s],
                sh_back_l_o[0],
            ],
            u1_back,
            -stations_0[n_r - 1].t,
            stations_0[n_r - 1].r,
        );
    }
    clearance_warning
}

/// Builds the strictly increasing canopy station grid covering `0.0`, curve stations, seam detach levels,
/// and lock-start stations right after each detach level.
fn build_canopy_u_grid(
    graph_u_norm: &[f64],
    segments: &[Segment],
    ordered_root_segs: &[usize],
    seam_pairs: &[(usize, usize)],
    seam_split_u: &[f64],
    strand_split_u: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let mut distinct_seams: Vec<f64> = Vec::new();
    let mut snapped_seams = seam_split_u.to_vec();
    let mut sorted_raw = if seam_split_u.is_empty() {
        strand_split_u.to_vec()
    } else {
        seam_split_u.to_vec()
    };
    sorted_raw.sort_by(f64::total_cmp);
    for u in sorted_raw {
        if distinct_seams.last().is_none_or(|&prev| (u - prev).abs() > 1e-3) {
            distinct_seams.push(u);
        }
    }
    for s in &mut snapped_seams {
        if let Some(&nearest) = distinct_seams
            .iter()
            .min_by(|a, b| (*a - *s).abs().total_cmp(&(*b - *s).abs()))
        {
            *s = nearest;
        }
    }
    let max_seam_u = distinct_seams.last().copied().unwrap_or(0.3);

    // Collect mandatory stations: 0.0, each distinct seam level u_s, and an immediate lock-start u_after > u_s.
    let mut mandatory: Vec<f64> = vec![0.0];
    for (li, &u_s) in distinct_seams.iter().enumerate() {
        mandatory.push(u_s);
        let next_seam = distinct_seams.get(li + 1).copied().unwrap_or(1.0);
        let mut min_next_vert = next_seam;
        if seam_pairs.is_empty() {
            for &seg_idx in ordered_root_segs {
                let seg = &segments[seg_idx];
                let u_end = graph_u_norm[*seg.vertices.last().unwrap_or(&seg.vertices[0])];
                min_next_vert = min_next_vert.min(u_end);
                if let Some(&v_next) = seg.vertices.iter().find(|&&v| graph_u_norm[v] > u_s + 2e-3) {
                    min_next_vert = min_next_vert.min(graph_u_norm[v_next]);
                }
            }
        } else {
            for (&pair, &su) in seam_pairs.iter().zip(&snapped_seams) {
                if (su - u_s).abs() > 1e-9 {
                    continue;
                }
                for si in <[usize; 2]>::from(pair) {
                    let seg = &segments[ordered_root_segs[si]];
                    let u_end = graph_u_norm[*seg.vertices.last().unwrap_or(&seg.vertices[0])];
                    min_next_vert = min_next_vert.min(u_end);
                    // Skip intermediate curve vertices within 2e-3 of u_s so detachment never creates a micro-sliver.
                    if let Some(&v_next) = seg.vertices.iter().find(|&&v| graph_u_norm[v] > u_s + 2e-3) {
                        min_next_vert = min_next_vert.min(graph_u_norm[v_next]);
                    }
                }
            }
        }
        let u_after = (min_next_vert - u_s).mul_add(0.40, u_s);
        mandatory.push(u_after);
    }
    mandatory.sort_by(f64::total_cmp);

    // Include intermediate curve vertex stations strictly inside (0, max_seam_u) far from mandatory levels.
    let mut grid = mandatory;
    for &seg_idx in ordered_root_segs {
        for &v in &segments[seg_idx].vertices {
            let u = graph_u_norm[v];
            if u > 2e-3 && u < max_seam_u - 2e-3 && grid.iter().all(|&g| (g - u).abs() > 2e-3) {
                grid.push(u);
            }
        }
    }
    grid.sort_by(f64::total_cmp);
    grid.dedup_by(|a, b| (*a - *b).abs() <= 1e-7);
    (grid, snapped_seams)
}

type BankOrder = Vec<(usize, f64)>;

/// Classifies root strands into two opposing banks around `polyline`, returning `(right_order, left_order)` indices.
#[allow(clippy::too_many_arguments, clippy::too_many_lines, clippy::cast_precision_loss)]
fn resolve_parting_banks(
    graph: &CurveGraph,
    segments: &[Segment],
    seg_frames: &[Vec<RmfFrame>],
    u_norm: &[f64],
    root_uvs: Option<&[[f32; 2]]>,
    section: &SectionProfile,
    cards_spec: &CardsSpec,
    root_segs: &[usize],
    probe_u: f64,
    bank_per_strand: Option<&[i32]>,
    bank_attr: Option<&str>,
    polyline: &PartingPolyline,
) -> Result<(BankOrder, BankOrder), String> {
    let n_strands = root_segs.len();
    let mut taus = Vec::with_capacity(n_strands);
    let mut side_dots = Vec::with_capacity(n_strands);
    for &si in root_segs {
        let st0 = sample_root_segment(
            graph,
            &segments[si],
            &seg_frames[si],
            u_norm,
            root_uvs,
            section,
            cards_spec,
            0.0,
        );
        let stp = sample_root_segment(
            graph,
            &segments[si],
            &seg_frames[si],
            u_norm,
            root_uvs,
            section,
            cards_spec,
            probe_u,
        );
        let (tau_i, q_i, t_seam_i) = polyline.project(st0.pos);
        let side_axis = t_seam_i.cross(st0.r).try_normalize().unwrap_or(st0.t);
        let flow = (stp.pos - q_i).try_normalize().unwrap_or(st0.t) + st0.t;
        taus.push(tau_i);
        side_dots.push(flow.dot(side_axis));
    }

    let read_i32_attr = |name: &str| -> Result<Vec<i32>, String> {
        if let Some(attr) = graph.extra_point_attrs.get(name) {
            if attr.width != 1 {
                return Err(format!("bank attribute {name:?} must be a scalar integer column"));
            }
            if let Values::I32(vals) = &attr.values {
                return Ok(root_segs
                    .iter()
                    .map(|&si| crate::builder::majority_i32(segments[si].vertices.iter().map(|&v| vals[v])))
                    .collect());
            }
            return Err(format!("bank attribute {name:?} must have integer (i32) values"));
        }
        if let Some(attr) = graph.extra_edge_attrs.get(name) {
            if attr.width != 1 {
                return Err(format!("bank attribute {name:?} must be a scalar integer column"));
            }
            if let Values::I32(vals) = &attr.values {
                return Ok(root_segs
                    .iter()
                    .map(|&si| crate::builder::majority_i32(segments[si].edge_indices.iter().map(|&ei| vals[ei])))
                    .collect());
            }
            return Err(format!("bank attribute {name:?} must have integer (i32) values"));
        }
        Err(format!("bank attribute {name:?} not found in point or edge attributes"))
    };

    let raw_labels: Vec<i32> = if let Some(explicit) = bank_per_strand {
        if explicit.len() != n_strands {
            return Err(format!(
                "bank sequence length {} must match root strand count {n_strands}",
                explicit.len()
            ));
        }
        explicit.to_vec()
    } else if let Some(attr_name) = bank_attr {
        read_i32_attr(attr_name)?
    } else if let Ok(inferred) = read_i32_attr("curve_group") {
        let mut uniq = inferred.clone();
        uniq.sort_unstable();
        uniq.dedup();
        if uniq.len() == 2 {
            inferred
        } else {
            side_dots.iter().map(|&d| i32::from(d < 0.0)).collect()
        }
    } else {
        side_dots.iter().map(|&d| i32::from(d < 0.0)).collect()
    };

    let mut distinct = raw_labels.clone();
    distinct.sort_unstable();
    distinct.dedup();
    if distinct.len() != 2 {
        return Err(format!(
            "hair_canopy(root_seam=...) requires guides on both banks (2 distinct bank labels), got {} group(s)",
            distinct.len()
        ));
    }
    let label_a = distinct[0];
    let mut group_a: Vec<(usize, f64, f64)> = Vec::new();
    let mut group_b: Vec<(usize, f64, f64)> = Vec::new();
    for i in 0..n_strands {
        if raw_labels[i] == label_a {
            group_a.push((i, taus[i], side_dots[i]));
        } else {
            group_b.push((i, taus[i], side_dots[i]));
        }
    }
    let mean_a = group_a.iter().map(|&(_, _, d)| d).sum::<f64>() / (group_a.len() as f64);
    let mean_b = group_b.iter().map(|&(_, _, d)| d).sum::<f64>() / (group_b.len() as f64);
    let (mut right_g, mut left_g) = if mean_a >= mean_b {
        (group_a, group_b)
    } else {
        (group_b, group_a)
    };

    right_g.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));
    left_g.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    Ok((
        right_g.into_iter().map(|(i, t, _)| (i, t)).collect(),
        left_g.into_iter().map(|(i, t, _)| (i, t)).collect(),
    ))
}

/// Sweeps ordered adjacent guide curves as a continuous canopy shell (`u in [0, split_u]`) that
/// detaches into individual locks (`u in [split_u, 1.0]`).
///
/// Supports open fans, closed 360-degree rings (`wrap = true`), curved parting-seam (`root_seam`) crowns,
/// per-seam and longitudinal `flute_depth`, all `hair_cards` sections/tips, and downstream `out_degree >= 2`
/// Y-splits below `split_u`.
#[allow(clippy::too_many_lines, clippy::cast_precision_loss, clippy::similar_names)]
pub fn canopy(curves: &Mesh, spec: &CanopySpec, root_seam: Option<&Mesh>) -> Result<(Mesh, CanopyReport), String> {
    let section = SectionProfile::resolve(&spec.section, spec.custom_section.as_deref(), spec.custom_closed)?;
    let tip_mode = TipMode::parse(&spec.tip)?;
    let uv_layout = parse_uv_layout(&spec.uv_layout)?;
    let uv_density = parse_uv_density(&spec.uv_density)?;

    if !spec.width_scale.is_finite() || spec.width_scale <= 0.0 {
        return Err("width_scale must be finite and positive".into());
    }
    if !spec.thickness_scale.is_finite() || spec.thickness_scale < 0.0 {
        return Err("thickness_scale must be finite and nonnegative".into());
    }
    if !spec.root_thickness_floor.is_finite() || !(0.0..=1.0).contains(&spec.root_thickness_floor) {
        return Err("root_thickness_floor must be finite and in [0, 1]".into());
    }
    if !spec.uv_pad.is_finite() || !(0.0..0.45).contains(&spec.uv_pad) {
        return Err("uv_pad must be in [0, 0.45)".into());
    }
    if spec.uv_slots == 0 {
        return Err("uv_slots must be at least 1".into());
    }
    if let Some(d) = spec.seam_depth_m
        && (!d.is_finite() || d < 0.0)
    {
        return Err("seam_depth_m must be finite and nonnegative".into());
    }

    let graph = CurveGraph::from_mesh(curves)?;
    let segments = graph.segments();
    let seg_frames = resolve_graph_frames(&graph);
    let (_, u_norm) = graph.vertex_arc_parameters();

    let mut children_of_seg: Vec<Vec<usize>> = vec![Vec::new(); segments.len()];
    let mut root_segs: Vec<usize> = Vec::new();
    for (si, seg) in segments.iter().enumerate() {
        if let Some(p_idx) = seg.parent_segment {
            children_of_seg[p_idx].push(si);
        } else {
            root_segs.push(si);
        }
    }

    let n_strands = root_segs.len();
    let outer_ring_edges = section.right_edge;
    let inner_ring_edges = if section.closed {
        section.vertices.len() - section.right_edge
    } else {
        outer_ring_edges
    };
    let min_ring_edges = outer_ring_edges.min(inner_ring_edges);
    let min_strands = if spec.wrap && (root_seam.is_none() || min_ring_edges < 2) {
        3
    } else {
        2
    };
    if n_strands < min_strands {
        return Err(format!(
            "hair_canopy(wrap={}, section={:?}) requires at least {min_strands} root guide strands, got {n_strands}",
            spec.wrap, section.name
        ));
    }

    let mut split_us: Vec<f64> = if let Some(per) = &spec.split_u_per_strand {
        if per.len() != n_strands {
            return Err(format!(
                "split_u sequence length {} must match root strand count {n_strands}",
                per.len()
            ));
        }
        per.clone()
    } else {
        vec![spec.split_u; n_strands]
    };

    for (i, (&seg_idx, &su)) in root_segs.iter().zip(&split_us).enumerate() {
        let seg = &segments[seg_idx];
        let u_end = u_norm[*seg.vertices.last().unwrap_or(&seg.vertices[0])];
        if !su.is_finite() || su <= 0.0 || su >= u_end - 1e-4 {
            return Err(format!(
                "strand {i}: split_u ({su}) must be strictly inside (0, {u_end:.4}) (before any branch junction or tip)"
            ));
        }
    }

    let cards_spec = CardsSpec {
        section: spec.section.clone(),
        custom_section: spec.custom_section.clone(),
        custom_closed: spec.custom_closed,
        tip: spec.tip.clone(),
        width_scale: spec.width_scale,
        thickness_scale: spec.thickness_scale,
        root_thickness_floor: spec.root_thickness_floor,
        uv_pad: spec.uv_pad,
        uv_layout: spec.uv_layout.clone(),
        uv_density: spec.uv_density.clone(),
        uv_slots: spec.uv_slots,
        cap_roots: spec.cap_roots,
    };

    let root_uvs = read_curve_root_uv(&graph);
    let min_split = split_us.iter().copied().fold(f64::INFINITY, f64::min);
    let probe_u = 0.5 * min_split;

    let mut orig_indices: Vec<usize> = (0..n_strands).collect();
    let mut reversed_without_parting = false;
    let parting_layout: Option<PartingLayout> = if let Some(seam_mesh) = root_seam {
        let polyline = PartingPolyline::from_mesh(seam_mesh)?;
        let (right_g, left_g) = resolve_parting_banks(
            &graph,
            &segments,
            &seg_frames,
            &u_norm,
            root_uvs.as_deref(),
            &section,
            &cards_spec,
            &root_segs,
            probe_u,
            spec.bank_per_strand.as_deref(),
            spec.bank_attr.as_deref(),
            &polyline,
        )?;
        let n_right = right_g.len();
        let n_left = left_g.len();
        let right_taus: Vec<f64> = right_g.iter().map(|&(_, t)| t).collect();
        let left_taus: Vec<f64> = left_g.iter().map(|&(_, t)| t).collect();
        let new_order: Vec<usize> = right_g.iter().chain(&left_g).map(|&(i, _)| i).collect();
        root_segs = new_order.iter().map(|&i| root_segs[i]).collect();
        split_us = new_order.iter().map(|&i| split_us[i]).collect();
        orig_indices = new_order;
        Some(PartingLayout {
            polyline,
            n_right,
            n_left,
            right_taus,
            left_taus,
        })
    } else {
        // Ensure left-to-right strand ordering along local `+s` so canopy outward normals and signed volume stay positive.
        let probe_stations: Vec<SampledStation> = root_segs
            .iter()
            .map(|&si| {
                sample_root_segment(
                    &graph,
                    &segments[si],
                    &seg_frames[si],
                    &u_norm,
                    root_uvs.as_deref(),
                    &section,
                    &cards_spec,
                    probe_u,
                )
            })
            .collect();
        let n_raw_seams = if spec.wrap { n_strands } else { n_strands - 1 };
        let mut orient_dot = 0.0_f64;
        for s in 0..n_raw_seams {
            let nxt = (s + 1) % n_strands;
            let diff = probe_stations[nxt].pos - probe_stations[s].pos;
            orient_dot += diff.dot(probe_stations[s].s);
        }
        if orient_dot < 0.0 {
            root_segs.reverse();
            split_us.reverse();
            orig_indices.reverse();
            reversed_without_parting = true;
        }
        None
    };

    // Build explicit inter-strand welded seam list `seam_pairs` and per-strand adjacency lookup.
    let seam_pairs: Vec<(usize, usize)> = if spec.wrap {
        (0..n_strands).map(|i| (i, (i + 1) % n_strands)).collect()
    } else {
        parting_layout.as_ref().map_or_else(
            || (0..(n_strands - 1)).map(|i| (i, i + 1)).collect(),
            |pl| {
                let mut pairs = Vec::with_capacity(n_strands.saturating_sub(2));
                for i in 0..(pl.n_right.saturating_sub(1)) {
                    pairs.push((i, i + 1));
                }
                for j in 0..(pl.n_left.saturating_sub(1)) {
                    pairs.push((pl.n_right + j, pl.n_right + j + 1));
                }
                pairs
            },
        )
    };
    let n_seams = seam_pairs.len();

    let mut left_seam_of: Vec<Option<usize>> = vec![None; n_strands];
    let mut right_seam_of: Vec<Option<usize>> = vec![None; n_strands];
    for (s, &(l, r)) in seam_pairs.iter().enumerate() {
        right_seam_of[l] = Some(s);
        left_seam_of[r] = Some(s);
    }

    let mut seam_flute_profiles = resolve_seam_flute_profiles(spec, n_seams)?;
    if reversed_without_parting && n_seams > 0 {
        if spec.wrap {
            let old = seam_flute_profiles.clone();
            for (k, dst) in seam_flute_profiles.iter_mut().enumerate() {
                dst.clone_from(&old[(2 * n_seams - 2 - k) % n_seams]);
            }
        } else {
            seam_flute_profiles.reverse();
        }
    }

    let orig_strand_i32: Vec<i32> = orig_indices
        .iter()
        .map(|&idx| i32::try_from(idx).unwrap_or(i32::MAX))
        .collect();

    let root_weights: Vec<f64> = root_segs
        .iter()
        .map(|&si| f64::from(graph.widths[segments[si].vertices[0]]).max(1e-4))
        .collect();
    let mut area_weights = Vec::with_capacity(n_strands);
    let mut phys_aspects = Vec::with_capacity(n_strands);
    for &si in &root_segs {
        let (len, mean_w, area) = strand_physical_dims(&graph, &segments, &children_of_seg, si, spec.width_scale);
        area_weights.push(area);
        phys_aspects.push((len / mean_w).max(0.5));
    }
    let uv_slots = compute_uv_slots(
        &root_weights,
        &area_weights,
        &phys_aspects,
        uv_layout,
        uv_density,
        spec.uv_pad,
        spec.uv_slots,
    );

    let has_parting = parting_layout.is_some();
    let has_crown_dome_cap = has_parting || (spec.wrap && spec.cap_roots && section.closed);
    let has_root_cap = (spec.cap_roots || has_parting) && section.closed;
    let has_tip_cap = section.closed && tip_mode != TipMode::WeldedPoint;
    let uv_bands: Vec<StrandCanopyUv> = uv_slots
        .iter()
        .enumerate()
        .map(|(i, slot)| {
            build_canopy_uv_bands(
                slot,
                right_seam_of[i].is_some(),
                has_root_cap,
                has_tip_cap,
                has_crown_dome_cap,
            )
        })
        .collect();

    let region_names: Vec<String> = graph
        .edge_regions
        .keys()
        .filter(|k| k.as_str() != "region/outer" && k.as_str() != "region/inner")
        .cloned()
        .collect();
    let region_idx: BTreeMap<String, usize> = region_names.iter().enumerate().map(|(i, k)| (k.clone(), i)).collect();
    let morph_names: Vec<String> = graph.morphs.iter().map(|(name, _)| name.clone()).collect();
    let discrete_ints = collect_discrete_int_columns(&graph);
    let face_int_names: Vec<String> = discrete_ints.iter().map(|(name, _)| name.clone()).collect();
    let buckets = section.strip_smooth_buckets();

    let mut builder = CardBuilder::new(region_names, morph_names, face_int_names);
    if root_uvs.is_some() {
        builder.enable_root_uv();
    }
    builder.copy_metadata_from(&graph);

    let root_regions: Vec<Vec<usize>> = root_segs
        .iter()
        .map(|&si| edge_regions(&graph, segments[si].edge_indices[0], &region_idx))
        .collect();
    let strand_int_attrs: Vec<Vec<i32>> = root_segs
        .iter()
        .map(|&si| subset_discrete_ints(&discrete_ints, &segments[si].vertices, &segments[si].edge_indices))
        .collect();
    let canopy_outer_group = builder.alloc_group();
    let canopy_inner_group = builder.alloc_group();

    let m = section.vertices.len();
    let r_idx = section.right_edge;
    let inner_edges = if section.closed { m - r_idx } else { 0 };
    // Share canopy_outer_group / canopy_inner_group with uncreased lock walls so the `split_u` detachment ring
    // stays C1-smooth (distinct per-lock point_ids already isolate normals between neighboring detached locks).
    let outer_uniform = buckets[..r_idx].iter().all(|&b| b == buckets[0]);
    let inner_uniform = section.closed && buckets[r_idx..].iter().all(|&b| b == buckets[r_idx]);
    let max_bucket = buckets.iter().copied().max().unwrap_or(0) as usize;
    let lock_strip_groups: Vec<Vec<u32>> = (0..n_strands)
        .map(|_| {
            let mut ids = vec![0_u32; max_bucket + 1];
            for (b_idx, slot) in ids.iter_mut().enumerate() {
                let b_u32 = u32::try_from(b_idx).unwrap_or(0);
                *slot = if outer_uniform && b_u32 == buckets[0] {
                    canopy_outer_group
                } else if inner_uniform && b_u32 == buckets[r_idx] && (!outer_uniform || b_u32 != buckets[0]) {
                    canopy_inner_group
                } else {
                    builder.alloc_group()
                };
            }
            buckets.iter().map(|&b| ids[b as usize]).collect()
        })
        .collect();

    let raw_seam_split_u: Vec<f64> = seam_pairs.iter().map(|&(l, r)| split_us[l].min(split_us[r])).collect();
    let (u_grid, seam_split_u) = build_canopy_u_grid(
        &u_norm,
        &segments,
        &root_segs,
        &seam_pairs,
        &raw_seam_split_u,
        &split_us,
    );
    let max_outer_y = section.vertices[..=r_idx]
        .iter()
        .map(|v| v.y)
        .fold(f64::NEG_INFINITY, f64::max)
        .max(0.1);
    let min_inner_y = if section.closed {
        section.vertices[r_idx..]
            .iter()
            .map(|v| v.y)
            .fold(f64::INFINITY, f64::min)
            .min(-0.1)
    } else {
        0.0
    };
    let sec_x_min = section.vertices.iter().map(|v| v.x).fold(f64::INFINITY, f64::min);
    let sec_x_max = section.vertices.iter().map(|v| v.x).fold(f64::NEG_INFINITY, f64::max);
    let sec_x_mid = f64::midpoint(sec_x_min, sec_x_max);
    let sec_x_half = (0.5 * (sec_x_max - sec_x_min)).max(1e-6);

    let root_flute_avg = if seam_flute_profiles.is_empty() {
        spec.flute_depth_profile
            .as_ref()
            .and_then(|p| p.first().copied())
            .unwrap_or(spec.flute_depth)
    } else {
        seam_flute_profiles.iter().map(|p| sample_profile(p, 0.0)).sum::<f64>() / (seam_flute_profiles.len() as f64)
    };

    // Emit stations along `u_grid`, bridging welded canopy steps and manifoldly detaching seams.
    let mut prev_rings: Vec<Option<StrandStationRing>> = vec![None; n_strands];
    let mut prev_welded: Vec<bool> = vec![true; n_seams];
    let mut handed_off: Vec<bool> = vec![false; n_strands];
    // Per-strand `(left, right)` detachment easing `(u_start, u_end, hw_start)` so staggered detachments
    // continue easing smoothly across subsequent half-welded canopy stations into `sweep_segment`.
    let mut side_detach_ease: Vec<[Option<(f64, f64, f64)>; 2]> = vec![[None, None]; n_strands];
    let left_x_extent = section.vertices[0].x.abs().max(1e-4);
    let right_x_extent = section.vertices[r_idx].x.abs().max(1e-4);
    let mut detached_handoffs: Vec<DetachedHandoff> = Vec::with_capacity(n_strands);
    let mut splits = 0_usize;
    let mut warnings = Vec::new();

    for (ki, &u_k) in u_grid.iter().enumerate() {
        let cur_welded: Vec<bool> = seam_split_u.iter().map(|&su| u_k <= su + 1e-9).collect();
        let cur_seam_flute: Vec<f64> = (0..n_seams)
            .map(|s| {
                let t_s = if seam_split_u[s] > MIN_LEN {
                    (u_k / seam_split_u[s]).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                sample_profile(&seam_flute_profiles[s], t_s)
            })
            .collect();

        let stations: Vec<SampledStation> = root_segs
            .iter()
            .map(|&si| {
                sample_root_segment(
                    &graph,
                    &segments[si],
                    &seg_frames[si],
                    &u_norm,
                    root_uvs.as_deref(),
                    &section,
                    &cards_spec,
                    u_k,
                )
            })
            .collect();

        // Compute smooth Hermite-dome seam midpoints for welded and just-detaching seams; allocate shared seam points.
        let mut seam_mid_pos: Vec<DVec3> = vec![DVec3::ZERO; n_seams];
        let mut seam_r_mid: Vec<DVec3> = vec![DVec3::Y; n_seams];
        let mut seam_b_out: Vec<Option<u64>> = vec![None; n_seams];
        let mut seam_b_in: Vec<Option<u64>> = vec![None; n_seams];
        for (s, &(l, r)) in seam_pairs.iter().enumerate() {
            let just_detached = ki > 0 && prev_welded[s] && !cur_welded[s];
            if !cur_welded[s] && !just_detached {
                continue;
            }
            let mid = hermite_dome_point(stations[l].pos, stations[l].r, stations[r].pos, stations[r].r, 0.5);
            let r_mid = (stations[l].r + stations[r].r).try_normalize().unwrap_or(stations[l].r);
            seam_mid_pos[s] = mid;
            seam_r_mid[s] = r_mid;
            if !cur_welded[s] {
                continue;
            }
            let hth_mid = f64::midpoint(stations[l].hth, stations[r].hth);
            let m_mid = avg_morphs(&stations[l].morphs, &stations[r].morphs);
            let y_seam_out = max_outer_y * (1.0 - cur_seam_flute[s]);
            builder.set_active_root_uv([
                f32::midpoint(stations[l].root_uv[0], stations[r].root_uv[0]),
                f32::midpoint(stations[l].root_uv[1], stations[r].root_uv[1]),
            ]);
            seam_b_out[s] = Some(builder.alloc_point(mid + r_mid * (y_seam_out * hth_mid), u_k, &m_mid));
            if section.closed {
                seam_b_in[s] = Some(builder.alloc_point(mid + r_mid * (min_inner_y * hth_mid), u_k, &m_mid));
            }
        }

        // Start or evaluate smooth, non-overlapping half-width easing on a free side whose seam detached.
        // Returns `(eased_hw, ease_end_u)`.
        let mut resolve_free_side_hw =
            |strand_i: usize, side_idx: usize, st: &SampledStation, seam_opt: Option<usize>, sign: f64| -> (f64, f64) {
                let side_extent = if side_idx == 0 { left_x_extent } else { right_x_extent };
                if let Some(s) = seam_opt
                    && ki > 0
                    && prev_welded[s]
                    && !cur_welded[s]
                {
                    let hw_canopy = (seam_mid_pos[s] - st.pos).dot(st.s * sign);
                    if hw_canopy > 1e-4 {
                        let cap = (0.88 * hw_canopy / side_extent).max(1e-4);
                        let hw_start = if st.hw < cap {
                            (st.hw - cap).mul_add(0.25, cap).max(1e-4)
                        } else {
                            cap
                        };
                        side_detach_ease[strand_i][side_idx] = Some((u_k, (u_k + 0.14).min(1.0), hw_start));
                    }
                }
                if let Some((u0, u1, hw0)) = side_detach_ease[strand_i][side_idx]
                    && u_k < u1
                    && u1 > u0 + 1e-9
                {
                    let s = smoothstep01((u_k - u0) / (u1 - u0));
                    return ((st.hw - hw0).mul_add(s, hw0).max(1e-4), u1);
                }
                (st.hw, u_k)
            };

        // Build per-strand station rings for all strands not yet handed off.
        let mut cur_rings: Vec<Option<StrandStationRing>> = vec![None; n_strands];
        let mut cur_detach_hw: Vec<Option<(f64, f64, f64)>> = vec![None; n_strands];
        for i in 0..n_strands {
            if handed_off[i] {
                continue;
            }
            let l_welded = left_seam_of[i].is_some_and(|s| cur_welded[s]);
            let r_welded = right_seam_of[i].is_some_and(|s| cur_welded[s]);
            let any_welded = l_welded || r_welded;
            let st = &stations[i];
            builder.set_active_root_uv(st.root_uv);

            let (outer, inner) = if any_welded {
                let d_l = left_seam_of[i].filter(|&s| cur_welded[s]).map(|s| cur_seam_flute[s]);
                let d_r = right_seam_of[i].filter(|&s| cur_welded[s]).map(|s| cur_seam_flute[s]);
                let (dl, dr) = match (d_l, d_r) {
                    (Some(a), Some(b)) => (a, b),
                    (Some(a), None) => (a, a),
                    (None, Some(b)) => (b, b),
                    (None, None) => (0.0, 0.0),
                };

                let (l_free_hw, _) = resolve_free_side_hw(i, 0, st, left_seam_of[i], -1.0);
                let (r_free_hw, _) = resolve_free_side_hw(i, 1, st, right_seam_of[i], 1.0);
                let (l_base, l_r_nrm) = left_seam_of[i]
                    .filter(|&s| cur_welded[s])
                    .map_or((st.pos + st.s * (section.vertices[0].x * l_free_hw), st.r), |s| {
                        (seam_mid_pos[s], seam_r_mid[s])
                    });
                let (r_base, r_r_nrm) = right_seam_of[i]
                    .filter(|&s| cur_welded[s])
                    .map_or((st.pos + st.s * (section.vertices[r_idx].x * r_free_hw), st.r), |s| {
                        (seam_mid_pos[s], seam_r_mid[s])
                    });

                // Smoothly transition from C1 cosine crown flutes into the section's native profile near detachment.
                let t_u = if split_us[i] > MIN_LEN {
                    (u_k / split_us[i]).clamp(0.0, 1.0)
                } else {
                    1.0
                };
                let sec_blend = smoothstep01((t_u - 0.55) / 0.45);

                let mut out_vec = Vec::with_capacity(r_idx + 1);
                let left_free_pid = if l_welded {
                    None
                } else {
                    let pv0 = section.vertices[0];
                    let p0 = l_base + st.r * (pv0.y * st.hth);
                    Some(builder.alloc_point(p0, u_k, &st.morphs))
                };
                let right_free_pid = if r_welded {
                    None
                } else {
                    let pvr = section.vertices[r_idx];
                    let pr = r_base + st.r * (pvr.y * st.hth);
                    Some(builder.alloc_point(pr, u_k, &st.morphs))
                };

                out_vec.push(if l_welded {
                    seam_b_out[left_seam_of[i].expect("left seam")].expect("b_out")
                } else {
                    left_free_pid.expect("left free")
                });
                for pv in &section.vertices[1..r_idx] {
                    let x_norm = ((pv.x - sec_x_mid) / sec_x_half).clamp(-1.0, 1.0);
                    let (base, n_local) = if x_norm < 0.0 {
                        let a = -x_norm;
                        (
                            hermite_dome_point(st.pos, st.r, l_base, l_r_nrm, a),
                            st.r.lerp(l_r_nrm, a).try_normalize().unwrap_or(st.r),
                        )
                    } else {
                        let a = x_norm;
                        (
                            hermite_dome_point(st.pos, st.r, r_base, r_r_nrm, a),
                            st.r.lerp(r_r_nrm, a).try_normalize().unwrap_or(st.r),
                        )
                    };
                    let t_x = f64::midpoint(x_norm, 1.0);
                    let d_local = (dr - dl).mul_add(t_x, dl);
                    let y_cos = max_outer_y * d_local.mul_add(-(1.0 - cosine_flute_weight(x_norm)), 1.0);
                    let y_sec = (1.0 - d_local).mul_add(max_outer_y - pv.y, pv.y);
                    let y_eff = (y_sec - y_cos).mul_add(sec_blend, y_cos);
                    out_vec.push(builder.alloc_point(base + n_local * (y_eff * st.hth), u_k, &st.morphs));
                }
                out_vec.push(if r_welded {
                    seam_b_out[right_seam_of[i].expect("right seam")].expect("b_out")
                } else {
                    right_free_pid.expect("right free")
                });

                let in_vec = if section.closed {
                    let mut v = Vec::with_capacity(inner_edges + 1);
                    v.push(if r_welded {
                        seam_b_in[right_seam_of[i].expect("right seam")].expect("b_in")
                    } else {
                        right_free_pid.expect("right free")
                    });
                    for pv in &section.vertices[(r_idx + 1)..m] {
                        let x_norm = ((pv.x - sec_x_mid) / sec_x_half).clamp(-1.0, 1.0);
                        let (base, n_local) = if x_norm < 0.0 {
                            let a = -x_norm;
                            (
                                hermite_dome_point(st.pos, st.r, l_base, l_r_nrm, a),
                                st.r.lerp(l_r_nrm, a).try_normalize().unwrap_or(st.r),
                            )
                        } else {
                            let a = x_norm;
                            (
                                hermite_dome_point(st.pos, st.r, r_base, r_r_nrm, a),
                                st.r.lerp(r_r_nrm, a).try_normalize().unwrap_or(st.r),
                            )
                        };
                        let t_x = f64::midpoint(x_norm, 1.0);
                        let d_local = (dr - dl).mul_add(t_x, dl);
                        let y_eff = (1.0 - d_local).mul_add(min_inner_y - pv.y, pv.y);
                        v.push(builder.alloc_point(base + n_local * (y_eff * st.hth), u_k, &st.morphs));
                    }
                    v.push(if l_welded {
                        seam_b_in[left_seam_of[i].expect("left seam")].expect("b_in")
                    } else {
                        left_free_pid.expect("left free")
                    });
                    v
                } else {
                    Vec::new()
                };
                (out_vec, in_vec)
            } else {
                // Fully detached lock-start ring: smoothly transition lateral width from canopy spacing into `st.hw`
                // without crossing the seam plane or creating an abrupt horizontal shelf.
                let (hw_l, ease_end_l) = resolve_free_side_hw(i, 0, st, left_seam_of[i], -1.0);
                let (hw_r, ease_end_r) = resolve_free_side_hw(i, 1, st, right_seam_of[i], 1.0);
                let ease_end = ease_end_l.max(ease_end_r);
                if ease_end > u_k + 1e-9 && ((hw_l - st.hw).abs() > 1e-5 || (hw_r - st.hw).abs() > 1e-5) {
                    cur_detach_hw[i] = Some((ease_end, hw_l, hw_r));
                }
                let full_ring =
                    builder.emit_ring_asymmetric(&section, st.pos, st.s, st.r, hw_l, hw_r, st.hth, u_k, &st.morphs);
                let out_vec = full_ring[..=r_idx].to_vec();
                let in_vec = if section.closed {
                    let mut v = full_ring[r_idx..].to_vec();
                    v.push(full_ring[0]);
                    v
                } else {
                    Vec::new()
                };
                (out_vec, in_vec)
            };

            cur_rings[i] = Some(StrandStationRing {
                outer,
                inner,
                s: st.s,
                t: st.t,
            });
        }

        if ki == 0 {
            let rings_0: Vec<StrandStationRing> = cur_rings
                .iter()
                .map(|r| r.as_ref().expect("root ring").clone())
                .collect();
            if let Some(pl) = &parting_layout {
                warnings.extend(cap_parted_crown_seam(
                    &mut builder,
                    &section,
                    pl,
                    &rings_0,
                    &stations,
                    &uv_bands,
                    &root_regions,
                    &strand_int_attrs,
                    &orig_strand_i32,
                    spec.wrap,
                    spec.cap_roots,
                    spec.seam_depth_m,
                    root_flute_avg,
                    max_outer_y,
                    min_inner_y,
                    canopy_outer_group,
                    canopy_inner_group,
                ));
            } else if spec.cap_roots && section.closed {
                if spec.wrap {
                    cap_wrapped_crown_dome(
                        &mut builder,
                        &section,
                        &rings_0,
                        &stations,
                        &uv_bands,
                        &root_regions,
                        &strand_int_attrs,
                        &orig_strand_i32,
                        canopy_outer_group,
                        canopy_inner_group,
                    );
                } else {
                    cap_open_canopy_roots(
                        &mut builder,
                        &section,
                        &rings_0,
                        &uv_bands,
                        &root_regions,
                        &strand_int_attrs,
                        &orig_strand_i32,
                    );
                }
            }
            // Hand off any strand that has zero welded inter-strand seams (e.g. 1-strand parted open bank).
            if has_parting {
                for i in 0..n_strands {
                    let l_welded = left_seam_of[i].is_some_and(|s| cur_welded[s]);
                    let r_welded = right_seam_of[i].is_some_and(|s| cur_welded[s]);
                    if !l_welded && !r_welded {
                        let ring = cur_rings[i].as_ref().expect("handoff ring");
                        let mut closed_ring = ring.outer.clone();
                        if section.closed {
                            closed_ring.extend_from_slice(&ring.inner[1..inner_edges]);
                        }
                        detached_handoffs.push(DetachedHandoff {
                            strand_idx: i,
                            start_ring: closed_ring,
                            start_v: u_k,
                            start_s: ring.s,
                            start_t: ring.t,
                            detach_width_blend: None,
                        });
                        handed_off[i] = true;
                    }
                }
            }
            prev_rings = cur_rings;
            prev_welded = cur_welded;
            continue;
        }

        let u_prev = u_grid[ki - 1];
        let u_mid = f64::midpoint(u_prev, u_k);
        // Bridge each active strand from `u_prev` to `u_k`.
        for i in 0..n_strands {
            if handed_off[i] {
                continue;
            }
            let ra = prev_rings[i].as_ref().expect("prev ring");
            let rb = cur_rings[i].as_ref().expect("cur ring");
            let uv = &uv_bands[i];
            let seg_edge = segment_edge_at_u(&u_norm, &segments[root_segs[i]], u_mid);
            let regions = edge_regions(&graph, seg_edge, &region_idx);
            let strand_id = orig_strand_i32[i];
            builder.set_active_int_attrs(strand_int_attrs[i].clone());

            let cur_detached =
                !left_seam_of[i].is_some_and(|s| cur_welded[s]) && !right_seam_of[i].is_some_and(|s| cur_welded[s]);

            let du0 = uv.u0_range[1] - uv.u0_range[0];
            let du1_o = uv.uv1_outer_u[1] - uv.uv1_outer_u[0];
            let du1_i = uv.uv1_inner_u[1] - uv.uv1_inner_u[0];
            let v0_a = map_v0(uv.v0_body_range, u_prev);
            let v0_b = map_v0(uv.v0_body_range, u_k);
            let v1_oa = map_v0(uv.uv1_outer_body_v, u_prev);
            let v1_ob = map_v0(uv.uv1_outer_body_v, u_k);
            let v1_ia = map_v0(uv.uv1_inner_body_v, u_prev);
            let v1_ib = map_v0(uv.uv1_inner_body_v, u_k);

            for j in 0..r_idx {
                let us0 = section.vertices[j].u_s;
                let us1 = section.vertices[j + 1].u_s;
                let u0_0 = to_f32(du0.mul_add(us0, uv.u0_range[0]));
                let u0_1 = to_f32(du0.mul_add(us1, uv.u0_range[0]));
                let u1_0 = to_f32(du1_o.mul_add(us0, uv.uv1_outer_u[0]));
                let u1_1 = to_f32(du1_o.mul_add(us1, uv.uv1_outer_u[0]));
                let sg_top = canopy_outer_group;
                let sg_bot = if cur_detached {
                    lock_strip_groups[i][j]
                } else {
                    canopy_outer_group
                };
                builder.push_quad(
                    [
                        PolyCorner {
                            point_id: ra.outer[j],
                            smooth_group: sg_top,
                            uv0: [u0_0, v0_a],
                            uv1: [u1_0, v1_oa],
                            tangent_u: ra.s,
                            tangent_v: -ra.t,
                            flow: [0.0, -1.0],
                        },
                        PolyCorner {
                            point_id: rb.outer[j],
                            smooth_group: sg_bot,
                            uv0: [u0_0, v0_b],
                            uv1: [u1_0, v1_ob],
                            tangent_u: rb.s,
                            tangent_v: -rb.t,
                            flow: [0.0, -1.0],
                        },
                        PolyCorner {
                            point_id: rb.outer[j + 1],
                            smooth_group: sg_bot,
                            uv0: [u0_1, v0_b],
                            uv1: [u1_1, v1_ob],
                            tangent_u: rb.s,
                            tangent_v: -rb.t,
                            flow: [0.0, -1.0],
                        },
                        PolyCorner {
                            point_id: ra.outer[j + 1],
                            smooth_group: sg_top,
                            uv0: [u0_1, v0_a],
                            uv1: [u1_1, v1_oa],
                            tangent_u: ra.s,
                            tangent_v: -ra.t,
                            flow: [0.0, -1.0],
                        },
                    ],
                    &regions,
                    true,
                    strand_id,
                );
            }

            for j in 0..inner_edges {
                let sec_j = r_idx + j;
                let sec_j1 = (sec_j + 1) % m;
                let us0 = 1.0 - section.vertices[sec_j].u_s;
                let us1 = 1.0 - section.vertices[sec_j1].u_s;
                let u0_0 = to_f32(du0.mul_add(us0, uv.u0_range[0]));
                let u0_1 = to_f32(du0.mul_add(us1, uv.u0_range[0]));
                let u1_0 = to_f32(du1_i.mul_add(us0, uv.uv1_inner_u[0]));
                let u1_1 = to_f32(du1_i.mul_add(us1, uv.uv1_inner_u[0]));
                let sg_top = canopy_inner_group;
                let sg_bot = if cur_detached {
                    lock_strip_groups[i][sec_j]
                } else {
                    canopy_inner_group
                };
                builder.push_quad(
                    [
                        PolyCorner {
                            point_id: ra.inner[j],
                            smooth_group: sg_top,
                            uv0: [u0_0, v0_a],
                            uv1: [u1_0, v1_ia],
                            tangent_u: -ra.s,
                            tangent_v: -ra.t,
                            flow: [0.0, -1.0],
                        },
                        PolyCorner {
                            point_id: rb.inner[j],
                            smooth_group: sg_bot,
                            uv0: [u0_0, v0_b],
                            uv1: [u1_0, v1_ib],
                            tangent_u: -rb.s,
                            tangent_v: -rb.t,
                            flow: [0.0, -1.0],
                        },
                        PolyCorner {
                            point_id: rb.inner[j + 1],
                            smooth_group: sg_bot,
                            uv0: [u0_1, v0_b],
                            uv1: [u1_1, v1_ib],
                            tangent_u: -rb.s,
                            tangent_v: -rb.t,
                            flow: [0.0, -1.0],
                        },
                        PolyCorner {
                            point_id: ra.inner[j + 1],
                            smooth_group: sg_top,
                            uv0: [u0_1, v0_a],
                            uv1: [u1_1, v1_ia],
                            tangent_u: -ra.s,
                            tangent_v: -ra.t,
                            flow: [0.0, -1.0],
                        },
                    ],
                    &regions,
                    false,
                    strand_id,
                );
            }
        }

        // Emit manifold 2-triangle crotch saddles for every seam detaching across `u_prev -> u_k`.
        for (s, &(l, r)) in seam_pairs.iter().enumerate() {
            if !prev_welded[s] || cur_welded[s] {
                continue;
            }
            let l_prev = prev_rings[l].as_ref().expect("left prev");
            let l_cur = cur_rings[l].as_ref().expect("left cur");
            let r_cur = cur_rings[r].as_ref().expect("right cur");

            let b_out = l_prev.outer[r_idx];
            let l_r_pid = l_cur.outer[r_idx];
            let r_0_pid = r_cur.outer[0];
            let uv = &uv_bands[l];
            let seg_edge = segment_edge_at_u(&u_norm, &segments[root_segs[l]], u_mid);
            let regions = edge_regions(&graph, seg_edge, &region_idx);
            let strand_id = orig_strand_i32[l];
            builder.set_active_int_attrs(strand_int_attrs[l].clone());

            let du0 = uv.u0_range[1] - uv.u0_range[0];
            let v0_top = map_v0(uv.v0_body_range, u_prev);
            let v0_bot = map_v0(uv.v0_body_range, u_k);
            let u0_o_lo = to_f32(du0.mul_add(0.92, uv.u0_range[0]));
            let u0_o_mid = to_f32(du0.mul_add(0.96, uv.u0_range[0]));
            let u0_o_hi = to_f32(uv.u0_range[1]);

            let u1_o_lo = to_f32(uv.uv1_outer_u[0]);
            let u1_o_mid = to_f32(f64::midpoint(uv.uv1_outer_u[0], uv.uv1_outer_u[1]));
            let u1_o_hi = to_f32(uv.uv1_outer_u[1]);
            let v1_o_top = to_f32(uv.uv1_outer_crotch_v[0]);
            let v1_o_bot = to_f32(uv.uv1_outer_crotch_v[1]);
            let s_avg = (l_cur.s + r_cur.s).try_normalize().unwrap_or(l_cur.s);
            let t_avg = (l_cur.t + r_cur.t).try_normalize().unwrap_or(l_cur.t);

            // Outer crotch triangle: [B_out, L_R, R_0] shares outer lock smooth groups for continuous shading.
            builder.push_tri(
                [
                    PolyCorner {
                        point_id: b_out,
                        smooth_group: canopy_outer_group,
                        uv0: [u0_o_mid, v0_top],
                        uv1: [u1_o_mid, v1_o_top],
                        tangent_u: s_avg,
                        tangent_v: -t_avg,
                        flow: [0.0, -1.0],
                    },
                    PolyCorner {
                        point_id: l_r_pid,
                        smooth_group: lock_strip_groups[l][r_idx - 1],
                        uv0: [u0_o_lo, v0_bot],
                        uv1: [u1_o_lo, v1_o_bot],
                        tangent_u: s_avg,
                        tangent_v: -t_avg,
                        flow: [0.0, -1.0],
                    },
                    PolyCorner {
                        point_id: r_0_pid,
                        smooth_group: lock_strip_groups[r][0],
                        uv0: [u0_o_hi, v0_bot],
                        uv1: [u1_o_hi, v1_o_bot],
                        tangent_u: s_avg,
                        tangent_v: -t_avg,
                        flow: [0.0, -1.0],
                    },
                ],
                &regions,
                true,
                strand_id,
            );

            if section.closed {
                let b_in = l_prev.inner[0];
                let u0_i_lo = to_f32(uv.u0_range[0]);
                let u0_i_mid = to_f32(du0.mul_add(0.04, uv.u0_range[0]));
                let u0_i_hi = to_f32(du0.mul_add(0.08, uv.u0_range[0]));

                let u1_i_lo = to_f32(uv.uv1_inner_u[0]);
                let u1_i_mid = to_f32(f64::midpoint(uv.uv1_inner_u[0], uv.uv1_inner_u[1]));
                let u1_i_hi = to_f32(uv.uv1_inner_u[1]);
                let v1_i_top = to_f32(uv.uv1_inner_crotch_v[0]);
                let v1_i_bot = to_f32(uv.uv1_inner_crotch_v[1]);

                // Inner crotch triangle: [B_in, R_0, L_R]
                builder.push_tri(
                    [
                        PolyCorner {
                            point_id: b_in,
                            smooth_group: canopy_inner_group,
                            uv0: [u0_i_mid, v0_top],
                            uv1: [u1_i_mid, v1_i_top],
                            tangent_u: -s_avg,
                            tangent_v: -t_avg,
                            flow: [0.0, -1.0],
                        },
                        PolyCorner {
                            point_id: r_0_pid,
                            smooth_group: lock_strip_groups[r][m - 1],
                            uv0: [u0_i_lo, v0_bot],
                            uv1: [u1_i_lo, v1_i_bot],
                            tangent_u: -s_avg,
                            tangent_v: -t_avg,
                            flow: [0.0, -1.0],
                        },
                        PolyCorner {
                            point_id: l_r_pid,
                            smooth_group: lock_strip_groups[l][r_idx],
                            uv0: [u0_i_hi, v0_bot],
                            uv1: [u1_i_hi, v1_i_bot],
                            tangent_u: -s_avg,
                            tangent_v: -t_avg,
                            flow: [0.0, -1.0],
                        },
                    ],
                    &regions,
                    false,
                    strand_id,
                );
            }
        }

        // Hand off every strand whose left and right seams are now both detached.
        for i in 0..n_strands {
            if handed_off[i] {
                continue;
            }
            let l_welded = left_seam_of[i].is_some_and(|s| cur_welded[s]);
            let r_welded = right_seam_of[i].is_some_and(|s| cur_welded[s]);
            if !l_welded && !r_welded {
                let ring = cur_rings[i].as_ref().expect("handoff ring");
                let mut closed_ring = ring.outer.clone();
                if section.closed {
                    closed_ring.extend_from_slice(&ring.inner[1..inner_edges]);
                }
                debug_assert_eq!(closed_ring.len(), m);
                let blend = cur_detach_hw[i].map(|(u_end, hl, hr)| (u_k, u_end, hl, hr));
                detached_handoffs.push(DetachedHandoff {
                    strand_idx: i,
                    start_ring: closed_ring,
                    start_v: u_k,
                    start_s: ring.s,
                    start_t: ring.t,
                    detach_width_blend: blend,
                });
                handed_off[i] = true;
            }
        }

        prev_rings = cur_rings;
        prev_welded = cur_welded;
    }

    // Sweep every detached lock from its lock-start ring down to its tip (including any late-u Y-splits).
    let ctx = SweepContext {
        graph: &graph,
        root_uvs: root_uvs.as_deref(),
        segments: &segments,
        seg_frames: &seg_frames,
        u_norm: &u_norm,
        children_of_seg: &children_of_seg,
        section: &section,
        tip_mode,
        spec: &cards_spec,
        region_idx: &region_idx,
        discrete_ints: &discrete_ints,
    };

    let mut min_uv_width_u = f64::INFINITY;
    let mut min_uv1_width_u = f64::INFINITY;
    for handoff in detached_handoffs {
        let i = handoff.strand_idx;
        let start_ring = handoff.start_ring;
        let start_v = handoff.start_v;
        let start_s = handoff.start_s;
        let start_t = handoff.start_t;
        let detach_width_blend = handoff.detach_width_blend;
        let seg_idx = root_segs[i];
        let seg = &segments[seg_idx];
        let uv = &uv_bands[i];
        let first_after = seg
            .vertices
            .iter()
            .position(|&v| u_norm[v] > start_v + 2e-3)
            .unwrap_or_else(|| seg.vertices.len().saturating_sub(1))
            .max(1);
        let state = BranchState {
            strand_index: orig_strand_i32[i],
            u0_range: uv.u0_range,
            v0_range: uv.v0_body_range,
            uv1_outer_u: uv.uv1_outer_u,
            uv1_inner_u: uv.uv1_inner_u,
            uv1_v_range: uv.uv1_outer_body_v,
            uv1_inner_v_range: uv.uv1_inner_body_v,
            uv1_root_cap_v: uv.uv1_root_cap_v,
            uv1_tip_cap_v: uv.uv1_tip_cap_v,
            start_ring: Some(start_ring),
            start_v: Some(start_v),
            start_s: Some(start_s),
            start_t: Some(start_t),
            start_vertex_idx: first_after,
            strip_groups: lock_strip_groups[i].clone(),
            detach_width_blend,
        };
        sweep_segment(
            &ctx,
            &mut builder,
            seg_idx,
            &state,
            &mut splits,
            &mut min_uv_width_u,
            &mut min_uv1_width_u,
        );
    }

    let outer_faces = builder.outer_face_count();
    let inner_faces = builder.inner_face_count();
    let mesh = builder.build()?;
    let polygons = mesh.polygon_count();

    let report = CanopyReport {
        strands: n_strands,
        seams_welded: n_seams,
        splits,
        wrap: spec.wrap,
        parted: has_parting,
        section: section.name,
        tip: spec.tip.clone(),
        uv_layout: spec.uv_layout.clone(),
        uv_density: spec.uv_density.clone(),
        polygons,
        outer_faces,
        inner_faces,
        min_uv_width_px_at_1k: if min_uv_width_u.is_finite() {
            min_uv_width_u * 1024.0
        } else {
            0.0
        },
        min_uv1_width_px_at_1k: if min_uv1_width_u.is_finite() {
            min_uv1_width_u * 1024.0
        } else {
            0.0
        },
        warnings,
    };
    Ok((mesh, report))
}
