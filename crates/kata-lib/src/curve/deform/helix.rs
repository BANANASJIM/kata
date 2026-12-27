//! Local-RMF multi-ribbon tapered drill helices with auto-resampling and cone-tangent normals.

use std::collections::{BTreeMap, HashMap};
use std::f64::consts::TAU;

use glam::DVec3;
use kata_model::{Attribute, Carry, Level, Mesh, Values};
use serde::{Deserialize, Serialize};

use super::Scope;
use crate::curve::rmf::{
    MAX_ADAPTIVE_SEGMENT_POINTS, RmfFrame, compute_graph_rmf, compute_vertex_rmf, orthogonalize_normal,
    sample_catmull_rom_polyline, transport_graph_normals,
};
use crate::curve::{
    CurveGraph, EdgeCarryBuilder, PointCarryBuilder, cusp_scale, polyline_curvatures, smoothstep, to_f32,
};

const MIN_HELIX_EDGES_PER_TURN: f64 = 6.0;
const AUTO_RESAMPLE_EDGES_PER_TURN: f64 = 16.0;
const MAX_HELIX_EDGE_PHASE_RAD: f64 = std::f64::consts::FRAC_PI_3 + 1e-6;

const fn default_one() -> f64 {
    1.0
}
const fn default_true() -> bool {
    true
}
const fn default_strands() -> usize {
    1
}
fn default_helix_radius() -> Vec<f64> {
    vec![0.02]
}
const fn default_turns() -> f64 {
    2.0
}
const fn default_ramp() -> f64 {
    0.15
}

/// Parameters for [`curve_helix`].
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct HelixSpec {
    #[serde(default)]
    pub selected: Option<Vec<bool>>,
    #[serde(default)]
    pub mirror: bool,
    #[serde(default = "default_helix_radius")]
    pub radius_m: Vec<f64>,
    #[serde(default = "default_turns")]
    pub turns: f64,
    #[serde(default)]
    pub pitch_m: Option<f64>,
    #[serde(default)]
    pub eccentricity: f64,
    #[serde(default)]
    pub phase_deg: f64,
    #[serde(default)]
    pub spatial_phase: f64,
    #[serde(default)]
    pub taper: f64,
    #[serde(default = "default_one")]
    pub taper_power: f64,
    #[serde(default)]
    pub start_u: f64,
    #[serde(default = "default_one")]
    pub end_u: f64,
    #[serde(default = "default_ramp")]
    pub ramp_u: f64,
    #[serde(default = "default_one")]
    pub handedness: f64,
    #[serde(default = "default_true")]
    pub outward_normal: bool,
    #[serde(default = "default_true")]
    pub auto_resample: bool,
    #[serde(default = "default_strands")]
    pub strands: usize,
    #[serde(default)]
    pub strand_phase_offset_deg: Option<f64>,
    #[serde(default)]
    pub strand_radius_scale: Option<Vec<f64>>,
    #[serde(default)]
    pub normal_mode: Option<String>,
    #[serde(default)]
    pub ribbon_bank_deg: f64,
}

/// Report returned by [`curve_helix`].
#[derive(Clone, Debug, Serialize)]
pub struct HelixReport {
    pub vertices: usize,
    pub segments: usize,
    pub strands: usize,
    pub max_offset_m: f64,
    pub auto_resampled: bool,
    pub normal_mode: String,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum NormalMode {
    ConeTangent,
    Outward,
    Rmf,
}

impl NormalMode {
    fn parse(raw: Option<&str>, outward_normal: bool) -> Result<Self, String> {
        match raw {
            None => Ok(if outward_normal { Self::ConeTangent } else { Self::Rmf }),
            Some("cone_tangent") => Ok(Self::ConeTangent),
            Some("outward") => Ok(Self::Outward),
            Some("rmf") => Ok(Self::Rmf),
            Some(other) => Err(format!(
                "normal_mode must be 'cone_tangent', 'outward', or 'rmf', got {other:?}"
            )),
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::ConeTangent => "cone_tangent",
            Self::Outward => "outward",
            Self::Rmf => "rmf",
        }
    }
}

#[allow(clippy::cast_precision_loss)]
fn sample_profile(profile: &[f64], u: f64) -> f64 {
    if profile.is_empty() {
        return 0.0;
    }
    if profile.len() == 1 {
        return profile[0];
    }
    let scaled = u.clamp(0.0, 1.0) * (profile.len() - 1) as f64;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let idx = (scaled.floor() as usize).min(profile.len() - 2);
    let frac = (scaled - idx as f64).clamp(0.0, 1.0);
    (profile[idx + 1] - profile[idx]).mul_add(frac, profile[idx])
}

fn validate_spec(spec: &HelixSpec) -> Result<(NormalMode, Vec<f64>), String> {
    if spec.radius_m.is_empty() || spec.radius_m.iter().any(|r| !r.is_finite() || *r < 0.0) {
        return Err("radius_m must contain finite nonnegative values".into());
    }
    if !spec.turns.is_finite() {
        return Err("turns must be finite".into());
    }
    if let Some(p) = spec.pitch_m
        && (!p.is_finite() || p <= 0.0)
    {
        return Err("pitch_m must be finite and positive".into());
    }
    if !spec.eccentricity.is_finite() || !(0.0..=1.0).contains(&spec.eccentricity) {
        return Err("eccentricity must be in [0, 1]".into());
    }
    if !(spec.phase_deg.is_finite()
        && spec.spatial_phase.is_finite()
        && spec.taper.is_finite()
        && spec.taper_power.is_finite()
        && spec.start_u.is_finite()
        && spec.end_u.is_finite()
        && spec.ramp_u.is_finite()
        && spec.handedness.is_finite()
        && spec.ribbon_bank_deg.is_finite())
    {
        return Err("helix numeric parameters must be finite".into());
    }
    if !(0.0..=1.0).contains(&spec.taper) {
        return Err("taper must be in [0, 1]".into());
    }
    if spec.taper_power <= 0.0 {
        return Err("taper_power must be positive".into());
    }
    if !(-180.0..=180.0).contains(&spec.ribbon_bank_deg) {
        return Err("ribbon_bank_deg must be in [-180, 180]".into());
    }
    if spec.start_u < 0.0 || spec.end_u > 1.0 || spec.end_u <= spec.start_u {
        return Err("start_u and end_u must satisfy 0 <= start_u < end_u <= 1".into());
    }
    if spec.ramp_u < 0.0 {
        return Err("ramp_u must be nonnegative".into());
    }
    if spec.strands == 0 {
        return Err("strands must be at least 1".into());
    }
    if let Some(off) = spec.strand_phase_offset_deg
        && !off.is_finite()
    {
        return Err("strand_phase_offset_deg must be finite".into());
    }
    let radius_scales = match &spec.strand_radius_scale {
        None => vec![1.0; spec.strands],
        Some(scales) => {
            if scales.iter().any(|s| !s.is_finite() || *s <= 0.0) {
                return Err("strand_radius_scale entries must be finite and positive".into());
            }
            if scales.len() == 1 {
                vec![scales[0]; spec.strands]
            } else if scales.len() == spec.strands {
                scales.clone()
            } else {
                return Err(format!(
                    "strand_radius_scale must have length 1 or strands ({}), got {}",
                    spec.strands,
                    scales.len()
                ));
            }
        }
    };
    let mode = NormalMode::parse(spec.normal_mode.as_deref(), spec.outward_normal)?;
    Ok((mode, radius_scales))
}

fn vertex_tree_ids(graph: &CurveGraph) -> Vec<usize> {
    let mut tree = vec![0; graph.positions.len()];
    for (ri, &root) in graph.roots.iter().enumerate() {
        tree[root] = ri;
    }
    for v in graph.topological_order() {
        let ri = tree[v];
        for &child in graph.out_children(v) {
            tree[child] = ri;
        }
    }
    tree
}

fn root_max_arc(graph: &CurveGraph, vertex_root: &[usize], s_root: &[f64]) -> Vec<f64> {
    let mut max_s = vec![0.0_f64; graph.roots.len()];
    for i in 0..graph.positions.len() {
        let r = vertex_root[i];
        if s_root[i] > max_s[r] {
            max_s[r] = s_root[i];
        }
    }
    max_s
}

/// Evaluates unwrapped helix cycles at vertex `i`.
fn eval_vertex_cycles(spec: &HelixSpec, u_i: f64, s_i: f64, span_len: f64) -> f64 {
    let active_u_span = spec.end_u - spec.start_u;
    let local_u = ((u_i - spec.start_u) / active_u_span).clamp(0.0, 1.0);
    spec.pitch_m.map_or(spec.turns * local_u, |pitch| {
        let s_start = spec.start_u * span_len;
        let s_end = spec.end_u * span_len;
        let active_arc = (s_i - s_start).clamp(0.0, (s_end - s_start).max(0.0));
        active_arc / pitch
    })
}

/// Subdivides segments that exceed the helix phase-step limit via Catmull-Rom, preserving junctions and selection.
#[allow(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn maybe_auto_resample(
    graph: &CurveGraph,
    selected: &[bool],
    spec: &HelixSpec,
) -> Result<Option<(CurveGraph, Vec<bool>)>, String> {
    let max_profile_r = spec.radius_m.iter().copied().fold(0.0_f64, f64::max);
    if max_profile_r <= 1e-12 {
        return Ok(None);
    }
    let (s_root, u_norm) = graph.vertex_arc_parameters();
    let vertex_root = vertex_tree_ids(graph);
    let root_max_s = root_max_arc(graph, &vertex_root, &s_root);
    let segments = graph.segments();

    let mut seg_targets: Vec<Option<usize>> = vec![None; segments.len()];
    let mut any_coarse = false;

    for (seg_idx, seg) in segments.iter().enumerate() {
        let mut worst_delta_rad = 0.0_f64;
        for pair in seg.vertices.windows(2) {
            let (va, vb) = (pair[0], pair[1]);
            if (!selected[va] && !selected[vb]) || u_norm[vb] <= spec.start_u + 1e-9 || u_norm[va] >= spec.end_u - 1e-9
            {
                continue;
            }
            let span_len = root_max_s[vertex_root[va]];
            let ca = eval_vertex_cycles(spec, u_norm[va], s_root[va], span_len);
            let cb = eval_vertex_cycles(spec, u_norm[vb], s_root[vb], span_len);
            let delta_rad = TAU * (cb - ca).abs();
            if delta_rad > worst_delta_rad {
                worst_delta_rad = delta_rad;
            }
        }
        if worst_delta_rad > MAX_HELIX_EDGE_PHASE_RAD {
            let span_len = root_max_s[vertex_root[seg.vertices[0]]];
            let total_turns: f64 = seg
                .vertices
                .windows(2)
                .map(|p| {
                    let ca = eval_vertex_cycles(spec, u_norm[p[0]], s_root[p[0]], span_len);
                    let cb = eval_vertex_cycles(spec, u_norm[p[1]], s_root[p[1]], span_len);
                    (cb - ca).abs()
                })
                .sum();
            if !spec.auto_resample {
                let recommended_points = ((total_turns * MIN_HELIX_EDGES_PER_TURN).ceil() as usize).max(2) + 1;
                return Err(format!(
                    "curve_helix: segment {seg_idx} has an active edge with phase jump {:.1} deg \
                     (> 60.0 deg / pi/3 limit across {:.2} turn(s) in u in [{:.2}, {:.2}]); \
                     resample with curve_resample(count>={recommended_points}) first",
                    worst_delta_rad.to_degrees(),
                    total_turns,
                    spec.start_u,
                    spec.end_u,
                ));
            }
            any_coarse = true;
            let seg_u_lo = u_norm[seg.vertices[0]];
            let seg_u_hi = u_norm[*seg.vertices.last().expect("segment has >=2 vertices")];
            let seg_u_span = (seg_u_hi - seg_u_lo).max(1e-6);
            let active_u_in_seg = (seg_u_hi.min(spec.end_u) - seg_u_lo.max(spec.start_u)).max(1e-6);
            let active_frac = (active_u_in_seg / seg_u_span).clamp(1e-3, 1.0);
            let needed = ((total_turns * AUTO_RESAMPLE_EDGES_PER_TURN / active_frac).ceil() as usize)
                .saturating_add(1)
                .max(seg.vertices.len().max(16))
                .min(MAX_ADAPTIVE_SEGMENT_POINTS);
            seg_targets[seg_idx] = Some(needed);
        }
    }

    if !any_coarse {
        return Ok(None);
    }

    let mut positions = Vec::new();
    let mut widths = Vec::new();
    let mut thicknesses = Vec::new();
    let mut twists = Vec::new();
    let mut normals = Vec::new();
    let mut out_selected = Vec::new();
    let mut edges = Vec::new();
    let mut regions: BTreeMap<String, Vec<bool>> = graph.edge_regions.keys().map(|k| (k.clone(), Vec::new())).collect();
    let mut point_carry = PointCarryBuilder::from_graph(graph);
    let mut edge_carry = EdgeCarryBuilder::from_graph(graph);
    let mut mapped_endpoint: HashMap<usize, usize> = HashMap::new();

    for (seg_idx, seg) in segments.iter().enumerate() {
        let start_v = seg.vertices[0];
        let start_out = if let Some(&existing) = mapped_endpoint.get(&start_v) {
            existing
        } else {
            let idx = positions.len();
            positions.push(graph.positions[start_v]);
            widths.push(graph.widths[start_v]);
            thicknesses.push(graph.thicknesses[start_v]);
            twists.push(graph.twists[start_v]);
            normals.push(graph.normals[start_v]);
            out_selected.push(selected[start_v]);
            point_carry.push_copy(graph, start_v);
            mapped_endpoint.insert(start_v, idx);
            idx
        };

        let mut prev_out = start_out;
        if let Some(target_n) = seg_targets[seg_idx] {
            let orig_pts: Vec<DVec3> = seg.vertices.iter().map(|&v| graph.positions[v]).collect();
            let (sampled_pts, u_vals, span_interp) = sample_catmull_rom_polyline(&orig_pts, target_n);
            let total: f64 = orig_pts.windows(2).map(|p| p[0].distance(p[1])).sum();
            let mut orig_u = Vec::with_capacity(orig_pts.len());
            orig_u.push(0.0_f64);
            for pair in orig_pts.windows(2) {
                let inc = if total > 1e-12 {
                    pair[0].distance(pair[1]) / total
                } else {
                    1.0 / ((orig_pts.len() - 1).max(1) as f64)
                };
                orig_u.push(orig_u[orig_u.len() - 1] + inc);
            }
            if let Some(last) = orig_u.last_mut() {
                *last = 1.0;
            }
            let mut cursor = 0_usize;
            for k in 1..target_n {
                let (s_idx, alpha) = span_interp[k];
                let va = seg.vertices[s_idx];
                let vb = seg.vertices[s_idx + 1];
                let a_f = to_f32(alpha);
                let out_idx = positions.len();
                positions.push(sampled_pts[k]);
                widths.push((graph.widths[vb] - graph.widths[va]).mul_add(a_f, graph.widths[va]));
                thicknesses.push((graph.thicknesses[vb] - graph.thicknesses[va]).mul_add(a_f, graph.thicknesses[va]));
                twists.push((graph.twists[vb] - graph.twists[va]).mul_add(a_f, graph.twists[va]));
                let nrm = graph.normals[va]
                    .lerp(graph.normals[vb], alpha)
                    .try_normalize()
                    .unwrap_or(graph.normals[va]);
                normals.push(nrm);
                out_selected.push(if alpha < 0.5 { selected[va] } else { selected[vb] });
                point_carry.push_linear(graph, va, vb, alpha);

                let mid_u = f64::midpoint(u_vals[k - 1], u_vals[k]);
                while cursor + 1 < seg.edge_indices.len() && orig_u[cursor + 1] < mid_u {
                    cursor += 1;
                }
                let src_eid = seg.edge_indices[cursor.min(seg.edge_indices.len() - 1)];
                edges.push([prev_out, out_idx]);
                edge_carry.push_copy(graph, src_eid);
                for (name, mask) in &graph.edge_regions {
                    if let Some(dst) = regions.get_mut(name) {
                        dst.push(mask[src_eid]);
                    }
                }
                prev_out = out_idx;
            }
        } else {
            for (edge_pos, &v) in seg.vertices.iter().skip(1).enumerate() {
                let out_idx = positions.len();
                positions.push(graph.positions[v]);
                widths.push(graph.widths[v]);
                thicknesses.push(graph.thicknesses[v]);
                twists.push(graph.twists[v]);
                normals.push(graph.normals[v]);
                out_selected.push(selected[v]);
                point_carry.push_copy(graph, v);

                let src_eid = seg.edge_indices[edge_pos];
                edges.push([prev_out, out_idx]);
                edge_carry.push_copy(graph, src_eid);
                for (name, mask) in &graph.edge_regions {
                    if let Some(dst) = regions.get_mut(name) {
                        dst.push(mask[src_eid]);
                    }
                }
                prev_out = out_idx;
            }
        }
        let end_v = *seg.vertices.last().expect("segment has >=2 vertices");
        mapped_endpoint.insert(end_v, prev_out);
    }

    let mut out_graph = CurveGraph::from_parts(
        positions,
        widths,
        thicknesses,
        twists,
        normals,
        graph.has_normals,
        edges,
        regions,
    )?;
    let (extra_point_attrs, morphs, joints, weights) = point_carry.finish();
    out_graph.extra_point_attrs = extra_point_attrs;
    out_graph.extra_edge_attrs = edge_carry.finish();
    out_graph.morphs = morphs;
    out_graph.joints = joints;
    out_graph.weights = weights;
    out_graph.copy_metadata_from(graph);
    Ok(Some((out_graph, out_selected)))
}

struct StrandDeformContext<'a> {
    spec: &'a HelixSpec,
    scope: &'a Scope,
    orig_positions: &'a [DVec3],
    orig_normals: &'a [DVec3],
    orig_twists: &'a [f32],
    frames: &'a [RmfFrame],
    segments: &'a [crate::curve::Segment],
    s_root: &'a [f64],
    u_norm: &'a [f64],
    root_max_s: &'a [f64],
    vertex_kappa: &'a [f64],
    minor_scale: f64,
    sign: f64,
    normal_mode: NormalMode,
}

/// Applies one co-wound ribbon pass (`extra_phase_rad`, `radius_scale`) onto `graph`, returning max displacement.
#[allow(clippy::too_many_lines)]
fn apply_helix_pass(
    graph: &mut CurveGraph,
    ctx: &StrandDeformContext<'_>,
    extra_phase_rad: f64,
    radius_scale: f64,
) -> f64 {
    let n = graph.positions.len();
    let spec = ctx.spec;
    let mut max_offset = 0.0_f64;
    let mut base_radii = vec![0.0_f64; n];
    let mut radial_hats: Vec<Option<(DVec3, f64)>> = vec![None; n];

    for i in 0..n {
        let u = ctx.u_norm[i];
        if !ctx.scope.selected[i] || u < spec.start_u {
            continue;
        }
        let local_u = ((u - spec.start_u) / (spec.end_u - spec.start_u)).clamp(0.0, 1.0);
        let ramp = if u <= 1e-12 {
            0.0
        } else if spec.ramp_u > 1e-9 {
            smoothstep(0.0, spec.ramp_u, local_u)
        } else {
            1.0
        };
        let taper_factor = spec.taper.mul_add(-local_u.powf(spec.taper_power), 1.0).max(0.0);
        let raw_r = sample_profile(&spec.radius_m, local_u) * ramp * taper_factor * radius_scale;
        let base_r = raw_r * cusp_scale(ctx.vertex_kappa[i], raw_r);
        base_radii[i] = base_r;

        let root_p = ctx.orig_positions[graph.roots[ctx.scope.tree[i]]];
        let spatial_off = spec.spatial_phase * (root_p.x + root_p.y + root_p.z);
        let angle_cycles = eval_vertex_cycles(spec, u, ctx.s_root[i], ctx.root_max_s[ctx.scope.tree[i]]);
        let theta = (ctx.sign * TAU).mul_add(angle_cycles, spec.phase_deg.to_radians() + extra_phase_rad) + spatial_off;
        let (sin_t, cos_t) = theta.sin_cos();

        let frame = ctx.frames[i];
        let dir_raw = frame.binormal * cos_t + frame.normal * (ctx.minor_scale * sin_t);
        if let Some(r_hat) = dir_raw.try_normalize() {
            radial_hats[i] = Some((r_hat, ramp));
        }

        if u > 1e-12 && base_r > 1e-12 {
            let offset = dir_raw * base_r;
            graph.positions[i] = ctx.orig_positions[i] + offset;
            max_offset = max_offset.max(offset.length());
        }
        if u > 1e-12 && spec.ribbon_bank_deg.abs() > 1e-12 {
            graph.twists[i] = ctx.orig_twists[i] + to_f32(spec.ribbon_bank_deg * ramp * ctx.sign);
        }
    }

    transport_graph_normals(graph, ctx.frames);

    if ctx.normal_mode != NormalMode::Rmf {
        let seg_frames = compute_graph_rmf(graph);
        let mut tangents = vec![DVec3::NEG_Y; n];
        let mut dr_ds = vec![0.0_f64; n];

        for (seg, sframes) in ctx.segments.iter().zip(&seg_frames) {
            let m = seg.vertices.len();
            for (k, (&v, sf)) in seg.vertices.iter().zip(sframes).enumerate() {
                tangents[v] = sf.tangent;
                if m >= 2 {
                    let (v_lo, v_hi) = if k == 0 {
                        (seg.vertices[0], seg.vertices[1])
                    } else if k + 1 == m {
                        (seg.vertices[m - 2], seg.vertices[m - 1])
                    } else {
                        (seg.vertices[k - 1], seg.vertices[k + 1])
                    };
                    let ds = ctx.s_root[v_hi] - ctx.s_root[v_lo];
                    if ds > 1e-9 {
                        dr_ds[v] = (base_radii[v_hi] - base_radii[v_lo]) / ds;
                    }
                }
            }
        }

        for i in 0..n {
            let Some((r_hat, w)) = radial_hats[i] else {
                continue;
            };
            let t = tangents[i];
            let target_raw = match ctx.normal_mode {
                NormalMode::ConeTangent => (r_hat - ctx.frames[i].tangent * dr_ds[i])
                    .try_normalize()
                    .unwrap_or(r_hat),
                NormalMode::Outward => r_hat,
                NormalMode::Rmf => continue,
            };
            let Some(target_n) = orthogonalize_normal(target_raw, t) else {
                continue;
            };
            let blend_w = if ctx.normal_mode == NormalMode::ConeTangent {
                if spec.start_u <= 1e-9 { 1.0 } else { w }
            } else {
                w * 0.85
            };
            if blend_w >= 1.0 - 1e-9 {
                graph.normals[i] = target_n;
            } else if blend_w > 1e-9 {
                // Rotate around `t` via signed angle so antipodal phase offsets never pass through zero.
                let base_n = orthogonalize_normal(graph.normals[i], t).unwrap_or(target_n);
                let sin_a = base_n.cross(target_n).dot(t);
                let cos_a = base_n.dot(target_n).clamp(-1.0, 1.0);
                let angle = sin_a.atan2(cos_a) * blend_w;
                let (sa, ca) = angle.sin_cos();
                let rotated = base_n * ca + t.cross(base_n) * sa;
                if let Some(unit) = orthogonalize_normal(rotated, t) {
                    graph.normals[i] = unit;
                }
            }
        }
    }

    for (v, &orig_n) in ctx.orig_normals.iter().enumerate() {
        if !ctx.scope.selected[v] {
            graph.normals[v] = orig_n;
        }
    }
    max_offset
}

fn existing_structure_ids(graph: &CurveGraph) -> Option<&[i32]> {
    let attr = graph.extra_point_attrs.get("curve_structure")?;
    match &attr.values {
        Values::I32(vals) if attr.width == 1 => Some(vals),
        _ => None,
    }
}

/// Emits multi-ribbon co-wound helices sharing `curve_structure` per parent spine with distinct `curve_member`.
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
fn build_multi_strand_helix(
    base_graph: &CurveGraph,
    ctx: &StrandDeformContext<'_>,
    radius_scales: &[f64],
) -> Result<(CurveGraph, Vec<bool>, f64), String> {
    let strands = ctx.spec.strands;
    let step_phase_deg = ctx
        .spec
        .strand_phase_offset_deg
        .unwrap_or_else(|| 360.0 / (strands as f64));
    let step_phase_rad = step_phase_deg.to_radians();

    // Generate deformed copy per ribbon index.
    let mut ribbon_graphs: Vec<CurveGraph> = Vec::with_capacity(strands);
    let mut max_offset = 0.0_f64;
    for (k, &r_scale) in radius_scales.iter().enumerate() {
        let mut g = base_graph.clone();
        let off = apply_helix_pass(&mut g, ctx, ctx.sign * (k as f64) * step_phase_rad, r_scale);
        max_offset = max_offset.max(off);
        ribbon_graphs.push(g);
    }

    // Group vertices and edges by root tree index.
    let n_trees = base_graph.roots.len();
    let mut tree_verts: Vec<Vec<usize>> = vec![Vec::new(); n_trees];
    for v in 0..base_graph.positions.len() {
        tree_verts[ctx.scope.tree[v]].push(v);
    }
    let mut tree_edges: Vec<Vec<usize>> = vec![Vec::new(); n_trees];
    for (ei, &[u, _]) in base_graph.edges.iter().enumerate() {
        tree_edges[ctx.scope.tree[u]].push(ei);
    }

    let src_struct = existing_structure_ids(base_graph);
    let mut next_struct_id = src_struct
        .and_then(|vals| vals.iter().copied().max())
        .map_or(0, |m| m.saturating_add(1).max(0));

    let mut positions = Vec::new();
    let mut widths = Vec::new();
    let mut thicknesses = Vec::new();
    let mut twists = Vec::new();
    let mut normals = Vec::new();
    let mut edges = Vec::new();
    let mut regions: BTreeMap<String, Vec<bool>> = base_graph
        .edge_regions
        .keys()
        .map(|k| (k.clone(), Vec::new()))
        .collect();
    let mut point_carry = PointCarryBuilder::from_graph(base_graph);
    let mut edge_carry = EdgeCarryBuilder::from_graph(base_graph);
    let mut curve_members = Vec::new();
    let mut curve_structures = Vec::new();
    let mut out_reflected = Vec::new();

    for ri in 0..n_trees {
        let copies = if ctx.scope.active[ri] { strands } else { 1 };
        let struct_id = src_struct
            .and_then(|vals| vals.get(base_graph.roots[ri]).copied())
            .filter(|&id| id >= 0)
            .unwrap_or_else(|| {
                let id = next_struct_id;
                next_struct_id = next_struct_id.saturating_add(1);
                id
            });
        let reflected_tree = ctx.scope.reflected[ri];

        for (copy_idx, ribbon_graph) in ribbon_graphs.iter().enumerate().take(copies) {
            let src_g = if ctx.scope.active[ri] { ribbon_graph } else { base_graph };
            let mut local_map: HashMap<usize, usize> = HashMap::with_capacity(tree_verts[ri].len());
            let member_id = i32::try_from(copy_idx).unwrap_or(i32::MAX);
            for &v in &tree_verts[ri] {
                let dst_v = positions.len();
                local_map.insert(v, dst_v);
                positions.push(src_g.positions[v]);
                widths.push(src_g.widths[v]);
                thicknesses.push(src_g.thicknesses[v]);
                twists.push(src_g.twists[v]);
                normals.push(src_g.normals[v]);
                point_carry.push_copy(base_graph, v);
                curve_members.push(member_id);
                curve_structures.push(struct_id);
                out_reflected.push(reflected_tree);
            }
            for &ei in &tree_edges[ri] {
                let [u, v] = base_graph.edges[ei];
                edges.push([local_map[&u], local_map[&v]]);
                edge_carry.push_copy(base_graph, ei);
                for (name, mask) in &base_graph.edge_regions {
                    if let Some(dst) = regions.get_mut(name) {
                        dst.push(mask[ei]);
                    }
                }
            }
        }
    }

    let mut out_graph = CurveGraph::from_parts(positions, widths, thicknesses, twists, normals, true, edges, regions)?;
    let (mut extra_point_attrs, morphs, joints, weights) = point_carry.finish();
    let extra_edge_attrs = edge_carry.finish();
    extra_point_attrs.insert(
        "curve_member".to_owned(),
        Attribute {
            level: Level::Point,
            carry: Carry::Majority,
            width: 1,
            values: Values::I32(curve_members.into()),
            edges: None,
        },
    );
    if !extra_edge_attrs.contains_key("curve_structure") {
        extra_point_attrs.insert(
            "curve_structure".to_owned(),
            Attribute {
                level: Level::Point,
                carry: Carry::Majority,
                width: 1,
                values: Values::I32(curve_structures.into()),
                edges: None,
            },
        );
    }
    out_graph.extra_point_attrs = extra_point_attrs;
    out_graph.extra_edge_attrs = extra_edge_attrs;
    out_graph.morphs = morphs;
    out_graph.joints = joints;
    out_graph.weights = weights;
    out_graph.copy_metadata_from(base_graph);

    Ok((out_graph, out_reflected, max_offset))
}

/// Applies a local-RMF spiral / drill curl modifier with auto-resampling, co-wound multi-ribbon strands,
/// cone-tangent normals, ribbon banking, eccentricity, radius profile, taper, and root pinning.
pub fn curve_helix(mesh: &Mesh, spec: &HelixSpec) -> Result<(Mesh, HelixReport), String> {
    let (normal_mode, radius_scales) = validate_spec(spec)?;

    let mut graph = CurveGraph::from_mesh(mesh)?;
    let n_orig = graph.positions.len();
    let mut selected = spec
        .selected
        .as_deref()
        .map_or_else(|| vec![true; n_orig], <[bool]>::to_vec);
    if selected.len() != n_orig {
        return Err(format!("selected must contain one flag per point ({n_orig})"));
    }

    let auto_resampled = if let Some((resampled_graph, resampled_sel)) = maybe_auto_resample(&graph, &selected, spec)? {
        graph = resampled_graph;
        selected = resampled_sel;
        true
    } else {
        false
    };

    let scope = Scope::new(&mut graph, Some(&selected), spec.mirror)?;
    let orig_normals = graph.normals.clone();
    let orig_positions = graph.positions.clone();
    let orig_twists = graph.twists.clone();
    let (s_root, u_norm) = graph.vertex_arc_parameters();
    let frames = compute_vertex_rmf(&graph);
    let segments = graph.segments();
    let root_max_s = root_max_arc(&graph, &scope.tree, &s_root);

    let mut vertex_kappa = vec![0.0_f64; graph.positions.len()];
    for seg in &segments {
        let seg_pts: Vec<DVec3> = seg.vertices.iter().map(|&v| orig_positions[v]).collect();
        let kappas = polyline_curvatures(&seg_pts);
        for (&v, &k) in seg.vertices.iter().zip(&kappas) {
            vertex_kappa[v] = vertex_kappa[v].max(k);
        }
    }

    let ctx = StrandDeformContext {
        spec,
        scope: &scope,
        orig_positions: &orig_positions,
        orig_normals: &orig_normals,
        orig_twists: &orig_twists,
        frames: &frames,
        segments: &segments,
        s_root: &s_root,
        u_norm: &u_norm,
        root_max_s: &root_max_s,
        vertex_kappa: &vertex_kappa,
        minor_scale: spec.eccentricity.mul_add(-spec.eccentricity, 1.0).max(0.0).sqrt(),
        sign: if spec.handedness < 0.0 { -1.0 } else { 1.0 },
        normal_mode,
    };

    if spec.strands == 1 {
        let max_offset = apply_helix_pass(&mut graph, &ctx, 0.0, radius_scales[0]);
        let report = HelixReport {
            vertices: graph.positions.len(),
            segments: segments.len(),
            strands: 1,
            max_offset_m: max_offset,
            auto_resampled,
            normal_mode: normal_mode.as_str().to_owned(),
        };
        return Ok((scope.finish(graph, orig_normals)?, report));
    }

    let (mut multi_graph, out_reflected, max_offset) = build_multi_strand_helix(&graph, &ctx, &radius_scales)?;
    for (i, &refl) in out_reflected.iter().enumerate() {
        if refl {
            multi_graph.positions[i].x *= -1.0;
            multi_graph.normals[i].x *= -1.0;
            multi_graph.twists[i] = -multi_graph.twists[i];
        }
    }
    let out_segments = multi_graph.segments().len();
    let report = HelixReport {
        vertices: multi_graph.positions.len(),
        segments: out_segments,
        strands: spec.strands,
        max_offset_m: max_offset,
        auto_resampled,
        normal_mode: normal_mode.as_str().to_owned(),
    };
    Ok((multi_graph.to_mesh()?, report))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(clippy::cast_precision_loss)]
    fn line_mesh(n: usize) -> Mesh {
        let positions: Vec<DVec3> = (0..n)
            .map(|i| DVec3::new(0.0, 1.0 - (i as f64) / ((n - 1).max(1) as f64), 0.0))
            .collect();
        let edges: Vec<[usize; 2]> = (0..n - 1).map(|i| [i, i + 1]).collect();
        CurveGraph::from_parts(
            positions,
            vec![0.02; n],
            vec![0.005; n],
            vec![0.0; n],
            vec![DVec3::Z; n],
            true,
            edges,
            BTreeMap::new(),
        )
        .expect("line graph")
        .to_mesh()
        .expect("line mesh")
    }

    #[test]
    fn auto_resamples_two_point_spine_and_emits_multi_ribbon_cone_tangent_normals() {
        let coarse = line_mesh(2);
        let spec: HelixSpec = serde_json::from_value(serde_json::json!({
            "radius_m": [0.005, 0.03, 0.025],
            "turns": 3.0,
            "taper": 1.0,
            "strands": 3,
            "auto_resample": true,
            "normal_mode": "cone_tangent",
            "ribbon_bank_deg": 18.0
        }))
        .expect("spec");

        let (out, rep) = curve_helix(&coarse, &spec).expect("multi-strand helix");
        assert!(rep.auto_resampled);
        assert_eq!(rep.strands, 3);
        assert_eq!(rep.normal_mode, "cone_tangent");
        assert!(rep.vertices >= 3 * 48);

        let g = CurveGraph::from_mesh(&out).expect("valid output graph");
        assert_eq!(g.roots.len(), 3);
        for n in &g.normals {
            assert!(n.is_finite());
            assert!((n.length() - 1.0).abs() < 1e-4);
        }
        assert!(g.extra_point_attrs.contains_key("curve_member"));
        assert!(g.extra_point_attrs.contains_key("curve_structure"));
        let max_twist = g.twists.iter().map(|t| t.abs()).fold(0.0_f32, f32::max);
        assert!(
            max_twist > 15.0,
            "expected degree-valued ribbon_bank_deg, got {max_twist}"
        );
    }

    #[test]
    fn strict_auto_resample_false_rejects_coarse_spine() {
        let coarse = line_mesh(4);
        let spec: HelixSpec = serde_json::from_value(serde_json::json!({
            "radius_m": [0.02],
            "turns": 3.0,
            "auto_resample": false
        }))
        .expect("spec");
        let err = curve_helix(&coarse, &spec).expect_err("must reject coarse spine");
        assert!(err.contains("curve_resample"));
    }
}
