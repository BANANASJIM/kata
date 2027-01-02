//! Wang et al. 2008 O(h^4) double-reflection Bishop RMF and smooth spline curvature-adaptive resampling.

use std::collections::{BTreeMap, HashSet};

use glam::DVec3;
use kata_model::Mesh;
use serde::{Deserialize, Serialize};

use super::{
    CurveGraph, EdgeCarryBuilder, PointCarryBuilder, TAPER_FROM, polyline_curvatures, stable_orthogonal, to_f32,
};

const MIN_VEC_SQ: f64 = 1e-20;
const COLLINEAR_SIN_SQ: f64 = 1e-6;
const MIN_SEG_LEN: f64 = 1e-9;

/// Projects `n` orthogonally onto the plane perpendicular to unit tangent `t` via double cross product,
/// returning `None` when `n` is degenerate or nearly collinear with `t`.
#[must_use]
pub(crate) fn orthogonalize_normal(n: DVec3, t: DVec3) -> Option<DVec3> {
    let n_sq = n.length_squared();
    if n_sq <= MIN_VEC_SQ {
        return None;
    }
    let cross = n.cross(t);
    if cross.length_squared() <= COLLINEAR_SIN_SQ * n_sq {
        return None;
    }
    t.cross(cross).try_normalize()
}
const MAX_NORM_CURVATURE: f64 = 50.0;
/// Spans over the part of a curve that narrows to its tip.
const TIP_SPANS: usize = 4;
/// Least distance between two points that are added to a curve which keeps its own, as a share of its largest width.
const MIN_SPAN_OF_WIDTH: f64 = 0.05;
const MIN_SPLINE_DENSE_SAMPLES: usize = 64;
const MAX_DENSE_SPLINE_SAMPLES: usize = 4096;
pub(super) const MAX_ADAPTIVE_SEGMENT_POINTS: usize = 2048;
const MAX_TURN_BISECT_ROUNDS: usize = 12;

/// Orthonormal right-handed frame at one curve station: `(tangent, normal, binormal)` with `binormal = normal x tangent`.
#[derive(Clone, Copy, Debug)]
pub struct RmfFrame {
    pub tangent: DVec3,
    pub normal: DVec3,
    pub binormal: DVec3,
}

/// Computes unit tangents along an ordered polyline using centered chord differences at interior vertices.
#[must_use]
pub fn polyline_tangents(points: &[DVec3]) -> Vec<DVec3> {
    let n = points.len();
    if n == 0 {
        return Vec::new();
    }
    if n == 1 {
        return vec![DVec3::NEG_Y];
    }
    let mut tangents = Vec::with_capacity(n);
    // Look ahead to the first non-zero edge so coincident leading points inherit the curve's initial direction.
    let mut last_valid = points
        .windows(2)
        .find_map(|pair| (pair[1] - pair[0]).try_normalize())
        .unwrap_or(DVec3::NEG_Y);
    for i in 0..n {
        let raw = if i == 0 {
            points[1] - points[0]
        } else if i + 1 == n {
            points[n - 1] - points[n - 2]
        } else {
            let prev = (points[i] - points[i - 1]).try_normalize();
            let next = (points[i + 1] - points[i]).try_normalize();
            match (prev, next) {
                (Some(a), Some(b)) => {
                    let avg = a + b;
                    if avg.length_squared() > MIN_VEC_SQ { avg } else { b }
                }
                (Some(a), None) => a,
                (None, Some(b)) => b,
                (None, None) => DVec3::ZERO,
            }
        };
        let t = raw.try_normalize().unwrap_or(last_valid);
        last_valid = t;
        tangents.push(t);
    }
    tangents
}

/// Double-reflection step (Wang et al. 2008) advancing normal `r0` from `(x0, t0)` to `(x1, t1)`.
#[must_use]
pub fn double_reflection_step(x0: DVec3, t0: DVec3, r0: DVec3, x1: DVec3, t1: DVec3) -> DVec3 {
    let v1 = x1 - x0;
    let c1 = v1.length_squared();
    // With no resolved chord, a second reflection on its own can reverse the frame.
    if c1 <= MIN_VEC_SQ {
        return transport_normal_across_tangent(t0, r0, t1);
    }
    let r_l = r0 - (2.0 / c1) * v1.dot(r0) * v1;
    let t_l = t0 - (2.0 / c1) * v1.dot(t0) * v1;
    let v2 = t1 - t_l;
    let c2 = v2.length_squared();
    let r_next = if c2 > MIN_VEC_SQ {
        r_l - (2.0 / c2) * v2.dot(r_l) * v2
    } else {
        r_l
    };
    let ortho = r_next - t1 * r_next.dot(t1);
    ortho.try_normalize().unwrap_or_else(|| stable_orthogonal(t1))
}

/// Transports a normal minimally from tangent `t0` to tangent `t1` across a shared junction point.
#[must_use]
pub fn transport_normal_across_tangent(t0: DVec3, r0: DVec3, t1: DVec3) -> DVec3 {
    let v = t1 - t0;
    let c = v.length_squared();
    let candidate = if c > MIN_VEC_SQ {
        let axis = t0.cross(t1);
        let sin_a = axis.length();
        let cos_a = t0.dot(t1).clamp(-1.0, 1.0);
        if sin_a > 1e-12 {
            let k = axis / sin_a;
            // Rodrigues rotation from t0 to t1 applied to r0.
            r0 * cos_a + k.cross(r0) * sin_a + k * (k.dot(r0) * (1.0 - cos_a))
        } else if cos_a < 0.0 {
            -r0
        } else {
            r0
        }
    } else {
        r0
    };
    let ortho = candidate - t1 * candidate.dot(t1);
    ortho.try_normalize().unwrap_or_else(|| stable_orthogonal(t1))
}

/// Computes Wang 2008 double-reflection Bishop RMF frames along an ordered polyline.
#[must_use]
pub fn compute_polyline_rmf(points: &[DVec3], initial_normal: Option<DVec3>) -> Vec<RmfFrame> {
    let n = points.len();
    if n == 0 {
        return Vec::new();
    }
    let tangents = polyline_tangents(points);
    let t0 = tangents[0];
    let mut r = initial_normal
        .and_then(|n0| orthogonalize_normal(n0, t0))
        .unwrap_or_else(|| stable_orthogonal(t0));
    let mut frames = Vec::with_capacity(n);
    frames.push(RmfFrame {
        tangent: t0,
        normal: r,
        binormal: r.cross(t0).try_normalize().unwrap_or_else(|| stable_orthogonal(t0)),
    });
    for i in 0..(n - 1) {
        r = double_reflection_step(points[i], tangents[i], r, points[i + 1], tangents[i + 1]);
        let t1 = tangents[i + 1];
        let s1 = r.cross(t1).try_normalize().unwrap_or_else(|| stable_orthogonal(t1));
        frames.push(RmfFrame {
            tangent: t1,
            normal: r,
            binormal: s1,
        });
    }
    frames
}

/// Computes Wang 2008 double-reflection RMF frames for every maximal unbranched segment in `graph`.
///
/// At `out_degree >= 2` junctions, each child segment inherits the parent segment's end frame transported
/// cleanly onto the child's initial tangent.
#[must_use]
pub fn compute_graph_rmf(graph: &CurveGraph) -> Vec<Vec<RmfFrame>> {
    let segments = graph.segments();
    let mut result: Vec<Vec<RmfFrame>> = Vec::with_capacity(segments.len());
    for seg in &segments {
        let pts: Vec<DVec3> = seg.vertices.iter().map(|&v| graph.positions[v]).collect();
        let tangents = polyline_tangents(&pts);
        let init_n = seg.parent_segment.map_or_else(
            || {
                let root = seg.vertices[0];
                (graph.has_normals && graph.normals[root].length_squared() > MIN_VEC_SQ).then_some(graph.normals[root])
            },
            |p_idx| {
                result[p_idx]
                    .last()
                    .copied()
                    .map(|pf| transport_normal_across_tangent(pf.tangent, pf.normal, tangents[0]))
            },
        );
        result.push(compute_polyline_rmf(&pts, init_n));
    }
    result
}

/// Computes per-vertex RMF frames across the directed forest (junction vertices keep the parent's arriving frame).
#[must_use]
pub fn compute_vertex_rmf(graph: &CurveGraph) -> Vec<RmfFrame> {
    let n = graph.positions.len();
    let default_frame = RmfFrame {
        tangent: DVec3::NEG_Y,
        normal: DVec3::Z,
        binormal: DVec3::X,
    };
    let mut frames = vec![default_frame; n];
    let mut assigned = vec![false; n];
    let segments = graph.segments();
    let seg_frames = compute_graph_rmf(graph);
    for (seg, sframes) in segments.iter().zip(&seg_frames) {
        for (&v, &frame) in seg.vertices.iter().zip(sframes) {
            if !assigned[v] {
                frames[v] = frame;
                assigned[v] = true;
            }
        }
    }
    frames
}

/// Computes per-segment frames honoring explicit per-point `curve_normal` when present.
///
/// Projects each vertex's `curve_normal` onto its tangent plane, falling back to Wang 2008 Bishop RMF
/// only when `curve_normal` is absent or collinear with the local tangent.
#[must_use]
pub fn resolve_graph_frames(graph: &CurveGraph) -> Vec<Vec<RmfFrame>> {
    let mut result = compute_graph_rmf(graph);
    if !graph.has_normals {
        return result;
    }
    let segments = graph.segments();
    for (seg, sframes) in segments.iter().zip(&mut result) {
        for (&v, frame) in seg.vertices.iter().zip(sframes.iter_mut()) {
            if let Some(n) = orthogonalize_normal(graph.normals[v], frame.tangent) {
                let s = n.cross(frame.tangent).try_normalize().unwrap_or(frame.binormal);
                frame.normal = n;
                frame.binormal = s;
            }
        }
    }
    result
}

/// Transports per-point `curve_normal` incrementally by each vertex's local tangent rotation from `orig_frames`.
///
/// Curves whose local tangents do not change keep exact 0.0-degree normal change instead of being overwritten by a
/// root-only Bishop RMF sweep. Vertices lacking a valid input normal fall back cleanly to Wang 2008 Bishop RMF.
pub fn transport_graph_normals(graph: &mut CurveGraph, orig_frames: &[RmfFrame]) {
    let new_frames = compute_vertex_rmf(graph);
    let had_normals = graph.has_normals;
    for (i, new_f) in new_frames.iter().enumerate() {
        let old_n = graph.normals[i];
        if !had_normals || old_n.length_squared() <= MIN_VEC_SQ {
            graph.normals[i] = new_f.normal;
            continue;
        }
        let old_t = orig_frames[i].tangent;
        let new_t = new_f.tangent;
        if (new_t - old_t).length_squared() <= MIN_VEC_SQ {
            // Exact zero tangent change: keep existing per-point normal untouched (0.0 deg change).
            continue;
        }
        graph.normals[i] = transport_normal_across_tangent(old_t, old_n, new_t);
    }
    graph.has_normals = true;
}

/// Parameters for [`curve_resample`].
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ResampleSpec {
    #[serde(default)]
    pub step_m: Option<f64>,
    #[serde(default)]
    pub count: Option<usize>,
    #[serde(default)]
    pub curvature_weight: f64,
    #[serde(default)]
    pub max_turn_deg: Option<f64>,
    #[serde(default = "default_interpolation")]
    pub interpolation: String,
    #[serde(default = "default_true")]
    pub recompute_normals: bool,
    /// Keeps every given point and only adds others: where the curve turns more than `max_turn_deg`, and below this share
    /// of every curve that ends in a tip. No two added points lie closer together than a twentieth of the width.
    #[serde(skip)]
    pub keep_points: Option<f64>,
}

const fn default_true() -> bool {
    true
}

fn default_interpolation() -> String {
    "linear".to_owned()
}

/// Report returned by [`curve_resample`].
#[derive(Clone, Debug, Serialize)]
pub struct ResampleReport {
    pub segments: usize,
    pub input_points: usize,
    pub output_points: usize,
    pub output_edges: usize,
    pub branches: usize,
    pub interpolation: String,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum InterpolationMode {
    Linear,
    CatmullRom,
    CubicBspline,
}

fn parse_interpolation(name: &str) -> Result<InterpolationMode, String> {
    match name {
        "linear" => Ok(InterpolationMode::Linear),
        "catmull_rom" => Ok(InterpolationMode::CatmullRom),
        "cubic_bspline" => Ok(InterpolationMode::CubicBspline),
        other => Err(format!(
            "interpolation must be 'linear', 'catmull_rom', or 'cubic_bspline', got {other:?}"
        )),
    }
}

fn segment_arc_lengths(points: &[DVec3]) -> Vec<f64> {
    let mut s = Vec::with_capacity(points.len());
    s.push(0.0);
    for pair in points.windows(2) {
        let prev = s[s.len() - 1];
        s.push(prev + pair[0].distance(pair[1]));
    }
    s
}

/// Evaluates discrete curvature density `kappa(s) * total_length` at each vertex, smoothed once to avoid noise spikes.
fn normalized_curvature(points: &[DVec3], s: &[f64]) -> Vec<f64> {
    let n = points.len();
    let total = s[n - 1];
    if n < 3 || total <= MIN_SEG_LEN {
        return vec![0.0; n];
    }
    let raw: Vec<f64> = polyline_curvatures(points)
        .into_iter()
        .map(|k| (k * total).min(MAX_NORM_CURVATURE))
        .collect();
    // Mild 3-tap smoothing so curvature-adaptive spacing transitions smoothly into bends.
    let mut smoothed = raw.clone();
    for i in 1..(n - 1) {
        smoothed[i] = 0.25f64.mul_add(raw[i + 1], 0.5f64.mul_add(raw[i], 0.25 * raw[i - 1]));
    }
    smoothed
}

/// Computes `target_count` monotonically increasing arc-length sample coordinates in `[0, total]`.
#[allow(clippy::cast_precision_loss)]
fn adaptive_sample_arcs(points: &[DVec3], s: &[f64], target_count: usize, curvature_weight: f64) -> Vec<f64> {
    let n = points.len();
    let total = s[n - 1];
    let count = target_count.max(2);
    if total <= MIN_SEG_LEN {
        return vec![0.0; count];
    }
    if count == 2 {
        return vec![0.0, total];
    }
    if curvature_weight <= 0.0 || n < 3 {
        let denom = (count - 1) as f64;
        return (0..count).map(|k| total * (k as f64 / denom)).collect();
    }
    let kappa = normalized_curvature(points, s);
    let mut cdf = vec![0.0_f64; n];
    for i in 1..n {
        let ds = s[i] - s[i - 1];
        let avg_k = f64::midpoint(kappa[i - 1], kappa[i]);
        let density = curvature_weight.mul_add(avg_k, 1.0);
        cdf[i] = density.mul_add(ds, cdf[i - 1]);
    }
    let total_cdf = cdf[n - 1];
    if total_cdf <= MIN_SEG_LEN {
        let denom = (count - 1) as f64;
        return (0..count).map(|k| total * (k as f64 / denom)).collect();
    }
    let mut out = Vec::with_capacity(count);
    out.push(0.0);
    let denom = (count - 1) as f64;
    let mut seg = 0_usize;
    for k in 1..(count - 1) {
        let target = total_cdf * (k as f64 / denom);
        while seg + 1 < n - 1 && cdf[seg + 1] < target {
            seg += 1;
        }
        let c0 = cdf[seg];
        let c1 = cdf[seg + 1];
        let alpha = if (c1 - c0) > 1e-12 {
            ((target - c0) / (c1 - c0)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let arc = f64::mul_add(alpha, s[seg + 1] - s[seg], s[seg]);
        out.push(arc);
    }
    out.push(total);
    out
}

/// Per-vertex unsigned turning angles (in radians) along an ordered polyline, skipping zero-length edges
/// so coincident bend points and symmetric 180-degree hairpins still record their full turning angle.
fn vertex_turn_angles(points: &[DVec3]) -> Vec<f64> {
    let n = points.len();
    let mut turns = vec![0.0_f64; n];
    if n < 2 {
        return turns;
    }
    let mut prev_dir: Option<DVec3> = None;
    for i in 0..(n - 1) {
        if let Some(dir) = (points[i + 1] - points[i]).try_normalize() {
            if let Some(prev) = prev_dir {
                turns[i] = prev.dot(dir).clamp(-1.0, 1.0).acos();
            }
            prev_dir = Some(dir);
        }
    }
    turns
}

/// Cumulative unsigned turning angle (in radians) along an ordered polyline.
fn cumulative_turn_angles(points: &[DVec3]) -> Vec<f64> {
    let turns = vertex_turn_angles(points);
    let mut cum = vec![0.0_f64; points.len()];
    let mut acc = 0.0_f64;
    for (dst, &turn) in cum.iter_mut().zip(&turns) {
        acc += turn;
        *dst = acc;
    }
    cum
}

/// Refines `base_arcs` along a piecewise-linear polyline while preserving original vertices where turning
/// actually occurs (never interpolating turn angles onto incoming straight edges or slicing sharp corners).
fn turn_adaptive_linear_arcs(
    orig_pts: &[DVec3],
    orig_s: &[f64],
    base_arcs: &[f64],
    max_turn_rad: f64,
    pure_turn_mode: bool,
) -> Vec<f64> {
    let m = orig_pts.len();
    if m < 3 || base_arcs.len() < 2 {
        return base_arcs.to_vec();
    }
    let v_turns = vertex_turn_angles(orig_pts);
    let total_theta: f64 = v_turns.iter().sum();
    if total_theta <= 1e-9 {
        return base_arcs.to_vec();
    }

    if pure_turn_mode {
        // Keep endpoints and every non-collinear original vertex so sharp corners are never sliced
        // and gentle arcs never collapse to a 2-point chord, while straight shafts stay lean.
        let mut out = Vec::with_capacity(m.min(MAX_ADAPTIVE_SEGMENT_POINTS));
        out.push(orig_s[0]);
        for i in 1..(m - 1) {
            if v_turns[i] > 1e-6
                && out.len() + 1 < MAX_ADAPTIVE_SEGMENT_POINTS
                && orig_s[i] > *out.last().unwrap_or(&-1.0) + MIN_SEG_LEN
                && orig_s[i] < orig_s[m - 1] - MIN_SEG_LEN
            {
                out.push(orig_s[i]);
            }
        }
        if orig_s[m - 1] > *out.last().unwrap_or(&-1.0) + MIN_SEG_LEN {
            out.push(orig_s[m - 1]);
        }
        if out.len() < 2 {
            return vec![orig_s[0], orig_s[m - 1]];
        }
        return out;
    }

    // Combined with count/step_m: retain `base_arcs` and inject original polyline vertices whenever a vertex
    // or accumulated span turn exceeds `budget` so corners are preserved on the polyline.
    let budget = (0.85 * max_turn_rad).max(1e-4);
    let cap = base_arcs
        .len()
        .saturating_add(m)
        .min(MAX_ADAPTIVE_SEGMENT_POINTS.max(base_arcs.len()));
    let mut out = Vec::with_capacity(cap);
    out.push(base_arcs[0]);
    let mut orig_idx = 1_usize;
    for pair in base_arcs.windows(2) {
        let s_lo = pair[0];
        let s_hi = pair[1];
        while orig_idx + 1 < m && orig_s[orig_idx] <= s_lo + MIN_SEG_LEN {
            orig_idx += 1;
        }
        let mut acc_turn = 0.0_f64;
        let mut j = orig_idx;
        while j + 1 < m && orig_s[j] < s_hi - MIN_SEG_LEN {
            let vt = v_turns[j];
            if vt > 1e-6 {
                acc_turn += vt;
                if (vt > budget || acc_turn > budget)
                    && out.len() + 1 < MAX_ADAPTIVE_SEGMENT_POINTS
                    && orig_s[j] > *out.last().unwrap_or(&s_lo) + MIN_SEG_LEN
                {
                    out.push(orig_s[j]);
                    acc_turn = 0.0;
                }
            }
            j += 1;
        }
        orig_idx = j;
        if s_hi > *out.last().unwrap_or(&-1.0) + MIN_SEG_LEN {
            out.push(s_hi);
        }
    }
    if out.len() < 2 {
        return vec![base_arcs[0], base_arcs[base_arcs.len() - 1]];
    }
    if let Some(last) = out.last_mut() {
        *last = base_arcs[base_arcs.len() - 1];
    }
    out
}

/// Refines `base_arcs` over `(dense_pts, dense_arcs)` so no span accumulates more than `0.85 * max_turn_rad`
/// of unsigned turning angle, keeping straight runs lean while preserving curved arcs from collapsing to chords.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn turn_adaptive_arcs(dense_pts: &[DVec3], dense_arcs: &[f64], base_arcs: &[f64], max_turn_rad: f64) -> Vec<f64> {
    let dn = dense_pts.len();
    if dn < 3 || base_arcs.len() < 2 {
        return base_arcs.to_vec();
    }
    let cum_theta = cumulative_turn_angles(dense_pts);
    let total_theta = cum_theta[dn - 1];
    if total_theta <= 1e-9 {
        return base_arcs.to_vec();
    }

    let sample_theta_at_arc = |arc: f64| -> f64 {
        let pos = dense_arcs.partition_point(|&s| s < arc);
        if pos == 0 {
            return cum_theta[0];
        }
        if pos >= dn {
            return cum_theta[dn - 1];
        }
        let s0 = dense_arcs[pos - 1];
        let s1 = dense_arcs[pos];
        let alpha = if (s1 - s0) > MIN_SEG_LEN {
            ((arc - s0) / (s1 - s0)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (cum_theta[pos] - cum_theta[pos - 1]).mul_add(alpha, cum_theta[pos - 1])
    };

    let sample_arc_at_theta = |theta: f64| -> f64 {
        let pos = cum_theta.partition_point(|&t| t < theta);
        if pos == 0 {
            return dense_arcs[0];
        }
        if pos >= dn {
            return dense_arcs[dn - 1];
        }
        let t0 = cum_theta[pos - 1];
        let t1 = cum_theta[pos];
        let alpha = if (t1 - t0) > 1e-12 {
            ((theta - t0) / (t1 - t0)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        (dense_arcs[pos] - dense_arcs[pos - 1]).mul_add(alpha, dense_arcs[pos - 1])
    };

    let budget = (0.85 * max_turn_rad).max(1e-4);
    let min_subs = if base_arcs.len() == 2 && total_theta > 1e-4 {
        3
    } else {
        1
    };
    let extra = ((total_theta / budget).ceil() as usize)
        .max(min_subs)
        .min(MAX_ADAPTIVE_SEGMENT_POINTS);
    let cap = base_arcs
        .len()
        .saturating_add(extra)
        .min(MAX_ADAPTIVE_SEGMENT_POINTS.max(base_arcs.len()));
    let mut out = Vec::with_capacity(cap);
    out.push(base_arcs[0]);
    for pair in base_arcs.windows(2) {
        let s_lo = pair[0];
        let s_hi = pair[1];
        let t_lo = sample_theta_at_arc(s_lo);
        let t_hi = sample_theta_at_arc(s_hi);
        let d_theta = t_hi - t_lo;
        let needed_subs = ((d_theta / budget).ceil() as usize).max(min_subs);
        if needed_subs >= 2 {
            let subs = needed_subs.clamp(2, MAX_ADAPTIVE_SEGMENT_POINTS);
            for k in 1..subs {
                if out.len() + 1 >= MAX_ADAPTIVE_SEGMENT_POINTS {
                    break;
                }
                let t_target = d_theta.mul_add(k as f64 / subs as f64, t_lo);
                let s_mid = sample_arc_at_theta(t_target).clamp(s_lo, s_hi);
                if s_mid > *out.last().unwrap_or(&s_lo) + MIN_SEG_LEN && s_mid < s_hi - MIN_SEG_LEN {
                    out.push(s_mid);
                }
            }
        }
        if s_hi > *out.last().unwrap_or(&-1.0) + MIN_SEG_LEN {
            out.push(s_hi);
        }
    }
    if out.len() < 2 {
        return vec![base_arcs[0], base_arcs[base_arcs.len() - 1]];
    }
    if let Some(last) = out.last_mut() {
        *last = base_arcs[base_arcs.len() - 1];
    }
    out
}

/// Refines spline parameter sequence `sample_us` via midpoint bisection until every discrete turning angle
/// (including across zero-length symmetric apex spans) is `<= max_turn_rad` (up to `MAX_ADAPTIVE_SEGMENT_POINTS`),
/// or the halves of a span would be shorter than `min_span_m`.
fn refine_spline_params_by_turn(
    sample_us: &mut Vec<f64>,
    eval_pos: impl Fn(f64) -> DVec3,
    max_turn_rad: f64,
    min_span_m: f64,
) {
    for _ in 0..MAX_TURN_BISECT_ROUNDS {
        if sample_us.len() >= MAX_ADAPTIVE_SEGMENT_POINTS || sample_us.len() < 3 {
            break;
        }
        let pts: Vec<DVec3> = sample_us.iter().map(|&u| eval_pos(u)).collect();
        let n = pts.len();
        let mut split_span = vec![false; n - 1];
        let mut any_over = false;
        let mut prev_edge: Option<(usize, DVec3)> = None;
        for e in 0..(n - 1) {
            if let Some(dir) = (pts[e + 1] - pts[e]).try_normalize() {
                if let Some((pe, pdir)) = prev_edge
                    && pdir.dot(dir).clamp(-1.0, 1.0).acos() > max_turn_rad
                {
                    for flag in &mut split_span[pe..=e] {
                        *flag = true;
                    }
                    any_over = true;
                }
                prev_edge = Some((e, dir));
            }
        }
        if !any_over {
            break;
        }
        let mut next = Vec::with_capacity((n * 2).min(MAX_ADAPTIVE_SEGMENT_POINTS));
        next.push(sample_us[0]);
        for j in 0..(n - 1) {
            let long = pts[j].distance(pts[j + 1]) >= 2.0 * min_span_m;
            if split_span[j] && long && next.len() + (n - 1 - j) < MAX_ADAPTIVE_SEGMENT_POINTS {
                let u_mid = f64::midpoint(sample_us[j], sample_us[j + 1]);
                if u_mid > sample_us[j] + 1e-12 && u_mid < sample_us[j + 1] - 1e-12 {
                    next.push(u_mid);
                }
            }
            next.push(sample_us[j + 1]);
        }
        if next.len() == sample_us.len() {
            break;
        }
        *sample_us = next;
    }
}

/// Centripetal (`alpha = 0.5`) cumulative parameters normalized to `[0, 1]`.
#[allow(clippy::cast_precision_loss)]
fn centripetal_params(points: &[DVec3]) -> Vec<f64> {
    let n = points.len();
    let mut t = Vec::with_capacity(n);
    t.push(0.0);
    for pair in points.windows(2) {
        let prev = t[t.len() - 1];
        t.push(prev + pair[0].distance(pair[1]).sqrt());
    }
    let total = t[n - 1];
    if total > MIN_SEG_LEN {
        for v in &mut t {
            *v /= total;
        }
    } else {
        let denom = (n.saturating_sub(1)).max(1) as f64;
        for (i, v) in t.iter_mut().enumerate() {
            *v = (i as f64) / denom;
        }
    }
    t
}

/// Barry-Goldman centripetal Catmull-Rom 4-point weights `(w0, w1, w2, w3)` at parameter `tau in [t1, t2]`.
fn catmull_rom_weights(t0: f64, t1: f64, t2: f64, t3: f64, tau: f64) -> [f64; 4] {
    let dt12 = t2 - t1;
    if dt12 <= 1e-12 {
        return [0.0, 1.0, 0.0, 0.0];
    }
    let a1_1 = if (t1 - t0) > 1e-12 { (tau - t0) / (t1 - t0) } else { 1.0 };
    let a1_0 = 1.0 - a1_1;
    let a2_1 = ((tau - t1) / dt12).clamp(0.0, 1.0);
    let a2_0 = 1.0 - a2_1;
    let a3_1 = if (t3 - t2) > 1e-12 { (tau - t2) / (t3 - t2) } else { 0.0 };
    let a3_0 = 1.0 - a3_1;

    let b1_1 = if (t2 - t0) > 1e-12 { (tau - t0) / (t2 - t0) } else { 1.0 };
    let b1_0 = 1.0 - b1_1;
    let b2_1 = if (t3 - t1) > 1e-12 { (tau - t1) / (t3 - t1) } else { 0.0 };
    let b2_0 = 1.0 - b2_1;

    let c1 = a2_1;
    let c0 = 1.0 - c1;

    let w0 = c0 * b1_0 * a1_0;
    let w1 = (c1 * b2_0).mul_add(a2_0, c0 * b1_0.mul_add(a1_1, b1_1 * a2_0));
    let w2 = c1.mul_add(b2_0.mul_add(a2_1, b2_1 * a3_0), c0 * b1_1 * a2_1);
    let w3 = c1 * b2_1 * a3_1;
    [w0, w1, w2, w3]
}

fn eval_catmull_rom_basis(knots: &[f64], u: f64) -> (usize, [f64; 4]) {
    let n = knots.len();
    let u_clamped = u.clamp(0.0, 1.0);
    let mut seg = 0_usize;
    while seg + 1 < n - 1 && knots[seg + 1] < u_clamped {
        seg += 1;
    }
    let t1 = knots[seg];
    let t2 = knots[seg + 1];
    let t0 = if seg == 0 { t1 - (t2 - t1) } else { knots[seg - 1] };
    let t3 = if seg + 2 >= n { t2 + (t2 - t1) } else { knots[seg + 2] };
    (seg, catmull_rom_weights(t0, t1, t2, t3, u_clamped))
}

fn sample_catmull_rom_vec(pts: &[DVec3], seg: usize, w: [f64; 4]) -> DVec3 {
    let n = pts.len();
    let p1 = pts[seg];
    let p2 = pts[seg + 1];
    let p0 = if seg == 0 { p1 * 2.0 - p2 } else { pts[seg - 1] };
    let p3 = if seg + 2 >= n { p2 * 2.0 - p1 } else { pts[seg + 2] };
    p0 * w[0] + p1 * w[1] + p2 * w[2] + p3 * w[3]
}

/// Uniformly arc-length samples an ordered control polyline along its smooth centripetal Catmull-Rom spline.
///
/// Returns `(positions, u_vals, span_interp)` where each `span_interp[k] = (seg_idx, alpha)` identifies the
/// original control segment `[seg_idx, seg_idx + 1]` and linear parameter `alpha in [0, 1]`.
#[allow(clippy::cast_precision_loss)]
#[must_use]
pub fn sample_catmull_rom_polyline(orig_pts: &[DVec3], samples: usize) -> (Vec<DVec3>, Vec<f64>, Vec<(usize, f64)>) {
    sample_catmull_rom_interval(orig_pts, samples.max(2), 0.0, 1.0)
}

/// Sample a subinterval of the same spline by normalized arc length, including both endpoints.
#[allow(clippy::cast_precision_loss)]
pub(super) fn sample_catmull_rom_interval(
    orig_pts: &[DVec3],
    count: usize,
    start: f64,
    end: f64,
) -> (Vec<DVec3>, Vec<f64>, Vec<(usize, f64)>) {
    let m = orig_pts.len();
    let mut u_vals: Vec<_> = (0..count)
        .map(|k| (end - start).mul_add(k as f64 / (count - 1) as f64, start))
        .collect();
    u_vals[count - 1] = end;
    if m < 3 {
        let positions = u_vals.iter().map(|&u| orig_pts[0].lerp(orig_pts[m - 1], u)).collect();
        let interp = u_vals.iter().map(|&u| (0, u)).collect();
        return (positions, u_vals, interp);
    }

    let u_bar = centripetal_params(orig_pts);
    let dense_n = MIN_SPLINE_DENSE_SAMPLES.max(8 * (m - 1)).max(4 * count);
    let dense_params: Vec<f64> = (0..dense_n).map(|i| (i as f64) / ((dense_n - 1) as f64)).collect();
    let dense_pts: Vec<DVec3> = dense_params
        .iter()
        .map(|&u| {
            let (seg, w) = eval_catmull_rom_basis(&u_bar, u);
            sample_catmull_rom_vec(orig_pts, seg, w)
        })
        .collect();
    let dense_arcs = segment_arc_lengths(&dense_pts);
    let dense_total = dense_arcs[dense_n - 1];

    let mut positions = Vec::with_capacity(count);
    let mut interp = Vec::with_capacity(count);
    let mut dense_cursor = 0_usize;

    for &frac in &u_vals {
        if frac <= 0.0 {
            positions.push(orig_pts[0]);
            interp.push((0, 0.0));
            continue;
        }
        if frac >= 1.0 {
            positions.push(orig_pts[m - 1]);
            interp.push((m - 2, 1.0));
            continue;
        }
        let target_arc = frac * dense_total;
        while dense_cursor + 1 < dense_n - 1 && dense_arcs[dense_cursor + 1] < target_arc {
            dense_cursor += 1;
        }
        let s0 = dense_arcs[dense_cursor];
        let s1 = dense_arcs[dense_cursor + 1];
        let a_d = if (s1 - s0) > MIN_SEG_LEN {
            ((target_arc - s0) / (s1 - s0)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let u = f64::mul_add(
            a_d,
            dense_params[dense_cursor + 1] - dense_params[dense_cursor],
            dense_params[dense_cursor],
        )
        .clamp(0.0, 1.0);
        let (seg, w) = eval_catmull_rom_basis(&u_bar, u);
        positions.push(sample_catmull_rom_vec(orig_pts, seg, w));
        let dt = u_bar[seg + 1] - u_bar[seg];
        let alpha = if dt > 1e-12 {
            ((u - u_bar[seg]) / dt).clamp(0.0, 1.0)
        } else {
            0.0
        };
        interp.push((seg, alpha));
    }
    (positions, u_vals, interp)
}

fn sample_catmull_rom_scalar(vals: &[f64], seg: usize, w: [f64; 4]) -> f64 {
    let n = vals.len();
    let v1 = vals[seg];
    let v2 = vals[seg + 1];
    let v0 = if seg == 0 {
        2.0f64.mul_add(v1, -v2)
    } else {
        vals[seg - 1]
    };
    let v3 = if seg + 2 >= n {
        2.0f64.mul_add(v2, -v1)
    } else {
        vals[seg + 2]
    };
    w[3].mul_add(v3, w[2].mul_add(v2, w[1].mul_add(v1, w[0] * v0)))
}

/// Builds a clamped centripetal-averaged B-spline knot vector (Piegl & Tiller Eq. 9.8).
fn clamped_bspline_knots(u_bar: &[f64], degree: usize) -> Vec<f64> {
    let n = u_bar.len();
    let mut knots = Vec::with_capacity(n + degree + 1);
    knots.extend(std::iter::repeat_n(0.0, degree + 1));
    if n > degree + 1 {
        #[allow(clippy::cast_precision_loss)]
        let inv_p = 1.0 / (degree as f64);
        for j in 1..(n - degree) {
            let sum: f64 = u_bar[j..(j + degree)].iter().sum();
            knots.push(sum * inv_p);
        }
    }
    knots.extend(std::iter::repeat_n(1.0, degree + 1));
    knots
}

/// Cox-de Boor non-vanishing basis functions (Piegl & Tiller Algorithms A2.1 & A2.2) for `degree <= 3`.
fn bspline_basis(n_ctrl: usize, degree: usize, knots: &[f64], u: f64) -> (usize, [f64; 4]) {
    let u_clamped = u.clamp(0.0, 1.0);
    if u_clamped <= knots[degree] {
        return (degree, [1.0, 0.0, 0.0, 0.0]);
    }
    if u_clamped >= knots[n_ctrl] {
        let mut basis = [0.0_f64; 4];
        basis[degree] = 1.0;
        return (n_ctrl - 1, basis);
    }
    let mut lo = degree;
    let mut hi = n_ctrl;
    let mut span = usize::midpoint(lo, hi);
    while u_clamped < knots[span] || u_clamped >= knots[span + 1] {
        if u_clamped < knots[span] {
            hi = span;
        } else {
            lo = span;
        }
        span = usize::midpoint(lo, hi);
    }

    let mut basis = [0.0_f64; 4];
    let mut left = [0.0_f64; 4];
    let mut right = [0.0_f64; 4];
    basis[0] = 1.0;
    for j in 1..=degree {
        left[j] = u_clamped - knots[span + 1 - j];
        right[j] = knots[span + j] - u_clamped;
        let mut saved = 0.0;
        for r in 0..j {
            let denom = right[r + 1] + left[j - r];
            let temp = if denom > 1e-15 { basis[r] / denom } else { 0.0 };
            basis[r] = right[r + 1].mul_add(temp, saved);
            saved = left[j - r] * temp;
        }
        basis[j] = saved;
    }
    (span, basis)
}

fn eval_bspline_vec(pts: &[DVec3], span: usize, degree: usize, basis: [f64; 4]) -> DVec3 {
    let mut acc = DVec3::ZERO;
    for k in 0..=degree {
        acc += pts[span - degree + k] * basis[k];
    }
    acc
}

fn eval_bspline_scalar(vals: &[f64], span: usize, degree: usize, basis: [f64; 4]) -> f64 {
    let mut acc = 0.0;
    for k in 0..=degree {
        acc = basis[k].mul_add(vals[span - degree + k], acc);
    }
    acc
}

struct SampledSegment {
    pts: Vec<DVec3>,
    widths: Vec<f32>,
    thicknesses: Vec<f32>,
    twists: Vec<f32>,
    normals: Vec<DVec3>,
    /// Weighted source vertex samples `(vertex, weight)` per resampled station for generic point attribute carry.
    point_samples: Vec<Vec<(usize, f64)>>,
    /// Sample station coordinates in the same monotonic domain as `orig_edge_bounds`.
    region_coords: Vec<f64>,
    /// Original vertex coordinates delimiting `seg.edge_indices` for per-edge region lookup.
    orig_edge_bounds: Vec<f64>,
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn target_segment_count(total_len: f64, orig_len: usize, spec: &ResampleSpec) -> usize {
    if let Some(count) = spec.count {
        return count.max(2);
    }
    if let Some(step) = spec.step_m {
        if total_len <= MIN_SEG_LEN {
            return 2;
        }
        return ((total_len / step).round() as usize + 1).max(2);
    }
    orig_len.max(2)
}

/// Piecewise linear `ys` over increasing `xs`.
fn table(xs: &[f64], ys: &[f64], x: f64) -> f64 {
    let i = xs.partition_point(|&at| at < x).clamp(1, xs.len() - 1);
    let span = xs[i] - xs[i - 1];
    let t = if span > 0.0 {
        ((x - xs[i - 1]) / span).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (ys[i] - ys[i - 1]).mul_add(t, ys[i - 1])
}

/// The given arc lengths and, below the share `from` or its own of a segment that ends in a tip, enough others for a taper.
#[allow(clippy::cast_precision_loss)]
fn arcs_with_tip(graph: &CurveGraph, seg_verts: &[usize], given: &[f64], from: f64) -> Vec<f64> {
    let mut arcs = given.to_vec();
    let total = given[given.len() - 1];
    let tip = seg_verts[seg_verts.len() - 1];
    if graph.out_degree(tip) == 0 && total > MIN_SEG_LEN {
        let from = graph.given(TAPER_FROM, tip).unwrap_or(from);
        let span = (1.0 - from) * total / TIP_SPANS as f64;
        for k in 0..TIP_SPANS {
            let arc = span.mul_add(k as f64, from * total);
            if given.iter().all(|at| (at - arc).abs() > 0.5 * span) {
                arcs.push(arc);
            }
        }
        arcs.sort_by(f64::total_cmp);
    }
    arcs
}

fn resample_segment_linear(
    graph: &CurveGraph,
    seg_verts: &[usize],
    orig_pts: &[DVec3],
    orig_s: &[f64],
    spec: &ResampleSpec,
    is_child: bool,
) -> SampledSegment {
    let total_len = orig_s[orig_s.len() - 1];
    let pure_turn_mode =
        spec.count.is_none() && spec.step_m.is_none() && spec.max_turn_deg.is_some() && spec.keep_points.is_none();
    let base_arcs = if spec.keep_points.is_some() && is_child {
        orig_s.to_vec()
    } else if let Some(from) = spec.keep_points {
        arcs_with_tip(graph, seg_verts, orig_s, from)
    } else if pure_turn_mode {
        vec![0.0, total_len]
    } else {
        let requested_n = target_segment_count(total_len, seg_verts.len(), spec);
        adaptive_sample_arcs(orig_pts, orig_s, requested_n, spec.curvature_weight)
    };
    let sample_arcs = if let Some(max_deg) = spec.max_turn_deg {
        turn_adaptive_linear_arcs(orig_pts, orig_s, &base_arcs, max_deg.to_radians(), pure_turn_mode)
    } else {
        base_arcs
    };
    let target_n = sample_arcs.len();

    let mut pts = Vec::with_capacity(target_n);
    let mut widths = Vec::with_capacity(target_n);
    let mut thicknesses = Vec::with_capacity(target_n);
    let mut twists = Vec::with_capacity(target_n);
    let mut normals = Vec::with_capacity(target_n);
    let mut point_samples = Vec::with_capacity(target_n);
    let mut cursor = 0_usize;

    for (k, &arc) in sample_arcs.iter().enumerate() {
        if k == 0 {
            let v0 = seg_verts[0];
            pts.push(graph.positions[v0]);
            widths.push(graph.widths[v0]);
            thicknesses.push(graph.thicknesses[v0]);
            twists.push(graph.twists[v0]);
            normals.push(graph.normals[v0]);
            point_samples.push(vec![(v0, 1.0)]);
            continue;
        }
        if k + 1 == target_n {
            let vl = seg_verts[seg_verts.len() - 1];
            pts.push(graph.positions[vl]);
            widths.push(graph.widths[vl]);
            thicknesses.push(graph.thicknesses[vl]);
            twists.push(graph.twists[vl]);
            normals.push(graph.normals[vl]);
            point_samples.push(vec![(vl, 1.0)]);
            continue;
        }
        while cursor + 1 < orig_s.len() - 1 && orig_s[cursor + 1] < arc {
            cursor += 1;
        }
        let s0 = orig_s[cursor];
        let s1 = orig_s[cursor + 1];
        let alpha = if (s1 - s0) > MIN_SEG_LEN {
            ((arc - s0) / (s1 - s0)).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let va = seg_verts[cursor];
        let vb = seg_verts[cursor + 1];
        let a_f = to_f32(alpha);
        pts.push(orig_pts[cursor].lerp(orig_pts[cursor + 1], alpha));
        widths.push(f32::mul_add(graph.widths[vb] - graph.widths[va], a_f, graph.widths[va]).max(0.0));
        thicknesses.push(
            f32::mul_add(
                graph.thicknesses[vb] - graph.thicknesses[va],
                a_f,
                graph.thicknesses[va],
            )
            .max(0.0),
        );
        twists.push(f32::mul_add(graph.twists[vb] - graph.twists[va], a_f, graph.twists[va]));
        normals.push(
            graph.normals[va]
                .lerp(graph.normals[vb], alpha)
                .try_normalize()
                .unwrap_or(graph.normals[va]),
        );
        point_samples.push(vec![(va, 1.0 - alpha), (vb, alpha)]);
    }

    SampledSegment {
        pts,
        widths,
        thicknesses,
        twists,
        normals,
        point_samples,
        region_coords: sample_arcs,
        orig_edge_bounds: orig_s.to_vec(),
    }
}

#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn resample_segment_spline(
    graph: &CurveGraph,
    seg_verts: &[usize],
    orig_pts: &[DVec3],
    orig_s: &[f64],
    mode: InterpolationMode,
    spec: &ResampleSpec,
    is_child: bool,
) -> SampledSegment {
    let m = orig_pts.len();
    let total_chord = orig_s[m - 1];
    if m < 3 || total_chord <= MIN_SEG_LEN {
        return resample_segment_linear(graph, seg_verts, orig_pts, orig_s, spec, is_child);
    }

    let u_bar = centripetal_params(orig_pts);
    let degree = (m - 1).min(3);
    let bspline_knots = (mode == InterpolationMode::CubicBspline).then(|| clamped_bspline_knots(&u_bar, degree));

    let eval_pos = |u: f64| -> DVec3 {
        match mode {
            InterpolationMode::CatmullRom => {
                let (seg, w) = eval_catmull_rom_basis(&u_bar, u);
                sample_catmull_rom_vec(orig_pts, seg, w)
            }
            InterpolationMode::CubicBspline => {
                let knots = bspline_knots.as_deref().unwrap_or(&[]);
                let (span, basis) = bspline_basis(m, degree, knots, u);
                eval_bspline_vec(orig_pts, span, degree, basis)
            }
            InterpolationMode::Linear => orig_pts[0],
        }
    };

    // Build a dense polyline along the analytic spline so arc length and curvature adaptation reflect the smooth curve.
    let est_n = target_segment_count(total_chord, m, spec);
    let mut dense_n = MIN_SPLINE_DENSE_SAMPLES.max(8 * (m - 1)).max(4 * est_n);
    let mut dense_params: Vec<f64> = (0..dense_n).map(|i| (i as f64) / ((dense_n - 1) as f64)).collect();
    let mut dense_pts: Vec<DVec3> = dense_params.iter().map(|&u| eval_pos(u)).collect();
    if let Some(max_deg) = spec.max_turn_deg {
        let max_rad = max_deg.to_radians();
        let total_turn = *cumulative_turn_angles(&dense_pts).last().unwrap_or(&0.0);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let target_dense = ((6.0 * total_turn / max_rad).ceil() as usize).min(MAX_DENSE_SPLINE_SAMPLES);
        if target_dense > dense_n {
            dense_n = target_dense;
            dense_params = (0..dense_n).map(|i| (i as f64) / ((dense_n - 1) as f64)).collect();
            dense_pts = dense_params.iter().map(|&u| eval_pos(u)).collect();
        }
    }
    let dense_arcs = segment_arc_lengths(&dense_pts);
    let dense_total = dense_arcs[dense_n - 1];

    let base_arcs = if spec.count.is_none() && spec.step_m.is_none() && spec.max_turn_deg.is_some() {
        vec![0.0, dense_total]
    } else {
        let target_n = target_segment_count(dense_total, m, spec);
        adaptive_sample_arcs(&dense_pts, &dense_arcs, target_n, spec.curvature_weight)
    };
    let sample_arcs = if let Some(max_deg) = spec.max_turn_deg {
        turn_adaptive_arcs(&dense_pts, &dense_arcs, &base_arcs, max_deg.to_radians())
    } else {
        base_arcs
    };

    // Invert dense spline arc-length table back to spline parameter u in [0, 1].
    let u_at = |arc: f64| table(&dense_arcs, &dense_params, arc);
    let kept = |from: f64| {
        let given: Vec<f64> = u_bar.iter().map(|&u| table(&dense_params, &dense_arcs, u)).collect();
        let mut added = arcs_with_tip(graph, seg_verts, &given, from);
        added.retain(|arc| given.iter().all(|at| at.to_bits() != arc.to_bits()));
        let mut us: Vec<f64> = u_bar.iter().copied().chain(added.into_iter().map(u_at)).collect();
        us.sort_by(f64::total_cmp);
        us
    };
    let mut sample_us = spec
        .keep_points
        .map_or_else(|| sample_arcs.iter().map(|&arc| u_at(arc)).collect(), kept);
    if let Some(max_deg) = spec.max_turn_deg {
        let widest = seg_verts
            .iter()
            .map(|&v| f64::from(graph.widths[v]))
            .fold(0.0, f64::max);
        let min_span_m = if spec.keep_points.is_some() {
            MIN_SPAN_OF_WIDTH * widest
        } else {
            0.0
        };
        refine_spline_params_by_turn(&mut sample_us, eval_pos, max_deg.to_radians(), min_span_m);
    }
    let mut size_verts = seg_verts.to_vec();
    if spec.keep_points.is_some() && is_child {
        // The junction has the trunk's size, and the child takes over from it at its own first point.
        size_verts[0] = seg_verts[1];
        sample_us.retain(|&u| u == 0.0 || u >= u_bar[1]);
    }
    let final_n = sample_us.len();

    let orig_widths: Vec<f64> = size_verts.iter().map(|&v| f64::from(graph.widths[v])).collect();
    let orig_thick: Vec<f64> = size_verts.iter().map(|&v| f64::from(graph.thicknesses[v])).collect();
    let orig_twists: Vec<f64> = seg_verts.iter().map(|&v| f64::from(graph.twists[v])).collect();
    let orig_normals: Vec<DVec3> = seg_verts.iter().map(|&v| graph.normals[v]).collect();

    let mut pts = Vec::with_capacity(final_n);
    let mut widths = Vec::with_capacity(final_n);
    let mut thicknesses = Vec::with_capacity(final_n);
    let mut twists = Vec::with_capacity(final_n);
    let mut normals = Vec::with_capacity(final_n);
    let mut point_samples = Vec::with_capacity(final_n);

    for (k, &u) in sample_us.iter().enumerate() {
        if k == 0 {
            let v0 = seg_verts[0];
            pts.push(graph.positions[v0]);
            widths.push(graph.widths[v0]);
            thicknesses.push(graph.thicknesses[v0]);
            twists.push(graph.twists[v0]);
            normals.push(graph.normals[v0]);
            point_samples.push(vec![(v0, 1.0)]);
            continue;
        }
        if k + 1 == final_n {
            let vl = seg_verts[m - 1];
            pts.push(graph.positions[vl]);
            widths.push(graph.widths[vl]);
            thicknesses.push(graph.thicknesses[vl]);
            twists.push(graph.twists[vl]);
            normals.push(graph.normals[vl]);
            point_samples.push(vec![(vl, 1.0)]);
            continue;
        }

        match mode {
            InterpolationMode::CatmullRom => {
                let (seg, w) = eval_catmull_rom_basis(&u_bar, u);
                pts.push(sample_catmull_rom_vec(orig_pts, seg, w));
                widths.push(to_f32(sample_catmull_rom_scalar(&orig_widths, seg, w).max(0.0)));
                thicknesses.push(to_f32(sample_catmull_rom_scalar(&orig_thick, seg, w).max(0.0)));
                twists.push(to_f32(sample_catmull_rom_scalar(&orig_twists, seg, w)));
                let raw_n = sample_catmull_rom_vec(&orig_normals, seg, w);
                normals.push(raw_n.try_normalize().unwrap_or(orig_normals[seg]));
                // Linear interpolation along the active knot span keeps carried attrs overshoot-free.
                let dt = u_bar[seg + 1] - u_bar[seg];
                let alpha = if dt > 1e-12 {
                    ((u - u_bar[seg]) / dt).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                point_samples.push(vec![(seg_verts[seg], 1.0 - alpha), (seg_verts[seg + 1], alpha)]);
            }
            InterpolationMode::CubicBspline => {
                let knots = bspline_knots.as_deref().unwrap_or(&[]);
                let (span, basis) = bspline_basis(m, degree, knots, u);
                pts.push(eval_bspline_vec(orig_pts, span, degree, basis));
                widths.push(to_f32(eval_bspline_scalar(&orig_widths, span, degree, basis).max(0.0)));
                thicknesses.push(to_f32(eval_bspline_scalar(&orig_thick, span, degree, basis).max(0.0)));
                twists.push(to_f32(eval_bspline_scalar(&orig_twists, span, degree, basis)));
                let raw_n = eval_bspline_vec(&orig_normals, span, degree, basis);
                normals.push(raw_n.try_normalize().unwrap_or_else(|| orig_normals[span.min(m - 1)]));
                let mut ws_vec = Vec::with_capacity(degree + 1);
                for j in 0..=degree {
                    ws_vec.push((seg_verts[span - degree + j], basis[j]));
                }
                point_samples.push(ws_vec);
            }
            InterpolationMode::Linear => unreachable!(),
        }
    }

    // Catmull-Rom interpolates each control point at u_bar[k]; B-spline approximates the polyline,
    // so normalized arc-length correspondence keeps edge regions aligned with original segment lengths.
    let (region_coords, orig_edge_bounds) = match mode {
        InterpolationMode::CatmullRom => (sample_us, u_bar),
        InterpolationMode::CubicBspline => {
            let out_arcs = segment_arc_lengths(&pts);
            let out_total = out_arcs[out_arcs.len() - 1];
            let norm_arcs = if out_total > MIN_SEG_LEN {
                out_arcs.iter().map(|&a| (a / out_total).clamp(0.0, 1.0)).collect()
            } else {
                vec![0.0; out_arcs.len()]
            };
            let norm_orig = orig_s.iter().map(|&s| (s / total_chord).clamp(0.0, 1.0)).collect();
            (norm_arcs, norm_orig)
        }
        InterpolationMode::Linear => unreachable!(),
    };

    SampledSegment {
        pts,
        widths,
        thicknesses,
        twists,
        normals,
        point_samples,
        region_coords,
        orig_edge_bounds,
    }
}

/// Resamples a directed-tree edge-curve `Mesh` along arc length with optional spline interpolation,
/// curvature-adaptive density, and Wang 2008 double-reflection Bishop RMF normal transport.
#[allow(clippy::too_many_lines, clippy::similar_names)]
pub fn curve_resample(mesh: &Mesh, spec: &ResampleSpec) -> Result<(Mesh, ResampleReport), String> {
    if spec.step_m.is_some() && spec.count.is_some() {
        return Err("specify either step_m or count, not both".into());
    }
    if let Some(step) = spec.step_m
        && (!step.is_finite() || step <= 0.0)
    {
        return Err(format!("step_m must be finite and positive, got {step}"));
    }
    if let Some(count) = spec.count
        && count < 2
    {
        return Err(format!("count must be at least 2, got {count}"));
    }
    if !spec.curvature_weight.is_finite() || spec.curvature_weight < 0.0 {
        return Err(format!(
            "curvature_weight must be finite and nonnegative, got {}",
            spec.curvature_weight
        ));
    }
    if let Some(max_deg) = spec.max_turn_deg
        && (!max_deg.is_finite() || max_deg <= 0.0 || max_deg >= 180.0)
    {
        return Err(format!("max_turn_deg must be finite and in (0, 180), got {max_deg}"));
    }
    let mode = parse_interpolation(&spec.interpolation)?;

    let graph = CurveGraph::from_mesh(mesh)?;
    let segments = graph.segments();
    let branches = (0..graph.positions.len()).filter(|&u| graph.out_degree(u) >= 2).count();

    // Pre-allocate endpoint vertex indices so shared roots and branch junctions remain exact shared vertices.
    let mut old_to_new: BTreeMap<usize, usize> = BTreeMap::new();
    let mut out_pos: Vec<DVec3> = Vec::new();
    let mut out_width: Vec<f32> = Vec::new();
    let mut out_thick: Vec<f32> = Vec::new();
    let mut out_twist: Vec<f32> = Vec::new();
    let mut out_normal: Vec<DVec3> = Vec::new();
    let mut out_edges: Vec<[usize; 2]> = Vec::new();
    let mut out_regions: BTreeMap<String, Vec<bool>> =
        graph.edge_regions.keys().map(|k| (k.clone(), Vec::new())).collect();
    let mut point_carry = PointCarryBuilder::from_graph(&graph);
    let mut edge_carry = EdgeCarryBuilder::from_graph(&graph);
    let mut out_point_ids: Option<Vec<u64>> = graph.point_ids.as_ref().map(|_| Vec::new());
    let reserved: HashSet<_> = graph.point_ids.iter().flatten().copied().collect();
    let mut fresh_ids = (0..=u64::MAX).filter(|id| !reserved.contains(id));

    for seg in &segments {
        for &old_v in &[seg.vertices[0], seg.vertices[seg.vertices.len() - 1]] {
            old_to_new.entry(old_v).or_insert_with(|| {
                let idx = out_pos.len();
                out_pos.push(graph.positions[old_v]);
                out_width.push(graph.widths[old_v]);
                out_thick.push(graph.thicknesses[old_v]);
                out_twist.push(graph.twists[old_v]);
                out_normal.push(graph.normals[old_v]);
                point_carry.push_copy(&graph, old_v);
                if let (Some(dst_ids), Some(src_ids)) = (&mut out_point_ids, &graph.point_ids) {
                    dst_ids.push(src_ids[old_v]);
                }
                idx
            });
        }
    }

    let mut seg_end_frames: Vec<Option<RmfFrame>> = vec![None; segments.len()];
    let mut normal_written: Vec<bool> = vec![false; out_pos.len()];

    for (seg_idx, seg) in segments.iter().enumerate() {
        let orig_pts: Vec<DVec3> = seg.vertices.iter().map(|&v| graph.positions[v]).collect();
        let orig_s = segment_arc_lengths(&orig_pts);

        let sampled = match mode {
            InterpolationMode::Linear => resample_segment_linear(
                &graph,
                &seg.vertices,
                &orig_pts,
                &orig_s,
                spec,
                seg.parent_segment.is_some(),
            ),
            InterpolationMode::CatmullRom | InterpolationMode::CubicBspline => resample_segment_spline(
                &graph,
                &seg.vertices,
                &orig_pts,
                &orig_s,
                mode,
                spec,
                seg.parent_segment.is_some(),
            ),
        };
        let target_n = sampled.pts.len();

        let new_tangents = polyline_tangents(&sampled.pts);
        let init_rmf_n = if let Some(p_idx) = seg.parent_segment {
            seg_end_frames[p_idx].map(|pf| transport_normal_across_tangent(pf.tangent, pf.normal, new_tangents[0]))
        } else if graph.has_normals && sampled.normals[0].length_squared() > MIN_VEC_SQ {
            Some(sampled.normals[0])
        } else {
            None
        };
        let frames = compute_polyline_rmf(&sampled.pts, init_rmf_n);
        seg_end_frames[seg_idx] = frames.last().copied();

        let start_new = old_to_new[&seg.vertices[0]];
        let end_new = old_to_new[&seg.vertices[seg.vertices.len() - 1]];

        let mut seg_new_verts = Vec::with_capacity(target_n);
        seg_new_verts.push(start_new);
        for k in 1..(target_n - 1) {
            let idx = out_pos.len();
            out_pos.push(sampled.pts[k]);
            out_width.push(sampled.widths[k]);
            out_thick.push(sampled.thicknesses[k]);
            out_twist.push(sampled.twists[k]);
            let final_n = if spec.recompute_normals || !graph.has_normals {
                frames[k].normal
            } else {
                orthogonalize_normal(sampled.normals[k], frames[k].tangent).unwrap_or(frames[k].normal)
            };
            out_normal.push(final_n);
            point_carry.push_weighted(&graph, &sampled.point_samples[k]);
            if let Some(dst_ids) = &mut out_point_ids {
                dst_ids.push(fresh_ids.next().expect("mesh rows fit u32"));
            }
            normal_written.push(true);
            seg_new_verts.push(idx);
        }
        seg_new_verts.push(end_new);

        if !normal_written[start_new] {
            out_normal[start_new] = if spec.recompute_normals || !graph.has_normals {
                frames[0].normal
            } else {
                orthogonalize_normal(sampled.normals[0], frames[0].tangent).unwrap_or(frames[0].normal)
            };
            normal_written[start_new] = true;
        }
        if !normal_written[end_new] {
            let last_f = frames[frames.len() - 1];
            out_normal[end_new] = if spec.recompute_normals || !graph.has_normals {
                last_f.normal
            } else {
                let last_n = sampled.normals[sampled.normals.len() - 1];
                orthogonalize_normal(last_n, last_f.tangent).unwrap_or(last_f.normal)
            };
            normal_written[end_new] = true;
        }

        // Map each resampled edge's region membership from the original edge spanning its midpoint coordinate.
        let mut mid_cursor = 0_usize;
        for (edge_idx, pair) in seg_new_verts.windows(2).enumerate() {
            let mid_coord = f64::midpoint(sampled.region_coords[edge_idx], sampled.region_coords[edge_idx + 1]);
            while mid_cursor + 1 < seg.edge_indices.len() && sampled.orig_edge_bounds[mid_cursor + 1] < mid_coord {
                mid_cursor += 1;
            }
            let src_eid = seg.edge_indices[mid_cursor.min(seg.edge_indices.len() - 1)];
            out_edges.push([pair[0], pair[1]]);
            edge_carry.push_copy(&graph, src_eid);
            for (name, mask) in &graph.edge_regions {
                if let Some(vec) = out_regions.get_mut(name) {
                    vec.push(mask[src_eid]);
                }
            }
        }
    }

    let mut out_graph = CurveGraph::from_parts(
        out_pos,
        out_width,
        out_thick,
        out_twist,
        out_normal,
        true,
        out_edges,
        out_regions,
    )?;
    let (extra_point_attrs, morphs, joints, weights) = point_carry.finish();
    out_graph.point_ids = out_point_ids;
    out_graph.extra_point_attrs = extra_point_attrs;
    out_graph.extra_edge_attrs = edge_carry.finish();
    out_graph.morphs = morphs;
    out_graph.joints = joints;
    out_graph.weights = weights;
    out_graph.copy_metadata_from(&graph);
    let report = ResampleReport {
        segments: segments.len(),
        input_points: graph.positions.len(),
        output_points: out_graph.positions.len(),
        output_edges: out_graph.edges.len(),
        branches,
        interpolation: spec.interpolation.clone(),
    };
    Ok((out_graph.to_mesh()?, report))
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::*;
    use crate::curve::fair::curvature;

    #[test]
    fn an_unresolved_chord_does_not_reverse_the_normal_on_a_small_turn() {
        let tangent = DVec3::new(0., -1., 1e-7).normalize();
        let normal = double_reflection_step(DVec3::ZERO, DVec3::NEG_Y, DVec3::NEG_Z, DVec3::NEG_Y * 1e-11, tangent);
        assert!(normal.dot(DVec3::NEG_Z) > 0.99);
        assert!(normal.dot(tangent).abs() < 1e-12);
    }

    #[test]
    fn bishop_rmf_has_no_inflection_flip_on_vertical_s_curve() {
        let n = 65_u32;
        let pts: Vec<DVec3> = (0..n)
            .map(|i| {
                let t = f64::from(i) / f64::from(n - 1);
                let y = 1.0 - t;
                let x = 0.25 * (2.0 * PI * t).sin();
                DVec3::new(x, y, 0.0)
            })
            .collect();
        let frames = compute_polyline_rmf(&pts, Some(DVec3::Z));
        assert_eq!(frames.len(), n as usize);
        for f in &frames {
            assert!((f.normal.length() - 1.0).abs() < 1e-9);
            assert!(f.normal.dot(f.tangent).abs() < 1e-9);
            assert!(
                f.normal.z > 0.99,
                "normal should stay aligned with +Z on planar S-curve: {:?}",
                f.normal
            );
        }
        for pair in frames.windows(2) {
            assert!(pair[0].normal.dot(pair[1].normal) > 0.99);
        }
    }

    #[test]
    fn curvature_adaptive_resampling_concentrates_samples_at_bends() {
        // Straight upper shaft y in [0.5, 1.0], curved lower S-bend y in [0.0, 0.5].
        let mut pts = Vec::new();
        for i in 0..=10 {
            let t = f64::from(i) / 10.0;
            pts.push(DVec3::new(0.0, 0.5f64.mul_add(-t, 1.0), 0.0));
        }
        for i in 1..=20 {
            let t = f64::from(i) / 20.0;
            let y = 0.5f64.mul_add(-t, 0.5);
            let x = 0.12 * (2.0 * PI * t).sin();
            pts.push(DVec3::new(x, y, 0.0));
        }
        let n = pts.len();
        let edges: Vec<[usize; 2]> = (0..n - 1).map(|i| [i, i + 1]).collect();
        let graph = CurveGraph::from_parts(
            pts,
            vec![0.02; n],
            vec![0.005; n],
            vec![0.0; n],
            vec![DVec3::Z; n],
            true,
            edges,
            BTreeMap::new(),
        )
        .expect("graph");
        let mesh = graph.to_mesh().expect("mesh");
        let (out, _rep) = curve_resample(
            &mesh,
            &ResampleSpec {
                step_m: None,
                count: Some(33),
                curvature_weight: 2.0,
                max_turn_deg: None,
                interpolation: "linear".to_owned(),
                recompute_normals: true,
                keep_points: None,
            },
        )
        .expect("resample");
        let straight_count = out.positions.iter().filter(|p| p[1] > 0.55).count();
        let bend_count = out.positions.iter().filter(|p| p[1] < 0.45).count();
        assert!(
            bend_count > straight_count,
            "expected denser sampling in curved S-bend ({bend_count}) than straight shaft ({straight_count})"
        );
    }

    #[test]
    fn spline_interpolation_smooths_coarse_polyline_monotonically() {
        let pts = vec![
            DVec3::new(0.0, 1.0, 0.0),
            DVec3::new(0.15, 0.72, 0.05),
            DVec3::new(0.18, 0.42, 0.02),
            DVec3::new(0.05, 0.18, -0.04),
            DVec3::new(-0.04, 0.0, -0.02),
        ];
        let n = pts.len();
        let edges: Vec<[usize; 2]> = (0..n - 1).map(|i| [i, i + 1]).collect();
        let mesh = CurveGraph::from_parts(
            pts,
            vec![0.03; n],
            vec![0.006; n],
            vec![0.0; n],
            vec![DVec3::Z; n],
            true,
            edges,
            BTreeMap::new(),
        )
        .expect("graph")
        .to_mesh()
        .expect("mesh");

        let run = |mode: &str| {
            let (out, _) = curve_resample(
                &mesh,
                &ResampleSpec {
                    step_m: None,
                    count: Some(33),
                    curvature_weight: 0.5,
                    max_turn_deg: None,
                    interpolation: mode.to_owned(),
                    recompute_normals: true,
                    keep_points: None,
                },
            )
            .expect("resample");
            let curv = curvature(&CurveGraph::from_mesh(&out).expect("curve"));
            (out, curv)
        };

        let (lin, lin_curv) = run("linear");
        let (cr, cr_curv) = run("catmull_rom");
        let (bs, bs_curv) = run("cubic_bspline");

        // Endpoint vertices are pre-allocated at indices 0 (root) and 1 (tip).
        assert_eq!(cr.positions[0], mesh.positions[0]);
        assert_eq!(cr.positions[1], mesh.positions[n - 1]);
        assert_eq!(bs.positions[0], mesh.positions[0]);
        assert_eq!(bs.positions[1], mesh.positions[n - 1]);
        assert!(cr_curv.curvature_variation < lin_curv.curvature_variation);
        assert!(bs_curv.curvature_variation < cr_curv.curvature_variation);
        assert!(bs_curv.min_turn_cos > lin_curv.min_turn_cos);
        assert_eq!(lin.positions.len(), 33);
    }

    #[test]
    fn near_collinear_input_normal_falls_back_to_stable_orthogonal_frame() {
        let pts = vec![
            DVec3::new(0.0, 1.0, 0.0),
            DVec3::new(0.0, 0.5, 0.0),
            DVec3::new(0.0, 0.0, 0.0),
        ];
        // n . t = 0.99999998 (nearly collinear with tangent -Y).
        let near_collinear = DVec3::new(2e-4, -1.0, 0.0).normalize();
        let frames = compute_polyline_rmf(&pts, Some(near_collinear));
        for f in &frames {
            assert!((f.normal.length() - 1.0).abs() < 1e-12);
            assert!(f.normal.dot(f.tangent).abs() < 1e-12);
            assert!((f.binormal.length() - 1.0).abs() < 1e-12);
        }

        let mesh = CurveGraph::from_parts(
            pts,
            vec![0.02; 3],
            vec![0.005; 3],
            vec![0.0; 3],
            vec![near_collinear; 3],
            true,
            vec![[0, 1], [1, 2]],
            BTreeMap::new(),
        )
        .expect("graph")
        .to_mesh()
        .expect("mesh");
        let (resampled, _) = curve_resample(
            &mesh,
            &ResampleSpec {
                step_m: None,
                count: Some(5),
                curvature_weight: 0.0,
                max_turn_deg: None,
                interpolation: "linear".to_owned(),
                recompute_normals: false,
                keep_points: None,
            },
        )
        .expect("resample");
        let out_graph = CurveGraph::from_mesh(&resampled).expect("out graph");
        let seg = &out_graph.segments()[0];
        let seg_pts: Vec<DVec3> = seg.vertices.iter().map(|&v| out_graph.positions[v]).collect();
        let tangents = polyline_tangents(&seg_pts);
        for (&v, &t) in seg.vertices.iter().zip(&tangents) {
            let n = out_graph.normals[v];
            assert!((n.length() - 1.0).abs() < 1e-5, "non-unit normal {n:?}");
            assert!(n.dot(t).abs() < 1e-5, "rank-2 normal collapse: n.t={}", n.dot(t));
        }
    }

    #[test]
    fn max_turn_deg_bounds_tight_u_turn_while_keeping_straight_shaft_lean() {
        // 0.5m straight shaft followed by a tight 180-degree semicircular U-turn (radius 0.02m).
        let mut pts = vec![
            DVec3::new(0.0, 0.52, 0.0),
            DVec3::new(0.0, 0.27, 0.0),
            DVec3::new(0.0, 0.02, 0.0),
        ];
        let r = 0.02_f64;
        for k in 1..=6 {
            let ang = PI * f64::from(k) / 6.0;
            pts.push(DVec3::new(r * (1.0 - ang.cos()), r.mul_add(-ang.sin(), 0.02), 0.0));
        }
        let n = pts.len();
        let edges: Vec<[usize; 2]> = (0..(n - 1)).map(|i| [i, i + 1]).collect();
        let mesh = CurveGraph::from_parts(
            pts,
            vec![0.01; n],
            vec![0.003; n],
            vec![0.0; n],
            vec![DVec3::Z; n],
            true,
            edges,
            BTreeMap::new(),
        )
        .expect("graph")
        .to_mesh()
        .expect("mesh");

        for mode in ["catmull_rom", "cubic_bspline"] {
            let (out, _rep) = curve_resample(
                &mesh,
                &ResampleSpec {
                    step_m: None,
                    count: None,
                    curvature_weight: 0.0,
                    max_turn_deg: Some(12.0),
                    interpolation: mode.to_owned(),
                    recompute_normals: true,
                    keep_points: None,
                },
            )
            .expect("resample");
            let curv = curvature(&CurveGraph::from_mesh(&out).expect("curve"));
            let turn = curv.min_turn_cos.acos().to_degrees();
            assert!(
                turn <= 12.05,
                "{mode} exceeded max_turn_deg=12 with a turn of {turn} degrees"
            );
            let straight_pts = out.positions.iter().filter(|p| p[1] > 0.15).count();
            let hook_pts = out.positions.iter().filter(|p| p[1] < 0.05).count();
            assert!(
                straight_pts <= 6,
                "{mode} wasted points on straight shaft: {straight_pts}"
            );
            assert!(hook_pts >= 12, "{mode} undersampled 180-deg U-turn: {hook_pts}");
        }

        for bad in [0.0, -5.0, 180.0, 200.0, f64::NAN] {
            assert!(
                curve_resample(
                    &mesh,
                    &ResampleSpec {
                        step_m: None,
                        count: None,
                        curvature_weight: 0.0,
                        max_turn_deg: Some(bad),
                        interpolation: "catmull_rom".to_owned(),
                        recompute_normals: true,
                        keep_points: None,
                    },
                )
                .is_err(),
                "expected error for max_turn_deg={bad}"
            );
        }
    }

    fn polyline_mesh(pts: Vec<DVec3>) -> Mesh {
        let n = pts.len();
        let edges: Vec<[usize; 2]> = (0..(n - 1)).map(|i| [i, i + 1]).collect();
        CurveGraph::from_parts(
            pts,
            vec![0.01; n],
            vec![0.003; n],
            vec![0.0; n],
            vec![DVec3::Z; n],
            true,
            edges,
            BTreeMap::new(),
        )
        .expect("graph")
        .to_mesh()
        .expect("mesh")
    }

    #[test]
    fn max_turn_deg_handles_large_dense_n_and_linear_corners() {
        // P0 #1: large input (m >= 514) and large requested count (>= 1025) with max_turn_deg must not panic.
        let dense_arc: Vec<DVec3> = (0..600)
            .map(|i| {
                let ang = PI * f64::from(i) / 599.0;
                DVec3::new(0.2 * ang.cos(), 0.2 * ang.sin(), 0.0)
            })
            .collect();
        let dense_mesh = polyline_mesh(dense_arc);
        let (out_dense, _) = curve_resample(
            &dense_mesh,
            &ResampleSpec {
                step_m: None,
                count: Some(1200),
                curvature_weight: 0.0,
                max_turn_deg: Some(15.0),
                interpolation: "catmull_rom".to_owned(),
                recompute_normals: true,
                keep_points: None,
            },
        )
        .expect("large dense_n resample must not panic");
        assert!(out_dense.positions.len() >= 1200);

        // P1 #2: linear mode preserves a 3-point 90-degree corner without slicing or dumping samples on straight edges.
        let corner_mesh = polyline_mesh(vec![
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(1.0, 0.0, 0.0),
            DVec3::new(1.0, 1.0, 0.0),
        ]);
        let (out_lin_pure, _) = curve_resample(
            &corner_mesh,
            &ResampleSpec {
                step_m: None,
                count: None,
                curvature_weight: 0.0,
                max_turn_deg: Some(30.0),
                interpolation: "linear".to_owned(),
                recompute_normals: true,
                keep_points: None,
            },
        )
        .expect("linear pure corner");
        assert_eq!(out_lin_pure.positions.len(), 3);
        let lin_g = CurveGraph::from_mesh(&out_lin_pure).expect("lin graph");
        let lin_chain = &lin_g.segments()[0].vertices;
        assert_eq!(lin_chain.len(), 3);
        assert!((lin_g.positions[lin_chain[1]] - DVec3::X).length() < 1e-5);

        let (out_lin_cnt, _) = curve_resample(
            &corner_mesh,
            &ResampleSpec {
                step_m: None,
                count: Some(4),
                curvature_weight: 0.0,
                max_turn_deg: Some(30.0),
                interpolation: "linear".to_owned(),
                recompute_normals: true,
                keep_points: None,
            },
        )
        .expect("linear count+turn corner");
        assert!(
            out_lin_cnt
                .positions
                .iter()
                .any(|p| (DVec3::from_array(p.map(f64::from)) - DVec3::X).length() < 1e-5),
            "linear count+max_turn_deg sliced off the 90-degree corner"
        );
    }

    #[test]
    fn max_turn_deg_preserves_gentle_arcs_foldbacks_and_tiny_budget_cap() {
        // P1 #3: 10-point 30-degree arc with max_turn_deg=40 must never collapse to a 2-point chord.
        let gentle_pts: Vec<DVec3> = (0..10)
            .map(|i| {
                let ang = (PI / 6.0) * f64::from(i) / 9.0;
                DVec3::new(ang.sin(), ang.cos(), 0.0)
            })
            .collect();
        let gentle_mesh = polyline_mesh(gentle_pts);
        for mode in ["linear", "catmull_rom", "cubic_bspline"] {
            let (out_arc, _) = curve_resample(
                &gentle_mesh,
                &ResampleSpec {
                    step_m: None,
                    count: None,
                    curvature_weight: 0.0,
                    max_turn_deg: Some(40.0),
                    interpolation: mode.to_owned(),
                    recompute_normals: true,
                    keep_points: None,
                },
            )
            .expect("gentle arc");
            assert!(
                out_arc.positions.len() >= 4,
                "{mode} collapsed 30-deg arc to {} pts",
                out_arc.positions.len()
            );
        }

        // P1 #4: duplicate bend points and symmetric even-sampled 180-deg foldbacks report full turning angle.
        let dup_corner = vec![
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(1.0, 0.0, 0.0),
            DVec3::new(1.0, 0.0, 0.0),
            DVec3::new(1.0, 1.0, 0.0),
        ];
        let cum_dup = cumulative_turn_angles(&dup_corner);
        assert!((cum_dup[cum_dup.len() - 1] - std::f64::consts::FRAC_PI_2).abs() < 1e-9);

        let sym_hairpin = vec![
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(0.0, 1.0, 0.0),
            DVec3::new(0.0, 1.0, 0.0),
            DVec3::new(0.0, 0.0, 0.0),
        ];
        let cum_sym = cumulative_turn_angles(&sym_hairpin);
        assert!((cum_sym[cum_sym.len() - 1] - PI).abs() < 1e-9);

        // P2 #7: tiny max_turn_deg stays bounded by MAX_ADAPTIVE_SEGMENT_POINTS without OOM.
        let (out_tiny, _) = curve_resample(
            &gentle_mesh,
            &ResampleSpec {
                step_m: None,
                count: None,
                curvature_weight: 0.0,
                max_turn_deg: Some(1e-4),
                interpolation: "catmull_rom".to_owned(),
                recompute_normals: true,
                keep_points: None,
            },
        )
        .expect("tiny max_turn_deg");
        assert!(out_tiny.positions.len() <= MAX_ADAPTIVE_SEGMENT_POINTS);
    }
}

/// An authored station for a swept cross-section.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Section {
    center: [f64; 3],
    tangent: [f64; 3],
    spans: [f64; 2],
    side: Option<[f64; 3]>,
    #[serde(default)]
    bow: f64,
    #[serde(default)]
    offset: f64,
}

/// An inherited station, expressed as center, incoming tangent, and transverse chord.
pub type SectionSeed = [[f64; 3]; 3];

/// Sample ordered cross-sections in transported frames. Errors identify the authored station.
#[allow(clippy::cast_precision_loss)]
pub fn sample_sections(
    sections: &[Section],
    columns: usize,
    inherited: Option<SectionSeed>,
) -> Result<Vec<Vec<[f64; 3]>>, String> {
    let mut previous = inherited.map(|seed| seed.map(DVec3::from_array));
    sections
        .iter()
        .enumerate()
        .map(|(i, section)| {
            let error = |why: &str| format!("section {i}: {why}");
            let center = DVec3::from_array(section.center);
            let tangent = DVec3::from_array(section.tangent)
                .try_normalize()
                .ok_or_else(|| error("tangent must be finite and nonzero"))?;
            let side = if let Some(side) = section.side {
                orthogonalize_normal(DVec3::from_array(side), tangent)
                    .ok_or_else(|| error("side must be finite and transverse to tangent"))?
            } else if let Some([old_center, old_tangent, old_side]) = previous {
                let old_tangent = old_tangent
                    .try_normalize()
                    .ok_or_else(|| error("inherited tangent must be finite and nonzero"))?;
                let old_side = orthogonalize_normal(old_side, old_tangent)
                    .ok_or_else(|| error("inherited chord must be transverse to the incoming tangent"))?;
                double_reflection_step(old_center, old_tangent, old_side, center, tangent)
            } else {
                return Err(error("the first section needs a side seed"));
            };
            if !center.is_finite()
                || !section.bow.is_finite()
                || !section.offset.is_finite()
                || section.spans.iter().any(|span| !span.is_finite() || *span <= 0.)
            {
                return Err(error(
                    "center, bow and offset must be finite and spans must be finite and positive",
                ));
            }
            previous = Some([center, tangent, side]);
            let normal = side.cross(tangent);
            Ok((0..columns)
                .map(|c| {
                    let t = (c as f64 / (columns - 1) as f64).mul_add(2., -1.);
                    let span = section.spans[usize::from(t > 0.)];
                    let depth = section.bow.mul_add(t.mul_add(-t, 1.), section.offset);
                    (center + (t * span) * side + depth * normal).to_array()
                })
                .collect())
        })
        .collect()
}
