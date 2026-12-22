//! Wang et al. 2008 O(h^4) double-reflection Bishop RMF and curvature-adaptive curve resampling.

use std::collections::BTreeMap;

use glam::DVec3;
use kata_model::Mesh;
use serde::{Deserialize, Serialize};

use super::{CurveGraph, stable_orthogonal, to_f32};

const MIN_VEC_SQ: f64 = 1e-20;
const MIN_SEG_LEN: f64 = 1e-9;
const MAX_NORM_CURVATURE: f64 = 50.0;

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
    let (r_l, t_l) = if c1 > MIN_VEC_SQ {
        let rl = r0 - (2.0 / c1) * v1.dot(r0) * v1;
        let tl = t0 - (2.0 / c1) * v1.dot(t0) * v1;
        (rl, tl)
    } else {
        (r0, t0)
    };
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
        .and_then(|n0| (n0 - t0 * n0.dot(t0)).try_normalize())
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

/// Transports root normals from `orig_frames` to the current tangents and propagates Wang 2008 RMF across `graph`.
pub fn transport_graph_normals(graph: &mut CurveGraph, orig_frames: &[RmfFrame]) {
    for &root in &graph.roots {
        if let Some(&child) = graph.out_edges[root].first() {
            let new_t0 = (graph.positions[child] - graph.positions[root])
                .try_normalize()
                .unwrap_or(orig_frames[root].tangent);
            let old_n0 = if graph.has_normals && graph.normals[root].length_squared() > 1e-12 {
                graph.normals[root]
            } else {
                orig_frames[root].normal
            };
            graph.normals[root] = transport_normal_across_tangent(orig_frames[root].tangent, old_n0, new_t0);
        }
    }
    graph.has_normals = true;
    let new_frames = compute_vertex_rmf(graph);
    for (i, frame) in new_frames.iter().enumerate() {
        graph.normals[i] = frame.normal;
    }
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
    #[serde(default = "default_true")]
    pub smooth_positions: bool,
    #[serde(default = "default_true")]
    pub recompute_normals: bool,
}

const fn default_true() -> bool {
    true
}

/// Report returned by [`curve_resample`].
#[derive(Clone, Debug, Serialize)]
pub struct ResampleReport {
    pub segments: usize,
    pub input_points: usize,
    pub output_points: usize,
    pub output_edges: usize,
    pub branches: usize,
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
    let mut raw = vec![0.0_f64; n];
    for i in 1..(n - 1) {
        let d0 = points[i] - points[i - 1];
        let d1 = points[i + 1] - points[i];
        let l0 = d0.length();
        let l1 = d1.length();
        if l0 > MIN_SEG_LEN && l1 > MIN_SEG_LEN {
            let t0 = d0 / l0;
            let t1 = d1 / l1;
            let cos_a = t0.dot(t1).clamp(-1.0, 1.0);
            let angle = cos_a.acos();
            let ds = f64::midpoint(l0, l1);
            raw[i] = ((angle / ds) * total).min(MAX_NORM_CURVATURE);
        }
    }
    raw[0] = raw[1];
    raw[n - 1] = raw[n - 2];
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

fn eval_catmull_rom(points: &[DVec3], s: &[f64], seg: usize, alpha: f64) -> DVec3 {
    let n = points.len();
    let p1 = points[seg];
    let p2 = points[seg + 1];
    if n < 3 {
        return p1.lerp(p2, alpha);
    }
    let ds = (s[seg + 1] - s[seg]).max(MIN_SEG_LEN);
    let m1 = if seg == 0 {
        (p2 - p1) / ds
    } else {
        let span = (s[seg + 1] - s[seg - 1]).max(MIN_SEG_LEN);
        (p2 - points[seg - 1]) / span
    };
    let m2 = if seg + 2 >= n {
        (p2 - p1) / ds
    } else {
        let span = (s[seg + 2] - s[seg]).max(MIN_SEG_LEN);
        (points[seg + 2] - p1) / span
    };
    let t = alpha;
    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = 3.0f64.mul_add(-t2, 2.0 * t3) + 1.0;
    let h10 = 2.0f64.mul_add(-t2, t3) + t;
    let h01 = 3.0f64.mul_add(t2, -2.0 * t3);
    let h11 = t3 - t2;
    p1 * h00 + m1 * (h10 * ds) + p2 * h01 + m2 * (h11 * ds)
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

/// Resamples a directed-tree edge-curve `Mesh` along arc length with optional curvature-adaptive density
/// and Wang 2008 double-reflection Bishop RMF normal transport.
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

    let graph = CurveGraph::from_mesh(mesh)?;
    let segments = graph.segments();
    let branches = graph.out_edges.iter().filter(|c| c.len() >= 2).count();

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

    for seg in &segments {
        for &old_v in &[seg.vertices[0], seg.vertices[seg.vertices.len() - 1]] {
            old_to_new.entry(old_v).or_insert_with(|| {
                let idx = out_pos.len();
                out_pos.push(graph.positions[old_v]);
                out_width.push(graph.widths[old_v]);
                out_thick.push(graph.thicknesses[old_v]);
                out_twist.push(graph.twists[old_v]);
                out_normal.push(graph.normals[old_v]);
                idx
            });
        }
    }

    let mut seg_end_frames: Vec<Option<RmfFrame>> = vec![None; segments.len()];
    let mut normal_written: Vec<bool> = vec![false; out_pos.len()];

    for (seg_idx, seg) in segments.iter().enumerate() {
        let orig_pts: Vec<DVec3> = seg.vertices.iter().map(|&v| graph.positions[v]).collect();
        let orig_s = segment_arc_lengths(&orig_pts);
        let total_len = orig_s[orig_s.len() - 1];
        let requested_n = target_segment_count(total_len, seg.vertices.len(), spec);
        let sample_arcs = adaptive_sample_arcs(&orig_pts, &orig_s, requested_n, spec.curvature_weight);
        let target_n = sample_arcs.len();

        let mut new_pts = Vec::with_capacity(target_n);
        let mut new_w = Vec::with_capacity(target_n);
        let mut new_th = Vec::with_capacity(target_n);
        let mut new_tw = Vec::with_capacity(target_n);
        let mut new_n = Vec::with_capacity(target_n);
        let mut orig_cursor = 0_usize;

        for (k, &arc) in sample_arcs.iter().enumerate() {
            if k == 0 {
                let v0 = seg.vertices[0];
                new_pts.push(graph.positions[v0]);
                new_w.push(graph.widths[v0]);
                new_th.push(graph.thicknesses[v0]);
                new_tw.push(graph.twists[v0]);
                new_n.push(graph.normals[v0]);
                continue;
            }
            if k + 1 == target_n {
                let vl = seg.vertices[seg.vertices.len() - 1];
                new_pts.push(graph.positions[vl]);
                new_w.push(graph.widths[vl]);
                new_th.push(graph.thicknesses[vl]);
                new_tw.push(graph.twists[vl]);
                new_n.push(graph.normals[vl]);
                continue;
            }
            while orig_cursor + 1 < orig_s.len() - 1 && orig_s[orig_cursor + 1] < arc {
                orig_cursor += 1;
            }
            let s0 = orig_s[orig_cursor];
            let s1 = orig_s[orig_cursor + 1];
            let alpha = if (s1 - s0) > MIN_SEG_LEN {
                ((arc - s0) / (s1 - s0)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let pos = if spec.smooth_positions {
                eval_catmull_rom(&orig_pts, &orig_s, orig_cursor, alpha)
            } else {
                orig_pts[orig_cursor].lerp(orig_pts[orig_cursor + 1], alpha)
            };
            let va = seg.vertices[orig_cursor];
            let vb = seg.vertices[orig_cursor + 1];
            let a_f = to_f32(alpha);
            new_pts.push(pos);
            new_w.push(f32::mul_add(graph.widths[vb] - graph.widths[va], a_f, graph.widths[va]));
            new_th.push(f32::mul_add(
                graph.thicknesses[vb] - graph.thicknesses[va],
                a_f,
                graph.thicknesses[va],
            ));
            new_tw.push(f32::mul_add(graph.twists[vb] - graph.twists[va], a_f, graph.twists[va]));
            let interp_n = graph.normals[va]
                .lerp(graph.normals[vb], alpha)
                .try_normalize()
                .unwrap_or(graph.normals[va]);
            new_n.push(interp_n);
        }

        let new_tangents = polyline_tangents(&new_pts);
        let init_rmf_n = if let Some(p_idx) = seg.parent_segment {
            seg_end_frames[p_idx].map(|pf| transport_normal_across_tangent(pf.tangent, pf.normal, new_tangents[0]))
        } else if graph.has_normals && new_n[0].length_squared() > MIN_VEC_SQ {
            Some(new_n[0])
        } else {
            None
        };
        let frames = compute_polyline_rmf(&new_pts, init_rmf_n);
        seg_end_frames[seg_idx] = frames.last().copied();

        let start_new = old_to_new[&seg.vertices[0]];
        let end_new = old_to_new[&seg.vertices[seg.vertices.len() - 1]];

        let mut seg_new_verts = Vec::with_capacity(target_n);
        seg_new_verts.push(start_new);
        for k in 1..(target_n - 1) {
            let idx = out_pos.len();
            out_pos.push(new_pts[k]);
            out_width.push(new_w[k]);
            out_thick.push(new_th[k]);
            out_twist.push(new_tw[k]);
            let final_n = if spec.recompute_normals || !graph.has_normals {
                frames[k].normal
            } else {
                let proj = new_n[k] - frames[k].tangent * new_n[k].dot(frames[k].tangent);
                proj.try_normalize().unwrap_or(frames[k].normal)
            };
            out_normal.push(final_n);
            normal_written.push(true);
            seg_new_verts.push(idx);
        }
        seg_new_verts.push(end_new);

        if !normal_written[start_new] {
            out_normal[start_new] = if spec.recompute_normals || !graph.has_normals {
                frames[0].normal
            } else {
                let proj = new_n[0] - frames[0].tangent * new_n[0].dot(frames[0].tangent);
                proj.try_normalize().unwrap_or(frames[0].normal)
            };
            normal_written[start_new] = true;
        }
        if !normal_written[end_new] {
            let last_f = frames[frames.len() - 1];
            out_normal[end_new] = if spec.recompute_normals || !graph.has_normals {
                last_f.normal
            } else {
                let last_n = new_n[new_n.len() - 1];
                let proj = last_n - last_f.tangent * last_n.dot(last_f.tangent);
                proj.try_normalize().unwrap_or(last_f.normal)
            };
            normal_written[end_new] = true;
        }

        // Map each resampled edge's region membership from the original edge spanning its midpoint arc.
        let mut mid_cursor = 0_usize;
        for (edge_idx, pair) in seg_new_verts.windows(2).enumerate() {
            let mid_arc = f64::midpoint(sample_arcs[edge_idx], sample_arcs[edge_idx + 1]);
            while mid_cursor + 1 < seg.edge_indices.len() && orig_s[mid_cursor + 1] < mid_arc {
                mid_cursor += 1;
            }
            let src_eid = seg.edge_indices[mid_cursor.min(seg.edge_indices.len() - 1)];
            out_edges.push([pair[0], pair[1]]);
            for (name, mask) in &graph.edge_regions {
                if let Some(vec) = out_regions.get_mut(name) {
                    vec.push(mask[src_eid]);
                }
            }
        }
    }

    let out_graph = CurveGraph::from_parts(
        out_pos,
        out_width,
        out_thick,
        out_twist,
        out_normal,
        true,
        out_edges,
        out_regions,
    )?;
    let report = ResampleReport {
        segments: segments.len(),
        input_points: graph.positions.len(),
        output_points: out_graph.positions.len(),
        output_edges: out_graph.edges.len(),
        branches,
    };
    Ok((out_graph.to_mesh()?, report))
}

#[cfg(test)]
mod tests {
    use std::f64::consts::PI;

    use super::*;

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
                smooth_positions: true,
                recompute_normals: true,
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
}
