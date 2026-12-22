//! Pure curve-to-curve secondary sub-strand generator in local RMF frame with curl-noise jitter.

use std::collections::BTreeMap;

use glam::DVec3;
use kata_model::Mesh;
use serde::{Deserialize, Serialize};

use crate::noise::CurlNoise3D;

use super::rmf::{compute_polyline_rmf, compute_vertex_rmf, resolve_graph_frames};
use super::{CurveGraph, EdgeCarryBuilder, PointCarryBuilder, SplitMix64, rotated_section_axes, smoothstep, to_f32};

const MIN_LEN: f64 = 1e-9;

const fn default_count() -> usize {
    2
}
const fn default_width_scale() -> f64 {
    0.35
}
const fn default_thickness_scale() -> f64 {
    0.5
}
const fn default_normal_offset() -> f64 {
    0.003
}
const fn default_jitter_amp() -> f64 {
    0.008
}
const fn default_jitter_freq() -> f32 {
    6.0
}
const fn default_start_range() -> [f64; 2] {
    [0.0, 0.2]
}
const fn default_end_range() -> [f64; 2] {
    [0.75, 1.0]
}
const fn default_root_taper() -> f64 {
    0.6
}
const fn default_tip_taper() -> f64 {
    0.1
}

/// Parameters for [`curve_sub_strands`].
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct SubStrandsSpec {
    #[serde(default = "default_count")]
    pub count: usize,
    #[serde(default = "default_width_scale")]
    pub width_scale: f64,
    #[serde(default = "default_thickness_scale")]
    pub thickness_scale: f64,
    #[serde(default)]
    pub lateral_offset_m: Option<f64>,
    #[serde(default = "default_normal_offset")]
    pub normal_offset_m: f64,
    #[serde(default = "default_jitter_amp")]
    pub jitter_amplitude_m: f64,
    #[serde(default = "default_jitter_freq")]
    pub jitter_frequency: f32,
    #[serde(default = "default_start_range")]
    pub start_u_range: [f64; 2],
    #[serde(default = "default_end_range")]
    pub end_u_range: [f64; 2],
    #[serde(default = "default_root_taper")]
    pub root_taper: f64,
    #[serde(default = "default_tip_taper")]
    pub tip_taper: f64,
    #[serde(default)]
    pub seed: i32,
    #[serde(default)]
    pub include_parents: bool,
}

/// Report returned by [`curve_sub_strands`].
#[derive(Clone, Debug, Serialize)]
pub struct SubStrandsReport {
    pub parent_segments: usize,
    pub generated_strands: usize,
    pub output_points: usize,
    pub output_edges: usize,
}

/// Pure curve-to-curve generator producing secondary sub-strands offset in local RMF frame with curl-noise jitter.
#[allow(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::similar_names,
    clippy::many_single_char_names
)]
pub fn curve_sub_strands(mesh: &Mesh, spec: &SubStrandsSpec) -> Result<(Mesh, SubStrandsReport), String> {
    if spec.count == 0 {
        return Err("count must be at least 1".into());
    }
    if !(spec.width_scale.is_finite()
        && spec.width_scale > 0.0
        && spec.thickness_scale.is_finite()
        && spec.thickness_scale >= 0.0
        && spec.normal_offset_m.is_finite()
        && spec.jitter_amplitude_m.is_finite()
        && spec.jitter_amplitude_m >= 0.0
        && spec.root_taper.is_finite()
        && spec.root_taper > 0.0
        && spec.tip_taper.is_finite()
        && spec.tip_taper >= 0.0)
    {
        return Err("sub-strand scale/offset/taper parameters must be finite and valid".into());
    }
    if let Some(lat) = spec.lateral_offset_m
        && (!lat.is_finite() || lat < 0.0)
    {
        return Err("lateral_offset_m must be finite and nonnegative".into());
    }
    let [su_lo, su_hi] = spec.start_u_range;
    let [eu_lo, eu_hi] = spec.end_u_range;
    if !(su_lo.is_finite()
        && su_hi.is_finite()
        && eu_lo.is_finite()
        && eu_hi.is_finite()
        && 0.0 <= su_lo
        && su_lo <= su_hi
        && eu_lo <= eu_hi
        && eu_hi <= 1.0
        && su_hi <= eu_lo + 1e-6
        && su_hi < eu_hi - 1e-4
        && su_hi < 1.0 - 1e-4)
    {
        return Err(
            "start_u_range and end_u_range must lie in [0, 1] with positive span (start_u_range[1] < end_u_range[1] and < 1.0)"
                .into(),
        );
    }

    let curl = if spec.jitter_amplitude_m > 0.0 {
        Some(CurlNoise3D::new(
            spec.seed.wrapping_add(1013),
            spec.jitter_frequency,
            2,
            2.0,
            0.5,
            "perlin",
        )?)
    } else {
        None
    };

    let graph = CurveGraph::from_mesh(mesh)?;
    let segments = graph.segments();
    let seg_frames = resolve_graph_frames(&graph);
    let mut rng = SplitMix64::new(i64::from(spec.seed).cast_unsigned());

    let mut out_pos = Vec::new();
    let mut out_w = Vec::new();
    let mut out_th = Vec::new();
    let mut out_tw = Vec::new();
    let mut out_n = Vec::new();
    let mut out_edges = Vec::new();
    let mut out_regions: BTreeMap<String, Vec<bool>> =
        graph.edge_regions.keys().map(|k| (k.clone(), Vec::new())).collect();
    let mut point_carry = PointCarryBuilder::from_graph(&graph);
    let mut edge_carry = EdgeCarryBuilder::from_graph(&graph);

    if spec.include_parents {
        let parent_frames = compute_vertex_rmf(&graph);
        out_pos.extend_from_slice(&graph.positions);
        out_w.extend_from_slice(&graph.widths);
        out_th.extend_from_slice(&graph.thicknesses);
        out_tw.extend_from_slice(&graph.twists);
        for (i, nrm) in graph.normals.iter().enumerate() {
            let unit = nrm.try_normalize().unwrap_or(parent_frames[i].normal);
            out_n.push(unit);
            point_carry.push_copy(&graph, i);
        }
        out_edges.extend_from_slice(&graph.edges);
        for ei in 0..graph.edges.len() {
            edge_carry.push_copy(&graph, ei);
        }
        for (name, mask) in &graph.edge_regions {
            if let Some(dst) = out_regions.get_mut(name) {
                dst.extend_from_slice(mask);
            }
        }
    }

    let mut generated = 0_usize;

    for (seg, frames) in segments.iter().zip(&seg_frames) {
        let m = seg.vertices.len();
        if m < 2 {
            continue;
        }
        let seg_pts: Vec<DVec3> = seg.vertices.iter().map(|&v| graph.positions[v]).collect();
        let mut s = Vec::with_capacity(m);
        s.push(0.0_f64);
        for pair in seg_pts.windows(2) {
            s.push(s[s.len() - 1] + pair[0].distance(pair[1]));
        }
        let total = s[m - 1];
        if total <= MIN_LEN {
            continue;
        }
        let active_regions: Vec<(String, bool)> = graph
            .edge_regions
            .iter()
            .map(|(name, mask)| (name.clone(), seg.edge_indices.iter().any(|&ei| mask[ei])))
            .collect();

        let sub_samples = m.max(6);
        for c in 0..spec.count {
            let start_u = rng.range(su_lo, su_hi);
            let end_u = rng.range(eu_lo, eu_hi).max(start_u + 0.05).min(1.0);
            // Alternate left/right balance with deterministic jitter.
            let side_base = if c % 2 == 0 { -1.0 } else { 1.0 };
            let lat_frac = side_base * rng.range(0.45, 1.15);
            let nrm_scale = rng.range(0.6, 1.4);
            let curl_shift = DVec3::new(rng.range(-5.0, 5.0), rng.range(-5.0, 5.0), rng.range(-5.0, 5.0));

            let mut sub_pts = Vec::with_capacity(sub_samples);
            let mut sub_w = Vec::with_capacity(sub_samples);
            let mut sub_th = Vec::with_capacity(sub_samples);
            let mut sub_tw = Vec::with_capacity(sub_samples);
            let mut ref_n = Vec::with_capacity(sub_samples);
            let mut sub_src_interp = Vec::with_capacity(sub_samples);
            let mut sub_src_edges = Vec::with_capacity(sub_samples);

            let mut cur = 0_usize;
            for k in 0..sub_samples {
                let t = k as f64 / (sub_samples - 1) as f64;
                let parent_u = (end_u - start_u).mul_add(t, start_u);
                let arc = parent_u * total;
                while cur + 1 < m - 1 && s[cur + 1] < arc {
                    cur += 1;
                }
                let ds = s[cur + 1] - s[cur];
                let alpha = if ds > MIN_LEN {
                    ((arc - s[cur]) / ds).clamp(0.0, 1.0)
                } else {
                    0.0
                };
                let va = seg.vertices[cur];
                let vb = seg.vertices[cur + 1];
                let p_base = seg_pts[cur].lerp(seg_pts[cur + 1], alpha);
                let f_t = frames[cur]
                    .tangent
                    .lerp(frames[cur + 1].tangent, alpha)
                    .try_normalize()
                    .unwrap_or(frames[cur].tangent);
                let f_n_raw = frames[cur]
                    .normal
                    .lerp(frames[cur + 1].normal, alpha)
                    .try_normalize()
                    .unwrap_or(frames[cur].normal);

                let a_f = to_f32(alpha);
                let parent_w = f64::from(f32::mul_add(graph.widths[vb] - graph.widths[va], a_f, graph.widths[va]));
                let parent_th = f64::from(f32::mul_add(
                    graph.thicknesses[vb] - graph.thicknesses[va],
                    a_f,
                    graph.thicknesses[va],
                ));
                let parent_tw = f32::mul_add(graph.twists[vb] - graph.twists[va], a_f, graph.twists[va]);
                let (f_n, f_s) = rotated_section_axes(f_t, f_n_raw, f64::from(parent_tw));

                let lat_mag = spec.lateral_offset_m.unwrap_or(0.5 * parent_w);
                // Smooth lift off parent from root t=0 to full offset.
                let detach = smoothstep(0.0, 0.2, t);
                let mut pos = p_base
                    + f_s * (lat_mag * lat_frac * 0.75f64.mul_add(detach, 0.25))
                    + f_n * (spec.normal_offset_m * nrm_scale * detach);

                if let Some(field) = &curl {
                    let jitter_env = t * t;
                    let q = p_base + curl_shift;
                    let v = DVec3::from(field.sample(q.to_array()));
                    pos += v * (spec.jitter_amplitude_m * jitter_env);
                }

                // Smooth root-to-tip width/thickness taper.
                let w_env = if t < 0.2 {
                    (1.0 - spec.root_taper).mul_add(smoothstep(0.0, 0.2, t), spec.root_taper)
                } else {
                    (spec.tip_taper - 1.0).mul_add(smoothstep(0.2, 1.0, t), 1.0)
                };
                sub_pts.push(pos);
                sub_w.push(to_f32((parent_w * spec.width_scale * w_env).max(1e-4)));
                sub_th.push(to_f32((parent_th * spec.thickness_scale * w_env).max(1e-4)));
                sub_tw.push(parent_tw);
                // Keep untwisted parent curve_normal alongside copied curve_twist so twist is not doubled.
                ref_n.push(f_n_raw);
                sub_src_interp.push((va, vb, alpha));
                sub_src_edges.push(seg.edge_indices[cur.min(seg.edge_indices.len() - 1)]);
            }

            let sub_frames = compute_polyline_rmf(&sub_pts, ref_n.first().copied());
            let base = out_pos.len();
            for k in 0..sub_samples {
                let t = sub_frames[k].tangent;
                let n_ref = ref_n[k];
                let proj = n_ref - t * n_ref.dot(t);
                let normal = if proj.length_squared() > 1e-8 {
                    proj.normalize()
                } else {
                    sub_frames[k].normal
                };
                out_pos.push(sub_pts[k]);
                out_w.push(sub_w[k]);
                out_th.push(sub_th[k]);
                out_tw.push(sub_tw[k]);
                out_n.push(normal);
                let (va, vb, alpha) = sub_src_interp[k];
                point_carry.push_linear(&graph, va, vb, alpha);
            }
            for (k, &src_eid) in sub_src_edges.iter().enumerate().take(sub_samples - 1) {
                out_edges.push([base + k, base + k + 1]);
                edge_carry.push_copy(&graph, src_eid);
                for (name, flag) in &active_regions {
                    if let Some(mask) = out_regions.get_mut(name) {
                        mask.push(*flag);
                    }
                }
            }
            generated += 1;
        }
    }

    let mut out_graph = CurveGraph::from_parts(out_pos, out_w, out_th, out_tw, out_n, true, out_edges, out_regions)?;
    let (extra_point_attrs, morphs, joints, weights) = point_carry.finish();
    out_graph.extra_point_attrs = extra_point_attrs;
    out_graph.extra_edge_attrs = edge_carry.finish();
    out_graph.morphs = morphs;
    out_graph.joints = joints;
    out_graph.weights = weights;
    out_graph.copy_metadata_from(&graph);
    let report = SubStrandsReport {
        parent_segments: segments.len(),
        generated_strands: generated,
        output_points: out_graph.positions.len(),
        output_edges: out_graph.edges.len(),
    };
    Ok((out_graph.to_mesh()?, report))
}
