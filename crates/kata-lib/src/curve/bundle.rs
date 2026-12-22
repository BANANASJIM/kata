//! Part-agnostic multi-blade bundle expansion in local Wang 2008 RMF frame.

use std::collections::BTreeMap;
use std::f64::consts::TAU;

use glam::DVec3;
use kata_model::Mesh;
use serde::{Deserialize, Serialize};

use crate::noise::CurlNoise3D;

use super::rmf::{RmfFrame, compute_graph_rmf, compute_polyline_rmf, compute_vertex_rmf};
use super::{CurveGraph, EdgeCarryBuilder, PointCarryBuilder, Segment, SplitMix64, smoothstep, to_f32};

const MIN_LEN: f64 = 1e-9;
const MIN_WIDTH: f64 = 1e-4;
const REGION_LEAD: &str = "region/bundle_lead";
const REGION_FLANK: &str = "region/bundle_flank";
const REGION_LINER: &str = "region/bundle_liner";
const REGION_WISP: &str = "region/bundle_wisp";

const fn default_flank_count() -> usize {
    2
}
const fn default_flank_spread_scale() -> f64 {
    0.75
}
const fn default_flank_width_scale() -> f64 {
    0.62
}
const fn default_flank_length_stagger() -> f64 {
    0.15
}
const fn default_flank_phase_jitter() -> f64 {
    0.25
}
const fn default_flank_tip_splay() -> f64 {
    0.35
}
const fn default_liner_count() -> usize {
    1
}
const fn default_liner_offset_m() -> f64 {
    0.006
}
const fn default_liner_width_scale() -> f64 {
    0.95
}
const fn default_wisp_count() -> usize {
    1
}
const fn default_wisp_curl_amplitude_m() -> f64 {
    0.008
}
const fn default_wisp_curl_frequency() -> f32 {
    6.0
}
const fn default_wisp_width_scale() -> f64 {
    0.22
}
const fn default_asymmetry() -> f64 {
    0.2
}
const fn default_true() -> bool {
    true
}

/// Parameters for [`curve_clump_bundle`].
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ClumpBundleSpec {
    #[serde(default = "default_flank_count")]
    pub flank_count: usize,
    #[serde(default = "default_flank_spread_scale")]
    pub flank_spread_scale: f64,
    #[serde(default = "default_flank_width_scale")]
    pub flank_width_scale: f64,
    #[serde(default = "default_flank_length_stagger")]
    pub flank_length_stagger: f64,
    #[serde(default = "default_flank_phase_jitter")]
    pub flank_phase_jitter: f64,
    #[serde(default = "default_flank_tip_splay")]
    pub flank_tip_splay: f64,
    #[serde(default = "default_liner_count")]
    pub liner_count: usize,
    #[serde(default = "default_liner_offset_m")]
    pub liner_offset_m: f64,
    #[serde(default = "default_liner_width_scale")]
    pub liner_width_scale: f64,
    #[serde(default = "default_wisp_count")]
    pub wisp_count: usize,
    #[serde(default = "default_wisp_curl_amplitude_m")]
    pub wisp_curl_amplitude_m: f64,
    #[serde(default = "default_wisp_curl_frequency")]
    pub wisp_curl_frequency: f32,
    #[serde(default = "default_wisp_width_scale")]
    pub wisp_width_scale: f64,
    #[serde(default = "default_asymmetry")]
    pub asymmetry: f64,
    #[serde(default)]
    pub seed: i32,
    #[serde(default = "default_true")]
    pub include_lead: bool,
}

/// Report returned by [`curve_clump_bundle`].
#[derive(Clone, Debug, Serialize)]
pub struct ClumpBundleReport {
    pub parent_segments: usize,
    pub lead_strands: usize,
    pub flank_strands: usize,
    pub liner_strands: usize,
    pub wisp_strands: usize,
    pub output_points: usize,
    pub output_edges: usize,
}

struct SegmentSampler<'a> {
    graph: &'a CurveGraph,
    seg: &'a Segment,
    pts: Vec<DVec3>,
    arcs: Vec<f64>,
    frames: &'a [RmfFrame],
    total: f64,
}

struct SampledStation {
    pos: DVec3,
    normal: DVec3,
    binormal: DVec3,
    width: f64,
    thickness: f64,
    twist: f32,
    va: usize,
    vb: usize,
    alpha: f64,
}

impl<'a> SegmentSampler<'a> {
    fn new(graph: &'a CurveGraph, seg: &'a Segment, frames: &'a [RmfFrame]) -> Option<Self> {
        let m = seg.vertices.len();
        if m < 2 {
            return None;
        }
        let pts: Vec<DVec3> = seg.vertices.iter().map(|&v| graph.positions[v]).collect();
        let mut arcs = Vec::with_capacity(m);
        arcs.push(0.0);
        for pair in pts.windows(2) {
            arcs.push(arcs[arcs.len() - 1] + pair[0].distance(pair[1]));
        }
        let total = arcs[m - 1];
        if total <= MIN_LEN {
            return None;
        }
        Some(Self {
            graph,
            seg,
            pts,
            arcs,
            frames,
            total,
        })
    }

    fn sample_at_u(&self, u: f64, cursor: &mut usize) -> SampledStation {
        let m = self.pts.len();
        let arc = u.clamp(0.0, 1.0) * self.total;
        while *cursor + 1 < m - 1 && self.arcs[*cursor + 1] < arc {
            *cursor += 1;
        }
        let i = *cursor;
        let ds = self.arcs[i + 1] - self.arcs[i];
        let alpha = if ds > MIN_LEN {
            ((arc - self.arcs[i]) / ds).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let va = self.seg.vertices[i];
        let vb = self.seg.vertices[i + 1];
        let pos = self.pts[i].lerp(self.pts[i + 1], alpha);
        let normal = self.frames[i]
            .normal
            .lerp(self.frames[i + 1].normal, alpha)
            .try_normalize()
            .unwrap_or(self.frames[i].normal);
        let binormal = self.frames[i]
            .binormal
            .lerp(self.frames[i + 1].binormal, alpha)
            .try_normalize()
            .unwrap_or(self.frames[i].binormal);
        let a_f = to_f32(alpha);
        let width = f64::from(f32::mul_add(
            self.graph.widths[vb] - self.graph.widths[va],
            a_f,
            self.graph.widths[va],
        ));
        let thickness = f64::from(f32::mul_add(
            self.graph.thicknesses[vb] - self.graph.thicknesses[va],
            a_f,
            self.graph.thicknesses[va],
        ));
        let twist = f32::mul_add(
            self.graph.twists[vb] - self.graph.twists[va],
            a_f,
            self.graph.twists[va],
        );
        SampledStation {
            pos,
            normal,
            binormal,
            width,
            thickness,
            twist,
            va,
            vb,
            alpha,
        }
    }

    fn source_edge_at_u(&self, u: f64) -> usize {
        let arc = u.clamp(0.0, 1.0) * self.total;
        let mut idx = 0_usize;
        while idx + 1 < self.seg.edge_indices.len() && self.arcs[idx + 1] < arc {
            idx += 1;
        }
        self.seg.edge_indices[idx.min(self.seg.edge_indices.len() - 1)]
    }
}

struct BundleBuilder {
    pos: Vec<DVec3>,
    widths: Vec<f32>,
    thicknesses: Vec<f32>,
    twists: Vec<f32>,
    normals: Vec<DVec3>,
    edges: Vec<[usize; 2]>,
    regions: BTreeMap<String, Vec<bool>>,
    point_carry: PointCarryBuilder,
    edge_carry: EdgeCarryBuilder,
}

impl BundleBuilder {
    fn new(graph: &CurveGraph) -> Self {
        let mut regions: BTreeMap<String, Vec<bool>> =
            graph.edge_regions.keys().map(|k| (k.clone(), Vec::new())).collect();
        for tag in [REGION_LEAD, REGION_FLANK, REGION_LINER, REGION_WISP] {
            regions.entry(tag.to_owned()).or_default();
        }
        Self {
            pos: Vec::new(),
            widths: Vec::new(),
            thicknesses: Vec::new(),
            twists: Vec::new(),
            normals: Vec::new(),
            edges: Vec::new(),
            regions,
            point_carry: PointCarryBuilder::from_graph(graph),
            edge_carry: EdgeCarryBuilder::from_graph(graph),
        }
    }

    fn append_lead_graph(&mut self, graph: &CurveGraph) {
        let frames = compute_vertex_rmf(graph);
        let edge_count = graph.edges.len();
        self.pos.extend_from_slice(&graph.positions);
        self.widths.extend_from_slice(&graph.widths);
        self.thicknesses.extend_from_slice(&graph.thicknesses);
        self.twists.extend_from_slice(&graph.twists);
        for (i, nrm) in graph.normals.iter().enumerate() {
            self.normals.push(nrm.try_normalize().unwrap_or(frames[i].normal));
            self.point_carry.push_copy(graph, i);
        }
        self.edges.extend_from_slice(&graph.edges);
        for ei in 0..edge_count {
            self.edge_carry.push_copy(graph, ei);
        }
        for (name, dst) in &mut self.regions {
            if name == REGION_LEAD {
                dst.resize(dst.len() + edge_count, true);
            } else if matches!(name.as_str(), REGION_FLANK | REGION_LINER | REGION_WISP) {
                dst.resize(dst.len() + edge_count, false);
            } else if let Some(src) = graph.edge_regions.get(name) {
                dst.extend_from_slice(src);
            } else {
                dst.resize(dst.len() + edge_count, false);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn append_chain(
        &mut self,
        pts: &[DVec3],
        widths: &[f32],
        thicknesses: &[f32],
        twists: &[f32],
        ref_normal: Option<DVec3>,
        sample_us: &[f64],
        src_interp: &[(usize, usize, f64)],
        sampler: &SegmentSampler<'_>,
        role_region: &str,
    ) {
        let n = pts.len();
        if n < 2 {
            return;
        }
        let frames = compute_polyline_rmf(pts, ref_normal);
        let base = self.pos.len();
        for k in 0..n {
            self.pos.push(pts[k]);
            self.widths.push(widths[k]);
            self.thicknesses.push(thicknesses[k]);
            self.twists.push(twists[k]);
            self.normals.push(frames[k].normal);
            let (va, vb, alpha) = src_interp[k];
            self.point_carry.push_linear(sampler.graph, va, vb, alpha);
        }
        for k in 0..(n - 1) {
            let mid_u = f64::midpoint(sample_us[k], sample_us[k + 1]);
            let src_eid = sampler.source_edge_at_u(mid_u);
            self.edges.push([base + k, base + k + 1]);
            self.edge_carry.push_copy(sampler.graph, src_eid);
            for (name, dst) in &mut self.regions {
                let flag = if name == role_region {
                    true
                } else if matches!(name.as_str(), REGION_LEAD | REGION_FLANK | REGION_LINER | REGION_WISP) {
                    false
                } else {
                    sampler.graph.edge_regions.get(name).is_some_and(|mask| mask[src_eid])
                };
                dst.push(flag);
            }
        }
    }
}

fn validate_spec(spec: &ClumpBundleSpec) -> Result<(), String> {
    if !spec.include_lead && spec.flank_count == 0 && spec.liner_count == 0 && spec.wisp_count == 0 {
        return Err("bundle must enable include_lead or at least one flank, liner, or wisp blade".into());
    }
    for (name, val, min_inclusive, strict_positive) in [
        ("flank_spread_scale", spec.flank_spread_scale, 0.0, false),
        ("flank_width_scale", spec.flank_width_scale, 0.0, true),
        ("flank_tip_splay", spec.flank_tip_splay, 0.0, false),
        ("liner_offset_m", spec.liner_offset_m, 0.0, false),
        ("liner_width_scale", spec.liner_width_scale, 0.0, true),
        ("wisp_curl_amplitude_m", spec.wisp_curl_amplitude_m, 0.0, false),
        ("wisp_width_scale", spec.wisp_width_scale, 0.0, true),
    ] {
        let valid = val.is_finite()
            && if strict_positive {
                val > min_inclusive
            } else {
                val >= min_inclusive
            };
        if !valid {
            return Err(format!("{name} must be finite and valid, got {val}"));
        }
    }
    if !spec.flank_length_stagger.is_finite() || !(0.0..=0.8).contains(&spec.flank_length_stagger) {
        return Err(format!(
            "flank_length_stagger must be in [0, 0.8], got {}",
            spec.flank_length_stagger
        ));
    }
    if !spec.flank_phase_jitter.is_finite() || !(0.0..=1.0).contains(&spec.flank_phase_jitter) {
        return Err(format!(
            "flank_phase_jitter must be in [0, 1], got {}",
            spec.flank_phase_jitter
        ));
    }
    if !spec.asymmetry.is_finite() || !(0.0..=1.0).contains(&spec.asymmetry) {
        return Err(format!("asymmetry must be in [0, 1], got {}", spec.asymmetry));
    }
    if !spec.wisp_curl_frequency.is_finite() || spec.wisp_curl_frequency <= 0.0 {
        return Err(format!(
            "wisp_curl_frequency must be finite and positive, got {}",
            spec.wisp_curl_frequency
        ));
    }
    Ok(())
}

/// Expands directed-tree curves into multi-blade bundles (lead + flanking staggered blades + recessed liners + outer curl wisps).
#[allow(clippy::too_many_lines, clippy::cast_precision_loss, clippy::similar_names)]
pub fn curve_clump_bundle(mesh: &Mesh, spec: &ClumpBundleSpec) -> Result<(Mesh, ClumpBundleReport), String> {
    validate_spec(spec)?;

    let curl = if spec.wisp_count > 0 && spec.wisp_curl_amplitude_m > 0.0 {
        Some(CurlNoise3D::new(
            spec.seed.wrapping_add(2027),
            spec.wisp_curl_frequency,
            2,
            2.0,
            0.5,
            "simplex",
        )?)
    } else {
        None
    };

    let graph = CurveGraph::from_mesh(mesh)?;
    let segments = graph.segments();
    let seg_frames = compute_graph_rmf(&graph);
    let mut rng = SplitMix64::new(i64::from(spec.seed).cast_unsigned());
    let mut builder = BundleBuilder::new(&graph);

    let lead_strands = if spec.include_lead {
        builder.append_lead_graph(&graph);
        segments.len()
    } else {
        0
    };

    let mut flank_strands = 0_usize;
    let mut liner_strands = 0_usize;
    let mut wisp_strands = 0_usize;

    for (seg, frames) in segments.iter().zip(&seg_frames) {
        let Some(sampler) = SegmentSampler::new(&graph, seg, frames) else {
            continue;
        };
        let samples = seg.vertices.len().max(6);
        let seg_asym_sign = if rng.next_unit() < 0.5 { -1.0 } else { 1.0 };
        let seg_asym = spec.asymmetry * seg_asym_sign * rng.range(0.3, 0.5);

        // 1. Flanking lateral staggered blades with convergent root u = 0.
        let tier_count = spec.flank_count.div_ceil(2).max(1);
        let tiers = tier_count as f64;
        for k in 0..spec.flank_count {
            let side = if k % 2 == 0 { -1.0 } else { 1.0 };
            let tier_idx = k / 2;
            let tier_frac = (tier_idx + 1) as f64 / tiers;
            let outer_tier_frac = if tier_count > 1 {
                tier_idx as f64 / (tier_count - 1) as f64
            } else {
                0.0
            };
            let side_asym = (side * seg_asym).clamp(-0.45, 0.45);

            let spread_jitter =
                0.55f64.mul_add(side_asym, spec.flank_phase_jitter.mul_add(rng.range(-0.22, 0.22), 1.0));
            let splay_jitter = 0.6f64.mul_add(side_asym, spec.flank_phase_jitter.mul_add(rng.range(-0.25, 0.25), 1.0));
            let stagger_base = spec.flank_length_stagger * 0.6f64.mul_add(tier_frac, 0.4);
            let stagger_jitter =
                stagger_base * 0.5f64.mul_add(-side_asym, spec.flank_phase_jitter.mul_add(rng.range(-0.35, 0.35), 1.0));
            let end_u = (1.0 - stagger_jitter).clamp(0.25, 1.0);
            let wave_phase = TAU * rng.next_unit();
            let depth_jitter = spec.flank_phase_jitter.mul_add(rng.range(-0.2, 0.2), 1.0);

            let mut pts = Vec::with_capacity(samples);
            let mut ws = Vec::with_capacity(samples);
            let mut thick = Vec::with_capacity(samples);
            let mut tws = Vec::with_capacity(samples);
            let mut us = Vec::with_capacity(samples);
            let mut src_interp = Vec::with_capacity(samples);
            let mut ref_n0 = None;
            let mut cursor = 0_usize;

            for i in 0..samples {
                let t = i as f64 / (samples - 1) as f64;
                let u = t * end_u;
                let st = sampler.sample_at_u(u, &mut cursor);
                if ref_n0.is_none() {
                    ref_n0 = Some(st.normal);
                }
                let detach = smoothstep(0.0, 0.25, t);
                let lat_base = side * st.width * spec.flank_spread_scale * tier_frac * spread_jitter * detach;
                let tip_splay = side * st.width * spec.flank_tip_splay * tier_frac * splay_jitter * t.powf(1.5);
                let phase_ripple =
                    st.width * 0.08 * spec.flank_phase_jitter * TAU.mul_add(t, wave_phase).sin() * detach;
                let depth_step = -0.35 * st.thickness * tier_frac * depth_jitter * detach;

                let pos = st.pos + st.binormal * (lat_base + tip_splay + phase_ripple) + st.normal * depth_step;
                let tier_w_decay = 0.25f64.mul_add(-outer_tier_frac, 1.0);
                let w = (st.width * spec.flank_width_scale * tier_w_decay).max(MIN_WIDTH);
                let th = (st.thickness * 0.3f64.mul_add(spec.flank_width_scale, 0.7)).max(MIN_WIDTH);

                pts.push(pos);
                ws.push(to_f32(w));
                thick.push(to_f32(th));
                tws.push(st.twist);
                us.push(u);
                src_interp.push((st.va, st.vb, st.alpha));
            }

            builder.append_chain(
                &pts,
                &ws,
                &thick,
                &tws,
                ref_n0,
                &us,
                &src_interp,
                &sampler,
                REGION_FLANK,
            );
            flank_strands += 1;
        }

        // 2. Recessed inner liner blades backing the lead along -normal.
        for k in 0..spec.liner_count {
            let lat_slot = if spec.liner_count <= 1 {
                0.0
            } else {
                let frac = k as f64 / (spec.liner_count - 1) as f64;
                0.7f64.mul_add(frac, -0.35)
            };
            let depth_mult = 0.25f64.mul_add(k as f64, 1.0);
            let end_u = (0.04 * spec.asymmetry).mul_add(-rng.next_unit(), 0.95).clamp(0.5, 1.0);

            let mut pts = Vec::with_capacity(samples);
            let mut ws = Vec::with_capacity(samples);
            let mut thick = Vec::with_capacity(samples);
            let mut tws = Vec::with_capacity(samples);
            let mut us = Vec::with_capacity(samples);
            let mut src_interp = Vec::with_capacity(samples);
            let mut ref_n0 = None;
            let mut cursor = 0_usize;

            for i in 0..samples {
                let t = i as f64 / (samples - 1) as f64;
                let u = t * end_u;
                let st = sampler.sample_at_u(u, &mut cursor);
                if ref_n0.is_none() {
                    ref_n0 = Some(st.normal);
                }
                let ramp = smoothstep(0.0, 0.15, t);
                let pos = st.pos - st.normal * (spec.liner_offset_m * depth_mult * ramp)
                    + st.binormal * (st.width * lat_slot * ramp);
                let w = (st.width * spec.liner_width_scale).max(MIN_WIDTH);
                let th = (st.thickness * 0.85).max(MIN_WIDTH);

                pts.push(pos);
                ws.push(to_f32(w));
                thick.push(to_f32(th));
                tws.push(st.twist);
                us.push(u);
                src_interp.push((st.va, st.vb, st.alpha));
            }

            builder.append_chain(
                &pts,
                &ws,
                &thick,
                &tws,
                ref_n0,
                &us,
                &src_interp,
                &sampler,
                REGION_LINER,
            );
            liner_strands += 1;
        }

        // 3. Outer curl-noise wisps breaking the silhouette cleanly.
        for k in 0..spec.wisp_count {
            let side = if k % 2 == 0 { 1.0 } else { -1.0 };
            let lat_frac = side * rng.range(0.35, 0.85) * (0.4 * side).mul_add(seg_asym, 1.0);
            let end_u = rng.range(0.75, 1.0);
            let curl_shift = DVec3::new(rng.range(-4.0, 4.0), rng.range(-4.0, 4.0), rng.range(-4.0, 4.0));

            let mut pts = Vec::with_capacity(samples);
            let mut ws = Vec::with_capacity(samples);
            let mut thick = Vec::with_capacity(samples);
            let mut tws = Vec::with_capacity(samples);
            let mut us = Vec::with_capacity(samples);
            let mut src_interp = Vec::with_capacity(samples);
            let mut ref_n0 = None;
            let mut cursor = 0_usize;

            for i in 0..samples {
                let t = i as f64 / (samples - 1) as f64;
                let u = t * end_u;
                let st = sampler.sample_at_u(u, &mut cursor);
                if ref_n0.is_none() {
                    ref_n0 = Some(st.normal);
                }
                let detach = smoothstep(0.0, 0.2, t);
                let mut pos =
                    st.pos + st.binormal * (st.width * lat_frac * detach) + st.normal * (0.6 * st.thickness * detach);
                if let Some(field) = &curl {
                    let q = st.pos + curl_shift;
                    let v = DVec3::from(field.sample(q.to_array()));
                    pos += v * (spec.wisp_curl_amplitude_m * t * t);
                }
                let taper = 0.65f64.mul_add(-smoothstep(0.35, 1.0, t), 1.0);
                let w = (st.width * spec.wisp_width_scale * taper).max(MIN_WIDTH);
                let th = (st.thickness * 0.45 * taper).max(MIN_WIDTH);

                pts.push(pos);
                ws.push(to_f32(w));
                thick.push(to_f32(th));
                tws.push(st.twist);
                us.push(u);
                src_interp.push((st.va, st.vb, st.alpha));
            }

            builder.append_chain(&pts, &ws, &thick, &tws, ref_n0, &us, &src_interp, &sampler, REGION_WISP);
            wisp_strands += 1;
        }
    }

    if builder.edges.is_empty() {
        return Err("curve_clump_bundle found no non-degenerate segments to expand".into());
    }

    let mut out_graph = CurveGraph::from_parts(
        builder.pos,
        builder.widths,
        builder.thicknesses,
        builder.twists,
        builder.normals,
        true,
        builder.edges,
        builder.regions,
    )?;
    let (extra_point_attrs, morphs, joints, weights) = builder.point_carry.finish();
    out_graph.extra_point_attrs = extra_point_attrs;
    out_graph.extra_edge_attrs = builder.edge_carry.finish();
    out_graph.morphs = morphs;
    out_graph.joints = joints;
    out_graph.weights = weights;
    out_graph.copy_metadata_from(&graph);
    let report = ClumpBundleReport {
        parent_segments: segments.len(),
        lead_strands,
        flank_strands,
        liner_strands,
        wisp_strands,
        output_points: out_graph.positions.len(),
        output_edges: out_graph.edges.len(),
    };
    Ok((out_graph.to_mesh()?, report))
}
