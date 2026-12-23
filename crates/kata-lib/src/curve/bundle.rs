//! Part-agnostic multi-blade bundle expansion in local Wang 2008 RMF frame.

use std::collections::BTreeMap;
use std::f64::consts::TAU;

use glam::DVec3;
use kata_model::{Attribute, Carry, Level, Mesh, Values};
use serde::{Deserialize, Serialize};

use crate::noise::CurlNoise3D;

use super::rmf::{RmfFrame, compute_polyline_rmf, compute_vertex_rmf};
use super::{
    Chain, CurveGraph, EdgeCarryBuilder, PointCarryBuilder, SplitMix64, rotated_section_axes, smoothstep, to_f32,
};

const MIN_LEN: f64 = 1e-9;
const MIN_WIDTH: f64 = 1e-4;

pub const BUNDLE_ROLE_LEAD: i32 = 0;
pub const BUNDLE_ROLE_FLANK: i32 = 1;
pub const BUNDLE_ROLE_LINER: i32 = 2;
pub const BUNDLE_ROLE_DETAIL: i32 = 3;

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
const fn default_detail_count() -> usize {
    1
}
const fn default_detail_curl_amplitude_m() -> f64 {
    0.008
}
const fn default_detail_curl_frequency() -> f32 {
    6.0
}
const fn default_detail_width_scale() -> f64 {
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
    #[serde(default = "default_detail_count")]
    pub detail_count: usize,
    #[serde(default = "default_detail_curl_amplitude_m")]
    pub detail_curl_amplitude_m: f64,
    #[serde(default = "default_detail_curl_frequency")]
    pub detail_curl_frequency: f32,
    #[serde(default = "default_detail_width_scale")]
    pub detail_width_scale: f64,
    #[serde(default = "default_asymmetry")]
    pub asymmetry: f64,
    #[serde(default)]
    pub seed: i32,
    #[serde(default = "default_true")]
    pub include_lead: bool,
}

/// Canonical integer role codes stored in `point["curve_bundle_role"]`.
#[derive(Clone, Debug, Serialize)]
pub struct BundleRoleCodes {
    pub lead: i32,
    pub flank: i32,
    pub liner: i32,
    pub detail: i32,
}

/// Report returned by [`curve_clump_bundle`].
#[derive(Clone, Debug, Serialize)]
pub struct ClumpBundleReport {
    pub parent_paths: usize,
    pub lead_curves: usize,
    pub flank_curves: usize,
    pub liner_curves: usize,
    pub detail_curves: usize,
    pub output_points: usize,
    pub output_edges: usize,
    pub role_codes: BundleRoleCodes,
}

struct PathSampler<'a> {
    graph: &'a CurveGraph,
    path: &'a Chain,
    pts: Vec<DVec3>,
    arcs: Vec<f64>,
    frames: Vec<RmfFrame>,
    total: f64,
}

struct SampledStation {
    pos: DVec3,
    raw_normal: DVec3,
    normal: DVec3,
    binormal: DVec3,
    width: f64,
    thickness: f64,
    twist: f32,
    va: usize,
    vb: usize,
    alpha: f64,
}

impl<'a> PathSampler<'a> {
    fn new(graph: &'a CurveGraph, path: &'a Chain) -> Option<Self> {
        let m = path.vertices.len();
        if m < 2 {
            return None;
        }
        let pts: Vec<DVec3> = path.vertices.iter().map(|&v| graph.positions[v]).collect();
        let mut arcs = Vec::with_capacity(m);
        arcs.push(0.0);
        for pair in pts.windows(2) {
            arcs.push(arcs[arcs.len() - 1] + pair[0].distance(pair[1]));
        }
        let total = arcs[m - 1];
        if total <= MIN_LEN {
            return None;
        }
        let root_v = path.vertices[0];
        let init_n =
            (graph.has_normals && graph.normals[root_v].length_squared() > 1e-12).then_some(graph.normals[root_v]);
        let mut frames = compute_polyline_rmf(&pts, init_n);
        // Honor per-point curve_normal along the path when present and non-collinear.
        if graph.has_normals {
            for (&v, frame) in path.vertices.iter().zip(&mut frames) {
                let n_raw = graph.normals[v];
                if n_raw.length_squared() > 1e-20 {
                    let proj = n_raw - frame.tangent * n_raw.dot(frame.tangent);
                    if proj.length_squared() > 1e-8 {
                        let n = proj.normalize();
                        let s = n.cross(frame.tangent).try_normalize().unwrap_or(frame.binormal);
                        frame.normal = n;
                        frame.binormal = s;
                    }
                }
            }
        }
        Some(Self {
            graph,
            path,
            pts,
            arcs,
            frames,
            total,
        })
    }

    fn locate_u(&self, u: f64, cursor: &mut usize) -> (usize, usize, usize, f64) {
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
        (i, self.path.vertices[i], self.path.vertices[i + 1], alpha)
    }

    fn sample_at_u(&self, u: f64, cursor: &mut usize) -> SampledStation {
        let (i, va, vb, alpha) = self.locate_u(u, cursor);
        let pos = self.pts[i].lerp(self.pts[i + 1], alpha);
        let tangent = self.frames[i]
            .tangent
            .lerp(self.frames[i + 1].tangent, alpha)
            .try_normalize()
            .unwrap_or(self.frames[i].tangent);
        let raw_normal = self.frames[i]
            .normal
            .lerp(self.frames[i + 1].normal, alpha)
            .try_normalize()
            .unwrap_or(self.frames[i].normal);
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
        // Apply curve_twist only to the offset frame so child strands offset in the twisted cross-section
        // while inheriting the parent's untwisted curve_normal alongside its curve_twist.
        let (normal, binormal) = rotated_section_axes(tangent, raw_normal, f64::from(twist));
        SampledStation {
            pos,
            raw_normal,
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

    /// Samples the parent's width & thickness taper profile at normalized parameter `t in [0, 1]`
    /// so staggered child blades inherit the parent's exact root-to-tip taper without blunt ends.
    fn taper_dims_at_t(&self, t: f64, cursor: &mut usize) -> (f64, f64) {
        let (_, va, vb, alpha) = self.locate_u(t, cursor);
        let a_f = to_f32(alpha);
        let w = f64::from(f32::mul_add(
            self.graph.widths[vb] - self.graph.widths[va],
            a_f,
            self.graph.widths[va],
        ));
        let th = f64::from(f32::mul_add(
            self.graph.thicknesses[vb] - self.graph.thicknesses[va],
            a_f,
            self.graph.thicknesses[va],
        ));
        (w, th)
    }

    fn source_edge_at_u(&self, u: f64) -> usize {
        let arc = u.clamp(0.0, 1.0) * self.total;
        let mut idx = 0_usize;
        while idx + 1 < self.path.edge_indices.len() && self.arcs[idx + 1] < arc {
            idx += 1;
        }
        self.path.edge_indices[idx.min(self.path.edge_indices.len() - 1)]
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
    roles: Vec<i32>,
    point_carry: PointCarryBuilder,
    edge_carry: EdgeCarryBuilder,
}

impl BundleBuilder {
    fn new(graph: &CurveGraph) -> Self {
        // Carry only the input curve's existing edge regions without polluting edge["region/*"] with bundle roles.
        let regions: BTreeMap<String, Vec<bool>> = graph.edge_regions.keys().map(|k| (k.clone(), Vec::new())).collect();
        Self {
            pos: Vec::new(),
            widths: Vec::new(),
            thicknesses: Vec::new(),
            twists: Vec::new(),
            normals: Vec::new(),
            edges: Vec::new(),
            regions,
            roles: Vec::new(),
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
            self.roles.push(BUNDLE_ROLE_LEAD);
            self.point_carry.push_copy(graph, i);
        }
        self.edges.extend_from_slice(&graph.edges);
        for ei in 0..edge_count {
            self.edge_carry.push_copy(graph, ei);
        }
        for (name, dst) in &mut self.regions {
            if let Some(src) = graph.edge_regions.get(name) {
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
        ref_normals: &[DVec3],
        sample_us: &[f64],
        src_interp: &[(usize, usize, f64)],
        sampler: &PathSampler<'_>,
        role_code: i32,
    ) {
        let n = pts.len();
        if n < 2 {
            return;
        }
        let frames = compute_polyline_rmf(pts, ref_normals.first().copied());
        let base = self.pos.len();
        for k in 0..n {
            let t = frames[k].tangent;
            let n_ref = ref_normals[k];
            let proj = n_ref - t * n_ref.dot(t);
            let normal = if proj.length_squared() > 1e-8 {
                proj.normalize()
            } else {
                frames[k].normal
            };
            self.pos.push(pts[k]);
            self.widths.push(widths[k]);
            self.thicknesses.push(thicknesses[k]);
            self.twists.push(twists[k]);
            self.normals.push(normal);
            self.roles.push(role_code);
            let (va, vb, alpha) = src_interp[k];
            self.point_carry.push_linear(sampler.graph, va, vb, alpha);
        }
        for k in 0..(n - 1) {
            let mid_u = f64::midpoint(sample_us[k], sample_us[k + 1]);
            let src_eid = sampler.source_edge_at_u(mid_u);
            self.edges.push([base + k, base + k + 1]);
            self.edge_carry.push_copy(sampler.graph, src_eid);
            for (name, dst) in &mut self.regions {
                let flag = sampler.graph.edge_regions.get(name).is_some_and(|mask| mask[src_eid]);
                dst.push(flag);
            }
        }
    }
}

fn validate_spec(spec: &ClumpBundleSpec) -> Result<(), String> {
    if !spec.include_lead && spec.flank_count == 0 && spec.liner_count == 0 && spec.detail_count == 0 {
        return Err("bundle must enable include_lead or at least one flank, liner, or detail curve".into());
    }
    for (name, val, min_inclusive, strict_positive) in [
        ("flank_spread_scale", spec.flank_spread_scale, 0.0, false),
        ("flank_width_scale", spec.flank_width_scale, 0.0, true),
        ("flank_tip_splay", spec.flank_tip_splay, 0.0, false),
        ("liner_offset_m", spec.liner_offset_m, 0.0, false),
        ("liner_width_scale", spec.liner_width_scale, 0.0, true),
        ("detail_curl_amplitude_m", spec.detail_curl_amplitude_m, 0.0, false),
        ("detail_width_scale", spec.detail_width_scale, 0.0, true),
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
    if !spec.detail_curl_frequency.is_finite() || spec.detail_curl_frequency <= 0.0 {
        return Err(format!(
            "detail_curl_frequency must be finite and positive, got {}",
            spec.detail_curl_frequency
        ));
    }
    Ok(())
}

/// Expands directed-tree curves into multi-blade bundles along continuous root-to-tip paths.
///
/// Stores bundle roles in `point["curve_bundle_role"]` (`0=lead, 1=flank, 2=liner, 3=detail`) instead of
/// polluting `edge["region/*"]`, respects `curve_twist`, and smoothly tapers staggered flank/liner tips.
#[allow(clippy::too_many_lines, clippy::cast_precision_loss, clippy::similar_names)]
pub fn curve_clump_bundle(mesh: &Mesh, spec: &ClumpBundleSpec) -> Result<(Mesh, ClumpBundleReport), String> {
    validate_spec(spec)?;

    let curl = if spec.detail_count > 0 && spec.detail_curl_amplitude_m > 0.0 {
        Some(CurlNoise3D::new(
            spec.seed.wrapping_add(2027),
            spec.detail_curl_frequency,
            2,
            2.0,
            0.5,
            "perlin",
        )?)
    } else {
        None
    };

    let graph = CurveGraph::from_mesh(mesh)?;
    let paths = graph.root_to_tip_paths();
    let mut rng = SplitMix64::new(i64::from(spec.seed).cast_unsigned());
    let mut builder = BundleBuilder::new(&graph);

    let lead_curves = if spec.include_lead {
        builder.append_lead_graph(&graph);
        paths.len()
    } else {
        0
    };

    let mut flank_curves = 0_usize;
    let mut liner_curves = 0_usize;
    let mut detail_curves = 0_usize;

    for path in &paths {
        let Some(sampler) = PathSampler::new(&graph, path) else {
            continue;
        };
        let samples = path.vertices.len().max(6);
        let seg_asym_sign = if rng.next_unit() < 0.5 { -1.0 } else { 1.0 };
        let seg_asym = spec.asymmetry * seg_asym_sign * rng.range(0.3, 0.5);

        // 1. Flanking lateral staggered blades with convergent root u = 0 and parent-matched tip taper.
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
            let mut ref_normals = Vec::with_capacity(samples);
            let mut cursor_u = 0_usize;
            let mut cursor_t = 0_usize;

            for i in 0..samples {
                let t = i as f64 / (samples - 1) as f64;
                let u = t * end_u;
                let st = sampler.sample_at_u(u, &mut cursor_u);
                let (taper_w, taper_th) = sampler.taper_dims_at_t(t, &mut cursor_t);
                let detach = smoothstep(0.0, 0.25, t);
                let lat_base = side * st.width * spec.flank_spread_scale * tier_frac * spread_jitter * detach;
                let tip_splay = side * st.width * spec.flank_tip_splay * tier_frac * splay_jitter * t.powf(1.5);
                let phase_ripple =
                    st.width * 0.08 * spec.flank_phase_jitter * TAU.mul_add(t, wave_phase).sin() * detach;
                let depth_step = -0.35 * st.thickness * tier_frac * depth_jitter * detach;

                let pos = st.pos + st.binormal * (lat_base + tip_splay + phase_ripple) + st.normal * depth_step;
                let tier_w_decay = 0.25f64.mul_add(-outer_tier_frac, 1.0);
                // Evaluate parent's taper profile at `t` (bounded by local parent width) so tips never end blunt.
                let eff_w = taper_w.min(st.width);
                let eff_th = taper_th.min(st.thickness);
                let w = (eff_w * spec.flank_width_scale * tier_w_decay).max(MIN_WIDTH);
                let th = (eff_th * 0.3f64.mul_add(spec.flank_width_scale, 0.7)).max(MIN_WIDTH);

                pts.push(pos);
                ws.push(to_f32(w));
                thick.push(to_f32(th));
                tws.push(st.twist);
                ref_normals.push(st.raw_normal);
                us.push(u);
                src_interp.push((st.va, st.vb, st.alpha));
            }

            builder.append_chain(
                &pts,
                &ws,
                &thick,
                &tws,
                &ref_normals,
                &us,
                &src_interp,
                &sampler,
                BUNDLE_ROLE_FLANK,
            );
            flank_curves += 1;
        }

        // 2. Recessed inner liner blades backing the lead along -normal with parent-matched tip taper.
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
            let mut ref_normals = Vec::with_capacity(samples);
            let mut cursor_u = 0_usize;
            let mut cursor_t = 0_usize;

            for i in 0..samples {
                let t = i as f64 / (samples - 1) as f64;
                let u = t * end_u;
                let st = sampler.sample_at_u(u, &mut cursor_u);
                let (taper_w, taper_th) = sampler.taper_dims_at_t(t, &mut cursor_t);
                let ramp = smoothstep(0.0, 0.15, t);
                let pos = st.pos - st.normal * (spec.liner_offset_m * depth_mult * ramp)
                    + st.binormal * (st.width * lat_slot * ramp);
                let eff_w = taper_w.min(st.width);
                let eff_th = taper_th.min(st.thickness);
                let w = (eff_w * spec.liner_width_scale).max(MIN_WIDTH);
                let th = (eff_th * 0.85).max(MIN_WIDTH);

                pts.push(pos);
                ws.push(to_f32(w));
                thick.push(to_f32(th));
                tws.push(st.twist);
                ref_normals.push(st.raw_normal);
                us.push(u);
                src_interp.push((st.va, st.vb, st.alpha));
            }

            builder.append_chain(
                &pts,
                &ws,
                &thick,
                &tws,
                &ref_normals,
                &us,
                &src_interp,
                &sampler,
                BUNDLE_ROLE_LINER,
            );
            liner_curves += 1;
        }

        // 3. Outer curl-noise detail curves breaking the silhouette cleanly.
        for k in 0..spec.detail_count {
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
            let mut ref_normals = Vec::with_capacity(samples);
            let mut cursor_u = 0_usize;
            let mut cursor_t = 0_usize;

            for i in 0..samples {
                let t = i as f64 / (samples - 1) as f64;
                let u = t * end_u;
                let st = sampler.sample_at_u(u, &mut cursor_u);
                let (taper_w, taper_th) = sampler.taper_dims_at_t(t, &mut cursor_t);
                let detach = smoothstep(0.0, 0.2, t);
                let mut pos =
                    st.pos + st.binormal * (st.width * lat_frac * detach) + st.normal * (0.6 * st.thickness * detach);
                if let Some(field) = &curl {
                    let q = st.pos + curl_shift;
                    let v = DVec3::from(field.sample(q.to_array()));
                    pos += v * (spec.detail_curl_amplitude_m * t * t);
                }
                let taper = 0.65f64.mul_add(-smoothstep(0.35, 1.0, t), 1.0);
                let w = (taper_w.min(st.width) * spec.detail_width_scale * taper).max(MIN_WIDTH);
                let th = (taper_th.min(st.thickness) * 0.45 * taper).max(MIN_WIDTH);

                pts.push(pos);
                ws.push(to_f32(w));
                thick.push(to_f32(th));
                tws.push(st.twist);
                ref_normals.push(st.raw_normal);
                us.push(u);
                src_interp.push((st.va, st.vb, st.alpha));
            }

            builder.append_chain(
                &pts,
                &ws,
                &thick,
                &tws,
                &ref_normals,
                &us,
                &src_interp,
                &sampler,
                BUNDLE_ROLE_DETAIL,
            );
            detail_curves += 1;
        }
    }

    if builder.edges.is_empty() {
        return Err("curve_clump_bundle found no non-degenerate paths to expand".into());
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
    let (mut extra_point_attrs, morphs, joints, weights) = builder.point_carry.finish();
    extra_point_attrs.insert(
        "curve_bundle_role".to_owned(),
        Attribute {
            level: Level::Point,
            carry: Carry::Majority,
            width: 1,
            values: Values::I32(builder.roles.into()),
            edges: None,
        },
    );
    out_graph.extra_point_attrs = extra_point_attrs;
    out_graph.extra_edge_attrs = builder.edge_carry.finish();
    out_graph.morphs = morphs;
    out_graph.joints = joints;
    out_graph.weights = weights;
    out_graph.copy_metadata_from(&graph);
    let report = ClumpBundleReport {
        parent_paths: paths.len(),
        lead_curves,
        flank_curves,
        liner_curves,
        detail_curves,
        output_points: out_graph.positions.len(),
        output_edges: out_graph.edges.len(),
        role_codes: BundleRoleCodes {
            lead: BUNDLE_ROLE_LEAD,
            flank: BUNDLE_ROLE_FLANK,
            liner: BUNDLE_ROLE_LINER,
            detail: BUNDLE_ROLE_DETAIL,
        },
    };
    Ok((out_graph.to_mesh()?, report))
}
