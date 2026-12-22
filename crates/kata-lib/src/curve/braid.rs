//! Part-agnostic multi-strand interweaving modifier (3-strand, fishtail, French braid).

use std::collections::BTreeMap;
use std::f64::consts::{PI, TAU};

use glam::DVec3;
use kata_model::Mesh;
use serde::{Deserialize, Serialize};

use super::rmf::{compute_polyline_rmf, polyline_tangents};
use super::{CurveGraph, smoothstep, to_f32};

const MIN_LEN: f64 = 1e-9;

fn default_pattern() -> String {
    "three_strand".to_owned()
}
const fn default_crossings() -> f64 {
    6.0
}
const fn default_taper() -> f64 {
    0.35
}
const fn default_start_u() -> f64 {
    0.05
}
const fn default_end_u() -> f64 {
    0.95
}
const fn default_strand_width_scale() -> f64 {
    0.55
}
const fn default_feed_pairs() -> usize {
    3
}

/// Parameters for [`curve_braid`].
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct BraidSpec {
    #[serde(default = "default_pattern")]
    pub pattern: String,
    #[serde(default = "default_crossings")]
    pub crossings: f64,
    #[serde(default)]
    pub width_m: Option<f64>,
    #[serde(default)]
    pub depth_m: Option<f64>,
    #[serde(default = "default_taper")]
    pub taper: f64,
    #[serde(default = "default_start_u")]
    pub start_u: f64,
    #[serde(default = "default_end_u")]
    pub end_u: f64,
    #[serde(default)]
    pub samples: Option<usize>,
    #[serde(default = "default_strand_width_scale")]
    pub strand_width_scale: f64,
    #[serde(default = "default_feed_pairs")]
    pub feed_pairs: usize,
}

/// Report returned by [`curve_braid`].
#[derive(Clone, Debug, Serialize)]
pub struct BraidReport {
    pub pattern: String,
    pub input_chains: usize,
    pub output_strands: usize,
    pub output_points: usize,
    pub output_edges: usize,
}

#[derive(Clone, Copy)]
enum BraidPattern {
    ThreeStrand,
    Fishtail,
    French,
}

fn parse_pattern(raw: &str) -> Result<BraidPattern, String> {
    match raw {
        "three_strand" | "standard" => Ok(BraidPattern::ThreeStrand),
        "fishtail" => Ok(BraidPattern::Fishtail),
        "french" => Ok(BraidPattern::French),
        other => Err(format!(
            "unknown braid pattern {other:?}; choose 'three_strand', 'fishtail', or 'french'"
        )),
    }
}

struct SampledSpine {
    positions: Vec<DVec3>,
    widths: Vec<f32>,
    thicknesses: Vec<f32>,
    twists: Vec<f32>,
    u_vals: Vec<f64>,
    frames: Vec<super::rmf::RmfFrame>,
}

#[allow(clippy::cast_precision_loss)]
fn sample_spine(graph: &CurveGraph, verts: &[usize], samples: usize) -> Result<SampledSpine, String> {
    let orig_pts: Vec<DVec3> = verts.iter().map(|&v| graph.positions[v]).collect();
    let mut s = Vec::with_capacity(orig_pts.len());
    s.push(0.0_f64);
    for pair in orig_pts.windows(2) {
        s.push(s[s.len() - 1] + pair[0].distance(pair[1]));
    }
    let total = s[s.len() - 1];
    if total <= MIN_LEN {
        return Err("curve_braid: spine has zero length".into());
    }

    let mut positions = Vec::with_capacity(samples);
    let mut widths = Vec::with_capacity(samples);
    let mut thicknesses = Vec::with_capacity(samples);
    let mut twists = Vec::with_capacity(samples);
    let mut u_vals = Vec::with_capacity(samples);

    let mut cur = 0_usize;
    let denom = (samples - 1).max(1) as f64;
    for k in 0..samples {
        let u = k as f64 / denom;
        let arc = u * total;
        while cur + 1 < s.len() - 1 && s[cur + 1] < arc {
            cur += 1;
        }
        let ds = s[cur + 1] - s[cur];
        let alpha = if ds > MIN_LEN {
            ((arc - s[cur]) / ds).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let va = verts[cur];
        let vb = verts[cur + 1];
        let a_f = to_f32(alpha);
        positions.push(orig_pts[cur].lerp(orig_pts[cur + 1], alpha));
        widths.push((graph.widths[vb] - graph.widths[va]).mul_add(a_f, graph.widths[va]));
        thicknesses.push((graph.thicknesses[vb] - graph.thicknesses[va]).mul_add(a_f, graph.thicknesses[va]));
        twists.push((graph.twists[vb] - graph.twists[va]).mul_add(a_f, graph.twists[va]));
        u_vals.push(u);
    }

    let init_n = if graph.has_normals && graph.normals[verts[0]].length_squared() > 1e-12 {
        Some(graph.normals[verts[0]])
    } else {
        None
    };
    let frames = compute_polyline_rmf(&positions, init_n);
    Ok(SampledSpine {
        positions,
        widths,
        thicknesses,
        twists,
        u_vals,
        frames,
    })
}

struct StrandBuilder {
    positions: Vec<DVec3>,
    widths: Vec<f32>,
    thicknesses: Vec<f32>,
    twists: Vec<f32>,
    normals: Vec<DVec3>,
    edges: Vec<[usize; 2]>,
    regions: BTreeMap<String, Vec<bool>>,
    strand_count: usize,
}

impl StrandBuilder {
    fn new(region_names: &[String]) -> Self {
        Self {
            positions: Vec::new(),
            widths: Vec::new(),
            thicknesses: Vec::new(),
            twists: Vec::new(),
            normals: Vec::new(),
            edges: Vec::new(),
            regions: region_names.iter().map(|k| (k.clone(), Vec::new())).collect(),
            strand_count: 0,
        }
    }

    fn push_strand(
        &mut self,
        pts: &[DVec3],
        w: &[f32],
        th: &[f32],
        tw: &[f32],
        ref_normals: &[DVec3],
        active_regions: &[(String, bool)],
    ) {
        if pts.len() < 2 {
            return;
        }
        let tangents = polyline_tangents(pts);
        let init_n = ref_normals.first().copied();
        let frames = compute_polyline_rmf(pts, init_n);
        let base = self.positions.len();
        for i in 0..pts.len() {
            self.positions.push(pts[i]);
            self.widths.push(w[i]);
            self.thicknesses.push(th[i]);
            self.twists.push(tw[i]);
            // Keep strand normal coherent with parent outward normal orthogonalized to the braided tangent.
            let t = tangents[i];
            let target = ref_normals.get(i).copied().unwrap_or(frames[i].normal);
            let nrm = (target - t * target.dot(t)).try_normalize().unwrap_or(frames[i].normal);
            self.normals.push(nrm);
        }
        for i in 0..(pts.len() - 1) {
            self.edges.push([base + i, base + i + 1]);
            for (name, flag) in active_regions {
                if let Some(mask) = self.regions.get_mut(name) {
                    mask.push(*flag);
                }
            }
        }
        self.strand_count += 1;
    }
}

/// Generates smooth periodic over-under interwoven braid curves from unbranched guide spines.
///
/// Explicitly rejects branched curves (`out_degree >= 2`) or cyclic topologies.
#[allow(
    clippy::too_many_lines,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
pub fn curve_braid(mesh: &Mesh, spec: &BraidSpec) -> Result<(Mesh, BraidReport), String> {
    let pattern = parse_pattern(&spec.pattern)?;
    if !spec.crossings.is_finite() || spec.crossings <= 0.0 {
        return Err("crossings must be finite and positive".into());
    }
    if let Some(w) = spec.width_m
        && (!w.is_finite() || w <= 0.0)
    {
        return Err("width_m must be finite and positive".into());
    }
    if let Some(d) = spec.depth_m
        && (!d.is_finite() || d <= 0.0)
    {
        return Err("depth_m must be finite and positive".into());
    }
    if !spec.taper.is_finite() || !(0.0..=1.0).contains(&spec.taper) {
        return Err("taper must be in [0, 1]".into());
    }
    if !spec.start_u.is_finite()
        || !spec.end_u.is_finite()
        || spec.start_u < 0.0
        || spec.end_u > 1.0
        || spec.end_u <= spec.start_u
    {
        return Err("start_u and end_u must satisfy 0 <= start_u < end_u <= 1".into());
    }
    if !spec.strand_width_scale.is_finite() || spec.strand_width_scale <= 0.0 {
        return Err("strand_width_scale must be finite and positive".into());
    }
    if let Some(s) = spec.samples
        && s < 4
    {
        return Err("samples must be at least 4".into());
    }

    let graph = CurveGraph::from_mesh(mesh)?;
    let chains = graph.unbranched_chains().map_err(|e| format!("curve_braid: {e}"))?;
    let region_names: Vec<String> = graph.edge_regions.keys().cloned().collect();
    let mut builder = StrandBuilder::new(&region_names);

    let min_samples = ((spec.crossings * 8.0).ceil() as usize + 1).max(16);

    for chain in &chains {
        let samples = spec.samples.unwrap_or_else(|| min_samples.max(chain.vertices.len()));
        let spine = sample_spine(&graph, &chain.vertices, samples)?;
        let mean_w = f64::from(spine.widths.iter().copied().sum::<f32>()) / (spine.widths.len().max(1) as f64);
        let amp_x = spec.width_m.unwrap_or_else(|| (mean_w * 0.6).max(0.005));
        let amp_y = spec.depth_m.unwrap_or_else(|| (amp_x * 0.45).max(0.002));
        let active_regions: Vec<(String, bool)> = graph
            .edge_regions
            .iter()
            .map(|(name, mask)| (name.clone(), chain.edge_indices.iter().any(|&ei| mask[ei])))
            .collect();

        let ref_normals: Vec<DVec3> = spine.frames.iter().map(|f| f.normal).collect();
        let active_span = spec.end_u - spec.start_u;
        let ramp = (active_span * 0.12).min(0.1);

        let eval_env = |u: f64| -> f64 {
            let onset = smoothstep(spec.start_u, spec.start_u + ramp, u);
            let tail = smoothstep(spec.end_u - ramp, spec.end_u, u).mul_add(-0.85, 1.0);
            let taper = spec.taper.mul_add(-u, 1.0);
            (onset * tail * taper).max(0.0)
        };

        match pattern {
            BraidPattern::ThreeStrand | BraidPattern::French => {
                // 3-strand periodic Lissajous weave: (A_x * sin(phi), A_y * sin(2*phi))
                // Guaranteed non-zero depth separation sqrt(3)*A_y at every transverse crossing.
                let cycles = spec.crossings * 0.5;
                for strand in 0..3_usize {
                    let phase_k = TAU * (strand as f64) / 3.0;
                    let mut pts = Vec::with_capacity(samples);
                    let mut ws = Vec::with_capacity(samples);
                    let mut thick_vals = Vec::with_capacity(samples);
                    let mut tws = Vec::with_capacity(samples);
                    for i in 0..samples {
                        let u = spine.u_vals[i];
                        let env = eval_env(u);
                        let local_u = ((u - spec.start_u) / active_span).clamp(0.0, 1.0);
                        let phi = (TAU * cycles).mul_add(local_u, phase_k);
                        let x_off = amp_x * env * phi.sin();
                        let y_off = amp_y * env * (2.0 * phi).sin();
                        let f = spine.frames[i];
                        pts.push(spine.positions[i] + f.binormal * x_off + f.normal * y_off);
                        let taper_w = (0.35 * spec.taper).mul_add(-u, 1.0);
                        ws.push(to_f32(
                            (f64::from(spine.widths[i]) * spec.strand_width_scale * taper_w).max(1e-4),
                        ));
                        thick_vals.push(to_f32((f64::from(spine.thicknesses[i]) * 0.75 * taper_w).max(1e-4)));
                        tws.push(spine.twists[i]);
                    }
                    builder.push_strand(&pts, &ws, &thick_vals, &tws, &ref_normals, &active_regions);
                }

                // French braid adds paired lateral feed-in strands merging smoothly into the central weave.
                if matches!(pattern, BraidPattern::French) && spec.feed_pairs > 0 {
                    for pair_idx in 0..spec.feed_pairs {
                        let join_u =
                            active_span.mul_add((pair_idx as f64 + 0.5) / (spec.feed_pairs as f64 + 0.5), spec.start_u);
                        let start_idx = ((join_u * 0.55) * (samples - 1) as f64).floor() as usize;
                        let end_idx = ((active_span.mul_add(0.28, join_u).min(spec.end_u)) * (samples - 1) as f64)
                            .ceil() as usize;
                        let end_idx = end_idx.min(samples - 1).max(start_idx + 2);
                        for side in [-1.0_f64, 1.0_f64] {
                            let len = end_idx - start_idx + 1;
                            let mut pts = Vec::with_capacity(len);
                            let mut ws = Vec::with_capacity(len);
                            let mut thick_vals = Vec::with_capacity(len);
                            let mut tws = Vec::with_capacity(len);
                            let mut norms = Vec::with_capacity(len);
                            for i in start_idx..=end_idx {
                                let t = (i - start_idx) as f64 / (len - 1).max(1) as f64;
                                let merge = smoothstep(0.0, 1.0, t);
                                let u = spine.u_vals[i];
                                let f = spine.frames[i];
                                let outer_lat = side * amp_x * 2.4 * (1.0 - merge);
                                let inner_x = side * amp_x * 0.65 * 0.5f64.mul_add(-merge, 1.0) * (PI * t).cos();
                                let y_off = amp_y * 0.7 * (PI * t).sin();
                                pts.push(spine.positions[i] + f.binormal * (outer_lat + inner_x) + f.normal * y_off);
                                let w_scale = spec.strand_width_scale * 0.75 * 0.25f64.mul_add(-u, 1.0);
                                ws.push(to_f32((f64::from(spine.widths[i]) * w_scale).max(1e-4)));
                                thick_vals.push(to_f32((f64::from(spine.thicknesses[i]) * 0.65).max(1e-4)));
                                tws.push(spine.twists[i]);
                                norms.push(f.normal);
                            }
                            builder.push_strand(&pts, &ws, &thick_vals, &tws, &norms, &active_regions);
                        }
                    }
                }
            }
            BraidPattern::Fishtail => {
                // 4-strand herringbone fishtail weave with odd-symmetric depth harmonic so every
                // pairwise crossing (both adjacent and opposite strands) maintains strict 3D separation.
                let cycles = spec.crossings * 0.5;
                for strand in 0..4_usize {
                    let phase_k = 0.5 * PI * (strand as f64);
                    let mut pts = Vec::with_capacity(samples);
                    let mut ws = Vec::with_capacity(samples);
                    let mut thick_vals = Vec::with_capacity(samples);
                    let mut tws = Vec::with_capacity(samples);
                    for i in 0..samples {
                        let u = spine.u_vals[i];
                        let env = eval_env(u);
                        let local_u = ((u - spec.start_u) / active_span).clamp(0.0, 1.0);
                        let phi = (TAU * cycles).mul_add(local_u, phase_k);
                        let x_off = amp_x * env * 0.15_f64.mul_add((3.0 * phi).cos(), 0.85 * phi.cos());
                        let y_off = amp_y * env * (-0.25_f64).mul_add((3.0 * phi).sin(), 0.75 * phi.sin());
                        let f = spine.frames[i];
                        pts.push(spine.positions[i] + f.binormal * x_off + f.normal * y_off);
                        let taper_w = (0.35 * spec.taper).mul_add(-u, 1.0);
                        ws.push(to_f32(
                            (f64::from(spine.widths[i]) * spec.strand_width_scale * 0.8 * taper_w).max(1e-4),
                        ));
                        thick_vals.push(to_f32((f64::from(spine.thicknesses[i]) * 0.65 * taper_w).max(1e-4)));
                        tws.push(spine.twists[i]);
                    }
                    builder.push_strand(&pts, &ws, &thick_vals, &tws, &ref_normals, &active_regions);
                }
            }
        }
    }

    let out_graph = CurveGraph::from_parts(
        builder.positions,
        builder.widths,
        builder.thicknesses,
        builder.twists,
        builder.normals,
        true,
        builder.edges,
        builder.regions,
    )?;
    let report = BraidReport {
        pattern: spec.pattern.clone(),
        input_chains: chains.len(),
        output_strands: builder.strand_count,
        output_points: out_graph.positions.len(),
        output_edges: out_graph.edges.len(),
    };
    Ok((out_graph.to_mesh()?, report))
}
