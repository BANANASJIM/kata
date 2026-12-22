//! Part-agnostic multi-strand interweaving modifier (3-strand, fishtail, French, Dutch, rope twist, 4-strand).

use std::collections::BTreeMap;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

use glam::DVec3;
use kata_model::{Attribute, Carry, Level, Mesh, Values};
use serde::{Deserialize, Serialize};

use super::rmf::{compute_polyline_rmf, polyline_tangents};
use super::{CurveGraph, EdgeCarryBuilder, PointCarryBuilder, smoothstep, to_f32};

const MIN_LEN: f64 = 1e-9;
const MAX_CURVATURE_AMP: f64 = 0.85;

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
    Dutch,
    RopeTwist,
    FourStrandFlat,
    FourStrandRound,
}

fn parse_pattern(raw: &str) -> Result<BraidPattern, String> {
    match raw {
        "three_strand" | "standard" => Ok(BraidPattern::ThreeStrand),
        "fishtail" => Ok(BraidPattern::Fishtail),
        "french" => Ok(BraidPattern::French),
        "dutch" => Ok(BraidPattern::Dutch),
        "rope_twist" => Ok(BraidPattern::RopeTwist),
        "four_strand_flat" => Ok(BraidPattern::FourStrandFlat),
        "four_strand_round" => Ok(BraidPattern::FourStrandRound),
        other => Err(format!(
            "unknown braid pattern {other:?}; choose 'three_strand', 'fishtail', 'french', 'dutch', \
             'rope_twist', 'four_strand_flat', or 'four_strand_round'"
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
    curvatures: Vec<f64>,
    /// Source vertex pair `(va, vb, alpha)` for carrying custom point attributes.
    src_interp: Vec<(usize, usize, f64)>,
    /// Source edge index for each sample station.
    src_edges: Vec<usize>,
}

fn discrete_curvatures(points: &[DVec3]) -> Vec<f64> {
    let n = points.len();
    if n < 3 {
        return vec![0.0; n];
    }
    let mut raw = vec![0.0_f64; n];
    for i in 1..(n - 1) {
        let e0 = points[i] - points[i - 1];
        let e1 = points[i + 1] - points[i];
        let l0 = e0.length();
        let l1 = e1.length();
        if l0 > MIN_LEN && l1 > MIN_LEN {
            let t0 = e0 / l0;
            let t1 = e1 / l1;
            let chord_turn = (t1 - t0).length(); // Exact 2 * sin(theta / 2).
            raw[i] = chord_turn / f64::midpoint(l0, l1);
        }
    }
    raw[0] = raw[1];
    raw[n - 1] = raw[n - 2];
    // Preserve peaks while smoothing entry into tight bends so cusp clamping never oscillates.
    let mut out = raw.clone();
    for i in 1..(n - 1) {
        let smoothed = 0.25_f64.mul_add(raw[i + 1], 0.5_f64.mul_add(raw[i], 0.25 * raw[i - 1]));
        out[i] = raw[i].max(smoothed);
    }
    out
}

#[allow(clippy::cast_precision_loss)]
fn sample_spine(
    graph: &CurveGraph,
    verts: &[usize],
    edge_indices: &[usize],
    samples: usize,
) -> Result<SampledSpine, String> {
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
    let mut src_interp = Vec::with_capacity(samples);
    let mut src_edges = Vec::with_capacity(samples);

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
        src_interp.push((va, vb, alpha));
        src_edges.push(edge_indices[cur.min(edge_indices.len() - 1)]);
    }

    let init_n = if graph.has_normals && graph.normals[verts[0]].length_squared() > 1e-12 {
        Some(graph.normals[verts[0]])
    } else {
        None
    };
    let frames = compute_polyline_rmf(&positions, init_n);
    let curvatures = discrete_curvatures(&positions);
    Ok(SampledSpine {
        positions,
        widths,
        thicknesses,
        twists,
        u_vals,
        frames,
        curvatures,
        src_interp,
        src_edges,
    })
}

fn existing_structure_id(graph: &CurveGraph, v: usize) -> Option<i32> {
    let attr = graph.extra_point_attrs.get("curve_structure")?;
    if attr.width != 1 {
        return None;
    }
    match &attr.values {
        Values::I32(vals) => vals.get(v).copied(),
        Values::F32(_) => None,
    }
}

struct StrandBuilder {
    positions: Vec<DVec3>,
    widths: Vec<f32>,
    thicknesses: Vec<f32>,
    twists: Vec<f32>,
    normals: Vec<DVec3>,
    edges: Vec<[usize; 2]>,
    regions: BTreeMap<String, Vec<bool>>,
    point_carry: PointCarryBuilder,
    edge_carry: EdgeCarryBuilder,
    curve_groups: Vec<i32>,
    curve_structures: Vec<i32>,
    strand_count: usize,
}

impl StrandBuilder {
    fn new(graph: &CurveGraph) -> Self {
        Self {
            positions: Vec::new(),
            widths: Vec::new(),
            thicknesses: Vec::new(),
            twists: Vec::new(),
            normals: Vec::new(),
            edges: Vec::new(),
            regions: graph.edge_regions.keys().map(|k| (k.clone(), Vec::new())).collect(),
            point_carry: PointCarryBuilder::from_graph(graph),
            edge_carry: EdgeCarryBuilder::from_graph(graph),
            curve_groups: Vec::new(),
            curve_structures: Vec::new(),
            strand_count: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push_strand(
        &mut self,
        graph: &CurveGraph,
        pts: &[DVec3],
        w: &[f32],
        th: &[f32],
        tw: &[f32],
        ref_normals: &[DVec3],
        src_interp: &[(usize, usize, f64)],
        src_edges: &[usize],
        active_regions: &[(String, bool)],
        structure_id: i32,
    ) {
        if pts.len() < 2 {
            return;
        }
        let tangents = polyline_tangents(pts);
        let init_n = ref_normals.first().copied();
        let frames = compute_polyline_rmf(pts, init_n);
        let base = self.positions.len();
        let group_id = i32::try_from(self.strand_count).unwrap_or(i32::MAX);
        for i in 0..pts.len() {
            self.positions.push(pts[i]);
            self.widths.push(w[i]);
            self.thicknesses.push(th[i]);
            self.twists.push(tw[i]);
            let t = tangents[i];
            let target = ref_normals.get(i).copied().unwrap_or(frames[i].normal);
            let nrm = (target - t * target.dot(t)).try_normalize().unwrap_or(frames[i].normal);
            self.normals.push(nrm);
            let (va, vb, alpha) = src_interp[i];
            self.point_carry.push_linear(graph, va, vb, alpha);
            self.curve_groups.push(group_id);
            self.curve_structures.push(structure_id);
        }
        for (i, &src_eid) in src_edges.iter().enumerate().take(pts.len() - 1) {
            self.edges.push([base + i, base + i + 1]);
            self.edge_carry.push_copy(graph, src_eid);
            for (name, flag) in active_regions {
                if let Some(mask) = self.regions.get_mut(name) {
                    mask.push(*flag);
                }
            }
        }
        self.strand_count += 1;
    }
}

/// Evaluates isotropic cusp-prevention scale factor guaranteeing `kappa * radial_amplitude <= 0.85`.
fn cusp_scale(kappa: f64, radial_amplitude: f64) -> f64 {
    let prod = kappa * radial_amplitude;
    if prod > MAX_CURVATURE_AMP {
        MAX_CURVATURE_AMP / prod
    } else {
        1.0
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
    let mut builder = StrandBuilder::new(&graph);

    let min_samples = ((spec.crossings * 8.0).ceil() as usize + 1).max(16);

    for (chain_idx, chain) in chains.iter().enumerate() {
        let samples = spec.samples.unwrap_or_else(|| min_samples.max(chain.vertices.len()));
        let spine = sample_spine(&graph, &chain.vertices, &chain.edge_indices, samples)?;
        let mean_w = f64::from(spine.widths.iter().copied().sum::<f32>()) / (spine.widths.len().max(1) as f64);
        let amp_x = spec.width_m.unwrap_or_else(|| (mean_w * 0.6).max(0.005));
        let default_depth_ratio = match pattern {
            BraidPattern::RopeTwist | BraidPattern::FourStrandRound => 1.0,
            _ => 0.45,
        };
        let amp_y = spec.depth_m.unwrap_or_else(|| (amp_x * default_depth_ratio).max(0.002));
        let active_regions: Vec<(String, bool)> = graph
            .edge_regions
            .iter()
            .map(|(name, mask)| (name.clone(), chain.edge_indices.iter().any(|&ei| mask[ei])))
            .collect();
        let structure_id = existing_structure_id(&graph, chain.vertices[0])
            .unwrap_or_else(|| i32::try_from(chain_idx).unwrap_or(i32::MAX));

        let ref_normals: Vec<DVec3> = spine.frames.iter().map(|f| f.normal).collect();
        let active_span = spec.end_u - spec.start_u;
        let ramp = (active_span * 0.12).min(0.1);

        // Smooth envelope reaching exact 0.0 at both start_u and end_u for clean flared-tail transitions.
        let eval_env = |u: f64| -> f64 {
            let onset = smoothstep(spec.start_u, spec.start_u + ramp, u);
            let tail = 1.0 - smoothstep(spec.end_u - ramp, spec.end_u, u);
            let taper = spec.taper.mul_add(-u, 1.0);
            (onset * tail * taper).max(0.0)
        };

        // Per-station clamped envelope guaranteeing `kappa * amplitude < 0.85` across all strands uniformly.
        let max_base_radius = match pattern {
            BraidPattern::FourStrandRound => 1.35 * amp_x.hypot(amp_y),
            BraidPattern::Dutch => amp_x.hypot(1.35 * amp_y),
            _ => amp_x.hypot(amp_y),
        };
        let station_env: Vec<f64> = (0..samples)
            .map(|i| {
                let env = eval_env(spine.u_vals[i]);
                env * cusp_scale(spine.curvatures[i], max_base_radius * env)
            })
            .collect();

        match pattern {
            BraidPattern::ThreeStrand | BraidPattern::French | BraidPattern::Dutch => {
                // 3-strand periodic Lissajous weave: guaranteed sqrt(3)*A_y depth separation at every crossing.
                // Dutch inverts depth handedness (under-braid) and raises the ridge proudly along +normal.
                let is_dutch = matches!(pattern, BraidPattern::Dutch);
                let depth_sign = if is_dutch { -1.0 } else { 1.0 };
                let ridge_lift = if is_dutch { 0.35 * amp_y } else { 0.0 };
                let cycles = spec.crossings * 0.5;

                let eval_core = |strand: usize, i: usize| -> (f64, f64) {
                    let phase_k = TAU * (strand as f64) / 3.0;
                    let u = spine.u_vals[i];
                    let env = station_env[i];
                    let local_u = ((u - spec.start_u) / active_span).clamp(0.0, 1.0);
                    let phi = (TAU * cycles).mul_add(local_u, phase_k);
                    let x_off = amp_x * env * phi.sin();
                    let y_off = (depth_sign * amp_y).mul_add((2.0 * phi).sin(), ridge_lift) * env;
                    (x_off, y_off)
                };

                for strand in 0..3_usize {
                    let mut pts = Vec::with_capacity(samples);
                    let mut ws = Vec::with_capacity(samples);
                    let mut thick_vals = Vec::with_capacity(samples);
                    let mut tws = Vec::with_capacity(samples);
                    for i in 0..samples {
                        let u = spine.u_vals[i];
                        let (x_off, y_off) = eval_core(strand, i);
                        let f = spine.frames[i];
                        pts.push(spine.positions[i] + f.binormal * x_off + f.normal * y_off);
                        let taper_w = (0.35 * spec.taper).mul_add(-u, 1.0);
                        ws.push(to_f32(
                            (f64::from(spine.widths[i]) * spec.strand_width_scale * taper_w).max(1e-4),
                        ));
                        thick_vals.push(to_f32((f64::from(spine.thicknesses[i]) * 0.75 * taper_w).max(1e-4)));
                        tws.push(spine.twists[i]);
                    }
                    builder.push_strand(
                        &graph,
                        &pts,
                        &ws,
                        &thick_vals,
                        &tws,
                        &ref_normals,
                        &spine.src_interp,
                        &spine.src_edges,
                        &active_regions,
                        structure_id,
                    );
                }

                // French and Dutch braids add paired lateral feed-in strands that terminate cleanly inside
                // the active braid envelope (seated onto a core strand at t = 1 without dangling).
                if matches!(pattern, BraidPattern::French | BraidPattern::Dutch) && spec.feed_pairs > 0 {
                    for pair_idx in 0..spec.feed_pairs {
                        let join_u =
                            active_span.mul_add((pair_idx as f64 + 0.5) / (spec.feed_pairs as f64 + 0.5), spec.start_u);
                        let start_idx = ((join_u * 0.55) * (samples - 1) as f64).floor() as usize;
                        let end_u_clamped = active_span
                            .mul_add(0.24, join_u)
                            .min(0.5_f64.mul_add(-ramp, spec.end_u));
                        let end_idx = (end_u_clamped.max(join_u) * (samples - 1) as f64).ceil() as usize;
                        let end_idx = end_idx.min(samples - 1).max(start_idx + 2);

                        for side in [-1.0_f64, 1.0_f64] {
                            // Choose the core strand on the matching side at `end_idx` so the feed-in tucks
                            // directly into the braid interior without crossing or dangling outside the envelope.
                            let target_strand = (0..3_usize)
                                .max_by(|&a, &b| {
                                    let (xa, _) = eval_core(a, end_idx);
                                    let (xb, _) = eval_core(b, end_idx);
                                    (xa * side).total_cmp(&(xb * side))
                                })
                                .unwrap_or(0);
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
                                let (tx, ty) = eval_core(target_strand, i);
                                let env_i = station_env[i];
                                let entry_x = side * amp_x * 1.9 * cusp_scale(spine.curvatures[i], 1.9 * amp_x);
                                let x_off = (tx - entry_x).mul_add(merge, entry_x);
                                // French feed-ins arc gently over into the weave; Dutch feed-ins tuck cleanly under the raised ridge.
                                let tuck_y = if is_dutch {
                                    (0.25 * amp_y).mul_add(-env_i, ty)
                                } else {
                                    ty
                                };
                                let arc_y = if is_dutch {
                                    0.15 * amp_y * (PI * t).sin()
                                } else {
                                    0.45 * amp_y * (PI * t).sin()
                                };
                                let y_off = tuck_y.mul_add(merge, arc_y * (1.0 - merge));
                                pts.push(spine.positions[i] + f.binormal * x_off + f.normal * y_off);
                                let end_taper = 0.35_f64.mul_add(-smoothstep(0.65, 1.0, t), 1.0);
                                let w_scale = spec.strand_width_scale * 0.72 * end_taper * 0.25_f64.mul_add(-u, 1.0);
                                ws.push(to_f32((f64::from(spine.widths[i]) * w_scale).max(1e-4)));
                                thick_vals.push(to_f32((f64::from(spine.thicknesses[i]) * 0.65 * end_taper).max(1e-4)));
                                tws.push(spine.twists[i]);
                                norms.push(f.normal);
                            }
                            builder.push_strand(
                                &graph,
                                &pts,
                                &ws,
                                &thick_vals,
                                &tws,
                                &norms,
                                &spine.src_interp[start_idx..=end_idx],
                                &spine.src_edges[start_idx..=end_idx],
                                &active_regions,
                                structure_id,
                            );
                        }
                    }
                }
            }
            BraidPattern::Fishtail => {
                let cycles = spec.crossings * 0.5;
                for strand in 0..4_usize {
                    let phase_k = FRAC_PI_2 * (strand as f64);
                    let mut pts = Vec::with_capacity(samples);
                    let mut ws = Vec::with_capacity(samples);
                    let mut thick_vals = Vec::with_capacity(samples);
                    let mut tws = Vec::with_capacity(samples);
                    for i in 0..samples {
                        let u = spine.u_vals[i];
                        let env = station_env[i];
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
                    builder.push_strand(
                        &graph,
                        &pts,
                        &ws,
                        &thick_vals,
                        &tws,
                        &ref_normals,
                        &spine.src_interp,
                        &spine.src_edges,
                        &active_regions,
                        structure_id,
                    );
                }
            }
            BraidPattern::RopeTwist => {
                // 2-strand helical double-twist: strictly diametrically separated at every station.
                let cycles = spec.crossings * 0.5;
                for strand in 0..2_usize {
                    let phase_k = PI * (strand as f64);
                    let mut pts = Vec::with_capacity(samples);
                    let mut ws = Vec::with_capacity(samples);
                    let mut thick_vals = Vec::with_capacity(samples);
                    let mut tws = Vec::with_capacity(samples);
                    for i in 0..samples {
                        let u = spine.u_vals[i];
                        let env = station_env[i];
                        let local_u = ((u - spec.start_u) / active_span).clamp(0.0, 1.0);
                        let phi = (TAU * cycles).mul_add(local_u, phase_k);
                        let x_off = amp_x * env * phi.cos();
                        let y_off = amp_y * env * phi.sin();
                        let f = spine.frames[i];
                        pts.push(spine.positions[i] + f.binormal * x_off + f.normal * y_off);
                        let taper_w = (0.35 * spec.taper).mul_add(-u, 1.0);
                        ws.push(to_f32(
                            (f64::from(spine.widths[i]) * spec.strand_width_scale * 1.15 * taper_w).max(1e-4),
                        ));
                        thick_vals.push(to_f32((f64::from(spine.thicknesses[i]) * 0.85 * taper_w).max(1e-4)));
                        tws.push(spine.twists[i]);
                    }
                    builder.push_strand(
                        &graph,
                        &pts,
                        &ws,
                        &thick_vals,
                        &tws,
                        &ref_normals,
                        &spine.src_interp,
                        &spine.src_edges,
                        &active_regions,
                        structure_id,
                    );
                }
            }
            BraidPattern::FourStrandFlat => {
                // Analytic 4-strand over-under-over flat weave: (A_x * sin(phi), A_y * cos(3 * phi)).
                // Opposite crossings separate by 2*A_y and adjacent crossings separate by sqrt(2)*A_y.
                let cycles = spec.crossings * 0.5;
                for strand in 0..4_usize {
                    let phase_k = FRAC_PI_2 * (strand as f64);
                    let mut pts = Vec::with_capacity(samples);
                    let mut ws = Vec::with_capacity(samples);
                    let mut thick_vals = Vec::with_capacity(samples);
                    let mut tws = Vec::with_capacity(samples);
                    for i in 0..samples {
                        let u = spine.u_vals[i];
                        let env = station_env[i];
                        let local_u = ((u - spec.start_u) / active_span).clamp(0.0, 1.0);
                        let phi = (TAU * cycles).mul_add(local_u, phase_k);
                        let x_off = amp_x * env * phi.sin();
                        let y_off = amp_y * env * (3.0 * phi).cos();
                        let f = spine.frames[i];
                        pts.push(spine.positions[i] + f.binormal * x_off + f.normal * y_off);
                        let taper_w = (0.35 * spec.taper).mul_add(-u, 1.0);
                        ws.push(to_f32(
                            (f64::from(spine.widths[i]) * spec.strand_width_scale * 0.78 * taper_w).max(1e-4),
                        ));
                        thick_vals.push(to_f32((f64::from(spine.thicknesses[i]) * 0.65 * taper_w).max(1e-4)));
                        tws.push(spine.twists[i]);
                    }
                    builder.push_strand(
                        &graph,
                        &pts,
                        &ws,
                        &thick_vals,
                        &tws,
                        &ref_normals,
                        &spine.src_interp,
                        &spine.src_edges,
                        &active_regions,
                        structure_id,
                    );
                }
            }
            BraidPattern::FourStrandRound => {
                // 4-strand cylindrical/round weave: 2 CW + 2 CCW strands with opposite radial breathing
                // guaranteeing >= 0.70 * min(A_x, A_y) separation at every azimuth crossing.
                let cycles = spec.crossings * 0.5;
                let radial_mod = 0.35_f64;
                for strand in 0..4_usize {
                    let is_cw = strand < 2;
                    let pair_offset = PI * ((strand % 2) as f64);
                    let mut pts = Vec::with_capacity(samples);
                    let mut ws = Vec::with_capacity(samples);
                    let mut thick_vals = Vec::with_capacity(samples);
                    let mut tws = Vec::with_capacity(samples);
                    for i in 0..samples {
                        let u = spine.u_vals[i];
                        let env = station_env[i];
                        let local_u = ((u - spec.start_u) / active_span).clamp(0.0, 1.0);
                        let phi = TAU * cycles * local_u;
                        let (theta, breath_sign) = if is_cw {
                            (phi + pair_offset, 1.0)
                        } else {
                            (-phi + FRAC_PI_2 + pair_offset, -1.0)
                        };
                        let r_scale = (breath_sign * radial_mod).mul_add((2.0 * phi).sin(), 1.0);
                        let x_off = amp_x * env * r_scale * theta.cos();
                        let y_off = amp_y * env * r_scale * theta.sin();
                        let f = spine.frames[i];
                        pts.push(spine.positions[i] + f.binormal * x_off + f.normal * y_off);
                        let taper_w = (0.35 * spec.taper).mul_add(-u, 1.0);
                        ws.push(to_f32(
                            (f64::from(spine.widths[i]) * spec.strand_width_scale * 0.78 * taper_w).max(1e-4),
                        ));
                        thick_vals.push(to_f32((f64::from(spine.thicknesses[i]) * 0.70 * taper_w).max(1e-4)));
                        tws.push(spine.twists[i]);
                    }
                    builder.push_strand(
                        &graph,
                        &pts,
                        &ws,
                        &thick_vals,
                        &tws,
                        &ref_normals,
                        &spine.src_interp,
                        &spine.src_edges,
                        &active_regions,
                        structure_id,
                    );
                }
            }
        }
    }

    let mut out_graph = CurveGraph::from_parts(
        builder.positions,
        builder.widths,
        builder.thicknesses,
        builder.twists,
        builder.normals,
        true,
        builder.edges,
        builder.regions,
    )?;
    let (mut extra_point_attrs, morphs, joints, weights) = builder.point_carry.finish();
    let mut extra_edge_attrs = builder.edge_carry.finish();
    if extra_edge_attrs.contains_key("curve_group") {
        let edge_groups: Vec<i32> = out_graph.edges.iter().map(|&[u, _]| builder.curve_groups[u]).collect();
        extra_edge_attrs.insert(
            "curve_group".to_owned(),
            super::EdgeAttr {
                carry: Carry::EdgeSplit,
                width: 1,
                values: Values::I32(edge_groups.into()),
            },
        );
    } else {
        extra_point_attrs.insert(
            "curve_group".to_owned(),
            Attribute {
                level: Level::Point,
                carry: Carry::Majority,
                width: 1,
                values: Values::I32(builder.curve_groups.into()),
                edges: None,
            },
        );
    }
    if !extra_edge_attrs.contains_key("curve_structure") {
        extra_point_attrs.insert(
            "curve_structure".to_owned(),
            Attribute {
                level: Level::Point,
                carry: Carry::Majority,
                width: 1,
                values: Values::I32(builder.curve_structures.into()),
                edges: None,
            },
        );
    }
    out_graph.extra_point_attrs = extra_point_attrs;
    out_graph.extra_edge_attrs = extra_edge_attrs;
    out_graph.morphs = morphs;
    out_graph.joints = joints;
    out_graph.weights = weights;
    out_graph.copy_metadata_from(&graph);

    let report = BraidReport {
        pattern: spec.pattern.clone(),
        input_chains: chains.len(),
        output_strands: builder.strand_count,
        output_points: out_graph.positions.len(),
        output_edges: out_graph.edges.len(),
    };
    Ok((out_graph.to_mesh()?, report))
}
