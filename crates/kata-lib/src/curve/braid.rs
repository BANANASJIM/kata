//! Part-agnostic multi-strand interweaving modifier (3-strand, fishtail, French, Dutch, rope twist, 4-strand).

use std::collections::BTreeMap;
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2, PI, SQRT_2, TAU};

use glam::DVec3;
use kata_model::{Attribute, Carry, Level, Mesh, Values};
use serde::{Deserialize, Serialize};

use super::rmf::{compute_polyline_rmf, orthogonalize_normal, polyline_tangents, sample_catmull_rom_polyline};
use super::{CurveGraph, EdgeCarryBuilder, PointCarryBuilder, cusp_scale, polyline_curvatures, smoothstep, to_f32};

const MIN_LEN: f64 = 1e-9;

fn default_pattern() -> String {
    "three_strand".to_owned()
}
/// Length between two crossings, in widths of the braid.
const PITCH: f64 = 1.5;
const MOST_CROSSINGS: f64 = 400.0;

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
    /// Crossings along the whole braid; `None` is as many as a braid of its width has.
    #[serde(default)]
    pub crossings: Option<f64>,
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
    pub min_strand_clearance_m: f64,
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

fn smoothed_curvatures(points: &[DVec3]) -> Vec<f64> {
    let raw = polyline_curvatures(points);
    let n = raw.len();
    if n < 3 {
        return raw;
    }
    let mut out = raw.clone();
    for i in 1..(n - 1) {
        let smoothed = 0.25_f64.mul_add(raw[i + 1], 0.5_f64.mul_add(raw[i], 0.25 * raw[i - 1]));
        out[i] = raw[i].max(smoothed);
    }
    out
}

fn sample_spine(
    graph: &CurveGraph,
    verts: &[usize],
    edge_indices: &[usize],
    samples: usize,
) -> Result<SampledSpine, String> {
    let orig_pts: Vec<DVec3> = verts.iter().map(|&v| graph.positions[v]).collect();
    let total: f64 = orig_pts.windows(2).map(|pair| pair[0].distance(pair[1])).sum();
    if total <= MIN_LEN {
        return Err("curve_braid: spine has zero length".into());
    }

    // Evaluate spine positions and curvature along a smooth centripetal Catmull-Rom spline so sparse control
    // spines do not concentrate chord turns into spurious curvature spikes at original control vertices.
    let (positions, u_vals, span_interp) = sample_catmull_rom_polyline(&orig_pts, samples);

    let mut widths = Vec::with_capacity(samples);
    let mut thicknesses = Vec::with_capacity(samples);
    let mut twists = Vec::with_capacity(samples);
    let mut src_interp = Vec::with_capacity(samples);

    for &(seg, alpha) in &span_interp {
        let va = verts[seg];
        let vb = verts[seg + 1];
        let a_f = to_f32(alpha);
        widths.push((graph.widths[vb] - graph.widths[va]).mul_add(a_f, graph.widths[va]));
        thicknesses.push((graph.thicknesses[vb] - graph.thicknesses[va]).mul_add(a_f, graph.thicknesses[va]));
        twists.push((graph.twists[vb] - graph.twists[va]).mul_add(a_f, graph.twists[va]));
        src_interp.push((va, vb, alpha));
    }

    // Map each sampled output edge to the original spine edge spanning its longitudinal midpoint.
    let mut orig_u = Vec::with_capacity(orig_pts.len());
    orig_u.push(0.0_f64);
    for pair in orig_pts.windows(2) {
        orig_u.push(orig_u[orig_u.len() - 1] + pair[0].distance(pair[1]) / total);
    }
    if let Some(last) = orig_u.last_mut() {
        *last = 1.0;
    }
    let mut src_edges = Vec::with_capacity(samples.saturating_sub(1));
    let mut cursor = 0_usize;
    for pair in u_vals.windows(2) {
        let mid_u = f64::midpoint(pair[0], pair[1]);
        while cursor + 1 < edge_indices.len() && orig_u[cursor + 1] < mid_u {
            cursor += 1;
        }
        src_edges.push(edge_indices[cursor.min(edge_indices.len() - 1)]);
    }

    let init_n = if graph.has_normals && graph.normals[verts[0]].length_squared() > 1e-12 {
        Some(graph.normals[verts[0]])
    } else {
        None
    };
    let frames = compute_polyline_rmf(&positions, init_n);
    let curvatures = smoothed_curvatures(&positions);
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
        Values::I32(vals) => vals.get(v).copied().filter(|&id| id >= 0),
        Values::F32(_) => None,
    }
}

fn max_existing_structure_id(graph: &CurveGraph) -> Option<i32> {
    let attr = graph.extra_point_attrs.get("curve_structure")?;
    if attr.width != 1 {
        return None;
    }
    match &attr.values {
        Values::I32(vals) => vals.iter().copied().filter(|&id| id >= 0).max(),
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
    braid_strands: Vec<i32>,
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
            braid_strands: Vec::new(),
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
        structure_id: i32,
    ) {
        if pts.len() < 2 {
            return;
        }
        let tangents = polyline_tangents(pts);
        let init_n = ref_normals.first().copied();
        let frames = compute_polyline_rmf(pts, init_n);
        let base = self.positions.len();
        let strand_id = i32::try_from(self.strand_count).unwrap_or(i32::MAX);
        for i in 0..pts.len() {
            self.positions.push(pts[i]);
            self.widths.push(w[i]);
            self.thicknesses.push(th[i]);
            self.twists.push(tw[i]);
            let t = tangents[i];
            let target = ref_normals.get(i).copied().unwrap_or(frames[i].normal);
            let nrm = orthogonalize_normal(target, t).unwrap_or(frames[i].normal);
            self.normals.push(nrm);
            let (va, vb, alpha) = src_interp[i];
            self.point_carry.push_linear(graph, va, vb, alpha);
            self.braid_strands.push(strand_id);
            self.curve_structures.push(structure_id);
        }
        for (i, &src_eid) in src_edges.iter().enumerate().take(pts.len() - 1) {
            self.edges.push([base + i, base + i + 1]);
            self.edge_carry.push_copy(graph, src_eid);
            for (name, mask) in &graph.edge_regions {
                if let Some(dst) = self.regions.get_mut(name) {
                    dst.push(mask[src_eid]);
                }
            }
        }
        self.strand_count += 1;
    }
}

/// How much of the braid is woven at each sample, from 0 at its start to 1 at its end, and how many crossings a braid
/// has with [`PITCH`] widths between them. It is woven more closely the thinner it is.
fn weave(spine: &SampledSpine, spec: &BraidSpec) -> (Vec<f64>, f64) {
    let max_w = f64::from(spine.widths.iter().copied().fold(0.0_f32, f32::max));
    let least = if max_w > MIN_LEN { 0.1 * max_w } else { 0.002 };
    let width = |i: usize| (f64::from(spine.widths[i]) * spec.taper.mul_add(-0.5 * spine.u_vals[i], 1.0)).max(least);
    let mut woven = vec![0.0_f64; spine.u_vals.len()];
    for i in 1..woven.len() {
        let length = spine.positions[i - 1].distance(spine.positions[i]);
        let whole = (spine.u_vals[i] - spine.u_vals[i - 1]).max(MIN_LEN);
        let inside = spine.u_vals[i].min(spec.end_u) - spine.u_vals[i - 1].max(spec.start_u);
        let across = f64::midpoint(width(i - 1), width(i)).max(MIN_LEN);
        woven[i] = woven[i - 1] + length * (inside / whole).max(0.0) / across;
    }
    let total = woven[woven.len() - 1].max(MIN_LEN);
    let crossings = (total / PITCH).clamp(1.0, MOST_CROSSINGS);
    (woven.into_iter().map(|share| share / total).collect(), crossings)
}

/// Minimum crossing separation coefficient (multiplied by `amp_y` or `min(amp_x, amp_y)`) and thickness scale per pattern.
const fn pattern_clearance_params(pattern: BraidPattern) -> (f64, f64, bool) {
    match pattern {
        BraidPattern::ThreeStrand | BraidPattern::French | BraidPattern::Dutch => (1.732_050_8, 0.6, false),
        BraidPattern::Fishtail => (FRAC_1_SQRT_2, 0.52, false),
        BraidPattern::RopeTwist => (2.0, 0.69, false),
        BraidPattern::FourStrandFlat => (SQRT_2, 0.38, false),
        BraidPattern::FourStrandRound => (0.70, 0.51, true),
    }
}

/// Closest parameters `(u, v)` in `[0, 1]^2` and Euclidean distance between segments `(p0, p1)` and `(q0, q1)`.
fn segment_segment_closest(p0: DVec3, p1: DVec3, q0: DVec3, q1: DVec3) -> (f64, f64, f64) {
    let dir1 = p1 - p0;
    let dir2 = q1 - q0;
    let offset = p0 - q0;
    let len1_sq = dir1.length_squared();
    let len2_sq = dir2.length_squared();
    let proj2 = dir2.dot(offset);
    let (param1, param2) = if len1_sq <= MIN_LEN * MIN_LEN && len2_sq <= MIN_LEN * MIN_LEN {
        (0.0, 0.0)
    } else if len1_sq <= MIN_LEN * MIN_LEN {
        (0.0, (proj2 / len2_sq).clamp(0.0, 1.0))
    } else {
        let proj1 = dir1.dot(offset);
        if len2_sq <= MIN_LEN * MIN_LEN {
            ((-proj1 / len1_sq).clamp(0.0, 1.0), 0.0)
        } else {
            let dot12 = dir1.dot(dir2);
            let denom = len1_sq.mul_add(len2_sq, -(dot12 * dot12));
            let mut s_val = if denom > 1e-18 {
                dot12.mul_add(proj2, -(proj1 * len2_sq)) / denom
            } else {
                0.0
            }
            .clamp(0.0, 1.0);
            let t_nom = dot12.mul_add(s_val, proj2);
            let t_val = if t_nom < 0.0 {
                s_val = (-proj1 / len1_sq).clamp(0.0, 1.0);
                0.0
            } else if t_nom > len2_sq {
                s_val = ((dot12 - proj1) / len1_sq).clamp(0.0, 1.0);
                1.0
            } else {
                t_nom / len2_sq
            };
            (s_val, t_val)
        }
    };
    let ca = p0 + dir1 * param1;
    let cb = q0 + dir2 * param2;
    (param1, param2, ca.distance(cb))
}

/// Measures continuous minimum surface-to-surface clearance `|p_a(u) - p_b(v)| - 0.5 * (th_a(u) + th_b(v))`
/// across all active segment pairs `(i, j)` of distinct core strands inside `[u_lo, u_hi]`.
fn measure_core_clearance(core_pts: &[Vec<DVec3>], core_th: &[Vec<f32>], u_vals: &[f64], u_lo: f64, u_hi: f64) -> f64 {
    let k_count = core_pts.len();
    if k_count < 2 || u_vals.len() < 2 {
        return 0.0;
    }
    let active_segs: Vec<usize> = (0..(u_vals.len() - 1))
        .filter(|&i| u_vals[i] >= u_lo && u_vals[i + 1] <= u_hi)
        .collect();
    if active_segs.is_empty() {
        return f64::INFINITY;
    }
    let max_th = core_th.iter().flatten().copied().fold(0.0_f32, f32::max);
    let max_th_f64 = f64::from(max_th);

    let mut min_clr = f64::INFINITY;
    for a in 0..k_count {
        for b in (a + 1)..k_count {
            for &i in &active_segs {
                let p0 = core_pts[a][i];
                let p1 = core_pts[a][i + 1];
                let a_min = p0.min(p1);
                let a_max = p0.max(p1);
                let first_th0 = f64::from(core_th[a][i]);
                let first_th1 = f64::from(core_th[a][i + 1]);
                for &j in &active_segs {
                    let q0 = core_pts[b][j];
                    let q1 = core_pts[b][j + 1];
                    if min_clr.is_finite() {
                        let b_min = q0.min(q1);
                        let b_max = q0.max(q1);
                        let gap = (a_min - b_max).max(b_min - a_max).max(DVec3::ZERO);
                        if gap.length() - max_th_f64 >= min_clr {
                            continue;
                        }
                    }
                    let (s, t, dist) = segment_segment_closest(p0, p1, q0, q1);
                    let first_th = (first_th1 - first_th0).mul_add(s, first_th0);
                    let other_th0 = f64::from(core_th[b][j]);
                    let other_th1 = f64::from(core_th[b][j + 1]);
                    let other_th = (other_th1 - other_th0).mul_add(t, other_th0);
                    min_clr = min_clr.min(dist - f64::midpoint(first_th, other_th));
                }
            }
        }
    }
    min_clr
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
    if spec
        .crossings
        .is_some_and(|crossings| !crossings.is_finite() || crossings <= 0.0)
    {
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

    let mut graph = CurveGraph::from_mesh(mesh)?;
    graph.sink_to_middle();
    let chains = graph.unbranched_chains().map_err(|e| format!("curve_braid: {e}"))?;
    let mut builder = StrandBuilder::new(&graph);

    let mut next_fresh_struct_id = max_existing_structure_id(&graph).map_or(0_i32, |m| m.saturating_add(1));
    let mut global_min_clearance = f64::INFINITY;
    let (sep_coeff, th_scale, is_round) = pattern_clearance_params(pattern);

    for chain in &chains {
        let active_span = spec.end_u - spec.start_u;
        let crossings = match spec.crossings {
            Some(crossings) => crossings,
            None => weave(&sample_spine(&graph, &chain.vertices, &chain.edge_indices, 64)?, spec).1,
        };
        let min_samples = ((crossings * 8.0).ceil() as usize + 1).max(16);
        let samples = spec.samples.unwrap_or_else(|| min_samples.max(chain.vertices.len()));
        let spine = sample_spine(&graph, &chain.vertices, &chain.edge_indices, samples)?;
        let mean_w = f64::from(spine.widths.iter().copied().sum::<f32>()) / (spine.widths.len().max(1) as f64);
        let max_th = f64::from(spine.thicknesses.iter().copied().fold(0.0_f32, f32::max));
        // Thickness-aware minimum weave amplitude so core strands maintain positive surface clearance at crossings.
        let min_sep_amp = (max_th * th_scale * 1.35) / sep_coeff;
        let default_amp_x = if is_round {
            (mean_w * 0.3).max(min_sep_amp).max(0.002)
        } else {
            (mean_w * 0.3).max(0.002)
        };
        let amp_x = spec.width_m.unwrap_or(default_amp_x);
        let default_depth_ratio = if is_round { 1.0 } else { 0.45 };
        let amp_y = spec
            .depth_m
            .unwrap_or_else(|| (amp_x * default_depth_ratio).max(min_sep_amp).max(0.002));

        let structure_id = existing_structure_id(&graph, chain.vertices[0]).unwrap_or_else(|| {
            let id = next_fresh_struct_id;
            next_fresh_struct_id = next_fresh_struct_id.saturating_add(1);
            id
        });

        let ref_normals: Vec<DVec3> = spine.frames.iter().map(|f| f.normal).collect();
        let ramp = (active_span * 0.12).min(0.1);

        // Smooth envelope reaching exact 0.0 at both start_u and end_u for clean flared-tail transitions.
        let eval_env = |u: f64| -> f64 {
            let onset = smoothstep(spec.start_u, spec.start_u + ramp, u);
            let tail = 1.0 - smoothstep(spec.end_u - ramp, spec.end_u, u);
            let taper = spec.taper.mul_add(-u, 1.0);
            (onset * tail * taper).max(0.0)
        };

        // Without a width or depth of its own a braid is as wide and as deep as its curve at every place.
        let local_x: Vec<f64> = (0..samples)
            .map(|i| match spec.width_m {
                None if mean_w > MIN_LEN => amp_x * f64::from(spine.widths[i]) / mean_w,
                _ => amp_x,
            })
            .collect();
        let local_y: Vec<f64> = (0..samples)
            .map(|i| match spec.depth_m {
                None if max_th > MIN_LEN => amp_y * f64::from(spine.thicknesses[i]) / max_th,
                _ => amp_y,
            })
            .collect();
        // Per-station clamped envelope guaranteeing `kappa * amplitude < 0.85` across all strands uniformly.
        let station_env: Vec<f64> = (0..samples)
            .map(|i| {
                let env = eval_env(spine.u_vals[i]);
                let radius = match pattern {
                    BraidPattern::FourStrandRound => 1.35 * local_x[i].hypot(local_y[i]),
                    BraidPattern::Dutch => local_x[i].hypot(1.35 * local_y[i]),
                    _ => local_x[i].hypot(local_y[i]),
                };
                env * cusp_scale(spine.curvatures[i], radius * env)
            })
            .collect();

        let (woven, _) = weave(&spine, spec);

        let mut core_pts_chain: Vec<Vec<DVec3>> = Vec::new();
        let mut core_th_chain: Vec<Vec<f32>> = Vec::new();

        match pattern {
            BraidPattern::ThreeStrand | BraidPattern::French | BraidPattern::Dutch => {
                // 3-strand periodic Lissajous weave: guaranteed sqrt(3)*A_y depth separation at every crossing.
                // Dutch inverts depth handedness (under-braid) and raises the ridge proudly along +normal.
                let is_dutch = matches!(pattern, BraidPattern::Dutch);
                let depth_sign: f64 = if is_dutch { -1.0 } else { 1.0 };
                let ridge_lift = if is_dutch { 0.35 } else { 0.0 };
                let cycles = crossings * 0.5;

                let eval_core = |strand: usize, i: usize| -> (f64, f64) {
                    let phase_k = TAU * (strand as f64) / 3.0;
                    let env = station_env[i];
                    let local_u = woven[i];
                    let phi = (TAU * cycles).mul_add(local_u, phase_k);
                    let x_off = local_x[i] * env * phi.sin();
                    let y_off = depth_sign.mul_add((2.0 * phi).sin(), ridge_lift) * local_y[i] * env;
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
                        let taper_th = spec.taper.mul_add(-u, 1.0).max(0.15);
                        ws.push(to_f32(
                            (f64::from(spine.widths[i]) * spec.strand_width_scale * taper_w).max(1e-4),
                        ));
                        thick_vals.push(to_f32(
                            (f64::from(spine.thicknesses[i]) * th_scale * taper_th).max(1e-4),
                        ));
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
                        structure_id,
                    );
                    core_pts_chain.push(pts);
                    core_th_chain.push(thick_vals);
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
                                let entry_x =
                                    side * local_x[i] * 1.9 * cusp_scale(spine.curvatures[i], 1.9 * local_x[i]);
                                let x_off = (tx - entry_x).mul_add(merge, entry_x);
                                let tuck_y = if is_dutch {
                                    (0.25 * local_y[i]).mul_add(-env_i, ty)
                                } else {
                                    ty
                                };
                                let arc_y = if is_dutch {
                                    0.15 * local_y[i] * (PI * t).sin()
                                } else {
                                    0.45 * local_y[i] * (PI * t).sin()
                                };
                                let y_off = tuck_y.mul_add(merge, arc_y * (1.0 - merge));
                                pts.push(spine.positions[i] + f.binormal * x_off + f.normal * y_off);
                                let end_taper = 0.35_f64.mul_add(-smoothstep(0.65, 1.0, t), 1.0);
                                let w_scale = spec.strand_width_scale * 0.72 * end_taper * 0.25_f64.mul_add(-u, 1.0);
                                ws.push(to_f32((f64::from(spine.widths[i]) * w_scale).max(1e-4)));
                                thick_vals.push(to_f32((f64::from(spine.thicknesses[i]) * 0.48 * end_taper).max(1e-4)));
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
                                &spine.src_edges[start_idx..end_idx],
                                structure_id,
                            );
                        }
                    }
                }
            }
            BraidPattern::Fishtail => {
                let cycles = crossings * 0.5;
                for strand in 0..4_usize {
                    let phase_k = FRAC_PI_2 * (strand as f64);
                    let mut pts = Vec::with_capacity(samples);
                    let mut ws = Vec::with_capacity(samples);
                    let mut thick_vals = Vec::with_capacity(samples);
                    let mut tws = Vec::with_capacity(samples);
                    for i in 0..samples {
                        let u = spine.u_vals[i];
                        let env = station_env[i];
                        let local_u = woven[i];
                        let phi = (TAU * cycles).mul_add(local_u, phase_k);
                        let x_off = local_x[i] * env * 0.15_f64.mul_add((3.0 * phi).cos(), 0.85 * phi.cos());
                        let y_off = local_y[i] * env * (-0.25_f64).mul_add((3.0 * phi).sin(), 0.75 * phi.sin());
                        let f = spine.frames[i];
                        pts.push(spine.positions[i] + f.binormal * x_off + f.normal * y_off);
                        let taper_w = (0.35 * spec.taper).mul_add(-u, 1.0);
                        let taper_th = spec.taper.mul_add(-u, 1.0).max(0.15);
                        ws.push(to_f32(
                            (f64::from(spine.widths[i]) * spec.strand_width_scale * 0.8 * taper_w).max(1e-4),
                        ));
                        thick_vals.push(to_f32(
                            (f64::from(spine.thicknesses[i]) * th_scale * taper_th).max(1e-4),
                        ));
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
                        structure_id,
                    );
                    core_pts_chain.push(pts);
                    core_th_chain.push(thick_vals);
                }
            }
            BraidPattern::RopeTwist => {
                // 2-strand helical double-twist: strictly diametrically separated at every station.
                let cycles = crossings * 0.5;
                for strand in 0..2_usize {
                    let phase_k = PI * (strand as f64);
                    let mut pts = Vec::with_capacity(samples);
                    let mut ws = Vec::with_capacity(samples);
                    let mut thick_vals = Vec::with_capacity(samples);
                    let mut tws = Vec::with_capacity(samples);
                    for i in 0..samples {
                        let u = spine.u_vals[i];
                        let env = station_env[i];
                        let local_u = woven[i];
                        let phi = (TAU * cycles).mul_add(local_u, phase_k);
                        let x_off = local_x[i] * env * phi.cos();
                        let y_off = local_y[i] * env * phi.sin();
                        let f = spine.frames[i];
                        pts.push(spine.positions[i] + f.binormal * x_off + f.normal * y_off);
                        let taper_w = (0.35 * spec.taper).mul_add(-u, 1.0);
                        let taper_th = spec.taper.mul_add(-u, 1.0).max(0.15);
                        ws.push(to_f32(
                            (f64::from(spine.widths[i]) * spec.strand_width_scale * 1.15 * taper_w).max(1e-4),
                        ));
                        thick_vals.push(to_f32(
                            (f64::from(spine.thicknesses[i]) * th_scale * taper_th).max(1e-4),
                        ));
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
                        structure_id,
                    );
                    core_pts_chain.push(pts);
                    core_th_chain.push(thick_vals);
                }
            }
            BraidPattern::FourStrandFlat => {
                // Analytic 4-strand over-under-over flat weave: (A_x * sin(phi), A_y * cos(3 * phi)).
                let cycles = crossings * 0.5;
                for strand in 0..4_usize {
                    let phase_k = FRAC_PI_2 * (strand as f64);
                    let mut pts = Vec::with_capacity(samples);
                    let mut ws = Vec::with_capacity(samples);
                    let mut thick_vals = Vec::with_capacity(samples);
                    let mut tws = Vec::with_capacity(samples);
                    for i in 0..samples {
                        let u = spine.u_vals[i];
                        let env = station_env[i];
                        let local_u = woven[i];
                        let phi = (TAU * cycles).mul_add(local_u, phase_k);
                        let x_off = local_x[i] * env * phi.sin();
                        let y_off = local_y[i] * env * (3.0 * phi).cos();
                        let f = spine.frames[i];
                        pts.push(spine.positions[i] + f.binormal * x_off + f.normal * y_off);
                        let taper_w = (0.35 * spec.taper).mul_add(-u, 1.0);
                        let taper_th = spec.taper.mul_add(-u, 1.0).max(0.15);
                        ws.push(to_f32(
                            (f64::from(spine.widths[i]) * spec.strand_width_scale * 0.78 * taper_w).max(1e-4),
                        ));
                        thick_vals.push(to_f32(
                            (f64::from(spine.thicknesses[i]) * th_scale * taper_th).max(1e-4),
                        ));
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
                        structure_id,
                    );
                    core_pts_chain.push(pts);
                    core_th_chain.push(thick_vals);
                }
            }
            BraidPattern::FourStrandRound => {
                // 4-strand cylindrical/round weave: 2 CW + 2 CCW strands with opposite radial breathing.
                let cycles = crossings * 0.5;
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
                        let local_u = woven[i];
                        let phi = TAU * cycles * local_u;
                        let (theta, breath_sign) = if is_cw {
                            (phi + pair_offset, 1.0)
                        } else {
                            (-phi + FRAC_PI_2 + pair_offset, -1.0)
                        };
                        let r_scale = (breath_sign * radial_mod).mul_add((2.0 * phi).sin(), 1.0);
                        let x_off = local_x[i] * env * r_scale * theta.cos();
                        let y_off = local_y[i] * env * r_scale * theta.sin();
                        let f = spine.frames[i];
                        pts.push(spine.positions[i] + f.binormal * x_off + f.normal * y_off);
                        let taper_w = (0.35 * spec.taper).mul_add(-u, 1.0);
                        let taper_th = spec.taper.mul_add(-u, 1.0).max(0.15);
                        ws.push(to_f32(
                            (f64::from(spine.widths[i]) * spec.strand_width_scale * 0.78 * taper_w).max(1e-4),
                        ));
                        thick_vals.push(to_f32(
                            (f64::from(spine.thicknesses[i]) * th_scale * taper_th).max(1e-4),
                        ));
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
                        structure_id,
                    );
                    core_pts_chain.push(pts);
                    core_th_chain.push(thick_vals);
                }
            }
        }

        let chain_clr = measure_core_clearance(
            &core_pts_chain,
            &core_th_chain,
            &spine.u_vals,
            spec.start_u + ramp,
            spec.end_u - ramp,
        );
        if chain_clr.is_finite() {
            global_min_clearance = global_min_clearance.min(chain_clr);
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
    let extra_edge_attrs = builder.edge_carry.finish();
    // Write braid member index into `curve_member` without clobbering input `curve_group`.
    extra_point_attrs.insert(
        "curve_member".to_owned(),
        Attribute {
            level: Level::Point,
            carry: Carry::Majority,
            width: 1,
            values: Values::I32(builder.braid_strands.into()),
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
        min_strand_clearance_m: if global_min_clearance.is_finite() {
            global_min_clearance
        } else {
            0.0
        },
    };
    Ok((out_graph.to_mesh()?, report))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn measure_core_clearance_detects_cross_index_segment_intersection() {
        // Two strands crossing at (0.5, 0.5, 0) at DIFFERENT longitudinal parameters:
        // strand A runs (0, 0, 0) -> (1, 1, 0), strand B runs (0, 1, 0) -> (1, 0, 0) with staggered u.
        // Matched indices are always >= 0.5 apart, yet the segments intersect with distance 0.0!
        let strand_a = vec![
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(0.25, 0.25, 0.0),
            DVec3::new(0.75, 0.75, 0.0),
            DVec3::new(1.0, 1.0, 0.0),
        ];
        let strand_b = vec![
            DVec3::new(0.0, 1.0, 0.0),
            DVec3::new(0.75, 0.25, 0.0),
            DVec3::new(0.25, 0.75, 0.0),
            DVec3::new(1.0, 0.0, 0.0),
        ];
        let u_vals = vec![0.0, 0.25, 0.75, 1.0];
        let th = vec![vec![0.01_f32; 4], vec![0.01_f32; 4]];
        let clr = measure_core_clearance(&[strand_a, strand_b], &th, &u_vals, 0.0, 1.0);
        assert!(
            (clr - (-0.01)).abs() < 1e-6,
            "expected -0.01 penetration from continuous segment intersection, got {clr}"
        );
    }
}
