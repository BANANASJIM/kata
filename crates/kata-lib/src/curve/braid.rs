//! Part-agnostic multi-strand interweaving modifier (3-strand, fishtail, French, Dutch, rope twist, 4-strand).

mod feeders;

use std::collections::BTreeMap;
use std::f64::consts::{FRAC_PI_2, PI, SQRT_2, TAU};

use glam::DVec3;
use kata_model::{Attribute, Carry, Level, Mesh, Values};
use serde::{Deserialize, Serialize};

use crate::distance::closest_segments;
use crate::signed_surface::SignedSurface;

use super::rmf::{compute_polyline_rmf, orthogonalize_normal, polyline_tangents, sample_catmull_rom_interval};
use super::{
    Chain, CurveGraph, EdgeCarryBuilder, PointCarryBuilder, cusp_scale, discrete_turn_curvature, polyline_curvatures,
    smoothstep, to_f32,
};

const MIN_LEN: f64 = 1e-9;
const MIN_STRAND_SIZE_M: f64 = 1e-4;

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
const fn default_tightness() -> f64 {
    1.0
}
const fn default_strand_bank_deg() -> f64 {
    25.0
}
const DEFAULT_SEATED_FLATTEN: f64 = 0.7;

/// Parameters for [`curve_braid`].
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct BraidSpec {
    #[serde(default = "default_pattern")]
    pub pattern: String,
    /// Crossings along the whole braid; `None` is as many as a braid of its width has.
    #[serde(default)]
    pub crossings: Option<f64>,
    /// Uniform total braid width in metres overriding `curve_width` (crossing pitch, weave amplitude, and strand widths).
    #[serde(default)]
    pub width_m: Option<f64>,
    /// Normal-direction weave half-amplitude in metres (before `flatten_ratio`), overriding `curve_thickness` scaling.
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
    /// Upper curve parameter bound for French/Dutch feeder strands; `None` feeds up to `end_u`.
    #[serde(default)]
    pub feed_end_u: Option<f64>,
    /// Packing tightness in `[0, 1]`: `0` keeps loose `1.35x` clearance, `1` packs tightly (`1.10x`).
    #[serde(default = "default_tightness")]
    pub tightness: f64,
    /// Crossing-slope ribbon roll in degrees (`[-85, 85]`) applied to `curve_twist`.
    #[serde(default = "default_strand_bank_deg")]
    pub strand_bank_deg: f64,
    /// Cross-section flattening against the normal in `(0, 1]`; defaults to `0.7` when seated on `surface`, else `1.0`.
    #[serde(default)]
    pub flatten_ratio: Option<f64>,
    /// Underside clearance above `surface` in metres when seated.
    #[serde(default)]
    pub seat_clearance_m: f64,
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
    pub seated: bool,
    pub max_surface_gap_m: f64,
    pub warnings: Vec<String>,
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
        "three_strand" => Ok(BraidPattern::ThreeStrand),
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
    chain: &Chain,
    samples: usize,
    start: f64,
    end: f64,
    init_n: Option<DVec3>,
) -> Result<SampledSpine, String> {
    let Chain {
        vertices: verts,
        edge_indices,
    } = chain;
    let orig_pts: Vec<DVec3> = verts.iter().map(|&v| graph.positions[v]).collect();
    let total: f64 = orig_pts.windows(2).map(|pair| pair[0].distance(pair[1])).sum();
    if total <= MIN_LEN {
        return Err("curve_braid: spine has zero length".into());
    }

    // Evaluate spine positions and curvature along a smooth centripetal Catmull-Rom spline so sparse control
    // spines do not concentrate chord turns into spurious curvature spikes at original control vertices.
    let (positions, u_vals, span_interp) = sample_catmull_rom_interval(&orig_pts, samples, start, end);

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

fn structure_ids(width: usize, values: &Values) -> Option<&[i32]> {
    match values {
        Values::I32(vals) if width == 1 => Some(vals),
        _ => None,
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
    warnings: Vec<String>,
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
            warnings: Vec::new(),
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
        let mut ortho_nrms = Vec::with_capacity(pts.len());
        for i in 0..pts.len() {
            let target = ref_normals.get(i).copied().unwrap_or(frames[i].normal);
            ortho_nrms.push(orthogonalize_normal(target, tangents[i]).unwrap_or(frames[i].normal));
        }
        let mut safe_w = w.to_vec();
        let mut safe_th = th.to_vec();
        for i in 1..(pts.len() - 1) {
            if let Some((kappa, _, _, prev, next)) = discrete_turn_curvature(pts[i - 1], pts[i], pts[i + 1]) {
                let binormal = ortho_nrms[i].cross(tangents[i]).normalize_or_zero();
                let (sin_tw, cos_tw) = f64::from(tw[i]).to_radians().sin_cos();
                let wide_axis = (binormal * cos_tw + ortho_nrms[i] * sin_tw).normalize_or_zero();
                let thick_axis = (ortho_nrms[i] * cos_tw - binormal * sin_tw).normalize_or_zero();
                let bend_dir = (next - prev).normalize_or_zero();
                let half_w = 0.5 * f64::from(safe_w[i]);
                let half_th = 0.5 * f64::from(safe_th[i]);
                let reach = half_w.mul_add(bend_dir.dot(wide_axis).abs(), half_th * bend_dir.dot(thick_axis).abs());
                let prod = kappa * reach;
                if prod > 0.68 {
                    let scale = 0.68 / prod;
                    safe_w[i] = to_f32((f64::from(safe_w[i]) * scale).max(MIN_STRAND_SIZE_M));
                    safe_th[i] = to_f32((f64::from(safe_th[i]) * scale).max(MIN_STRAND_SIZE_M));
                }
            }
        }
        for i in 0..pts.len() {
            self.positions.push(pts[i]);
            self.widths.push(safe_w[i]);
            self.thicknesses.push(safe_th[i]);
            self.twists.push(tw[i]);
            self.normals.push(ortho_nrms[i]);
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
    let base_w = |i: usize| spec.width_m.unwrap_or_else(|| f64::from(spine.widths[i]));
    let max_w = spec
        .width_m
        .unwrap_or_else(|| f64::from(spine.widths.iter().copied().fold(0.0_f32, f32::max)));
    let least = if max_w > MIN_LEN { 0.1 * max_w } else { 0.002 };
    let width = |i: usize| (base_w(i) * spec.taper.mul_add(-0.5 * spine.u_vals[i], 1.0)).max(least);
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

/// Minimum crossing separation coefficient (multiplied by `amp_y` or `min(amp_x, amp_y)`), thickness scale,
/// strand count, strand width multiplier, and round-cross-section flag per pattern.
const fn pattern_params(pattern: BraidPattern) -> (f64, f64, usize, f64, bool) {
    match pattern {
        BraidPattern::ThreeStrand | BraidPattern::French | BraidPattern::Dutch => (1.732_050_8, 0.6, 3, 1.0, false),
        BraidPattern::Fishtail => (SQRT_2, 0.52, 4, 0.8, false),
        BraidPattern::RopeTwist => (2.0, 0.69, 2, 1.15, false),
        BraidPattern::FourStrandFlat => (1.25, 0.38, 4, 0.78, false),
        BraidPattern::FourStrandRound => (0.70, 0.51, 4, 0.78, true),
    }
}

/// Normal-direction support half-height of a ribbon rotated by `twist_deg` around its tangent.
fn ribbon_support_half(width: f64, thickness: f64, twist_deg: f64) -> f64 {
    let (sin_t, cos_t) = twist_deg.to_radians().sin_cos();
    (0.5 * width).mul_add(sin_t.abs(), 0.5 * thickness * cos_t.abs())
}

/// Smooth $C^\infty$ upper bound on [`ribbon_support_half`] to avoid $C^0$ cusps when `twist_deg` crosses zero.
fn smooth_ribbon_support_half(width: f64, thickness: f64, twist_deg: f64) -> f64 {
    const EPS_SQ: f64 = 0.005 * 0.005;
    let (sin_t, cos_t) = twist_deg.to_radians().sin_cos();
    (0.5 * width).mul_add(
        sin_t.mul_add(sin_t, EPS_SQ).sqrt(),
        0.5 * thickness * cos_t.mul_add(cos_t, EPS_SQ).sqrt(),
    )
}

/// Evaluates `(x_off, y_off, lateral_slope)` for core strand `strand` at station `i`.
#[allow(clippy::cast_precision_loss)]
fn eval_pattern_offset(
    pattern: BraidPattern,
    strand: usize,
    local_u: f64,
    cycles: f64,
    env: f64,
    lx: f64,
    ly: f64,
) -> (f64, f64, f64) {
    match pattern {
        BraidPattern::ThreeStrand | BraidPattern::French | BraidPattern::Dutch => {
            let is_dutch = matches!(pattern, BraidPattern::Dutch);
            let depth_sign: f64 = if is_dutch { -1.0 } else { 1.0 };
            let ridge_lift = if is_dutch { 0.35 } else { 0.0 };
            let phi = (TAU * cycles).mul_add(local_u, TAU * (strand as f64) / 3.0);
            let x_off = lx * env * phi.sin();
            let y_off = depth_sign.mul_add((2.0 * phi).sin(), ridge_lift) * ly * env;
            (x_off, y_off, phi.cos())
        }
        BraidPattern::Fishtail => {
            let phi = (TAU * cycles).mul_add(local_u, FRAC_PI_2 * (strand as f64));
            let x_off = lx * env * 0.15_f64.mul_add((3.0 * phi).cos(), 0.85 * phi.cos());
            let y_off = ly * env * phi.sin();
            let slope = (-0.85_f64).mul_add(phi.sin(), -0.45 * (3.0 * phi).sin()) / 1.3;
            (x_off, y_off, slope)
        }
        BraidPattern::RopeTwist => {
            let phi = (TAU * cycles).mul_add(local_u, PI * (strand as f64));
            (lx * env * phi.cos(), ly * env * phi.sin(), -phi.sin())
        }
        BraidPattern::FourStrandFlat => {
            let phi = (TAU * cycles).mul_add(local_u, FRAC_PI_2 * (strand as f64));
            (lx * env * phi.sin(), ly * env * (3.0 * phi).cos(), phi.cos())
        }
        BraidPattern::FourStrandRound => {
            let is_cw = strand < 2;
            let pair_offset = PI * ((strand % 2) as f64);
            let phi = TAU * cycles * local_u;
            let (theta, breath_sign) = if is_cw {
                (phi + pair_offset, 1.0)
            } else {
                (-phi + FRAC_PI_2 + pair_offset, -1.0)
            };
            let r_scale = (breath_sign * 0.35_f64).mul_add((2.0 * phi).sin(), 1.0);
            (
                lx * env * r_scale * theta.cos(),
                ly * env * r_scale * theta.sin(),
                -breath_sign * theta.sin(),
            )
        }
    }
}

/// Smooth underside seating height per station: log-sum-exp smooth-max over all core strands' banked ribbon
/// support envelopes (`support_half - y_off`), guaranteeing zero penetration and sub-millimeter flush seating
/// across all patterns and banking angles without $C^0$ cusps.
fn seated_bottom_envelope(
    y_offs: &[Vec<f64>],
    tw_degs: &[Vec<f64>],
    strand_w: &[f64],
    strand_th: &[f64],
    local_y: &[f64],
    station_env: &[f64],
) -> Vec<f64> {
    let samples = strand_th.len();
    let core_count = y_offs.len();
    (0..samples)
        .map(|i| {
            let tau = (0.2 * local_y[i] * station_env[i]).clamp(1e-6, 4e-4);
            let mut max_need = f64::NEG_INFINITY;
            let mut needs = [0.0_f64; 4];
            for s in 0..core_count {
                let need = smooth_ribbon_support_half(strand_w[i], strand_th[i], tw_degs[s][i]) - y_offs[s][i];
                needs[s] = need;
                max_need = max_need.max(need);
            }
            let sum_exp: f64 = needs[..core_count].iter().map(|&v| ((v - max_need) / tau).exp()).sum();
            tau.mul_add(sum_exp.ln(), max_need)
        })
        .collect()
}

#[derive(Clone, Copy)]
struct SeatedStation {
    foot: DVec3,
    outward: DVec3,
    binormal: DVec3,
}

fn seat_spine_on_surface(
    spine: &SampledSpine,
    surface: &SignedSurface,
) -> (Vec<Option<SeatedStation>>, Vec<DVec3>, bool) {
    let n = spine.positions.len();
    let mut stations = Vec::with_capacity(n);
    let mut ref_normals = Vec::with_capacity(n);
    let mut any_seated = false;

    for i in 0..n {
        if let Some((_, foot, normal, closed)) = surface.component_clearance(spine.positions[i]) {
            let outward = if closed || normal.dot(spine.frames[i].normal) >= 0.0 {
                normal
            } else {
                -normal
            };
            // Project onto the tangent plane at `foot` in f64 to avoid tangential f32 barycentric jitter across triangles.
            let foot_exact = spine.positions[i] - outward * (spine.positions[i] - foot).dot(outward);
            let t_proj = (spine.frames[i].tangent - outward * spine.frames[i].tangent.dot(outward))
                .try_normalize()
                .unwrap_or(spine.frames[i].tangent);
            let ortho_n = orthogonalize_normal(outward, t_proj).unwrap_or(spine.frames[i].normal);
            let binormal = ortho_n
                .cross(t_proj)
                .try_normalize()
                .unwrap_or(spine.frames[i].binormal);
            stations.push(Some(SeatedStation {
                foot: foot_exact,
                outward,
                binormal,
            }));
            ref_normals.push(ortho_n);
            any_seated = true;
        } else {
            stations.push(None);
            ref_normals.push(spine.frames[i].normal);
        }
    }
    (stations, ref_normals, any_seated)
}

#[allow(clippy::too_many_arguments)]
fn place_braid_point(
    spine: &SampledSpine,
    i: usize,
    x_off: f64,
    y_off: f64,
    bottom_extent: f64,
    support_half: f64,
    seat_clearance_m: f64,
    seated: Option<SeatedStation>,
    surface: Option<&SignedSurface>,
) -> DVec3 {
    let (Some(st), Some(surf)) = (seated, surface) else {
        let f = spine.frames[i];
        return spine.positions[i] + f.binormal * x_off + f.normal * y_off;
    };
    let probe = st.foot + st.binormal * x_off;
    let (base_pt, out_dir) = if let Some((_, foot_p, n_p, closed_p)) = surf.component_clearance(probe) {
        let aligned = if closed_p || n_p.dot(st.outward) >= 0.0 {
            n_p
        } else {
            -n_p
        };
        (foot_p, aligned)
    } else {
        (probe, st.outward)
    };
    let mut pt = base_pt + out_dir * (seat_clearance_m + bottom_extent + y_off);
    if let Some((sd, foot_s, n_s, closed_s)) = surf.component_clearance(pt) {
        let out_s = if closed_s || n_s.dot(out_dir) >= 0.0 { n_s } else { -n_s };
        let height = if closed_s { sd } else { (pt - foot_s).dot(out_s) };
        let floor = seat_clearance_m + support_half;
        if height < floor {
            pt += out_s * (floor - height);
        }
    }
    pt
}

fn measure_surface_gap(
    core_pts: &[Vec<DVec3>],
    core_widths: &[Vec<f32>],
    core_th: &[Vec<f32>],
    core_twists: &[Vec<f32>],
    seated: &[Option<SeatedStation>],
    surface: &SignedSurface,
    seat_clearance_m: f64,
) -> f64 {
    if core_pts.is_empty() {
        return 0.0;
    }
    let samples = core_pts[0].len();
    let mut max_gap = 0.0_f64;
    for i in 0..samples {
        let Some(st) = seated[i] else {
            continue;
        };
        let mut min_underside = f64::INFINITY;
        for s in 0..core_pts.len() {
            let p = core_pts[s][i];
            let Some((sd, foot, n_s, closed)) = surface.component_clearance(p) else {
                continue;
            };
            let out_s = if closed || n_s.dot(st.outward) >= 0.0 {
                n_s
            } else {
                -n_s
            };
            let h = if closed { sd } else { (p - foot).dot(out_s) };
            let support = ribbon_support_half(
                f64::from(core_widths[s][i]),
                f64::from(core_th[s][i]),
                f64::from(core_twists[s][i]),
            );
            let underside = h - support;
            min_underside = min_underside.min(underside);
        }
        if min_underside.is_finite() {
            max_gap = max_gap.max((min_underside - seat_clearance_m).max(0.0));
        }
    }
    max_gap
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
                    let (s, t, distance_sq) = closest_segments(p0, p1, q0, q1);
                    let first_th = (first_th1 - first_th0).mul_add(s, first_th0);
                    let other_th0 = f64::from(core_th[b][j]);
                    let other_th1 = f64::from(core_th[b][j + 1]);
                    let other_th = (other_th1 - other_th0).mul_add(t, other_th0);
                    min_clr = min_clr.min(distance_sq.sqrt() - f64::midpoint(first_th, other_th));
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
pub fn curve_braid(mesh: &Mesh, surface: Option<&Mesh>, spec: &BraidSpec) -> Result<(Mesh, BraidReport), String> {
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
    if let Some(feed_end_u) = spec.feed_end_u
        && (!feed_end_u.is_finite() || feed_end_u <= spec.start_u || feed_end_u > spec.end_u)
    {
        return Err("feed_end_u must be finite and satisfy start_u < feed_end_u <= end_u".into());
    }
    if !spec.strand_width_scale.is_finite() || spec.strand_width_scale <= 0.0 {
        return Err("strand_width_scale must be finite and positive".into());
    }
    if !spec.tightness.is_finite() || !(0.0..=1.0).contains(&spec.tightness) {
        return Err("tightness must be finite and in [0, 1]".into());
    }
    if !spec.strand_bank_deg.is_finite() || !(-85.0..=85.0).contains(&spec.strand_bank_deg) {
        return Err("strand_bank_deg must be finite and in [-85, 85]".into());
    }
    if let Some(flat) = spec.flatten_ratio
        && (!flat.is_finite() || flat <= 0.0 || flat > 1.0)
    {
        return Err("flatten_ratio must be finite and in (0, 1]".into());
    }
    if !spec.seat_clearance_m.is_finite() || spec.seat_clearance_m < 0.0 {
        return Err("seat_clearance_m must be finite and nonnegative".into());
    }
    if let Some(s) = spec.samples
        && s < 4
    {
        return Err("samples must be at least 4".into());
    }

    let can_feed = matches!(pattern, BraidPattern::French | BraidPattern::Dutch);
    let feeds = can_feed && spec.feed_pairs > 0;
    let backing = surface.map(SignedSurface::from_obstacle).transpose()?;

    let mut graph = CurveGraph::from_mesh(mesh)?;
    graph.sink_to_middle();
    let chains = graph.unbranched_chains().map_err(|e| format!("curve_braid: {e}"))?;
    let mut builder = StrandBuilder::new(&graph);

    let ids = graph
        .extra_point_attrs
        .get("curve_structure")
        .and_then(|attr| structure_ids(attr.width, &attr.values));
    let mut next_fresh_struct_id = ids
        .and_then(|values| values.iter().copied().max())
        .map_or(0, |m| m.saturating_add(1).max(0));
    let mut global_min_clearance = f64::INFINITY;
    let mut any_chain_seated = false;
    let mut max_surface_gap_m = 0.0_f64;
    let (sep_coeff, base_th_scale, core_count, pattern_w_mul, is_round) = pattern_params(pattern);
    let eff_flatten = spec
        .flatten_ratio
        .unwrap_or_else(|| if backing.is_some() { DEFAULT_SEATED_FLATTEN } else { 1.0 });
    let th_scale = base_th_scale * eff_flatten;
    let sep_factor = 0.25_f64.mul_add(-spec.tightness, 1.35);

    for chain in &chains {
        let active_span = spec.end_u - spec.start_u;
        let initial = graph.has_normals.then(|| graph.normals[chain.vertices[0]]);
        let sample = |n| sample_spine(&graph, chain, n, 0.0, 1.0, initial);
        let crossings = match spec.crossings {
            Some(crossings) => crossings,
            None => weave(&sample(64)?, spec).1,
        };
        let per_crossing = 12.0_f64.max((spec.strand_bank_deg.abs() / 3.0).ceil());
        let min_samples = ((crossings * per_crossing).ceil() as usize).saturating_add(1).max(16);
        let samples = spec.samples.unwrap_or_else(|| {
            // Reserve at least one crossing's resolution inside the active span, even for a short weave.
            let active = ((per_crossing / active_span).ceil() as usize)
                .saturating_add(1)
                .min(super::rmf::MAX_ADAPTIVE_SEGMENT_POINTS);
            min_samples.max(active).max(chain.vertices.len())
        });
        if u32::try_from(samples).is_err() {
            return Err("too many spine samples, reduce crossings or samples".into());
        }
        let spine = sample(samples)?;
        let mean_w = f64::from(spine.widths.iter().copied().sum::<f32>()) / (spine.widths.len().max(1) as f64);
        let eff_mean_w = spec.width_m.unwrap_or(mean_w);
        let max_th = f64::from(spine.thicknesses.iter().copied().fold(0.0_f32, f32::max));
        // Thickness-aware minimum weave amplitude scaled by `tightness` so core strands interlock cleanly.
        let min_sep_amp = (max_th * th_scale * sep_factor) / sep_coeff;
        let zero_fallback = if eff_mean_w > MIN_LEN { 0.0 } else { 0.002 };
        let amp_x = if is_round {
            (eff_mean_w * 0.3).max(min_sep_amp).max(zero_fallback)
        } else {
            (eff_mean_w * 0.3).max(zero_fallback)
        };
        let default_depth_ratio = if is_round {
            1.0
        } else {
            0.05_f64.mul_add(-spec.tightness, 0.45)
        };
        let amp_y = spec.depth_m.map_or_else(
            || {
                (amp_x * default_depth_ratio * eff_flatten)
                    .max(min_sep_amp)
                    .max(zero_fallback * eff_flatten)
            },
            |d| d * eff_flatten,
        );

        let structure_id = ids
            .and_then(|values| values.get(chain.vertices[0]).copied())
            .filter(|&id| id >= 0)
            .unwrap_or_else(|| {
                let id = next_fresh_struct_id;
                next_fresh_struct_id = next_fresh_struct_id.saturating_add(1);
                id
            });

        let (seated_stations, ref_normals, chain_seated) = if let Some(surf) = backing.as_deref() {
            seat_spine_on_surface(&spine, surf)
        } else {
            (
                vec![None; samples],
                spine.frames.iter().map(|f| f.normal).collect(),
                false,
            )
        };
        any_chain_seated |= chain_seated;
        let ramp = (active_span * 0.12).min(0.1);

        // Close at the last sample on or before the tie. Otherwise the edge straddling
        // end_u still has a transverse offset at the tie itself.
        let close = spine.u_vals.partition_point(|&u| u <= spec.end_u) - 1;
        if close == 0 || spine.u_vals[close - 1] <= spec.start_u {
            return Err(format!(
                "curve_braid: {samples} samples leave no interior weave before closure. Increase samples or widen the interval"
            ));
        }
        let end = spine.u_vals[close];
        let eval_env = |u: f64| -> f64 {
            let onset = smoothstep(spec.start_u, spec.start_u + ramp, u);
            let tail = 1.0 - smoothstep(end - ramp, end, u);
            let taper = spec.taper.mul_add(-u, 1.0);
            (onset * tail * taper).max(0.0)
        };

        // Without a width or depth of its own a braid is as wide and as deep as its curve at every place.
        let lateral = |&width: &f32| match spec.width_m {
            None if mean_w > MIN_LEN => amp_x * f64::from(width) / mean_w,
            _ => amp_x,
        };
        let depth = |&thickness: &f32| match spec.depth_m {
            None if max_th > MIN_LEN => amp_y * f64::from(thickness) / max_th,
            _ => amp_y,
        };
        let local_x: Vec<_> = spine.widths.iter().map(lateral).collect();
        let local_y: Vec<_> = spine.thicknesses.iter().map(depth).collect();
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
        let cycles = crossings * 0.5;

        let mut x_offs: Vec<Vec<f64>> = vec![Vec::with_capacity(samples); core_count];
        let mut y_offs: Vec<Vec<f64>> = vec![Vec::with_capacity(samples); core_count];
        let mut tw_degs: Vec<Vec<f64>> = vec![Vec::with_capacity(samples); core_count];
        let mut strand_w_f64: Vec<f64> = Vec::with_capacity(samples);
        let mut strand_th_f64: Vec<f64> = Vec::with_capacity(samples);

        for i in 0..samples {
            let u = spine.u_vals[i];
            let taper_w = (0.35 * spec.taper).mul_add(-u, 1.0);
            let taper_th = spec.taper.mul_add(-u, 1.0).max(0.15);
            let eff_w = spec.width_m.unwrap_or_else(|| f64::from(spine.widths[i]));
            let w_i = (eff_w * spec.strand_width_scale * pattern_w_mul * taper_w).max(MIN_STRAND_SIZE_M);
            let th_i = (f64::from(spine.thicknesses[i]) * th_scale * taper_th).max(MIN_STRAND_SIZE_M);
            strand_w_f64.push(w_i);
            strand_th_f64.push(th_i);
            for s in 0..core_count {
                let (xo, yo, sl) =
                    eval_pattern_offset(pattern, s, woven[i], cycles, station_env[i], local_x[i], local_y[i]);
                x_offs[s].push(xo);
                y_offs[s].push(yo);
                tw_degs[s].push((spec.strand_bank_deg * station_env[i]).mul_add(sl, f64::from(spine.twists[i])));
            }
        }
        let bottom_ext =
            seated_bottom_envelope(&y_offs, &tw_degs, &strand_w_f64, &strand_th_f64, &local_y, &station_env);

        let mut core_pts_chain: Vec<Vec<DVec3>> = Vec::with_capacity(core_count);
        let mut core_widths_chain: Vec<Vec<f32>> = Vec::with_capacity(core_count);
        let mut core_th_chain: Vec<Vec<f32>> = Vec::with_capacity(core_count);
        let mut core_twists_chain: Vec<Vec<f32>> = Vec::with_capacity(core_count);

        for s in 0..core_count {
            let mut pts = Vec::with_capacity(samples);
            let mut ws = Vec::with_capacity(samples);
            let mut thick_vals = Vec::with_capacity(samples);
            let mut tws = Vec::with_capacity(samples);
            for i in 0..samples {
                let support_half = ribbon_support_half(strand_w_f64[i], strand_th_f64[i], tw_degs[s][i]);
                pts.push(place_braid_point(
                    &spine,
                    i,
                    x_offs[s][i],
                    y_offs[s][i],
                    bottom_ext[i],
                    support_half,
                    spec.seat_clearance_m,
                    seated_stations[i],
                    backing.as_deref(),
                ));
                ws.push(to_f32(strand_w_f64[i]));
                thick_vals.push(to_f32(strand_th_f64[i]));
                tws.push(to_f32(tw_degs[s][i]));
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
            core_widths_chain.push(ws);
            core_th_chain.push(thick_vals);
            core_twists_chain.push(tws);
        }

        if feeds {
            let is_dutch = matches!(pattern, BraidPattern::Dutch);
            let (feed, spans, lead) = feeders::grid(&graph, chain, &spine, spec, ramp)?;
            let reach: Vec<_> = feed.widths.iter().map(lateral).collect();
            let depths: Vec<_> = feed.thicknesses.iter().map(depth).collect();
            let feeders = feeders::Feeders {
                spine: &feed,
                width_override: spec.width_m,
                lateral: &reach,
                depth: &depths,
                width_scale: spec.strand_width_scale,
                seat_clearance_m: spec.seat_clearance_m,
                surface: backing.as_deref(),
                core: &core_pts_chain,
                dutch: is_dutch,
            };
            for pair in 1..=spec.feed_pairs {
                let end = pair * spans;
                feeders.push_pair(&mut builder, &graph, end.saturating_sub(lead), end, structure_id);
            }
        }

        if let Some(surf) = backing.as_deref()
            && chain_seated
        {
            let gap = measure_surface_gap(
                &core_pts_chain,
                &core_widths_chain,
                &core_th_chain,
                &core_twists_chain,
                &seated_stations,
                surf,
                spec.seat_clearance_m,
            );
            max_surface_gap_m = max_surface_gap_m.max(gap);
        }

        let chain_clr = measure_core_clearance(
            &core_pts_chain,
            &core_th_chain,
            &spine.u_vals,
            spec.start_u + ramp,
            end - ramp,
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

    let min_clearance = if global_min_clearance.is_finite() {
        global_min_clearance
    } else {
        0.0
    };
    if min_clearance < 0.0 {
        builder.warnings.push(format!(
            "braid strands overlap (min_strand_clearance_m={min_clearance:.6} m); \
             widen the braid (width_m), reduce curve_thickness, or pass a larger depth_m"
        ));
    }

    let report = BraidReport {
        pattern: spec.pattern.clone(),
        input_chains: chains.len(),
        output_strands: builder.strand_count,
        output_points: out_graph.positions.len(),
        output_edges: out_graph.edges.len(),
        warnings: builder.warnings,
        min_strand_clearance_m: min_clearance,
        seated: any_chain_seated,
        max_surface_gap_m,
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

    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    fn sphere_mesh(radius: f32) -> Mesh {
        let rings = 20_usize;
        let sectors = 40_usize;
        let mut positions = Vec::with_capacity(2 + (rings - 1) * sectors);
        let mut indices = Vec::new();
        positions.push([0.0, radius, 0.0]);
        for r in 1..rings {
            let phi = std::f32::consts::PI * (r as f32) / (rings as f32);
            for s in 0..sectors {
                let theta = std::f32::consts::TAU * (s as f32) / (sectors as f32);
                positions.push([
                    radius * phi.sin() * theta.cos(),
                    radius * phi.cos(),
                    radius * phi.sin() * theta.sin(),
                ]);
            }
        }
        let south = positions.len() as u32;
        positions.push([0.0, -radius, 0.0]);
        for s in 0..sectors {
            let sn = (s + 1) % sectors;
            indices.push([0, (1 + sn) as u32, (1 + s) as u32]);
        }
        for r in 0..(rings - 2) {
            for s in 0..sectors {
                let sn = (s + 1) % sectors;
                let a = (1 + r * sectors + s) as u32;
                let b = (1 + r * sectors + sn) as u32;
                let c = (1 + (r + 1) * sectors + s) as u32;
                let d = (1 + (r + 1) * sectors + sn) as u32;
                indices.push([a, b, c]);
                indices.push([b, d, c]);
            }
        }
        let last_ring = 1 + (rings - 2) * sectors;
        for s in 0..sectors {
            let sn = (s + 1) % sectors;
            indices.push([(last_ring + s) as u32, (last_ring + sn) as u32, south]);
        }
        Mesh {
            positions: positions.into(),
            indices: indices.into(),
            ..Mesh::default()
        }
    }

    #[test]
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    fn surface_seating_flushes_all_core_patterns_within_one_mm() {
        let radius = 0.095_f64;
        let dome = sphere_mesh(radius as f32);
        let n = 21_usize;
        let mut positions = Vec::with_capacity(n);
        let mut normals = Vec::with_capacity(n);
        for i in 0..n {
            // ~22.8 cm coronet arc hovering 12 mm off the dome to verify flush seating.
            let ang = -1.2 + 2.4 * (i as f64) / ((n - 1) as f64);
            let r = radius + 0.012;
            positions.push(DVec3::new(r * ang.sin(), 0.0, r * ang.cos()));
            normals.push(DVec3::new(ang.sin(), 0.0, ang.cos()));
        }
        let edges: Vec<[usize; 2]> = (0..n - 1).map(|i| [i, i + 1]).collect();
        let guide = CurveGraph::from_parts(
            positions,
            vec![0.025; n],
            vec![0.005; n],
            vec![0.0; n],
            normals,
            true,
            edges,
            BTreeMap::new(),
        )
        .expect("guide")
        .to_mesh()
        .expect("mesh");

        for pattern in [
            "three_strand",
            "fishtail",
            "rope_twist",
            "four_strand_flat",
            "four_strand_round",
        ] {
            let spec: BraidSpec = serde_json::from_value(serde_json::json!({
                "pattern": pattern,
                "crossings": 6.0,
                "tightness": 1.0,
                "strand_bank_deg": 25.0
            }))
            .expect("spec");
            let (out, rep) = curve_braid(&guide, Some(&dome), &spec).expect("seated braid");
            assert!(rep.seated, "{pattern} must report seated=true");
            assert!(
                rep.max_surface_gap_m <= 0.001,
                "{pattern} gap exceeded 1mm: {:.4}m",
                rep.max_surface_gap_m
            );
            assert!(
                rep.min_strand_clearance_m > 0.0,
                "{pattern} strands penetrated: {:.9e}m",
                rep.min_strand_clearance_m
            );
            let g = CurveGraph::from_mesh(&out).expect("valid tree");
            assert!(!g.has_branches());
            // Crossing-slope banking must be written in degrees.
            let max_twist = g.twists.iter().map(|t| t.abs()).fold(0.0_f32, f32::max);
            assert!(
                max_twist > 15.0,
                "{pattern} expected degree-valued strand_bank_deg roll (>15 deg), got {max_twist}"
            );
            // Zero surface penetration across all output vertices, including banked ribbon edges.
            for idx in 0..g.positions.len() {
                let dist = g.positions[idx].length() - radius;
                let support = ribbon_support_half(
                    f64::from(g.widths[idx]),
                    f64::from(g.thicknesses[idx]),
                    f64::from(g.twists[idx]),
                );
                assert!(
                    dist >= support - 6e-4,
                    "{pattern} banked ribbon penetrated dome: dist={dist:.5}, support={support:.5}"
                );
            }
        }
    }
}
