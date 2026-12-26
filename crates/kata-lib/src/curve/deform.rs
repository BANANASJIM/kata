//! Part-agnostic Eulerian spatial field deformation, local RMF helix curls, and bundle gathering.

use std::f64::consts::TAU;

use glam::{DQuat, DVec3};
use kata_model::Mesh;
use serde::{Deserialize, Serialize};

use crate::noise::CurlNoise3D;

use super::rmf::{compute_graph_rmf, compute_vertex_rmf, polyline_tangents, transport_graph_normals};
use super::{CurveGraph, cusp_scale, polyline_curvatures, smoothstep};

mod constraints;

const MIN_LEN: f64 = 1e-9;
const MIN_HELIX_EDGES_PER_TURN: f64 = 6.0;
const MAX_HELIX_EDGE_PHASE_RAD: f64 = std::f64::consts::FRAC_PI_3 + 1e-6;

const fn default_one() -> f64 {
    1.0
}
const fn default_true() -> bool {
    true
}
const fn default_wave_dir() -> [f64; 3] {
    [0.0, -1.0, 0.0]
}
const fn default_wave_axis() -> [f64; 3] {
    [1.0, 0.0, 0.0]
}
const fn default_vortex_axis() -> [f64; 3] {
    [0.0, 1.0, 0.0]
}
const fn default_envelope_power() -> f64 {
    1.5
}
const fn default_curl_freq() -> f32 {
    4.0
}
const fn default_curl_octaves() -> i32 {
    2
}
const fn default_curl_lacunarity() -> f32 {
    2.0
}
const fn default_curl_gain() -> f32 {
    0.5
}
fn default_curl_kind() -> String {
    "perlin".to_owned()
}
fn default_transport() -> String {
    "rmf".to_owned()
}

/// Parameters for [`curve_field_deform`].
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct FieldDeformSpec {
    #[serde(default)]
    pub wave_amplitude: f64,
    #[serde(default = "default_one")]
    pub wave_frequency: f64,
    #[serde(default = "default_wave_dir")]
    pub wave_direction: [f64; 3],
    #[serde(default = "default_wave_axis")]
    pub wave_axis: [f64; 3],
    #[serde(default)]
    pub wave_phase: f64,

    #[serde(default)]
    pub curl_amplitude: f64,
    #[serde(default = "default_curl_freq")]
    pub curl_frequency: f32,
    #[serde(default)]
    pub curl_seed: i32,
    #[serde(default = "default_curl_octaves")]
    pub curl_octaves: i32,
    #[serde(default = "default_curl_lacunarity")]
    pub curl_lacunarity: f32,
    #[serde(default = "default_curl_gain")]
    pub curl_gain: f32,
    #[serde(default = "default_curl_kind")]
    pub curl_kind: String,

    #[serde(default)]
    pub vortex_angle_deg: f64,
    #[serde(default)]
    pub vortex_origin: [f64; 3],
    #[serde(default = "default_vortex_axis")]
    pub vortex_axis: [f64; 3],
    #[serde(default)]
    pub vortex_falloff_m: Option<f64>,

    #[serde(default)]
    pub gravity: [f64; 3],
    #[serde(default)]
    pub radial_expand: f64,
    #[serde(default)]
    pub radial_origin: [f64; 3],

    #[serde(default)]
    pub start_u: f64,
    #[serde(default = "default_one")]
    pub end_u: f64,
    #[serde(default = "default_envelope_power")]
    pub envelope_power: f64,
    #[serde(default = "default_true")]
    pub pin_root: bool,
    #[serde(default = "default_true")]
    pub preserve_length: bool,
    #[serde(default = "default_transport")]
    pub transport: String,
}

/// Report returned by [`curve_field_deform`].
#[derive(Clone, Debug, Serialize)]
pub struct FieldDeformReport {
    pub vertices: usize,
    pub max_displacement_m: f64,
    pub preserved_length: bool,
    pub transport: String,
}

fn envelope_weight(u: f64, start_u: f64, end_u: f64, power: f64, pin_root: bool) -> f64 {
    if pin_root && u <= 1e-12 {
        return 0.0;
    }
    let s = if end_u > start_u + 1e-12 {
        ((u - start_u) / (end_u - start_u)).clamp(0.0, 1.0)
    } else if u >= start_u {
        1.0
    } else {
        0.0
    };
    let smooth = s * s * 2.0f64.mul_add(-s, 3.0);
    smooth.powf(power.max(1e-3))
}

fn check_finite3(v: [f64; 3], name: &str) -> Result<DVec3, String> {
    if !v.iter().all(|c| c.is_finite()) {
        return Err(format!("{name} must be finite"));
    }
    Ok(DVec3::from(v))
}

/// Applies shared Eulerian spatial deformation fields along directed-tree curves.
///
/// Combines wave, 3D curl-noise, vortex, gravity, and radial fields with root-to-tip envelope weighting
/// and optional RMF normal transport.
#[allow(clippy::too_many_lines)]
pub fn curve_field_deform(mesh: &Mesh, spec: &FieldDeformSpec) -> Result<(Mesh, FieldDeformReport), String> {
    if !matches!(spec.transport.as_str(), "rmf" | "none") {
        return Err(format!("transport must be 'rmf' or 'none', got {:?}", spec.transport));
    }
    for (name, val) in [
        ("wave_amplitude", spec.wave_amplitude),
        ("wave_frequency", spec.wave_frequency),
        ("wave_phase", spec.wave_phase),
        ("curl_amplitude", spec.curl_amplitude),
        ("vortex_angle_deg", spec.vortex_angle_deg),
        ("radial_expand", spec.radial_expand),
        ("start_u", spec.start_u),
        ("end_u", spec.end_u),
        ("envelope_power", spec.envelope_power),
    ] {
        if !val.is_finite() {
            return Err(format!("{name} must be finite"));
        }
    }
    if spec.envelope_power <= 0.0 {
        return Err("envelope_power must be positive".into());
    }
    if let Some(r) = spec.vortex_falloff_m
        && (!r.is_finite() || r <= 0.0)
    {
        return Err("vortex_falloff_m must be finite and positive".into());
    }
    let wave_dir = check_finite3(spec.wave_direction, "wave_direction")?
        .try_normalize()
        .ok_or_else(|| "wave_direction must be nonzero".to_owned())?;
    let wave_axis = check_finite3(spec.wave_axis, "wave_axis")?
        .try_normalize()
        .ok_or_else(|| "wave_axis must be nonzero".to_owned())?;
    let vortex_origin = check_finite3(spec.vortex_origin, "vortex_origin")?;
    let vortex_axis = check_finite3(spec.vortex_axis, "vortex_axis")?
        .try_normalize()
        .ok_or_else(|| "vortex_axis must be nonzero".to_owned())?;
    let gravity = check_finite3(spec.gravity, "gravity")?;
    let radial_origin = check_finite3(spec.radial_origin, "radial_origin")?;

    let curl_field = if spec.curl_amplitude.abs() > 0.0 {
        Some(CurlNoise3D::new(
            spec.curl_seed,
            spec.curl_frequency,
            spec.curl_octaves,
            spec.curl_lacunarity,
            spec.curl_gain,
            &spec.curl_kind,
        )?)
    } else {
        None
    };

    let mut graph = CurveGraph::from_mesh(mesh)?;
    let orig_positions = graph.positions.clone();
    let rest_lengths = graph.edge_lengths();
    let (_, u_norm) = graph.vertex_arc_parameters();
    let orig_frames = compute_vertex_rmf(&graph);
    if !graph.has_normals {
        for (i, frame) in orig_frames.iter().enumerate() {
            graph.normals[i] = frame.normal;
        }
        graph.has_normals = true;
    }

    for i in 0..graph.positions.len() {
        let p = orig_positions[i];
        let u = u_norm[i];
        let w = envelope_weight(u, spec.start_u, spec.end_u, spec.envelope_power, spec.pin_root);
        if w <= 0.0 {
            continue;
        }
        let mut p_new = p;

        // Wave displacement (Eulerian function of position p).
        if spec.wave_amplitude.abs() > 0.0 {
            let phase = (TAU * spec.wave_frequency).mul_add(p.dot(wave_dir), spec.wave_phase);
            p_new += wave_axis * (spec.wave_amplitude * phase.sin() * w);
        }

        // Divergence-free 3D curl-noise (Eulerian function of position p).
        if let Some(curl) = &curl_field {
            let v = DVec3::from(curl.sample(p.to_array()));
            p_new += v * (spec.curl_amplitude * w);
        }

        // Gravity sag (quadratic cantilever profile).
        if gravity.length_squared() > 0.0 {
            p_new += gravity * (w * u);
        }

        // Radial expand.
        if spec.radial_expand.abs() > 0.0 {
            let radial = p - radial_origin;
            if let Some(dir) = radial.try_normalize() {
                p_new += dir * (spec.radial_expand * w);
            }
        }

        // Vortex rotation around vortex_axis through vortex_origin.
        if spec.vortex_angle_deg.abs() > 0.0 {
            let rel = p_new - vortex_origin;
            let falloff = spec.vortex_falloff_m.map_or(1.0, |r| {
                let perp = rel - vortex_axis * rel.dot(vortex_axis);
                (-perp.length_squared() / (2.0 * r * r)).exp()
            });
            let angle = (spec.vortex_angle_deg * w * falloff).to_radians();
            p_new = vortex_origin + DQuat::from_axis_angle(vortex_axis, angle) * rel;
        }

        graph.positions[i] = p_new;
    }

    if spec.preserve_length {
        graph.restore_edge_lengths(&rest_lengths);
    }

    if spec.transport == "rmf" {
        transport_graph_normals(&mut graph, &orig_frames);
    }

    let max_disp = orig_positions
        .iter()
        .zip(&graph.positions)
        .map(|(a, b)| a.distance(*b))
        .fold(0.0_f64, f64::max);

    let report = FieldDeformReport {
        vertices: graph.positions.len(),
        max_displacement_m: max_disp,
        preserved_length: spec.preserve_length,
        transport: spec.transport.clone(),
    };
    Ok((graph.to_mesh()?, report))
}

/// Work in the same frame on both sides so reflection includes the RMF and phase.
struct Scope {
    selected: Vec<bool>,
    tree: Vec<usize>,
    reflected: Vec<bool>,
    active: Vec<bool>,
}

impl Scope {
    fn new(graph: &mut CurveGraph, selected: Option<&[bool]>, mirror: bool) -> Result<Self, String> {
        let n = graph.positions.len();
        let selected = selected.map_or_else(|| vec![true; n], <[bool]>::to_vec);
        if selected.len() != n {
            return Err(format!("selected must contain one flag per point ({n})"));
        }
        let mut tree = vec![0; n];
        let mut active = vec![false; graph.roots.len()];
        let mut reflected = vec![false; graph.roots.len()];
        for (ri, &root) in graph.roots.iter().enumerate() {
            tree[root] = ri;
        }
        let mut x = vec![0.0; graph.roots.len()];
        for v in graph.topological_order() {
            let ri = tree[v];
            x[ri] += graph.positions[v].x;
            active[ri] |= selected[v];
            for &child in graph.out_children(v) {
                tree[child] = ri;
            }
        }
        if mirror {
            for (ri, &root) in graph.roots.iter().enumerate() {
                let side = graph
                    .edge_regions
                    .iter()
                    .filter_map(|(name, mask)| {
                        let (_, side @ ("L" | "R")) = name.rsplit_once(['.', '_'])? else {
                            return None;
                        };
                        graph
                            .out_edges_of(root)
                            .iter()
                            .any(|&edge| mask[edge])
                            .then_some((side, mask))
                    })
                    .min_by_key(|(_, mask)| mask.iter().filter(|&&on| on).count());
                reflected[ri] = side.map_or(x[ri] < 0.0, |(side, _)| side == "R");
            }
        }
        let scope = Self {
            selected,
            tree,
            reflected,
            active,
        };
        scope.reflect(graph);
        Ok(scope)
    }

    fn finish(&self, mut graph: CurveGraph, normals: Vec<DVec3>) -> Result<Mesh, String> {
        for (v, normal) in normals.into_iter().enumerate() {
            if !self.selected[v] {
                graph.normals[v] = normal;
            }
        }
        self.reflect(&mut graph);
        graph.to_mesh()
    }

    fn reflect(&self, graph: &mut CurveGraph) {
        for (i, &ri) in self.tree.iter().enumerate() {
            if self.reflected[ri] {
                graph.positions[i].x *= -1.0;
                graph.normals[i].x *= -1.0;
            }
        }
    }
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

/// Report returned by [`curve_helix`].
#[derive(Clone, Debug, Serialize)]
pub struct HelixReport {
    pub vertices: usize,
    pub segments: usize,
    pub max_offset_m: f64,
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

/// Applies a local-RMF spiral / drill curl modifier with eccentricity, radius profile, taper, and root pinning.
#[allow(clippy::too_many_lines)]
pub fn curve_helix(mesh: &Mesh, spec: &HelixSpec) -> Result<(Mesh, HelixReport), String> {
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
        && spec.start_u.is_finite()
        && spec.end_u.is_finite()
        && spec.ramp_u.is_finite()
        && spec.handedness.is_finite())
    {
        return Err("helix numeric parameters must be finite".into());
    }
    if spec.end_u <= spec.start_u {
        return Err("end_u must be greater than start_u".into());
    }

    let mut graph = CurveGraph::from_mesh(mesh)?;
    let scope = Scope::new(&mut graph, spec.selected.as_deref(), spec.mirror)?;
    let orig_normals = graph.normals.clone();
    let orig_positions = graph.positions.clone();
    let (s_root, u_norm) = graph.vertex_arc_parameters();
    let frames = compute_vertex_rmf(&graph);
    let segments = graph.segments();

    let vertex_root = &scope.tree;
    // Track per-root longest path length so branched trees share a continuous arc-length domain in `pitch_m` mode.
    let mut root_max_s = vec![0.0_f64; graph.roots.len()];
    for i in 0..graph.positions.len() {
        let r = vertex_root[i];
        if s_root[i] > root_max_s[r] {
            root_max_s[r] = s_root[i];
        }
    }

    let minor_scale = spec.eccentricity.mul_add(-spec.eccentricity, 1.0).max(0.0).sqrt();
    let sign = if spec.handedness < 0.0 { -1.0 } else { 1.0 };
    let max_profile_r = spec.radius_m.iter().copied().fold(0.0_f64, f64::max);
    let active_u_span = spec.end_u - spec.start_u;
    let eval_cycles = |i: usize| -> f64 {
        let local_u = ((u_norm[i] - spec.start_u) / active_u_span).clamp(0.0, 1.0);
        spec.pitch_m.map_or(spec.turns * local_u, |pitch| {
            // Use continuous tree arc length `s_root[i]` clamped to the active span so branches stay phase-continuous.
            let span_len = root_max_s[vertex_root[i]];
            let s_start = spec.start_u * span_len;
            let s_end = spec.end_u * span_len;
            let active_arc = (s_root[i] - s_start).clamp(0.0, (s_end - s_start).max(0.0));
            active_arc / pitch
        })
    };

    // Validate per-edge unwrapped phase increment against pi/3 (6 edges/turn) on every active edge
    // so non-uniform coarse edges cannot alias a full turn in one segment.
    if max_profile_r > 1e-12 {
        for (seg_idx, seg) in segments.iter().enumerate() {
            let mut worst_delta_rad = 0.0_f64;
            for pair in seg.vertices.windows(2) {
                let (va, vb) = (pair[0], pair[1]);
                if (!scope.selected[va] && !scope.selected[vb])
                    || u_norm[vb] <= spec.start_u + 1e-9
                    || u_norm[va] >= spec.end_u - 1e-9
                {
                    continue;
                }
                let delta_rad = TAU * (eval_cycles(vb) - eval_cycles(va)).abs();
                if delta_rad > worst_delta_rad {
                    worst_delta_rad = delta_rad;
                }
            }
            if worst_delta_rad > MAX_HELIX_EDGE_PHASE_RAD {
                let total_turns = seg
                    .vertices
                    .windows(2)
                    .map(|p| (eval_cycles(p[1]) - eval_cycles(p[0])).abs())
                    .sum::<f64>();
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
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
        }
    }

    // Compute per-vertex spine curvature using the shared polyline curvature helper for cusp prevention.
    let mut vertex_kappa = vec![0.0_f64; graph.positions.len()];
    for seg in &segments {
        let seg_pts: Vec<DVec3> = seg.vertices.iter().map(|&v| orig_positions[v]).collect();
        let kappas = polyline_curvatures(&seg_pts);
        for (&v, &k) in seg.vertices.iter().zip(&kappas) {
            vertex_kappa[v] = vertex_kappa[v].max(k);
        }
    }

    let mut max_offset = 0.0_f64;

    // Track per-vertex radial direction for optional outward_normal alignment.
    let mut radial_dirs: Vec<Option<(DVec3, f64)>> = vec![None; graph.positions.len()];

    for i in 0..graph.positions.len() {
        let u = u_norm[i];
        if !scope.selected[i] || u <= 1e-12 || u < spec.start_u {
            continue;
        }
        let local_u = ((u - spec.start_u) / (spec.end_u - spec.start_u)).clamp(0.0, 1.0);
        let ramp = if spec.ramp_u > 1e-9 {
            smoothstep(0.0, spec.ramp_u, local_u)
        } else {
            1.0
        };
        let taper_factor = spec.taper.mul_add(-local_u, 1.0).max(0.0);
        let raw_r = sample_profile(&spec.radius_m, local_u) * ramp * taper_factor;
        let base_r = raw_r * cusp_scale(vertex_kappa[i], raw_r);
        if base_r <= 1e-12 {
            continue;
        }

        let root_p = orig_positions[graph.roots[vertex_root[i]]];
        let spatial_off = spec.spatial_phase * (root_p.x + root_p.y + root_p.z);
        let angle_cycles = eval_cycles(i);
        let theta = (sign * TAU).mul_add(angle_cycles, spec.phase_deg.to_radians()) + spatial_off;
        let (sin_t, cos_t) = theta.sin_cos();

        let frame = frames[i];
        // Transverse offset along binormal `s` and depth offset along normal `r`.
        let offset = frame.binormal * (base_r * cos_t) + frame.normal * (base_r * minor_scale * sin_t);
        graph.positions[i] = orig_positions[i] + offset;
        let mag = offset.length();
        if mag > max_offset {
            max_offset = mag;
        }
        if let Some(dir) = offset.try_normalize() {
            radial_dirs[i] = Some((dir, ramp));
        }
    }

    // Update curve normals cleanly (RMF + optional outward radial bias).
    transport_graph_normals(&mut graph, &frames);
    if spec.outward_normal {
        let seg_frames = compute_graph_rmf(&graph);
        let mut tangents = vec![DVec3::NEG_Y; graph.positions.len()];
        for (seg, sframes) in segments.iter().zip(&seg_frames) {
            for (&v, sf) in seg.vertices.iter().zip(sframes) {
                tangents[v] = sf.tangent;
            }
        }
        for i in 0..graph.positions.len() {
            if let Some((rad, w)) = radial_dirs[i] {
                let t = tangents[i];
                let rad_ortho = (rad - t * rad.dot(t)).try_normalize();
                if let Some(target_n) = rad_ortho {
                    let blended = graph.normals[i].lerp(target_n, w * 0.85);
                    if let Some(unit) = (blended - t * blended.dot(t)).try_normalize() {
                        graph.normals[i] = unit;
                    }
                }
            }
        }
    }

    let report = HelixReport {
        vertices: graph.positions.len(),
        segments: segments.len(),
        max_offset_m: max_offset,
    };
    Ok((scope.finish(graph, orig_normals)?, report))
}

/// Parameters for [`curve_gather`].
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GatherSpec {
    #[serde(default)]
    pub selected: Option<Vec<bool>>,
    #[serde(default)]
    pub mirror: bool,
    pub center: [f64; 3],
    #[serde(default)]
    pub axis: Option<[f64; 3]>,
    #[serde(default = "default_gather_mode")]
    pub cinch_mode: String,
    #[serde(default = "default_gather_radius")]
    pub radius_m: f64,
    #[serde(default = "default_gather_u")]
    pub gather_u: f64,
    #[serde(default = "default_gather_width")]
    pub width_before: f64,
    #[serde(default = "default_gather_width")]
    pub width_after: f64,
    #[serde(default = "default_one")]
    pub strength: f64,
    #[serde(default = "default_true")]
    pub pin_root: bool,
    #[serde(default = "default_true")]
    pub preserve_length: bool,
    #[serde(default)]
    pub flare: f64,
    #[serde(default)]
    pub min_clearance_m: f64,
}

fn default_gather_mode() -> String {
    "u_norm".to_owned()
}
const fn default_gather_radius() -> f64 {
    0.015
}
const fn default_gather_u() -> f64 {
    0.35
}
const fn default_gather_width() -> f64 {
    0.25
}

/// Report returned by [`curve_gather`].
#[derive(Clone, Debug, Serialize)]
pub struct GatherReport {
    pub vertices: usize,
    pub roots: usize,
    pub cinch_mode: String,
    pub axis: [f64; 3],
    pub width_units: String,
    pub max_displacement_m: f64,
    pub min_cinch_radius_m: f64,
    pub warnings: Vec<String>,
}

/// Solves the exact intersection of sphere `|q - p_u| = rest` with cylinder exterior `r_perp(q) >= floor_r`
/// around `(center, axis)` so edge length and anti-collapse radial clearance hold simultaneously.
fn project_sphere_outside_cylinder(
    p_u: DVec3,
    cand: DVec3,
    rest: f64,
    center: DVec3,
    axis: DVec3,
    floor_r: f64,
    fallback_dir: DVec3,
) -> DVec3 {
    let rel_q = cand - center;
    let axial_q = rel_q.dot(axis);
    let radial_q = rel_q - axis * axial_q;
    if floor_r <= 1e-12 || radial_q.length_squared() >= floor_r * floor_r {
        return cand;
    }
    let dir = radial_q.try_normalize().unwrap_or(fallback_dir);
    let q_perp = dir * floor_r;
    let rel_u = p_u - center;
    let axial_u = rel_u.dot(axis);
    let radial_u = rel_u - axis * axial_u;
    let perp_diff_sq = (q_perp - radial_u).length_squared();
    if perp_diff_sq <= rest * rest {
        let sign: f64 = if axial_q >= axial_u { 1.0 } else { -1.0 };
        let delta_a = rest.mul_add(rest, -perp_diff_sq).max(0.0).sqrt();
        center + axis * sign.mul_add(delta_a, axial_u) + q_perp
    } else {
        // Cylinder wall lies farther than one edge length radially from `p_u`: move straight toward the target
        // radial point on the sphere so exact arc length still holds.
        let target = center + axis * axial_q + q_perp;
        (target - p_u).try_normalize().map_or(cand, |unit| p_u + unit * rest)
    }
}

fn ring_slots(
    positions: &[DVec3],
    roots: &[usize],
    center: DVec3,
    axis: DVec3,
    spec: &GatherSpec,
) -> (Vec<DVec3>, f64) {
    let n_roots = roots.len();
    let mut root_angles = vec![0.0_f64; n_roots];
    // Build orthonormal basis `(e1, e2)` perpendicular to `axis` for deterministic radial slot assignment.
    let e1 = super::stable_orthogonal(axis);
    let e2 = axis.cross(e1).normalize();

    for (ri, &r) in roots.iter().enumerate() {
        let rel = positions[r] - center;
        let perp = rel - axis * rel.dot(axis);
        if perp.length_squared() > MIN_LEN {
            root_angles[ri] = perp.dot(e2).atan2(perp.dot(e1));
        } else {
            #[allow(clippy::cast_precision_loss)]
            let fallback = TAU * (ri as f64) / (n_roots.max(1) as f64);
            root_angles[ri] = fallback;
        }
    }

    // Effective ring radius satisfies exact chord-distance clearance between adjacent evenly spaced roots.
    #[allow(clippy::cast_precision_loss)]
    let packed_radius = if spec.min_clearance_m > 0.0 && n_roots > 1 {
        let sin_half = (std::f64::consts::PI / (n_roots as f64)).sin().max(1e-9);
        let min_r = spec.min_clearance_m / (2.0 * sin_half);
        spec.radius_m.max(min_r)
    } else {
        spec.radius_m
    };

    // If anti-collapse clearance is active, spread angles evenly while preserving angular order AND
    // aligning phase by the circular mean delta so radial packing introduces 0 deg net bundle twist.
    if spec.min_clearance_m > 0.0 && n_roots > 1 {
        let mut order: Vec<usize> = (0..n_roots).collect();
        order.sort_by(|&a, &b| root_angles[a].total_cmp(&root_angles[b]));
        let mut sin_sum = 0.0_f64;
        let mut cos_sum = 0.0_f64;
        #[allow(clippy::cast_precision_loss)]
        for (slot, &ri) in order.iter().enumerate() {
            let slot_angle = TAU * (slot as f64) / (n_roots as f64);
            let (s_d, c_d) = (root_angles[ri] - slot_angle).sin_cos();
            sin_sum += s_d;
            cos_sum += c_d;
        }
        let phase_offset = if sin_sum.hypot(cos_sum) > 1e-12 {
            sin_sum.atan2(cos_sum)
        } else {
            root_angles[order[0]]
        };
        #[allow(clippy::cast_precision_loss)]
        for (slot, &ri) in order.iter().enumerate() {
            root_angles[ri] = TAU * (slot as f64) / (n_roots as f64) + phase_offset;
        }
    }

    let slot_dirs: Vec<DVec3> = root_angles
        .iter()
        .map(|&a| {
            let (sin_a, cos_a) = a.sin_cos();
            (e1 * cos_a + e2 * sin_a).normalize()
        })
        .collect();

    (slot_dirs, packed_radius)
}

/// Gathers a bundle of curves smoothly toward a cinch point or plane.
///
/// Supports normalized-`u` or world-space plane weighting, coupled arc-length and anti-collapse radial
/// packing clearance, optional post-cinch flare, and coherent outward `curve_normal`.
#[allow(clippy::too_many_lines)]
pub fn curve_gather(mesh: &Mesh, spec: &GatherSpec) -> Result<(Mesh, GatherReport), String> {
    let world_plane = match spec.cinch_mode.as_str() {
        "u_norm" => false,
        "plane" => true,
        other => return Err(format!("cinch_mode must be 'u_norm' or 'plane', got {other:?}")),
    };
    let center = check_finite3(spec.center, "center")?;
    if !spec.radius_m.is_finite() || spec.radius_m < 0.0 {
        return Err("radius_m must be finite and nonnegative".into());
    }
    if !spec.gather_u.is_finite() || !(0.0..=1.0).contains(&spec.gather_u) {
        return Err("gather_u must be in [0, 1]".into());
    }
    if !spec.width_before.is_finite() || spec.width_before <= 0.0 {
        return Err("width_before must be finite and positive".into());
    }
    if !spec.width_after.is_finite() || spec.width_after <= 0.0 {
        return Err("width_after must be finite and positive".into());
    }
    if !spec.strength.is_finite() || !(0.0..=1.0).contains(&spec.strength) {
        return Err("strength must be in [0, 1]".into());
    }
    if !spec.flare.is_finite() || !spec.min_clearance_m.is_finite() || spec.min_clearance_m < 0.0 {
        return Err("flare and min_clearance_m must be finite (and min_clearance_m >= 0)".into());
    }

    let mut graph = CurveGraph::from_mesh(mesh)?;
    let scope = Scope::new(&mut graph, spec.selected.as_deref(), spec.mirror)?;
    let orig_normals = graph.normals.clone();
    let n = graph.positions.len();
    let orig_positions = graph.positions.clone();
    let rest_lengths = graph.edge_lengths();
    let (s_root, u_norm) = graph.vertex_arc_parameters();
    let orig_frames = compute_vertex_rmf(&graph);
    if !graph.has_normals {
        for (i, frame) in orig_frames.iter().enumerate() {
            graph.normals[i] = frame.normal;
        }
        graph.has_normals = true;
    }

    let axis = if let Some(ax) = spec.axis {
        check_finite3(ax, "axis")?
            .try_normalize()
            .ok_or_else(|| "axis must be nonzero".to_owned())?
    } else {
        let mut sum = DVec3::ZERO;
        if world_plane {
            let band = spec.width_before.max(spec.width_after);
            for (i, f) in orig_frames.iter().enumerate() {
                if scope.selected[i] && orig_positions[i].distance(center) <= 2.0 * band {
                    sum += f.tangent;
                }
            }
            if sum.length_squared() <= MIN_LEN {
                for (i, f) in orig_frames.iter().enumerate() {
                    if scope.selected[i] {
                        sum += f.tangent;
                    }
                }
            }
        } else {
            for (i, f) in orig_frames.iter().enumerate() {
                if scope.selected[i] && (u_norm[i] - spec.gather_u).abs() <= 0.2 {
                    sum += f.tangent;
                }
            }
        }
        sum.try_normalize().unwrap_or(DVec3::NEG_Y)
    };

    let vertex_root_idx = &scope.tree;
    let n_roots = graph.roots.len();
    let mut root_max_len = vec![0.0_f64; n_roots];
    let mut root_max_pos_axial = vec![0.0_f64; n_roots];
    for i in 0..n {
        let ri = vertex_root_idx[i];
        root_max_len[ri] = root_max_len[ri].max(s_root[i]);
        let ax_d = (orig_positions[i] - center).dot(axis);
        if ax_d > root_max_pos_axial[ri] {
            root_max_pos_axial[ri] = ax_d;
        }
    }
    let mut slots = vec![(DVec3::ZERO, 0.0); n_roots];
    for side in [false, true] {
        let group: Vec<_> = (0..n_roots)
            .filter(|&ri| scope.active[ri] && scope.reflected[ri] == side)
            .collect();
        let roots: Vec<_> = group.iter().map(|&ri| graph.roots[ri]).collect();
        let (dirs, radius) = ring_slots(&orig_positions, &roots, center, axis, spec);
        for (ri, dir) in group.into_iter().zip(dirs) {
            slots[ri] = (dir, radius);
        }
    }

    let mut weights = vec![0.0_f64; n];
    let mut axial_coords = vec![0.0_f64; n];
    for i in 0..n {
        let rel = orig_positions[i] - center;
        let axial_coord = rel.dot(axis);
        axial_coords[i] = axial_coord;
        let u = u_norm[i];
        if !scope.selected[i] || (spec.pin_root && u <= 1e-12) {
            continue;
        }
        let delta = if world_plane { axial_coord } else { u - spec.gather_u };
        let sigma = if delta < 0.0 {
            spec.width_before
        } else {
            spec.width_after
        };
        let mut gauss = (-0.5 * (delta / sigma) * (delta / sigma)).exp();
        if spec.pin_root {
            let fade = if world_plane {
                let ri = vertex_root_idx[i];
                let fade_dist = (0.5 * spec.width_before).min(0.25 * root_max_len[ri]).max(1e-4);
                smoothstep(0.0, fade_dist, s_root[i])
            } else {
                smoothstep(0.0, (spec.gather_u * 0.5).max(0.05), u)
            };
            gauss *= fade;
        }
        weights[i] = (spec.strength * gauss).clamp(0.0, 1.0);
    }

    let mut turns = vec![None; n];
    for i in 0..n {
        let u = u_norm[i];
        if !scope.selected[i] || (spec.pin_root && u <= 1e-12) {
            continue;
        }
        let w = weights[i];
        let p = orig_positions[i];
        let axial_coord = axial_coords[i];
        let rel = p - center;
        let radial_vec = rel - axis * axial_coord;

        let ri = vertex_root_idx[i];
        let (slot_dir, packed_radius) = slots[ri];
        // A straight chord between opposite slots crosses the axis and can trap both
        // strands on the same side of the clearance cylinder during length restoration.
        let initial = radial_vec.try_normalize().unwrap_or(slot_dir);
        let rotate = spec.min_clearance_m > 0.0 && initial.distance_squared(slot_dir) > MIN_LEN;
        let radial_dir = if rotate {
            let angle = axis.dot(initial.cross(slot_dir)).atan2(initial.dot(slot_dir));
            DQuat::from_axis_angle(axis, w * angle) * initial
        } else {
            initial
        };
        let mut radius = (1.0 - w).mul_add(radial_vec.length(), w * packed_radius);

        // Optional post-cinch radial flare.
        if spec.flare.abs() > 0.0 {
            let tail_u = if world_plane {
                if axial_coord > 0.0 {
                    let denom = root_max_pos_axial[ri].max(spec.width_after).max(1e-6);
                    (axial_coord / denom).clamp(0.0, 1.0)
                } else {
                    0.0
                }
            } else if u > spec.gather_u {
                ((u - spec.gather_u) / (1.0 - spec.gather_u).max(1e-6)).clamp(0.0, 1.0)
            } else {
                0.0
            };
            if tail_u > 0.0 {
                radius = (spec.flare * tail_u).mul_add(tail_u, radius);
            }
        }
        if spec.min_clearance_m > 0.0 {
            radius = radius.max(w * packed_radius);
        }
        graph.positions[i] = center + axis * axial_coord + radial_dir * radius;
        if rotate {
            turns[i] = Some(radial_dir * radius);
        }
    }

    let cinch = constraints::Cinch {
        spec,
        scope: &scope,
        original: &orig_positions,
        axis,
        center,
        slots: &slots,
        arc: &s_root,
        parameter: &u_norm,
    };
    let warnings = cinch.solve(&mut graph, &rest_lengths, |v, parent, candidate, rest| {
        if let Some(target) = turns[v] {
            let offset = parent - center;
            let height = axis.dot(offset);
            let step = target - (offset - height * axis);
            let axial_sq = rest.mul_add(rest, -step.length_squared());
            if axial_sq >= 0.0 {
                let along = axial_sq.sqrt().copysign(axial_coords[v] - height);
                return parent + step + axis * along;
            }
        }
        let (dir, radius) = slots[vertex_root_idx[v]];
        let floor = if spec.min_clearance_m > 0.0 {
            radius * weights[v]
        } else {
            0.0
        };
        project_sphere_outside_cylinder(parent, candidate, rest, center, axis, floor, dir)
    });

    // Compute final reported minimum cinch radius from the post-restoration, post-clearance positions.
    let mut min_cinch_r = f64::INFINITY;
    if world_plane {
        // Measure radius at vertices near the cinch plane (or closest vertex per root if coarse).
        let plane_band = 0.25 * spec.width_before.min(spec.width_after);
        for (i, &p) in graph.positions.iter().enumerate() {
            let rel = p - center;
            let ax_d = rel.dot(axis);
            if scope.selected[i] && ax_d.abs() <= plane_band {
                let r_final = (rel - axis * ax_d).length();
                min_cinch_r = min_cinch_r.min(r_final);
            }
        }
        if !min_cinch_r.is_finite() {
            for ri in 0..n_roots {
                let mut best_i: Option<(usize, f64)> = None;
                for i in 0..n {
                    if !scope.selected[i] || vertex_root_idx[i] != ri {
                        continue;
                    }
                    let ax_abs = (graph.positions[i] - center).dot(axis).abs();
                    if best_i.is_none_or(|(_, d)| ax_abs < d) {
                        best_i = Some((i, ax_abs));
                    }
                }
                if let Some((bi, _)) = best_i {
                    let rel = graph.positions[bi] - center;
                    let r_final = (rel - axis * rel.dot(axis)).length();
                    min_cinch_r = min_cinch_r.min(r_final);
                }
            }
        }
    } else {
        for i in 0..n {
            if scope.selected[i] && (u_norm[i] - spec.gather_u).abs() < 0.1 {
                let rel = graph.positions[i] - center;
                let r_final = (rel - axis * rel.dot(axis)).length();
                min_cinch_r = min_cinch_r.min(r_final);
            }
        }
    }

    // Transport normals smoothly and align outward from cinch axis near the tie.
    transport_graph_normals(&mut graph, &orig_frames);
    let segments = graph.segments();
    let mut tangents = vec![DVec3::NEG_Y; n];
    for seg in &segments {
        let pts: Vec<DVec3> = seg.vertices.iter().map(|&v| graph.positions[v]).collect();
        let ts = polyline_tangents(&pts);
        for (&v, t) in seg.vertices.iter().zip(ts) {
            tangents[v] = t;
        }
    }
    for i in 0..n {
        let w = weights[i];
        if w > 0.05 {
            let rel = graph.positions[i] - center;
            let radial = rel - axis * rel.dot(axis);
            if let Some(dir) = radial.try_normalize() {
                let t = tangents[i];
                if let Some(ortho) = (dir - t * dir.dot(t)).try_normalize() {
                    let blended = graph.normals[i].lerp(ortho, w * 0.7);
                    if let Some(unit) = (blended - t * blended.dot(t)).try_normalize() {
                        graph.normals[i] = unit;
                    }
                }
            }
        }
    }

    let max_disp = orig_positions
        .iter()
        .zip(&graph.positions)
        .map(|(a, b)| a.distance(*b))
        .fold(0.0_f64, f64::max);

    let report = GatherReport {
        warnings,
        vertices: n,
        roots: scope.active.iter().filter(|&&yes| yes).count(),
        cinch_mode: spec.cinch_mode.clone(),
        axis: axis.to_array(),
        width_units: if world_plane { "m".to_owned() } else { "u".to_owned() },
        max_displacement_m: max_disp,
        min_cinch_radius_m: if min_cinch_r.is_finite() { min_cinch_r } else { 0.0 },
    };
    Ok((scope.finish(graph, orig_normals)?, report))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clearance_projection_keeps_the_rest_sphere_and_cylinder() {
        let parent = DVec3::new(0.02, 0.1, 0.0);
        let point = project_sphere_outside_cylinder(parent, DVec3::ZERO, 0.1, DVec3::ZERO, DVec3::Y, 0.04, DVec3::X);
        assert!((point.distance(parent) - 0.1).abs() < 1e-10);
        assert!((point.x.hypot(point.z) - 0.04).abs() < 1e-10);
    }
}
