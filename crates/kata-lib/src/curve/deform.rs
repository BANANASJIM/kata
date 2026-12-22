//! Part-agnostic Eulerian spatial field deformation, local RMF helix curls, and bundle gathering.

use std::f64::consts::TAU;

use glam::{DQuat, DVec3};
use kata_model::Mesh;
use serde::{Deserialize, Serialize};

use crate::noise::CurlNoise3D;

use super::rmf::{compute_graph_rmf, compute_vertex_rmf, polyline_tangents, transport_normal_across_tangent};
use super::{CurveGraph, smoothstep};

const MIN_LEN: f64 = 1e-9;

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
    "simplex".to_owned()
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

fn transport_graph_normals(graph: &mut CurveGraph, orig_frames: &[super::rmf::RmfFrame]) {
    // Transport each root's reference normal from original root tangent to deformed root tangent,
    // then propagate Wang 2008 double-reflection RMF across the entire deformed tree.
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

/// Parameters for [`curve_helix`].
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct HelixSpec {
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
    let orig_positions = graph.positions.clone();
    let (s_root, u_norm) = graph.vertex_arc_parameters();
    let frames = compute_vertex_rmf(&graph);
    let segments = graph.segments();

    // Assign each vertex its tree root for spatial phase coherence.
    let mut vertex_root = vec![0_usize; graph.positions.len()];
    let mut stack: Vec<(usize, usize)> = graph.roots.iter().map(|&r| (r, r)).collect();
    while let Some((u, r)) = stack.pop() {
        vertex_root[u] = r;
        for &v in &graph.out_edges[u] {
            stack.push((v, r));
        }
    }

    let minor_scale = spec.eccentricity.mul_add(-spec.eccentricity, 1.0).max(0.0).sqrt();
    let sign = if spec.handedness < 0.0 { -1.0 } else { 1.0 };
    let mut max_offset = 0.0_f64;

    // Track per-vertex radial direction for optional outward_normal alignment.
    let mut radial_dirs: Vec<Option<(DVec3, f64)>> = vec![None; graph.positions.len()];

    for i in 0..graph.positions.len() {
        let u = u_norm[i];
        if u <= 1e-12 || u < spec.start_u {
            continue;
        }
        let local_u = ((u - spec.start_u) / (spec.end_u - spec.start_u)).clamp(0.0, 1.0);
        let ramp = if spec.ramp_u > 1e-9 {
            smoothstep(0.0, spec.ramp_u, local_u)
        } else {
            1.0
        };
        let taper_factor = spec.taper.mul_add(-local_u, 1.0).max(0.0);
        let base_r = sample_profile(&spec.radius_m, local_u) * ramp * taper_factor;
        if base_r <= 1e-12 {
            continue;
        }

        let root_p = orig_positions[vertex_root[i]];
        let spatial_off = spec.spatial_phase * (root_p.x + root_p.y + root_p.z);
        let angle_cycles = spec.pitch_m.map_or(spec.turns * local_u, |pitch| {
            // Clamp arc-length progression to the active [start_u, end_u] span just like `turns * local_u`.
            let total_path_len = if u > 1e-12 { s_root[i] / u } else { 0.0 };
            let active_arc = (u - spec.start_u).clamp(0.0, spec.end_u - spec.start_u) * total_path_len;
            active_arc / pitch
        });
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
    Ok((graph.to_mesh()?, report))
}

/// Parameters for [`curve_gather`].
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GatherSpec {
    pub center: [f64; 3],
    #[serde(default)]
    pub axis: Option<[f64; 3]>,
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
    pub max_displacement_m: f64,
    pub min_cinch_radius_m: f64,
}

/// Gathers a bundle of curves smoothly toward a cinch point/ring with asymmetric Gaussian waist envelope,
/// optional radial packing clearance, and coherent outward `curve_normal`.
#[allow(clippy::too_many_lines)]
pub fn curve_gather(mesh: &Mesh, spec: &GatherSpec) -> Result<(Mesh, GatherReport), String> {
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

    let axis = if let Some(ax) = spec.axis {
        check_finite3(ax, "axis")?
            .try_normalize()
            .ok_or_else(|| "axis must be nonzero".to_owned())?
    } else {
        let mut sum = DVec3::ZERO;
        for (i, f) in orig_frames.iter().enumerate() {
            if (u_norm[i] - spec.gather_u).abs() <= 0.2 {
                sum += f.tangent;
            }
        }
        sum.try_normalize().unwrap_or(DVec3::NEG_Y)
    };

    // Build orthonormal basis `(e1, e2)` perpendicular to `axis` for deterministic radial slot assignment.
    let e1 = super::stable_orthogonal(axis);
    let e2 = axis.cross(e1).normalize();

    // Map each vertex to its root index, and compute per-root radial angle around the cinch axis.
    let mut vertex_root_idx = vec![0_usize; graph.positions.len()];
    let mut stack: Vec<(usize, usize)> = graph.roots.iter().enumerate().map(|(ri, &r)| (r, ri)).collect();
    while let Some((u, ri)) = stack.pop() {
        vertex_root_idx[u] = ri;
        for &v in &graph.out_edges[u] {
            stack.push((v, ri));
        }
    }

    let n_roots = graph.roots.len();
    let mut root_angles = vec![0.0_f64; n_roots];
    for (ri, &r) in graph.roots.iter().enumerate() {
        let rel = orig_positions[r] - center;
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

    // If anti-collapse clearance is active, spread angles evenly while preserving angular order.
    if spec.min_clearance_m > 0.0 && n_roots > 1 {
        let mut order: Vec<usize> = (0..n_roots).collect();
        order.sort_by(|&a, &b| root_angles[a].total_cmp(&root_angles[b]));
        #[allow(clippy::cast_precision_loss)]
        for (slot, &ri) in order.iter().enumerate() {
            root_angles[ri] = TAU * (slot as f64) / (n_roots as f64);
        }
    }

    for i in 0..graph.positions.len() {
        let u = u_norm[i];
        if spec.pin_root && u <= 1e-12 {
            continue;
        }
        let du = u - spec.gather_u;
        let sigma = if du < 0.0 { spec.width_before } else { spec.width_after };
        let mut gauss = (-0.5 * (du / sigma) * (du / sigma)).exp();
        if spec.pin_root {
            let root_fade = smoothstep(0.0, (spec.gather_u * 0.5).max(0.05), u);
            gauss *= root_fade;
        }
        let w = (spec.strength * gauss).clamp(0.0, 1.0);

        let p = orig_positions[i];
        let rel = p - center;
        let axial_coord = rel.dot(axis);
        let radial_vec = rel - axis * axial_coord;

        let ri = vertex_root_idx[i];
        let (sin_a, cos_a) = root_angles[ri].sin_cos();
        let slot_dir = (e1 * cos_a + e2 * sin_a).normalize();
        let radial_dir = if spec.min_clearance_m > 0.0 && n_roots > 1 {
            slot_dir
        } else {
            radial_vec.try_normalize().unwrap_or(slot_dir)
        };

        // Target point on cinch ring at the vertex's axial projection.
        let cinch_point = center + axis * axial_coord + radial_dir * packed_radius;
        let mut p_new = p.lerp(cinch_point, w);

        // Optional post-cinch radial flare.
        if spec.flare.abs() > 0.0 && u > spec.gather_u {
            let tail_u = ((u - spec.gather_u) / (1.0 - spec.gather_u).max(1e-6)).clamp(0.0, 1.0);
            p_new += radial_dir * (spec.flare * tail_u * tail_u);
        }

        graph.positions[i] = p_new;
    }

    if spec.preserve_length {
        graph.restore_edge_lengths(&rest_lengths);
    }

    // Smoothly enforce anti-collapse radial clearance around the cinch axis without threshold snapping.
    if spec.min_clearance_m > 0.0 && packed_radius > 0.0 {
        for i in 0..graph.positions.len() {
            let u = u_norm[i];
            if spec.pin_root && u <= 1e-12 {
                continue;
            }
            let du = u - spec.gather_u;
            let sigma = if du < 0.0 { spec.width_before } else { spec.width_after };
            let mut gauss = (-0.5 * (du / sigma) * (du / sigma)).exp();
            if spec.pin_root {
                gauss *= smoothstep(0.0, (spec.gather_u * 0.5).max(0.05), u);
            }
            let w = (spec.strength * gauss).clamp(0.0, 1.0);
            let floor_r = packed_radius * w;
            if floor_r > 1e-12 {
                let rel = graph.positions[i] - center;
                let axial = rel.dot(axis);
                let radial = rel - axis * axial;
                let cur_r = radial.length();
                if cur_r < floor_r {
                    let ri = vertex_root_idx[i];
                    let (sin_a, cos_a) = root_angles[ri].sin_cos();
                    let slot_dir = (e1 * cos_a + e2 * sin_a).normalize();
                    let dir = radial.try_normalize().unwrap_or(slot_dir);
                    graph.positions[i] = center + axis * axial + dir * floor_r;
                }
            }
        }
    }

    // Compute final reported minimum cinch radius from the post-restoration, post-clearance positions.
    let mut min_cinch_r = f64::INFINITY;
    for i in 0..graph.positions.len() {
        if (u_norm[i] - spec.gather_u).abs() < 0.1 {
            let rel = graph.positions[i] - center;
            let r_final = (rel - axis * rel.dot(axis)).length();
            min_cinch_r = min_cinch_r.min(r_final);
        }
    }

    // Transport normals smoothly and align outward from cinch axis near the tie.
    transport_graph_normals(&mut graph, &orig_frames);
    let segments = graph.segments();
    let mut tangents = vec![DVec3::NEG_Y; graph.positions.len()];
    for seg in &segments {
        let pts: Vec<DVec3> = seg.vertices.iter().map(|&v| graph.positions[v]).collect();
        let ts = polyline_tangents(&pts);
        for (&v, t) in seg.vertices.iter().zip(ts) {
            tangents[v] = t;
        }
    }
    for i in 0..graph.positions.len() {
        let u = u_norm[i];
        let du = u - spec.gather_u;
        let sigma = if du < 0.0 { spec.width_before } else { spec.width_after };
        let w = (spec.strength * (-0.5 * (du / sigma) * (du / sigma)).exp()).clamp(0.0, 1.0);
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
        vertices: graph.positions.len(),
        roots: n_roots,
        max_displacement_m: max_disp,
        min_cinch_radius_m: if min_cinch_r.is_finite() { min_cinch_r } else { 0.0 },
    };
    Ok((graph.to_mesh()?, report))
}
