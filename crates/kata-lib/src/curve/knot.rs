//! Part-agnostic parametric folded-loop, rosette, figure-eight, torus-coil, and chignon curve generator.

use std::collections::BTreeMap;
use std::f64::consts::{FRAC_PI_2, PI, TAU};

use glam::DVec3;
use kata_model::{Attribute, Carry, Level, Mesh, Values};
use serde::{Deserialize, Serialize};

use crate::signed_surface::SignedSurface;

use super::rmf::{MAX_ADAPTIVE_SEGMENT_POINTS, compute_polyline_rmf, orthogonalize_normal, polyline_tangents};
use super::{CurveGraph, polyline_curvatures, smoothstep, stable_orthogonal, to_f32};

const MIN_SIZE_M: f64 = 1e-4;
const MAX_RIBBON_CURVATURE_PROD: f64 = 0.50;

fn default_pattern() -> String {
    "rosette".to_owned()
}
const fn default_radius() -> f64 {
    0.04
}
const fn default_lobes() -> usize {
    3
}
const fn default_layers() -> usize {
    1
}
const fn default_turns() -> f64 {
    1.0
}
const fn default_samples() -> usize {
    32
}
const fn default_width() -> f64 {
    0.02
}
const fn default_thickness() -> f64 {
    0.006
}
const fn default_tuck_center() -> f64 {
    0.35
}
const fn default_overlap_lift() -> f64 {
    0.004
}
const fn default_ribbon_roll_deg() -> f64 {
    20.0
}

/// Parameters for [`curve_knot`].
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct KnotSpec {
    #[serde(default = "default_pattern")]
    pub pattern: String,
    #[serde(default)]
    pub center: [f64; 3],
    #[serde(default)]
    pub axis: Option<[f64; 3]>,
    #[serde(default)]
    pub up: Option<[f64; 3]>,
    #[serde(default = "default_radius")]
    pub radius_m: f64,
    #[serde(default = "default_lobes")]
    pub lobes: usize,
    #[serde(default = "default_layers")]
    pub layers: usize,
    #[serde(default = "default_turns")]
    pub turns: f64,
    #[serde(default = "default_samples")]
    pub samples: usize,
    #[serde(default = "default_width")]
    pub width_m: f64,
    #[serde(default = "default_thickness")]
    pub thickness_m: f64,
    #[serde(default = "default_tuck_center")]
    pub tuck_center: f64,
    #[serde(default = "default_overlap_lift")]
    pub overlap_lift_m: f64,
    #[serde(default = "default_ribbon_roll_deg")]
    pub ribbon_roll_deg: f64,
    #[serde(default)]
    pub tilt_deg: f64,
    #[serde(default)]
    pub seat_offset_m: f64,
    #[serde(default)]
    pub mirror: bool,
}

/// Structured report returned by [`curve_knot`].
#[derive(Clone, Debug, Serialize)]
pub struct KnotReport {
    pub pattern: String,
    pub strands: usize,
    pub layers: usize,
    pub output_points: usize,
    pub output_edges: usize,
    pub min_surface_clearance_m: f64,
    pub seated: bool,
    pub mirrored: bool,
}

#[derive(Clone, Copy)]
enum KnotPattern {
    Rosette,
    FigureEight,
    TorusCoil,
    FoldedBun,
}

impl KnotPattern {
    fn parse(raw: &str) -> Result<Self, String> {
        match raw {
            "rosette" => Ok(Self::Rosette),
            "figure_eight" => Ok(Self::FigureEight),
            "torus_coil" => Ok(Self::TorusCoil),
            "folded_bun" => Ok(Self::FoldedBun),
            other => Err(format!(
                "unknown knot pattern {other:?}; choose 'rosette', 'figure_eight', 'torus_coil', or 'folded_bun'"
            )),
        }
    }
}

fn check_vec3(v: [f64; 3], name: &str) -> Result<DVec3, String> {
    if !v.iter().all(|c| c.is_finite()) {
        return Err(format!("{name} must be finite"));
    }
    Ok(DVec3::from(v))
}

fn validate_spec(spec: &KnotSpec) -> Result<KnotPattern, String> {
    let pattern = KnotPattern::parse(&spec.pattern)?;
    let _ = check_vec3(spec.center, "center")?;
    if let Some(ax) = spec.axis {
        let v = check_vec3(ax, "axis")?;
        if v.length_squared() <= 1e-18 {
            return Err("axis must be nonzero".into());
        }
    }
    if let Some(up) = spec.up {
        let v = check_vec3(up, "up")?;
        if v.length_squared() <= 1e-18 {
            return Err("up must be nonzero".into());
        }
    }
    if !spec.radius_m.is_finite() || spec.radius_m <= 0.0 {
        return Err("radius_m must be finite and positive".into());
    }
    if spec.lobes == 0 {
        return Err("lobes must be at least 1".into());
    }
    if spec.layers == 0 {
        return Err("layers must be at least 1".into());
    }
    if !spec.turns.is_finite() || spec.turns <= 0.0 {
        return Err("turns must be finite and positive".into());
    }
    if spec.samples < 8 {
        return Err("samples must be at least 8".into());
    }
    if !spec.width_m.is_finite() || spec.width_m <= 0.0 {
        return Err("width_m must be finite and positive".into());
    }
    if !spec.thickness_m.is_finite() || spec.thickness_m <= 0.0 {
        return Err("thickness_m must be finite and positive".into());
    }
    if !spec.tuck_center.is_finite() || !(0.0..=0.9).contains(&spec.tuck_center) {
        return Err("tuck_center must be finite and in [0, 0.9]".into());
    }
    if !spec.overlap_lift_m.is_finite() || spec.overlap_lift_m < 0.0 {
        return Err("overlap_lift_m must be finite and nonnegative".into());
    }
    if !spec.ribbon_roll_deg.is_finite() || !(-85.0..=85.0).contains(&spec.ribbon_roll_deg) {
        return Err("ribbon_roll_deg must be finite and in [-85, 85]".into());
    }
    if !spec.tilt_deg.is_finite() || !(-60.0..=60.0).contains(&spec.tilt_deg) {
        return Err("tilt_deg must be finite and in [-60, 60]".into());
    }
    if !spec.seat_offset_m.is_finite() || spec.seat_offset_m < 0.0 {
        return Err("seat_offset_m must be finite and nonnegative".into());
    }
    Ok(pattern)
}

#[derive(Clone, Copy)]
struct LocalSample {
    x: f64,
    y: f64,
    z: f64,
    n_local: DVec3,
    width: f32,
    thickness: f32,
    twist: f32,
}

fn reflect_x(v: DVec3) -> DVec3 {
    DVec3::new(-v.x, v.y, v.z)
}

fn ribbon_support_half(width: f64, thickness: f64, twist_deg: f64) -> f64 {
    let (sin_t, cos_t) = twist_deg.to_radians().sin_cos();
    (0.5 * width).mul_add(sin_t.abs(), 0.5 * thickness * cos_t.abs())
}

/// Scales per-strand sample count with `spec.turns` so multi-turn coils and figure-eights keep smooth angular steps.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
fn effective_samples(pattern: KnotPattern, spec: &KnotSpec) -> usize {
    let turn_min = match pattern {
        KnotPattern::Rosette => ((spec.turns.clamp(0.4, 2.0) * 16.0).ceil() as usize).saturating_add(1),
        KnotPattern::FigureEight => ((spec.turns * 32.0).ceil() as usize).saturating_add(1),
        KnotPattern::TorusCoil => {
            let minor_turns = (spec.turns * 3.0).max(1.0);
            ((minor_turns * 20.0).ceil() as usize).saturating_add(1)
        }
        KnotPattern::FoldedBun => ((spec.turns * 24.0).ceil() as usize).saturating_add(1),
    };
    spec.samples.max(turn_min).min(MAX_ADAPTIVE_SEGMENT_POINTS)
}

/// Symmetric `[0.25, 0.5, 0.25]` strand smoothing for scalar surface drops and interpolated surface normals.
fn smooth_seated_samples(drops: &mut [f64], normals: &mut [DVec3], passes: usize) {
    let m = drops.len();
    if m < 3 {
        return;
    }
    let mut next_d = vec![0.0_f64; m];
    let mut next_n = vec![DVec3::Z; m];
    for _ in 0..passes {
        next_d[0] = drops[0];
        next_d[m - 1] = drops[m - 1];
        next_n[0] = normals[0];
        next_n[m - 1] = normals[m - 1];
        for i in 1..(m - 1) {
            next_d[i] = 0.25_f64.mul_add(drops[i + 1], 0.5_f64.mul_add(drops[i], 0.25 * drops[i - 1]));
            let avg_n = normals[i - 1] * 0.25 + normals[i] * 0.5 + normals[i + 1] * 0.25;
            next_n[i] = avg_n.try_normalize().unwrap_or(normals[i]);
        }
        drops.copy_from_slice(&next_d);
        normals.copy_from_slice(&next_n);
    }
}

/// Evaluates all strands for one knot instance in local `(x, y, z)` coordinates (where `+z` is `axis`).
#[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
fn build_local_strands(pattern: KnotPattern, spec: &KnotSpec) -> Vec<(usize, Vec<LocalSample>)> {
    let mut strands = Vec::with_capacity(spec.layers * spec.lobes);
    let eff_samples = effective_samples(pattern, spec);
    let tilt_rad = spec.tilt_deg.to_radians();
    let tilt_sin = tilt_rad.sin();

    for layer in 0..spec.layers {
        let layer_frac = (layer as f64) / (spec.layers as f64);
        let layer_scale = 0.24_f64.mul_add(-layer_frac, 1.0);
        let z_layer = (layer as f64) * 0.6_f64.mul_add(spec.thickness_m, spec.overlap_lift_m);
        let layer_w_scale = 0.15_f64.mul_add(-layer_frac, 1.0);

        for lobe in 0..spec.lobes {
            let mut pts = Vec::with_capacity(eff_samples);
            for i in 0..eff_samples {
                let param_t = (i as f64) / ((eff_samples - 1) as f64);
                let psi = PI * param_t;
                let crest = psi.sin().max(0.0);
                // Taper width & thickness cleanly into tucked roots/tips while keeping full blade along the crest.
                let w_env = 0.65_f64.mul_add(crest.sqrt(), 0.35);
                let th_env = 0.55_f64.mul_add(crest.sqrt(), 0.45);
                let w_i = to_f32((spec.width_m * layer_w_scale * w_env).max(MIN_SIZE_M));
                let th_i = to_f32((spec.thickness_m * layer_w_scale * th_env).max(MIN_SIZE_M));

                let sample = match pattern {
                    KnotPattern::Rosette => {
                        let r_out = spec.radius_m * layer_scale;
                        let r_in = (r_out * (1.0 - spec.tuck_center)).clamp(r_out * 0.12, r_out * 0.85);
                        let theta_0 =
                            (layer as f64).mul_add(PI / (spec.lobes as f64), TAU * (lobe as f64) / (spec.lobes as f64));
                        let half_span = (PI / (spec.lobes as f64).max(2.0)) * 1.18 * spec.turns.clamp(0.4, 2.0);
                        let theta = half_span.mul_add(2.0_f64.mul_add(param_t, -1.0), theta_0);
                        let r_t = (r_out - r_in).mul_add(crest.powf(0.85), r_in);
                        let (sin_th, cos_th) = theta.sin_cos();
                        let x = r_t * cos_th;
                        let y = r_t * sin_th;
                        let shingle =
                            (0.65 * spec.overlap_lift_m).mul_add(crest, spec.overlap_lift_m * (1.0 - param_t));
                        let cup = (r_t - r_in) * tilt_sin;
                        let z = z_layer + shingle + cup;
                        let n_local = DVec3::new(0.28 * cos_th, 0.28 * sin_th, 1.0).normalize();
                        let twist = to_f32(spec.ribbon_roll_deg * psi.cos());
                        LocalSample {
                            x,
                            y,
                            z,
                            n_local,
                            width: w_i,
                            thickness: th_i,
                            twist,
                        }
                    }
                    KnotPattern::FigureEight => {
                        let spread = if spec.lobes > 1 {
                            ((lobe as f64) / ((spec.lobes - 1) as f64) - 0.5) * 0.26
                        } else {
                            0.0
                        };
                        let semi_major = spec.radius_m * layer_scale * (1.0 + spread);
                        let semi_minor = semi_major * 0.55;
                        let margin = 0.04_f64;
                        let phi_start = margin.mul_add(TAU, -FRAC_PI_2);
                        let phi_span = 2.0_f64.mul_add(-margin, spec.turns).max(0.5) * TAU;
                        let phi = phi_span.mul_add(param_t, phi_start);
                        let x = semi_major * phi.cos();
                        let y = semi_minor * (2.0 * phi).sin();
                        let over_under = 0.55_f64.mul_add(spec.thickness_m, spec.overlap_lift_m) * phi.sin();
                        let tuck_drop = -spec.overlap_lift_m * spec.tuck_center * (1.0 - crest);
                        let lobe_step = (lobe as f64) * 0.35 * spec.overlap_lift_m;
                        let radial_r = x.hypot(y);
                        let z = radial_r.mul_add(tilt_sin, z_layer + lobe_step + over_under + tuck_drop);
                        let n_local = DVec3::new(
                            0.22 * (x / semi_major.max(1e-6)),
                            0.22 * (y / semi_minor.max(1e-6)),
                            1.0,
                        )
                        .normalize();
                        let twist = to_f32(spec.ribbon_roll_deg * phi.cos());
                        LocalSample {
                            x,
                            y,
                            z,
                            n_local,
                            width: w_i,
                            thickness: th_i,
                            twist,
                        }
                    }
                    KnotPattern::TorusCoil => {
                        let r_major = spec.radius_m * (0.72 * layer_scale);
                        let r_minor = 0.25_f64.mul_add(
                            spec.overlap_lift_m,
                            (spec.radius_m * 0.28 * layer_scale).max(spec.thickness_m * 1.1),
                        );
                        let minor_turns = (spec.turns * 3.0).max(1.0);
                        let alpha_0 = (layer as f64).mul_add(0.7, TAU * (lobe as f64) / (spec.lobes as f64));
                        let theta = (TAU * 0.96).mul_add(param_t, (layer as f64) * 0.35);
                        let alpha = minor_turns.mul_add(theta, alpha_0);
                        let (sin_a, cos_a) = alpha.sin_cos();
                        let (sin_th, cos_th) = theta.sin_cos();
                        let end_blend =
                            smoothstep(0.0, 0.12, param_t).mul_add(-(1.0 - smoothstep(0.88, 1.0, param_t)), 1.0);
                        let end_tuck = (spec.tuck_center * 0.4).mul_add(-end_blend, 1.0);
                        let radial = r_minor.mul_add(cos_a, r_major * end_tuck);
                        let x = radial * cos_th;
                        let y = radial * sin_th;
                        let z = (radial - r_major).mul_add(tilt_sin, r_minor.mul_add(1.0 + sin_a, z_layer));
                        let n_local = DVec3::new(cos_th * cos_a, sin_th * cos_a, sin_a).normalize();
                        let twist = to_f32(spec.ribbon_roll_deg * sin_a);
                        LocalSample {
                            x,
                            y,
                            z,
                            n_local,
                            width: w_i,
                            thickness: th_i,
                            twist,
                        }
                    }
                    KnotPattern::FoldedBun => {
                        let r_dome = spec.radius_m * layer_scale;
                        let h_dome = spec
                            .overlap_lift_m
                            .mul_add(layer as f64, spec.radius_m * 0.18_f64.mul_add(layer_frac, 0.62));
                        let theta_0 =
                            (layer as f64).mul_add(PI / (spec.lobes as f64), TAU * (lobe as f64) / (spec.lobes as f64));
                        let off_pole = r_dome * 0.12_f64.mul_add(layer_frac, 0.28);
                        let end_tuck = (spec.tuck_center * 0.45).mul_add(-(1.0 - crest), 1.0);
                        let local_u = -r_dome * end_tuck * psi.cos();
                        let local_v = off_pole * crest;
                        let swirl = (0.65 * spec.turns * PI * (param_t - 0.5)) * crest;
                        let (sin_rot, cos_rot) = (theta_0 + swirl).sin_cos();
                        let x = cos_rot.mul_add(local_u, -sin_rot * local_v);
                        let y = sin_rot.mul_add(local_u, cos_rot * local_v);
                        let shingle = spec.overlap_lift_m
                            * (1.0 - param_t)
                            * 0.5_f64.mul_add((lobe as f64) / (spec.lobes as f64), 1.0);
                        let z = (r_dome * crest * 0.25).mul_add(tilt_sin, h_dome.mul_add(crest, z_layer) + shingle);
                        let n_local = DVec3::new(
                            x / r_dome.max(1e-6),
                            y / r_dome.max(1e-6),
                            (z - z_layer) / h_dome.max(1e-6) + 0.25,
                        )
                        .normalize();
                        let twist = to_f32(spec.ribbon_roll_deg * psi.cos());
                        LocalSample {
                            x,
                            y,
                            z,
                            n_local,
                            width: w_i,
                            thickness: th_i,
                            twist,
                        }
                    }
                };
                pts.push(sample);
            }
            strands.push((layer, pts));
        }
    }
    strands
}

struct KnotFrame {
    origin: DVec3,
    e1: DVec3,
    e2: DVec3,
    axis: DVec3,
    flip_twist: bool,
}

fn resolve_frame(
    center: DVec3,
    axis_opt: Option<DVec3>,
    up_opt: Option<DVec3>,
    surface: Option<&SignedSurface>,
    mirrored: bool,
) -> (KnotFrame, bool) {
    let mut seated_origin = center;
    let mut surf_axis = None;
    let hit_surface = surface.is_some_and(|surf| {
        if let Some((_, foot, n_s, closed)) = surf.component_clearance(center) {
            let out = if closed || axis_opt.is_none_or(|a| n_s.dot(a) >= 0.0) {
                n_s
            } else {
                -n_s
            };
            seated_origin = foot;
            surf_axis = Some(out);
        } else {
            let (foot, n_s) = surf.project_target(center.as_vec3().to_array(), 0.0);
            seated_origin = foot;
            surf_axis = Some(n_s);
        }
        true
    });

    let axis = axis_opt
        .and_then(DVec3::try_normalize)
        .or(surf_axis)
        .unwrap_or(DVec3::Z);

    let up_hint = up_opt.unwrap_or(DVec3::Y);
    let e2 = orthogonalize_normal(up_hint, axis).unwrap_or_else(|| stable_orthogonal(axis));
    let mut e1 = e2.cross(axis).normalize();
    if mirrored {
        e1 = -e1;
    }

    (
        KnotFrame {
            origin: seated_origin,
            e1,
            e2,
            axis,
            flip_twist: mirrored,
        },
        hit_surface,
    )
}

/// Generates parametric folded-loop, rosette, figure-eight, torus-coil, or folded-bun directed-tree curves,
/// optionally conformed and seated onto a backing `surface`.
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
pub fn curve_knot(surface: Option<&Mesh>, spec: &KnotSpec) -> Result<(Mesh, KnotReport), String> {
    let pattern = validate_spec(spec)?;
    let backing = surface.map(SignedSurface::from_obstacle).transpose()?;

    let center = DVec3::from(spec.center);
    let axis_opt = spec.axis.map(DVec3::from);
    let up_opt = spec.up.map(DVec3::from);

    let local_strands = build_local_strands(pattern, spec);
    let z_min = local_strands
        .iter()
        .flat_map(|(_, pts)| pts.iter().map(|s| s.z))
        .fold(f64::INFINITY, f64::min);

    let mut instances: Vec<(KnotFrame, i32, Option<&'static str>)> =
        Vec::with_capacity(if spec.mirror { 2 } else { 1 });
    let (frame_l, seated_l) = resolve_frame(center, axis_opt, up_opt, backing.as_deref(), false);
    let mut any_seated = seated_l;
    instances.push((frame_l, 0, spec.mirror.then_some("region/knot.L")));

    if spec.mirror {
        let (frame_r, seated_r) = resolve_frame(
            reflect_x(center),
            axis_opt.map(reflect_x),
            up_opt.map(reflect_x),
            backing.as_deref(),
            true,
        );
        any_seated |= seated_r;
        instances.push((frame_r, 1, Some("region/knot.R")));
    }

    let mut positions = Vec::new();
    let mut widths = Vec::new();
    let mut thicknesses = Vec::new();
    let mut twists = Vec::new();
    let mut normals = Vec::new();
    let mut edges = Vec::new();
    let mut curve_groups = Vec::new();
    let mut curve_structures = Vec::new();
    let mut curve_members = Vec::new();
    let mut edge_regions: BTreeMap<String, Vec<bool>> = BTreeMap::new();
    if spec.mirror {
        edge_regions.insert("region/knot.L".to_owned(), Vec::new());
        edge_regions.insert("region/knot.R".to_owned(), Vec::new());
    }

    let mut min_surf_clr = f64::INFINITY;
    let mut total_strands = 0_usize;

    for (frame, struct_id, region_key) in &instances {
        for (member_idx, (layer_idx, samples)) in local_strands.iter().enumerate() {
            let mut s_pts = Vec::with_capacity(samples.len());
            let mut s_nrms = Vec::with_capacity(samples.len());
            let mut s_widths = Vec::with_capacity(samples.len());
            let mut s_thick = Vec::with_capacity(samples.len());
            let mut s_twists = Vec::with_capacity(samples.len());

            if let Some(surf) = backing.as_deref() {
                let mut probes = Vec::with_capacity(samples.len());
                let mut drops = Vec::with_capacity(samples.len());
                let mut surf_nrms = Vec::with_capacity(samples.len());
                for sample in samples {
                    let probe_xy = frame.origin + frame.e1 * sample.x + frame.e2 * sample.y;
                    let (foot_xy, out_xy) = if let Some((_, foot, n_s, closed)) = surf.component_clearance(probe_xy) {
                        let out = if closed || n_s.dot(frame.axis) >= 0.0 {
                            n_s
                        } else {
                            -n_s
                        };
                        (foot, out)
                    } else {
                        let (foot, n_s) = surf.project_target(probe_xy.as_vec3().to_array(), 0.0);
                        let out = if n_s.dot(frame.axis) >= 0.0 { n_s } else { -n_s };
                        (foot, out)
                    };
                    probes.push(probe_xy);
                    // Project along smooth interpolated vertex normal to eliminate faceted Voronoi edge stalling.
                    drops.push((probe_xy - foot_xy).dot(out_xy));
                    surf_nrms.push(out_xy);
                }
                smooth_seated_samples(&mut drops, &mut surf_nrms, 2);

                let m_s = samples.len();
                let mut smooth_supports = Vec::with_capacity(m_s);
                for (idx, sample) in samples.iter().enumerate() {
                    let param_t = (idx as f64) / ((m_s - 1).max(1) as f64);
                    let crest = (PI * param_t).sin().max(0.0);
                    // C^infty upper width envelope avoids the infinite d/dt sqrt(sin(pi*t)) slope at t=0,1.
                    let exact_sup = ribbon_support_half(
                        f64::from(sample.width),
                        f64::from(sample.thickness),
                        f64::from(sample.twist),
                    );
                    let w_env = 0.65_f64.mul_add(crest.sqrt(), 0.35);
                    let smooth_w_env = 0.37_f64.mul_add(crest, 0.63);
                    let smooth_w = f64::from(sample.width) * (smooth_w_env / w_env).max(1.0);
                    let smooth_sup =
                        ribbon_support_half(smooth_w, f64::from(sample.thickness), f64::from(sample.twist));
                    smooth_supports.push(exact_sup.max(smooth_sup));
                }

                for (((sample, &probe_xy), (&drop_s, &out_xy)), &support_half) in samples
                    .iter()
                    .zip(&probes)
                    .zip(drops.iter().zip(&surf_nrms))
                    .zip(&smooth_supports)
                {
                    let z_above = (sample.z - z_min).max(0.0);
                    let foot_smooth = probe_xy - out_xy * drop_s;
                    let mut p = foot_smooth + out_xy * (spec.seat_offset_m + support_half + z_above);
                    let exact_support = ribbon_support_half(
                        f64::from(sample.width),
                        f64::from(sample.thickness),
                        f64::from(sample.twist),
                    );
                    let floor = spec.seat_offset_m + exact_support;
                    if let Some((sd, foot_s, n_s, closed_s)) = surf.component_clearance(p) {
                        let out_s = if closed_s || n_s.dot(out_xy) >= 0.0 { n_s } else { -n_s };
                        let h = if closed_s { sd } else { (p - foot_s).dot(out_s) };
                        if h < floor {
                            // Push smoothly outward without snapping laterally onto faceted triangle edges.
                            p += out_s * (floor - h);
                            min_surf_clr = min_surf_clr.min(spec.seat_offset_m);
                        } else {
                            min_surf_clr = min_surf_clr.min(h - exact_support);
                        }
                    }
                    let n_world =
                        (frame.e1 * sample.n_local.x + frame.e2 * sample.n_local.y + out_xy * sample.n_local.z)
                            .try_normalize()
                            .unwrap_or(out_xy);
                    s_pts.push(p);
                    s_nrms.push(n_world);
                    s_widths.push(sample.width);
                    s_thick.push(sample.thickness);
                    s_twists.push(if frame.flip_twist { -sample.twist } else { sample.twist });
                }
            } else {
                for sample in samples {
                    let z_above = (sample.z - z_min).max(0.0);
                    let p = frame.origin
                        + frame.e1 * sample.x
                        + frame.e2 * sample.y
                        + frame.axis * (spec.seat_offset_m + z_above);
                    let n_world =
                        (frame.e1 * sample.n_local.x + frame.e2 * sample.n_local.y + frame.axis * sample.n_local.z)
                            .try_normalize()
                            .unwrap_or(frame.axis);
                    s_pts.push(p);
                    s_nrms.push(n_world);
                    s_widths.push(sample.width);
                    s_thick.push(sample.thickness);
                    s_twists.push(if frame.flip_twist { -sample.twist } else { sample.twist });
                }
            }

            let tangents = polyline_tangents(&s_pts);
            let rmf = compute_polyline_rmf(&s_pts, s_nrms.first().copied());
            let base = positions.len();
            let group_id = i32::try_from(*layer_idx).unwrap_or(i32::MAX);
            let member_id = i32::try_from(member_idx).unwrap_or(i32::MAX);

            let mut s_orthos = Vec::with_capacity(s_pts.len());
            for i in 0..s_pts.len() {
                s_orthos.push(orthogonalize_normal(s_nrms[i], tangents[i]).unwrap_or(rmf[i].normal));
            }
            // Guard ribbon cross-section against tight 3D curvature (including banked/twisted turns) so
            // swept meshes stay manifold with zero inverted faces.
            let raw_kappas = polyline_curvatures(&s_pts);
            let m = s_pts.len();
            for i in 0..m {
                let mut k_eff = raw_kappas[i];
                if i > 0 {
                    k_eff = k_eff.max(raw_kappas[i - 1]);
                }
                if i + 1 < m {
                    k_eff = k_eff.max(raw_kappas[i + 1]);
                }
                let half_w = 0.5 * f64::from(s_widths[i]);
                if k_eff * half_w > MAX_RIBBON_CURVATURE_PROD {
                    let scale = MAX_RIBBON_CURVATURE_PROD / (k_eff * half_w);
                    s_widths[i] = to_f32((f64::from(s_widths[i]) * scale).max(MIN_SIZE_M));
                    s_thick[i] = to_f32((f64::from(s_thick[i]) * scale.sqrt()).max(MIN_SIZE_M));
                }
            }

            for i in 0..s_pts.len() {
                positions.push(s_pts[i]);
                widths.push(s_widths[i]);
                thicknesses.push(s_thick[i]);
                twists.push(s_twists[i]);
                normals.push(s_orthos[i]);
                curve_groups.push(group_id);
                curve_structures.push(*struct_id);
                curve_members.push(member_id);
            }
            for i in 0..(s_pts.len() - 1) {
                edges.push([base + i, base + i + 1]);
                for (name, mask) in &mut edge_regions {
                    mask.push(region_key.is_some_and(|rk| rk == name));
                }
            }
            total_strands += 1;
        }
    }

    let mut graph = CurveGraph::from_parts(
        positions,
        widths,
        thicknesses,
        twists,
        normals,
        true,
        edges,
        edge_regions,
    )?;
    for (name, vals) in [
        ("curve_group", curve_groups),
        ("curve_structure", curve_structures),
        ("curve_member", curve_members),
    ] {
        graph.extra_point_attrs.insert(
            name.to_owned(),
            Attribute {
                level: Level::Point,
                carry: Carry::Majority,
                width: 1,
                values: Values::I32(vals.into()),
                edges: None,
            },
        );
    }

    let report = KnotReport {
        pattern: spec.pattern.clone(),
        strands: total_strands,
        layers: spec.layers,
        output_points: graph.positions.len(),
        output_edges: graph.edges.len(),
        min_surface_clearance_m: if min_surf_clr.is_finite() { min_surf_clr } else { 0.0 },
        seated: any_seated,
        mirrored: spec.mirror,
    };
    Ok((graph.to_mesh()?, report))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    fn uv_sphere(radius: f32) -> Mesh {
        let rings = 16_usize;
        let sectors = 32_usize;
        let mut positions = Vec::with_capacity(2 + (rings - 1) * sectors);
        let mut indices = Vec::new();
        positions.push([0.0, radius, 0.0]);
        for r in 1..rings {
            let v = (r as f32) / (rings as f32);
            let phi = std::f32::consts::PI * v;
            for s in 0..sectors {
                let u = (s as f32) / (sectors as f32);
                let theta = std::f32::consts::TAU * u;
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
            let s_next = (s + 1) % sectors;
            indices.push([0, (1 + s_next) as u32, (1 + s) as u32]);
        }
        for r in 0..(rings - 2) {
            for s in 0..sectors {
                let s_next = (s + 1) % sectors;
                let a = (1 + r * sectors + s) as u32;
                let b = (1 + r * sectors + s_next) as u32;
                let c = (1 + (r + 1) * sectors + s) as u32;
                let d = (1 + (r + 1) * sectors + s_next) as u32;
                indices.push([a, b, c]);
                indices.push([b, d, c]);
            }
        }
        let last_ring = 1 + (rings - 2) * sectors;
        for s in 0..sectors {
            let s_next = (s + 1) % sectors;
            indices.push([(last_ring + s) as u32, (last_ring + s_next) as u32, south]);
        }
        Mesh {
            positions: positions.into(),
            indices: indices.into(),
            ..Mesh::default()
        }
    }

    #[test]
    fn all_four_patterns_produce_valid_directed_trees_and_seat_on_sphere() {
        let radius = 0.10_f64;
        let sphere = uv_sphere(0.10);
        for pattern in ["rosette", "figure_eight", "torus_coil", "folded_bun"] {
            let spec: KnotSpec = serde_json::from_value(serde_json::json!({
                "pattern": pattern,
                "center": [0.05, 0.0, 0.086],
                "radius_m": 0.035,
                "lobes": 4,
                "layers": 2,
                "samples": 24,
                "seat_offset_m": 0.001,
                "mirror": true
            }))
            .expect("spec");

            let (mesh, rep) = curve_knot(Some(&sphere), &spec).expect("knot");
            assert!(rep.seated);
            assert!(rep.mirrored);
            assert_eq!(rep.strands, 2 * 4 * 2);
            assert!(
                rep.min_surface_clearance_m >= 0.0009,
                "{pattern} penetrated surface: {}",
                rep.min_surface_clearance_m
            );
            let g = CurveGraph::from_mesh(&mesh).expect("valid tree");
            assert!(!g.has_branches());
            assert_eq!(g.roots.len(), 16);
            assert!(g.edge_regions.contains_key("region/knot.L"));
            assert!(g.edge_regions.contains_key("region/knot.R"));
            let max_twist = g.twists.iter().map(|t| t.abs()).fold(0.0_f32, f32::max);
            assert!(
                max_twist > 10.0,
                "{pattern} expected degree-valued ribbon_roll_deg (>10 deg), got {max_twist}"
            );
            for p in &g.positions {
                assert!(
                    p.length() >= radius + 0.0005,
                    "{pattern} vertex fell inside sphere: r={:.5}",
                    p.length()
                );
            }
            for n in &g.normals {
                assert!(n.is_finite());
                assert!((n.length() - 1.0).abs() < 1e-4);
            }
        }
    }
}
