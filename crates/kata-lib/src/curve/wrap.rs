//! Generic spiral/loop curve wrapping around a target manifold shell surface.

use std::collections::BTreeMap;
use std::f64::consts::TAU;

use glam::{DVec3, Vec3};
use kata_model::{Attribute, Carry, Level, Mesh, Values};
use serde::{Deserialize, Serialize};

use crate::bvh::Aabb;
use crate::rays::Rays;
use crate::signed_surface::SignedSurface;

use super::rmf::{compute_polyline_rmf, polyline_tangents};
use super::{CurveGraph, section_support_radius, smoothstep, stable_orthogonal, to_f32};

const MIN_WIDTH: f64 = 1e-4;
const MIN_THICKNESS: f64 = 1e-4;

const fn default_strands() -> usize {
    8
}
const fn default_turns() -> f64 {
    1.5
}
const fn default_samples() -> usize {
    32
}
const fn default_clearance() -> f64 {
    0.002
}
const fn default_width() -> f64 {
    0.02
}
const fn default_thickness() -> f64 {
    0.006
}
const fn default_start_lat() -> f64 {
    -65.0
}
const fn default_end_lat() -> f64 {
    70.0
}
const fn default_one() -> f64 {
    1.0
}
const fn default_tuck_u() -> f64 {
    0.18
}

/// Parameters for [`curve_wrap_surface`].
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WrapSpec {
    #[serde(default = "default_strands")]
    pub strands: usize,
    #[serde(default = "default_turns")]
    pub turns: f64,
    #[serde(default = "default_samples")]
    pub samples: usize,
    #[serde(default)]
    pub axis: Option<[f64; 3]>,
    #[serde(default)]
    pub origin: Option<[f64; 3]>,
    #[serde(default = "default_clearance")]
    pub clearance_m: f64,
    #[serde(default = "default_width")]
    pub width_m: f64,
    #[serde(default = "default_thickness")]
    pub thickness_m: f64,
    #[serde(default = "default_start_lat")]
    pub start_latitude_deg: f64,
    #[serde(default = "default_end_lat")]
    pub end_latitude_deg: f64,
    #[serde(default)]
    pub phase_deg: f64,
    #[serde(default = "default_one")]
    pub handedness: f64,
    #[serde(default)]
    pub layer_step_m: f64,
    #[serde(default)]
    pub tuck_depth_m: f64,
    #[serde(default = "default_tuck_u")]
    pub tuck_u: f64,
}

/// Structured receipt returned by [`curve_wrap_surface`].
#[derive(Clone, Debug, Serialize)]
pub struct WrapReport {
    pub strands: usize,
    pub output_points: usize,
    pub output_edges: usize,
    pub min_surface_clearance_m: f64,
    pub min_inter_strand_distance_m: f64,
    pub tuck_depth_m: f64,
}

fn validate_spec(spec: &WrapSpec) -> Result<(), String> {
    if spec.strands == 0 {
        return Err("strands must be at least 1".into());
    }
    if !spec.turns.is_finite() || spec.turns <= 0.0 {
        return Err("turns must be finite and positive".into());
    }
    if spec.samples < 4 {
        return Err("samples must be at least 4".into());
    }
    if !spec.clearance_m.is_finite() || spec.clearance_m < 0.0 {
        return Err("clearance_m must be finite and nonnegative".into());
    }
    if !spec.width_m.is_finite() || spec.width_m <= 0.0 {
        return Err("width_m must be finite and positive".into());
    }
    if !spec.thickness_m.is_finite() || spec.thickness_m <= 0.0 {
        return Err("thickness_m must be finite and positive".into());
    }
    if !spec.start_latitude_deg.is_finite()
        || !spec.end_latitude_deg.is_finite()
        || spec.start_latitude_deg <= -89.0
        || spec.start_latitude_deg >= 89.0
        || spec.end_latitude_deg <= -89.0
        || spec.end_latitude_deg >= 89.0
    {
        return Err("start_latitude_deg and end_latitude_deg must be finite and in (-89, 89)".into());
    }
    if !spec.phase_deg.is_finite() || !spec.handedness.is_finite() {
        return Err("phase_deg and handedness must be finite".into());
    }
    if !spec.layer_step_m.is_finite() || spec.layer_step_m < 0.0 {
        return Err("layer_step_m must be finite and nonnegative".into());
    }
    if !spec.tuck_depth_m.is_finite() || spec.tuck_depth_m < 0.0 {
        return Err("tuck_depth_m must be finite and nonnegative".into());
    }
    if !spec.tuck_u.is_finite() || spec.tuck_u <= 0.0 || spec.tuck_u > 0.5 {
        return Err("tuck_u must be finite and in (0, 0.5]".into());
    }
    Ok(())
}

/// Generates uniformly angularly spaced spiral/loop curves wrapping cleanly around a manifold shell `surface`
/// with optional inward tip tuck and guaranteed non-penetration.
#[allow(
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation
)]
pub fn curve_wrap_surface(surface: &Mesh, spec: &WrapSpec) -> Result<(Mesh, WrapReport), String> {
    validate_spec(spec)?;
    if surface.positions.is_empty() || surface.indices.is_empty() {
        return Err("target shell surface mesh must contain triangles".into());
    }

    let signed_surf = SignedSurface::from_obstacle_cached(surface, 0.0)?
        .ok_or_else(|| "target shell surface mesh must contain triangles".to_owned())?
        .0;
    let rays = Rays::from_triangles(&surface.positions, surface.indices.to_vec(), None)?;

    let bounds = Aabb::from_points(surface.positions.iter().map(|&p| Vec3::from(p).as_dvec3()));
    let default_origin = (bounds.min + bounds.max) * 0.5;
    let bound_radius = (bounds.max - bounds.min).length().max(1e-3);

    let origin = if let Some(o) = spec.origin {
        if !o.iter().all(|c| c.is_finite()) {
            return Err("origin must be finite".into());
        }
        DVec3::from(o)
    } else {
        default_origin
    };

    let axis = if let Some(ax) = spec.axis {
        if !ax.iter().all(|c| c.is_finite()) {
            return Err("axis must be finite".into());
        }
        DVec3::from(ax)
            .try_normalize()
            .ok_or_else(|| "axis must be nonzero".to_owned())?
    } else {
        DVec3::Y
    };

    let e1 = stable_orthogonal(axis);
    let e2 = axis.cross(e1).normalize();
    let sign = if spec.handedness < 0.0 { -1.0 } else { 1.0 };
    let total_pts = spec.strands * spec.samples;

    // Precompute outward ray directions for all (strand, sample) stations in one parallel batch.
    let mut dirs = Vec::with_capacity(total_pts);
    let mut t_vals = Vec::with_capacity(total_pts);
    let mut ray_origins = Vec::with_capacity(total_pts);
    let mut ray_dirs = Vec::with_capacity(total_pts);

    for k in 0..spec.strands {
        let theta0 = (TAU * (k as f64) / (spec.strands as f64)) + spec.phase_deg.to_radians();
        for i in 0..spec.samples {
            let t = i as f64 / (spec.samples - 1) as f64;
            let lat_deg = (spec.end_latitude_deg - spec.start_latitude_deg).mul_add(t, spec.start_latitude_deg);
            let (sin_lat, cos_lat) = lat_deg.to_radians().sin_cos();
            let theta = (sign * TAU * spec.turns).mul_add(t, theta0);
            let (sin_th, cos_th) = theta.sin_cos();
            let dir = ((e1 * cos_th + e2 * sin_th) * cos_lat + axis * sin_lat).normalize();
            dirs.push(dir);
            t_vals.push(t);
            ray_origins.push(origin.as_vec3().to_array());
            ray_dirs.push(dir.as_vec3().to_array());
        }
    }

    let hits = rays.cast(&ray_origins, &ray_dirs, true)?;
    let mut farthest_hit: Vec<Option<(f64, DVec3)>> = vec![None; total_pts];
    for hit in hits {
        let idx = hit.ray as usize;
        let dist = f64::from(hit.distance);
        if farthest_hit[idx].is_none_or(|(best_d, _)| dist > best_d) {
            farthest_hit[idx] = Some((dist, Vec3::from(hit.point).as_dvec3()));
        }
    }

    let mut positions = Vec::with_capacity(total_pts);
    let mut widths = Vec::with_capacity(total_pts);
    let mut thicknesses = Vec::with_capacity(total_pts);
    let mut twists = Vec::with_capacity(total_pts);
    let mut normals = Vec::with_capacity(total_pts);
    let mut edges = Vec::with_capacity(spec.strands * (spec.samples - 1));
    let mut curve_groups = Vec::with_capacity(total_pts);
    let mut curve_structures = Vec::with_capacity(total_pts);
    let mut strand_chains: Vec<Vec<DVec3>> = Vec::with_capacity(spec.strands);
    let mut min_surf_clr = f64::INFINITY;

    for k in 0..spec.strands {
        let mut s_pts = Vec::with_capacity(spec.samples);
        let mut s_nrms = Vec::with_capacity(spec.samples);
        for i in 0..spec.samples {
            let idx = k * spec.samples + i;
            let dir = dirs[idx];
            let t = t_vals[idx];

            let (hit_pt, raw_n) = if let Some((_, pt)) = farthest_hit[idx] {
                let (_, _, n_s) = signed_surf.signed_clearance(pt).unwrap_or((0.0, pt, dir));
                let n = if n_s.dot(dir) >= 0.0 { n_s } else { dir };
                (pt, n)
            } else {
                let probe = origin + dir * bound_radius;
                let (foot, n_s) = signed_surf.project_target(probe.as_vec3().to_array(), 0.0);
                (foot, n_s)
            };

            let tip_taper = 0.55_f64.mul_add(-smoothstep(0.75, 1.0, t), 1.0);
            let w_i = (spec.width_m * tip_taper).max(MIN_WIDTH);
            let th_i = (spec.thickness_m * tip_taper).max(MIN_THICKNESS);
            let twist_i = 0.0_f64;
            // Include the swept cross-section's support radius (>= 0.5 * curve_thickness) so swept cards
            // never penetrate the target shell.
            let approx_tangent = axis
                .cross(raw_n)
                .try_normalize()
                .unwrap_or_else(|| stable_orthogonal(raw_n));
            let support_r = section_support_radius(0.5 * w_i, 0.5 * th_i, approx_tangent, raw_n, twist_i, raw_n);
            let min_center_clr = spec.clearance_m + support_r;

            let layer_lift = spec.layer_step_m * (spec.turns * t);
            let offset = if spec.tuck_depth_m > 0.0 {
                let tuck_blend = smoothstep(1.0 - spec.tuck_u, 1.0, t);
                let body_lift = spec.tuck_depth_m + layer_lift;
                body_lift.mul_add(1.0 - tuck_blend, min_center_clr)
            } else {
                min_center_clr + layer_lift
            };

            let mut pos = hit_pt + raw_n * offset;
            // Enforce strict non-penetration of the full swept cross-section against the signed surface.
            if let Some((sd, foot, n_s)) = signed_surf.signed_clearance(pos) {
                if sd < min_center_clr {
                    pos = foot + n_s * min_center_clr;
                    min_surf_clr = min_surf_clr.min(spec.clearance_m);
                } else {
                    min_surf_clr = min_surf_clr.min(sd - support_r);
                }
            }

            s_pts.push(pos);
            s_nrms.push(raw_n);
            widths.push(to_f32(w_i));
            thicknesses.push(to_f32(th_i));
            twists.push(to_f32(twist_i));
            curve_groups.push(i32::try_from(k).unwrap_or(i32::MAX));
            curve_structures.push(0_i32);
        }

        let tangents = polyline_tangents(&s_pts);
        let rmf = compute_polyline_rmf(&s_pts, s_nrms.first().copied());
        let base = positions.len();
        for i in 0..spec.samples {
            positions.push(s_pts[i]);
            let t = tangents[i];
            let ortho = (s_nrms[i] - t * s_nrms[i].dot(t))
                .try_normalize()
                .unwrap_or(rmf[i].normal);
            normals.push(ortho);
        }
        for i in 0..(spec.samples - 1) {
            edges.push([base + i, base + i + 1]);
        }
        strand_chains.push(s_pts);
    }

    // Measure minimum inter-strand distance across distinct strands.
    let mut min_inter = f64::INFINITY;
    if spec.strands > 1 {
        for a in 0..spec.strands {
            for b in (a + 1)..spec.strands {
                for &pa in &strand_chains[a] {
                    for &pb in &strand_chains[b] {
                        let d = pa.distance(pb);
                        if d < min_inter {
                            min_inter = d;
                        }
                    }
                }
            }
        }
    } else {
        min_inter = 0.0;
    }

    let mut graph = CurveGraph::from_parts(
        positions,
        widths,
        thicknesses,
        twists,
        normals,
        true,
        edges,
        BTreeMap::new(),
    )?;
    graph.extra_point_attrs.insert(
        "curve_group".to_owned(),
        Attribute {
            level: Level::Point,
            carry: Carry::Majority,
            width: 1,
            values: Values::I32(curve_groups.into()),
            edges: None,
        },
    );
    graph.extra_point_attrs.insert(
        "curve_structure".to_owned(),
        Attribute {
            level: Level::Point,
            carry: Carry::Majority,
            width: 1,
            values: Values::I32(curve_structures.into()),
            edges: None,
        },
    );

    let report = WrapReport {
        strands: spec.strands,
        output_points: graph.positions.len(),
        output_edges: graph.edges.len(),
        min_surface_clearance_m: if min_surf_clr.is_finite() { min_surf_clr } else { 0.0 },
        min_inter_strand_distance_m: if min_inter.is_finite() { min_inter } else { 0.0 },
        tuck_depth_m: spec.tuck_depth_m,
    };
    Ok((graph.to_mesh()?, report))
}
