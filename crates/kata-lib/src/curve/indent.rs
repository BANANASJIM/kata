//! Generic inward contact indentation of directed curves against a backing surface and external pressers.

use glam::DVec3;
use kata_model::Mesh;
use serde::{Deserialize, Serialize};

use crate::rays::Rays;
use crate::signed_surface::SignedSurface;

use super::rmf::{compute_vertex_rmf, transport_graph_normals};
use super::{CurveGraph, smoothstep, stable_orthogonal, to_f32};

const MIN_LEN: f64 = 1e-9;
const MIN_THICKNESS: f64 = 1e-5;

const fn default_min_surface_clearance() -> f64 {
    0.001
}
const fn default_presser_clearance() -> f64 {
    0.0005
}
const fn default_band_falloff() -> f64 {
    0.015
}
const fn default_thickness_compress() -> f64 {
    0.5
}
const fn default_true() -> bool {
    true
}
fn default_transport() -> String {
    "rmf".to_owned()
}

/// Parameters for [`curve_indent_by_collider`].
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct IndentSpec {
    #[serde(default = "default_min_surface_clearance")]
    pub min_surface_clearance_m: f64,
    #[serde(default = "default_presser_clearance")]
    pub presser_clearance_m: f64,
    #[serde(default = "default_band_falloff")]
    pub band_falloff_m: f64,
    #[serde(default = "default_thickness_compress")]
    pub thickness_compress: f64,
    #[serde(default)]
    pub shoulder_bulge: f64,
    #[serde(default = "default_true")]
    pub pin_root: bool,
    #[serde(default = "default_true")]
    pub preserve_length: bool,
    #[serde(default = "default_transport")]
    pub transport: String,
}

/// Structured receipt returned by [`curve_indent_by_collider`].
#[derive(Clone, Debug, Serialize)]
pub struct IndentReport {
    pub vertices: usize,
    pub indented_vertices: usize,
    pub max_indent_m: f64,
    pub max_bulge_m: f64,
    pub min_surface_clearance_m: f64,
    pub min_thickness_ratio: f64,
    pub preserved_length: bool,
    pub transport: String,
}

fn validate_spec(spec: &IndentSpec) -> Result<(), String> {
    if !spec.min_surface_clearance_m.is_finite() || spec.min_surface_clearance_m < 0.0 {
        return Err("min_surface_clearance_m must be finite and nonnegative".into());
    }
    if !spec.presser_clearance_m.is_finite() || spec.presser_clearance_m < 0.0 {
        return Err("presser_clearance_m must be finite and nonnegative".into());
    }
    if !spec.band_falloff_m.is_finite() || spec.band_falloff_m <= 0.0 {
        return Err("band_falloff_m must be finite and positive".into());
    }
    if !spec.thickness_compress.is_finite() || !(0.0..=1.0).contains(&spec.thickness_compress) {
        return Err("thickness_compress must be finite and in [0, 1]".into());
    }
    if !spec.shoulder_bulge.is_finite() || spec.shoulder_bulge < 0.0 {
        return Err("shoulder_bulge must be finite and nonnegative".into());
    }
    if !matches!(spec.transport.as_str(), "rmf" | "none") {
        return Err(format!("transport must be 'rmf' or 'none', got {:?}", spec.transport));
    }
    Ok(())
}

fn backing_clearance(backing: &SignedSurface, p: DVec3) -> Option<(f64, DVec3, DVec3)> {
    let (sd, foot, n_smooth) = backing.signed_clearance(p)?;
    // Use the exact closest-point normal `(p - foot) / |p - foot|` away from the surface so untouched vertices
    // satisfy `foot + out_n * sd == p` identically and normal-line rays pass straight through `p`.
    let out_n = if sd > 1e-6 {
        (p - foot).try_normalize().unwrap_or(n_smooth)
    } else if sd < -1e-6 {
        (foot - p).try_normalize().unwrap_or(n_smooth)
    } else {
        n_smooth
    };
    Some((sd, foot, out_n))
}

/// Evaluates the live presser underside height cap at a displaced candidate position `p`, preventing
/// `preserve_length` tangential shifts from pulling exit vertices back inside any presser collider.
fn live_presser_cap(
    p: DVec3,
    half_th: f64,
    backing: &SignedSurface,
    presser_data: &[(std::sync::Arc<SignedSurface>, Rays<'_>)],
    spec: &IndentSpec,
) -> Result<Option<f64>, String> {
    let Some((sd_p, foot, out_n)) = backing_clearance(backing, p) else {
        return Ok(None);
    };
    let reach = sd_p + spec.presser_clearance_m + half_th;
    let mut min_cap: Option<f64> = None;

    for (p_surf, p_rays) in presser_data {
        let is_closed = p_surf.is_closed();
        let foot_inside = is_closed && p_surf.signed_clearance(foot).is_some_and(|(sd_f, _, _)| sd_f <= 0.0);
        if foot_inside {
            let cap = spec.min_surface_clearance_m;
            min_cap = Some(min_cap.map_or(cap, |cur| cur.min(cap)));
            continue;
        }
        let closed_inside_p = is_closed && p_surf.signed_clearance(p).is_some_and(|(sd_c, _, _)| sd_c <= 0.0);
        let origin = [foot.as_vec3().to_array()];
        let dir = [out_n.as_vec3().to_array()];
        let hits = p_rays.cast(&origin, &dir, true)?;
        let min_hit = hits.iter().map(|h| f64::from(h.distance)).fold(f64::INFINITY, f64::min);
        let inner_h = if min_hit.is_finite() && min_hit <= reach {
            Some(min_hit)
        } else if closed_inside_p {
            Some(0.0)
        } else {
            None
        };
        if let Some(h_in) = inner_h {
            let cap = (h_in - spec.presser_clearance_m - half_th).max(spec.min_surface_clearance_m);
            min_cap = Some(min_cap.map_or(cap, |cur| cur.min(cap)));
        }
    }
    Ok(min_cap)
}

/// Projects `cand` onto sphere `|q - p_u| = rest` while keeping height along `n_q` within `[h_min, h_max]`.
fn constrain_edge_height(
    p_u: DVec3,
    cand: DVec3,
    rest: f64,
    backing: &SignedSurface,
    h_min: f64,
    h_max: Option<f64>,
) -> DVec3 {
    let Some((sd_q, foot_q, n_q)) = backing_clearance(backing, cand) else {
        return cand;
    };
    let below = sd_q < h_min;
    let above = h_max.is_some_and(|cap| sd_q > cap);
    if !below && !above {
        return cand;
    }
    let target_h = sd_q.clamp(h_min, h_max.unwrap_or(f64::INFINITY));
    let du = (p_u - foot_q).dot(n_q) - target_h;
    if du.abs() < rest {
        let circle_center = p_u - n_q * du;
        let radius = du.mul_add(-du, rest * rest).max(0.0).sqrt();
        let rel = cand - circle_center;
        let tang = rel - n_q * rel.dot(n_q);
        let dir = tang.try_normalize().unwrap_or_else(|| stable_orthogonal(n_q));
        circle_center + dir * radius
    } else {
        // Target plane lies beyond one edge length from `p_u`; move directly toward the plane on the sphere.
        let sign = if du > 0.0 { -1.0 } else { 1.0 };
        p_u + n_q * (sign * rest)
    }
}

/// Presses directed curves inward toward an impenetrable backing `surface` beneath external `pressers`.
///
/// Compresses `curve_thickness` across the contact band, optionally adds an outward shoulder bulge outside
/// the contact rim, preserves arc length, and transports `curve_normal` via Wang 2008 RMF.
#[allow(clippy::too_many_lines)]
pub fn curve_indent_by_collider(
    curves: &Mesh,
    surface: &Mesh,
    pressers: &[Mesh],
    spec: &IndentSpec,
) -> Result<(Mesh, IndentReport), String> {
    validate_spec(spec)?;
    if surface.positions.is_empty() || surface.indices.is_empty() {
        return Err("backing surface mesh must contain triangles".into());
    }
    if pressers.is_empty() {
        return Err("give at least one pressing collider mesh".into());
    }

    let backing = SignedSurface::from_obstacle_cached(surface, 0.0)?
        .ok_or_else(|| "backing surface mesh must contain triangles".to_owned())?
        .0;
    let mut presser_data: Vec<(std::sync::Arc<SignedSurface>, Rays<'_>)> = Vec::with_capacity(pressers.len());
    for mesh in pressers {
        if mesh.positions.is_empty() || mesh.indices.is_empty() {
            continue;
        }
        let Some((surf, _)) = SignedSurface::from_obstacle_cached(mesh, 0.0)? else {
            continue;
        };
        let rays = Rays::from_triangles(&mesh.positions, mesh.indices.to_vec(), None)?;
        presser_data.push((surf, rays));
    }
    if presser_data.is_empty() {
        return Err("pressers must contain at least one triangle mesh".into());
    }

    let mut graph = CurveGraph::from_mesh(curves)?;
    let n = graph.positions.len();
    let orig_positions = graph.positions.clone();
    let orig_thicknesses = graph.thicknesses.clone();
    let rest_lengths = graph.edge_lengths();
    let orig_frames = compute_vertex_rmf(&graph);
    if !graph.has_normals {
        for (i, frame) in orig_frames.iter().enumerate() {
            graph.normals[i] = frame.normal;
        }
        graph.has_normals = true;
    }

    // Batch backing queries and normal-line raycasts for all in-domain curve vertices.
    // Off-domain vertices past an open backing rim (`signed_clearance == None`) are left untouched.
    let mut backing_hits: Vec<Option<(f64, DVec3, DVec3)>> = Vec::with_capacity(n);
    let mut ray_to_vert: Vec<usize> = Vec::with_capacity(n);
    let mut ray_origins = Vec::with_capacity(n);
    let mut ray_dirs = Vec::with_capacity(n);
    for (i, &p) in orig_positions.iter().enumerate() {
        let hit = backing_clearance(&backing, p);
        if let Some((_, foot, nrm)) = hit {
            ray_to_vert.push(i);
            ray_origins.push(foot.as_vec3().to_array());
            ray_dirs.push(nrm.as_vec3().to_array());
        }
        backing_hits.push(hit);
    }

    // Collect the nearest inner underside hit height along each vertex's backing normal across all pressers.
    let mut min_hit_h: Vec<Option<f64>> = vec![None; n];
    let mut min_presser_dist = vec![f64::INFINITY; n];
    let mut inside_presser = vec![false; n];
    let mut foot_inside_presser = vec![false; n];

    for (p_surf, p_rays) in &presser_data {
        if !ray_origins.is_empty() {
            let hits = p_rays.cast(&ray_origins, &ray_dirs, true)?;
            for hit in hits {
                let vi = ray_to_vert[hit.ray as usize];
                let d = f64::from(hit.distance);
                if min_hit_h[vi].is_none_or(|cur| d < cur) {
                    min_hit_h[vi] = Some(d);
                }
            }
        }
        let is_closed = p_surf.is_closed();
        for i in 0..n {
            let Some((_, foot, _)) = backing_hits[i] else {
                continue;
            };
            if let Some((sd_p, p_foot, _)) = p_surf.signed_clearance(orig_positions[i]) {
                if is_closed && sd_p <= 0.0 {
                    inside_presser[i] = true;
                    min_presser_dist[i] = 0.0;
                } else {
                    let dist = if is_closed {
                        sd_p
                    } else {
                        orig_positions[i].distance(p_foot)
                    };
                    min_presser_dist[i] = min_presser_dist[i].min(dist);
                }
            }
            if is_closed
                && let Some((sd_foot, _, _)) = p_surf.signed_clearance(foot)
                && sd_foot <= 0.0
            {
                foot_inside_presser[i] = true;
            }
        }
    }

    let mut h_cap: Vec<Option<f64>> = vec![None; n];
    let mut indented_vertices = 0_usize;
    let mut max_indent_m = 0.0_f64;
    let mut max_bulge_m = 0.0_f64;
    let mut min_thickness_ratio = 1.0_f64;

    for i in 0..n {
        if spec.pin_root && graph.in_deg[i] == 0 {
            continue;
        }
        let Some((h_i, foot_i, surf_nrm_i)) = backing_hits[i] else {
            continue;
        };
        let orig_th = f64::from(orig_thicknesses[i]);
        let compressed_th = orig_th * (1.0 - spec.thickness_compress);
        let reach = 0.5_f64.mul_add(orig_th, h_i + spec.presser_clearance_m);

        let inner_h = if foot_inside_presser[i] {
            Some(0.0)
        } else if inside_presser[i] {
            Some(min_hit_h[i].filter(|&h| h <= reach).unwrap_or(0.0))
        } else {
            min_hit_h[i].filter(|&h| h <= reach)
        };

        let (target_h, contact_w) = if let Some(h_in) = inner_h {
            let cap = 0.5_f64
                .mul_add(-compressed_th, h_in - spec.presser_clearance_m)
                .max(spec.min_surface_clearance_m);
            h_cap[i] = Some(cap);
            if h_i > cap {
                indented_vertices += 1;
                max_indent_m = max_indent_m.max(h_i - cap);
                (cap, 1.0)
            } else {
                (h_i.max(spec.min_surface_clearance_m), 1.0)
            }
        } else {
            let d = min_presser_dist[i];
            let cw = 1.0 - smoothstep(0.0, spec.band_falloff_m, d);
            let bulge = if spec.shoulder_bulge > 0.0 && d < 2.0 * spec.band_falloff_m {
                let t = (d / (2.0 * spec.band_falloff_m)).clamp(0.0, 1.0);
                spec.shoulder_bulge * (4.0 * t * (1.0 - t))
            } else {
                0.0
            };
            max_bulge_m = max_bulge_m.max(bulge);
            ((h_i + bulge).max(spec.min_surface_clearance_m), cw)
        };

        graph.positions[i] = foot_i + surf_nrm_i * target_h;
        let ratio = spec.thickness_compress.mul_add(-contact_w, 1.0).clamp(0.0, 1.0);
        if orig_th > 0.0 {
            let new_th = (orig_th * ratio).max(MIN_THICKNESS.min(orig_th));
            graph.thicknesses[i] = to_f32(new_th);
            min_thickness_ratio = min_thickness_ratio.min(new_th / orig_th);
        }
    }

    if spec.preserve_length {
        let order = graph.topological_order();
        for &u in &order {
            let p_u = graph.positions[u];
            let start = graph.out_offsets[u];
            let end = graph.out_offsets[u + 1];
            for idx in start..end {
                let v = graph.out_targets[idx];
                let eid = graph.out_edge_ids[idx];
                let rest = rest_lengths[eid];
                if rest <= MIN_LEN {
                    graph.positions[v] = p_u;
                    continue;
                }
                let dir = graph.positions[v] - p_u;
                if let Some(unit) = dir.try_normalize() {
                    let cand = p_u + unit * rest;
                    let half_th = 0.5 * f64::from(graph.thicknesses[v]);
                    let cap_0 = match (
                        h_cap[v],
                        live_presser_cap(cand, half_th, &backing, &presser_data, spec)?,
                    ) {
                        (Some(a), Some(b)) => Some(a.min(b)),
                        (a, b) => a.or(b),
                    };
                    let mut constrained =
                        constrain_edge_height(p_u, cand, rest, &backing, spec.min_surface_clearance_m, cap_0);
                    // Re-evaluate presser cap and backing height at the shifted position so curved backings
                    // or presser rims never pull an exit vertex back into a presser.
                    let cap_1 = match (
                        cap_0,
                        live_presser_cap(constrained, half_th, &backing, &presser_data, spec)?,
                    ) {
                        (Some(a), Some(b)) => Some(a.min(b)),
                        (a, b) => a.or(b),
                    };
                    constrained =
                        constrain_edge_height(p_u, constrained, rest, &backing, spec.min_surface_clearance_m, cap_1);
                    graph.positions[v] = constrained;
                }
            }
        }
    }

    if spec.transport == "rmf" {
        transport_graph_normals(&mut graph, &orig_frames);
    }

    let mut min_surf_clr = f64::INFINITY;
    for (i, &p) in graph.positions.iter().enumerate() {
        if spec.pin_root && graph.in_deg[i] == 0 {
            continue;
        }
        if let Some((sd, _, _)) = backing_clearance(&backing, p) {
            min_surf_clr = min_surf_clr.min(sd);
        }
    }
    if !min_surf_clr.is_finite() {
        min_surf_clr = 0.0;
    }

    let report = IndentReport {
        vertices: n,
        indented_vertices,
        max_indent_m,
        max_bulge_m,
        min_surface_clearance_m: min_surf_clr,
        min_thickness_ratio,
        preserved_length: spec.preserve_length,
        transport: spec.transport.clone(),
    };
    Ok((graph.to_mesh()?, report))
}
