use glam::DVec3;
use parry3d_f64::query::PointQueryWithLocation;
use rayon::prelude::*;

use super::{
    BindStats, DEGEN_EPS, MvcBinding, ON_FACE_EPS, as_dvecs, build_trimesh, solid_angle, validate_closed_surface,
};

const VERTEX_EPS: f64 = 1e-12;

fn winding_number(p: DVec3, cage: &[DVec3], tris: &[[u32; 3]]) -> f64 {
    let total: f64 = tris
        .iter()
        .map(|&t| {
            solid_angle(
                cage[t[0] as usize] - p,
                cage[t[1] as usize] - p,
                cage[t[2] as usize] - p,
            )
        })
        .sum();
    total / (4.0 * std::f64::consts::PI)
}

fn mvc_point(point: DVec3, cage: &[DVec3], tris: &[[u32; 3]], out: &mut [f32]) {
    out.fill(0.0);
    let n_v = cage.len();
    let mut unit_dirs = Vec::with_capacity(n_v);
    let mut dists = Vec::with_capacity(n_v);
    for (i, &vert) in cage.iter().enumerate() {
        let diff = vert - point;
        let dist = diff.length();
        if dist < VERTEX_EPS {
            out[i] = 1.0;
            return;
        }
        dists.push(dist);
        unit_dirs.push(diff / dist);
    }

    let mut weights = vec![0.0_f64; n_v];
    for &tri in tris {
        let idx = tri.map(|i| i as usize);
        let [u0, u1, u2] = idx.map(|i| unit_dirs[i]);
        let [d0, d1, d2] = idx.map(|i| dists[i]);
        let chord = [(u1 - u2).length(), (u2 - u0).length(), (u0 - u1).length()];
        let theta = chord.map(|len| 2.0 * (0.5 * len).clamp(0.0, 1.0).asin());
        let half = 0.5 * (theta[0] + theta[1] + theta[2]);
        if (std::f64::consts::PI - half).abs() < VERTEX_EPS {
            let b0 = theta[0].sin() * d1 * d2;
            let b1 = theta[1].sin() * d2 * d0;
            let b2 = theta[2].sin() * d0 * d1;
            let sum = b0 + b1 + b2;
            if sum > DEGEN_EPS {
                #[allow(clippy::cast_possible_truncation)]
                {
                    out[idx[0]] = (b0 / sum) as f32;
                    out[idx[1]] = (b1 / sum) as f32;
                    out[idx[2]] = (b2 / sum) as f32;
                }
                return;
            }
            continue;
        }
        let sin_t = theta.map(f64::sin);
        if sin_t.iter().any(|&val| val.abs() < VERTEX_EPS) {
            continue;
        }
        let sin_h = half.sin();
        let cos_d = [
            (2.0 * sin_h * (half - theta[0]).sin() / (sin_t[1] * sin_t[2]) - 1.0).clamp(-1.0, 1.0),
            (2.0 * sin_h * (half - theta[1]).sin() / (sin_t[2] * sin_t[0]) - 1.0).clamp(-1.0, 1.0),
            (2.0 * sin_h * (half - theta[2]).sin() / (sin_t[0] * sin_t[1]) - 1.0).clamp(-1.0, 1.0),
        ];
        let det = u0.dot(u1.cross(u2));
        let sign = if det >= 0.0 { 1.0 } else { -1.0 };
        let sin_d = cos_d.map(|ci| sign * ci.mul_add(-ci, 1.0).max(0.0).sqrt());
        if sin_d.iter().any(|&si| si.abs() < VERTEX_EPS) {
            continue;
        }
        weights[idx[0]] +=
            cos_d[1].mul_add(-theta[2], cos_d[2].mul_add(-theta[1], theta[0])) / (2.0 * d0 * sin_t[1] * sin_d[2]);
        weights[idx[1]] +=
            cos_d[2].mul_add(-theta[0], cos_d[0].mul_add(-theta[2], theta[1])) / (2.0 * d1 * sin_t[2] * sin_d[0]);
        weights[idx[2]] +=
            cos_d[0].mul_add(-theta[1], cos_d[1].mul_add(-theta[0], theta[2])) / (2.0 * d2 * sin_t[0] * sin_d[1]);
    }
    let total: f64 = weights.iter().sum();
    if total.abs() > DEGEN_EPS {
        let inv = 1.0 / total;
        #[allow(clippy::cast_possible_truncation)]
        for (dst, val) in out.iter_mut().zip(weights) {
            *dst = (val * inv) as f32;
        }
    }
}

/// Bind `targets` to a closed outward-oriented surface cage using Ju-Schaefer-Warren 3D MVC.
pub fn bind_mvc(targets: &[[f64; 3]], cage_rest: &[[f64; 3]], cage_tris: &[[u32; 3]]) -> Result<MvcBinding, String> {
    let target_pts = as_dvecs(targets, "targets")?;
    let cage_pts = as_dvecs(cage_rest, "cage_rest")?;
    validate_closed_surface(&cage_pts, cage_tris)?;
    let mesh = build_trimesh(&cage_pts, cage_tris)?;
    let n_t = target_pts.len();
    let n_v = cage_pts.len();

    let rows: Vec<(Vec<f32>, bool, f64)> = target_pts
        .par_iter()
        .map(|&p| {
            let mut row = vec![0.0_f32; n_v];
            mvc_point(p, &cage_pts, cage_tris, &mut row);
            let (hit, _) = mesh.project_local_point_and_get_location(p, false);
            let dist = p.distance(hit.point);
            let is_inside = dist <= ON_FACE_EPS || winding_number(p, &cage_pts, cage_tris) >= 0.5;
            (row, is_inside, if is_inside { 0.0 } else { dist })
        })
        .collect();

    let mut weights = Vec::with_capacity(n_t * n_v);
    let mut stats = BindStats::default();
    for (row, is_inside, dist) in rows {
        if is_inside {
            stats.inside += 1;
        } else {
            stats.exterior += 1;
            stats.max_exterior_m = stats.max_exterior_m.max(dist);
        }
        for &val in &row {
            stats.max_abs_weight = stats.max_abs_weight.max(f64::from(val.abs()));
        }
        weights.extend_from_slice(&row);
    }
    Ok(MvcBinding { weights, stats })
}

/// Evaluate deformed target positions from an MVC weight matrix.
pub fn eval_mvc(cage_curr: &[[f64; 3]], weights: &[f32], n_targets: usize) -> Result<Vec<[f64; 3]>, String> {
    let cage_pts = as_dvecs(cage_curr, "cage_curr")?;
    let n_v = cage_pts.len();
    if weights.len() != n_targets * n_v {
        return Err(format!(
            "MVC weights length {} does not match {} targets x {} cage vertices",
            weights.len(),
            n_targets,
            n_v
        ));
    }
    Ok((0..n_targets)
        .into_par_iter()
        .map(|i| {
            let row = &weights[i * n_v..(i + 1) * n_v];
            let mut acc = DVec3::ZERO;
            for (&w, &v) in row.iter().zip(&cage_pts) {
                if w != 0.0 {
                    acc += v * f64::from(w);
                }
            }
            acc.to_array()
        })
        .collect())
}
