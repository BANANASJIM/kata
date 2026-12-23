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
        let m = [u1.cross(u2), u2.cross(u0), u0.cross(u1)];
        let sin_t = [m[0].length(), m[1].length(), m[2].length()];
        let theta = [
            sin_t[0].atan2(u1.dot(u2)),
            sin_t[1].atan2(u2.dot(u0)),
            sin_t[2].atan2(u0.dot(u1)),
        ];
        let half = 0.5 * (theta[0] + theta[1] + theta[2]);
        if (std::f64::consts::PI - half).abs() < VERTEX_EPS {
            let b0 = sin_t[0] * d1 * d2;
            let b1 = sin_t[1] * d2 * d0;
            let b2 = sin_t[2] * d0 * d1;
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
        if sin_t.iter().any(|&val| val < VERTEX_EPS) {
            continue;
        }
        let det = u0.dot(m[0]);
        if det.abs() < VERTEX_EPS {
            continue;
        }
        let cos_d = [
            (-m[1].dot(m[2]) / (sin_t[1] * sin_t[2])).clamp(-1.0, 1.0),
            (-m[2].dot(m[0]) / (sin_t[2] * sin_t[0])).clamp(-1.0, 1.0),
            (-m[0].dot(m[1]) / (sin_t[0] * sin_t[1])).clamp(-1.0, 1.0),
        ];
        let inv_2det = 0.5 / det;
        weights[idx[0]] +=
            cos_d[1].mul_add(-theta[2], cos_d[2].mul_add(-theta[1], theta[0])) * sin_t[0] * inv_2det / d0;
        weights[idx[1]] +=
            cos_d[2].mul_add(-theta[0], cos_d[0].mul_add(-theta[2], theta[1])) * sin_t[1] * inv_2det / d1;
        weights[idx[2]] +=
            cos_d[0].mul_add(-theta[1], cos_d[1].mul_add(-theta[0], theta[2])) * sin_t[2] * inv_2det / d2;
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
            let (hit, (face_id, location)) = mesh.project_local_point_and_get_location(p, false);
            let dist = p.distance(hit.point);
            if dist <= ON_FACE_EPS {
                let tri = cage_tris[face_id as usize];
                let bary = location
                    .barycentric_coordinates()
                    .map_or([1.0 / 3.0; 3], |b| b.map(|v| v.clamp(0.0, 1.0)));
                let sum: f64 = bary.iter().sum();
                if sum > DEGEN_EPS {
                    #[allow(clippy::cast_possible_truncation)]
                    for k in 0..3 {
                        row[tri[k] as usize] = (bary[k] / sum) as f32;
                    }
                    return (row, true, 0.0);
                }
            }
            mvc_point(p, &cage_pts, cage_tris, &mut row);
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mvc_tetrahedron_edge_singularity_reproduces_exact_barycentric_weights() {
        let cage = vec![
            [0.0, 0.0, 0.0],
            [1.0 / 8.0, 0.0, 0.0],
            [0.0, 5.0 / 8.0, 0.0],
            [0.0, 0.0, 1.0 / 8.0],
        ];
        // Outward-oriented tetrahedron faces.
        let tris = vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
        let target = vec![[5.0 / 256.0, 135.0 / 256.0, 0.0]];

        let binding = bind_mvc(&target, &cage, &tris).expect("bind_mvc");
        assert_eq!(binding.stats.inside, 1);
        assert_eq!(binding.stats.exterior, 0);
        let want = [0.0_f32, 0.15625, 0.84375, 0.0];
        for (got, expected) in binding.weights.iter().zip(want) {
            assert!(
                (got - expected).abs() < 1e-6,
                "got weights {:?}, expected {want:?}",
                binding.weights
            );
        }
        let evaluated = eval_mvc(&cage, &binding.weights, 1).expect("eval_mvc");
        assert!(
            DVec3::from(evaluated[0]).abs_diff_eq(DVec3::from(target[0]), 1e-6),
            "got {:?} vs {:?}",
            evaluated[0],
            target[0]
        );
    }
}
