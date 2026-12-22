//! Knupp TMOP regularized `mu_2` quad shape optimization in local tangent frames.

use glam::DVec3;

const AREA_EPS: f64 = 1e-18;
const DIR_EPS: f64 = 1e-12;
const REG_SCALE: f64 = 1e-4;
const COLLAPSED_EDGE_SCALE: f64 = 1e-4;
const MAX_STEP_EDGE_MULT: f64 = 2.0;

struct QuadTarget {
    corners: [usize; 4],
    /// `sqrt(a_tgt)` for the quad's `(u, v)` edge axes; target matrix `W = diag(s_u, 1/s_u)`.
    s_u: f64,
    /// Scale-relative determinant regularization for smooth untangling on degenerate/inverted corners.
    delta: f64,
}

/// Precomputed per-quad TMOP targets and non-quad fallback polygon scales.
pub struct TmopTargets {
    quads: Vec<QuadTarget>,
    non_quad_polys: Vec<Vec<usize>>,
    non_quad_h2: Vec<f64>,
}

fn mean_quad_edge_sq(quads: &[[usize; 4]], pos: &[DVec3]) -> Option<f64> {
    let mut sum = 0.0_f64;
    let mut count = 0_u32;
    for &q in quads {
        for k in 0..4 {
            sum += pos[q[k]].distance_squared(pos[q[(k + 1) % 4]]);
            count += 1;
        }
    }
    (count > 0).then(|| sum / f64::from(count)).filter(|&h| h > AREA_EPS)
}

fn mean_poly_edge_sq(polys: &[Vec<usize>], pos: &[DVec3]) -> Option<f64> {
    let mut sum = 0.0_f64;
    let mut count = 0_u32;
    for poly in polys {
        let m = poly.len();
        for i in 0..m {
            sum += pos[poly[i]].distance_squared(pos[poly[(i + 1) % m]]);
            count += 1;
        }
    }
    (count > 0).then(|| sum / f64::from(count)).filter(|&h| h > AREA_EPS)
}

impl TmopTargets {
    pub fn build(
        quads: &[[usize; 4]],
        non_quad_polys: &[Vec<usize>],
        orig_pos: &[DVec3],
        isotropic: bool,
        max_aspect: f64,
    ) -> Self {
        let mesh_h2 = mean_quad_edge_sq(quads, orig_pos)
            .or_else(|| mean_poly_edge_sq(non_quad_polys, orig_pos))
            .unwrap_or(1.0);

        let inv_max_aspect = 1.0 / max_aspect;
        let quad_targets = quads
            .iter()
            .map(|&corners| {
                let p0 = orig_pos[corners[0]];
                let p1 = orig_pos[corners[1]];
                let p2 = orig_pos[corners[2]];
                let p3 = orig_pos[corners[3]];
                let lu = f64::midpoint(p1.distance(p0), p2.distance(p3));
                let lv = f64::midpoint(p3.distance(p0), p2.distance(p1));
                let a_tgt = if isotropic || (lu <= DIR_EPS && lv <= DIR_EPS) {
                    1.0
                } else {
                    (lu.max(DIR_EPS) / lv.max(DIR_EPS)).clamp(inv_max_aspect, max_aspect)
                };
                // Keep regularization proportional to each quad's own scale; fall back to mesh_h2 only if zero-sized.
                let local_scale = (lu * lv).max(COLLAPSED_EDGE_SCALE * lu.max(lv).powi(2));
                let area_scale = if local_scale > AREA_EPS { local_scale } else { mesh_h2 };
                QuadTarget {
                    corners,
                    s_u: a_tgt.sqrt(),
                    delta: REG_SCALE * area_scale,
                }
            })
            .collect();

        let non_quad_h2 = non_quad_polys
            .iter()
            .map(|poly| {
                let m = poly.len();
                let sum: f64 = (0..m)
                    .map(|i| orig_pos[poly[i]].distance_squared(orig_pos[poly[(i + 1) % m]]))
                    .sum();
                let count = u32::try_from(m).unwrap_or(u32::MAX);
                let mean_sq = if count > 0 { sum / f64::from(count) } else { 0.0 };
                if mean_sq > AREA_EPS { mean_sq } else { mesh_h2 }
            })
            .collect();

        Self {
            quads: quad_targets,
            non_quad_polys: non_quad_polys.to_vec(),
            non_quad_h2,
        }
    }

    #[cfg(test)]
    pub fn compute_raw_deltas(&self, cur_pos: &[DVec3], normals: &[DVec3], max_edge_len: &[f64]) -> Vec<DVec3> {
        self.compute_projected_deltas(cur_pos, normals, max_edge_len, |_, delta| delta)
    }

    pub fn compute_projected_deltas(
        &self,
        cur_pos: &[DVec3],
        normals: &[DVec3],
        max_edge_len: &[f64],
        project: impl Fn(usize, DVec3) -> DVec3,
    ) -> Vec<DVec3> {
        let n = cur_pos.len();
        let mut neg_grad = vec![DVec3::ZERO; n];
        let mut stiff = vec![0.0_f64; n];

        for q in &self.quads {
            let pts = q.corners.map(|v| cur_pos[v]);
            let v_normals = q.corners.map(|v| normals[v]);
            let Some((t1, t2)) = quad_frame(pts, v_normals) else {
                continue;
            };
            let inv_s = 1.0 / q.s_u;
            for k in 0..4 {
                let v_k = q.corners[k];
                let v_next = q.corners[(k + 1) % 4];
                let v_prev = q.corners[(k + 3) % 4];
                // Corners 0, 2 align (e1, e2) with (u, v); corners 1, 3 align (e1, e2) with (v, u).
                let (d1, d2) = if k % 2 == 0 { (inv_s, q.s_u) } else { (q.s_u, inv_s) };
                let e1 = cur_pos[v_next] - cur_pos[v_k];
                let e2 = cur_pos[v_prev] - cur_pos[v_k];
                let eval = corner_mu2_grad_hess(e1, e2, t1, t2, d1, d2, q.delta);
                neg_grad[v_next] -= eval.grad_e1;
                neg_grad[v_prev] -= eval.grad_e2;
                neg_grad[v_k] += eval.grad_e1 + eval.grad_e2;
                stiff[v_next] += eval.h_e1;
                stiff[v_prev] += eval.h_e2;
                stiff[v_k] += eval.h_e1 + eval.h_e2;
            }
        }

        // Blend non-quad polygons with scale-matched uniform Laplacian (matching [1/m^2] stiffness units).
        for (poly, &h2) in self.non_quad_polys.iter().zip(&self.non_quad_h2) {
            let m = poly.len();
            let inv_h2 = 1.0 / h2;
            for i in 0..m {
                let u = poly[i];
                let next = poly[(i + 1) % m];
                let prev = poly[(i + m - 1) % m];
                neg_grad[u] += ((cur_pos[next] - cur_pos[u]) + (cur_pos[prev] - cur_pos[u])) * inv_h2;
                stiff[u] = 2.0_f64.mul_add(inv_h2, stiff[u]);
            }
        }

        (0..n)
            .map(|u| {
                if stiff[u] <= AREA_EPS {
                    return DVec3::ZERO;
                }
                let raw = neg_grad[u] / stiff[u];
                if !raw.is_finite() {
                    return DVec3::ZERO;
                }
                // Project onto the active constraint manifold before capping step magnitude so large
                // off-manifold normal components on 3D creases never shrink tangential steps.
                let delta = project(u, raw);
                if !delta.is_finite() {
                    return DVec3::ZERO;
                }
                let cap = MAX_STEP_EDGE_MULT * max_edge_len[u];
                let len_sq = delta.length_squared();
                if cap > DIR_EPS && len_sq > cap * cap {
                    delta * (cap / len_sq.sqrt())
                } else {
                    delta
                }
            })
            .collect()
    }
}

fn quad_frame(pts: [DVec3; 4], v_normals: [DVec3; 4]) -> Option<(DVec3, DVec3)> {
    let n_avg = (v_normals[0] + v_normals[1] + v_normals[2] + v_normals[3]).try_normalize();
    let n_diag = (pts[2] - pts[0]).cross(pts[3] - pts[1]).try_normalize();
    let n_q = match (n_diag, n_avg) {
        (Some(nd), Some(na)) => {
            if nd.dot(na) > 0.0 {
                nd
            } else {
                na
            }
        }
        (Some(nd), None) => nd,
        (None, Some(na)) => na,
        (None, None) => return None,
    };
    let ref_axis = if n_q.x.abs() < 0.9 { DVec3::X } else { DVec3::Y };
    let t1 = n_q.cross(ref_axis).try_normalize()?;
    let t2 = n_q.cross(t1);
    Some((t1, t2))
}

struct CornerEval {
    grad_e1: DVec3,
    grad_e2: DVec3,
    h_e1: f64,
    h_e2: f64,
}

fn column_hess_max_eig(c: [f64; 2], j_other: [f64; 2], frob_sq: f64, tau: f64, r: f64) -> f64 {
    let inv_tau = 1.0 / tau;
    let c_cross = 1.0 / (tau * r);
    let c_jj = frob_sq / (r * r * r);
    let m00 = (c_jj * j_other[0]).mul_add(j_other[0], (2.0 * c_cross * c[0]).mul_add(-j_other[0], inv_tau));
    let m11 = (c_jj * j_other[1]).mul_add(j_other[1], (2.0 * c_cross * c[1]).mul_add(-j_other[1], inv_tau));
    let m01 = (c_jj * j_other[0]).mul_add(j_other[1], -c_cross * c[0].mul_add(j_other[1], c[1] * j_other[0]));
    let avg = f64::midpoint(m00, m11);
    let half_diff = 0.5 * (m00 - m11);
    (avg + half_diff.hypot(m01)).max(inv_tau)
}

fn regularized_tau(det: f64, delta: f64) -> (f64, f64) {
    let r = det.hypot(2.0 * delta);
    // Avoid catastrophic cancellation when det < 0.
    let tau = if det >= 0.0 {
        f64::midpoint(det, r)
    } else {
        (2.0 * delta * delta) / (r - det)
    };
    (tau, r)
}

fn frobenius_sq(t00: f64, t10: f64, t01: f64, t11: f64) -> f64 {
    t11.mul_add(t11, t01.mul_add(t01, t10.mul_add(t10, t00 * t00)))
}

fn corner_mu2_grad_hess(e1: DVec3, e2: DVec3, t1: DVec3, t2: DVec3, d1: f64, d2: f64, delta: f64) -> CornerEval {
    let t00 = d1 * e1.dot(t1);
    let t10 = d1 * e1.dot(t2);
    let t01 = d2 * e2.dot(t1);
    let t11 = d2 * e2.dot(t2);

    let frob_sq = frobenius_sq(t00, t10, t01, t11);
    let det = t00.mul_add(t11, -(t01 * t10));
    let (tau, r) = regularized_tau(det, delta);
    if tau <= 0.0 || !tau.is_finite() || r <= 0.0 {
        return CornerEval {
            grad_e1: DVec3::ZERO,
            grad_e2: DVec3::ZERO,
            h_e1: 0.0,
            h_e2: 0.0,
        };
    }

    let inv_tau = 1.0 / tau;
    let coeff_cof = frob_sq / (2.0 * tau * r);
    let gt00 = inv_tau.mul_add(t00, -(coeff_cof * t11));
    let gt10 = inv_tau.mul_add(t10, coeff_cof * t01);
    let gt01 = inv_tau.mul_add(t01, coeff_cof * t10);
    let gt11 = inv_tau.mul_add(t11, -(coeff_cof * t00));

    let grad_e1 = t1 * (d1 * gt00) + t2 * (d1 * gt10);
    let grad_e2 = t1 * (d2 * gt01) + t2 * (d2 * gt11);

    let h_e1 = d1 * d1 * column_hess_max_eig([t00, t10], [t11, -t01], frob_sq, tau, r);
    let h_e2 = d2 * d2 * column_hess_max_eig([t01, t11], [-t10, t00], frob_sq, tau, r);
    CornerEval {
        grad_e1,
        grad_e2,
        h_e1,
        h_e2,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn eval_mu2(e1: DVec3, e2: DVec3, t1: DVec3, t2: DVec3, d1: f64, d2: f64, delta: f64) -> f64 {
        let t00 = d1 * e1.dot(t1);
        let t10 = d1 * e1.dot(t2);
        let t01 = d2 * e2.dot(t1);
        let t11 = d2 * e2.dot(t2);
        let frob_sq = frobenius_sq(t00, t10, t01, t11);
        let det = t00.mul_add(t11, -(t01 * t10));
        let (tau, _) = regularized_tau(det, delta);
        frob_sq / (2.0 * tau) - 1.0
    }

    #[test]
    fn analytical_gradient_matches_finite_differences_at_all_four_corners() {
        // Distorted 3D quad in a tilted plane, tested for anisotropic (2.4:1), isotropic (1:1), and inverted corners.
        let n_q = DVec3::new(0.3, -0.4, 0.866).normalize();
        let t1 = n_q.cross(DVec3::X).normalize();
        let t2 = n_q.cross(t1);

        let quad_configs: [([DVec3; 4], f64, f64); 3] = [
            (
                [
                    DVec3::ZERO,
                    t1 * 0.24 + t2 * 0.05,
                    t1 * 0.31 + t2 * 0.14,
                    t1 * 0.08 + t2 * 0.11,
                ],
                2.4_f64.sqrt(),
                1e-5,
            ),
            (
                [
                    DVec3::ZERO,
                    t1 * 0.12 - t2 * 0.03,
                    t1 * 0.17 + t2 * 0.10,
                    t1 * 0.02 + t2 * 0.09,
                ],
                1.0,
                1e-5,
            ),
            // Inverted / concave corner (negative determinant) verifies regularized untangling gradient.
            (
                [
                    DVec3::ZERO,
                    t1 * 0.15 + t2 * 0.02,
                    t1 * 0.05 + t2 * 0.01,
                    t1 * 0.02 + t2 * 0.14,
                ],
                1.7_f64.sqrt(),
                1e-3,
            ),
        ];

        let eps = 1e-7_f64;
        for (pts, s_u, delta) in quad_configs {
            let inv_s = 1.0 / s_u;
            for k in 0..4 {
                let (d1, d2) = if k % 2 == 0 { (inv_s, s_u) } else { (s_u, inv_s) };
                let p_k = pts[k];
                let p_next = pts[(k + 1) % 4];
                let p_prev = pts[(k + 3) % 4];
                let eval = corner_mu2_grad_hess(p_next - p_k, p_prev - p_k, t1, t2, d1, d2, delta);
                let grads = [-(eval.grad_e1 + eval.grad_e2), eval.grad_e1, eval.grad_e2];

                for (slot, analytic) in grads.into_iter().enumerate() {
                    for axis in 0..3 {
                        let mut step = DVec3::ZERO;
                        step[axis] = eps;
                        let mut plus = [p_k, p_next, p_prev];
                        let mut minus = [p_k, p_next, p_prev];
                        plus[slot] += step;
                        minus[slot] -= step;
                        let f_plus = eval_mu2(plus[1] - plus[0], plus[2] - plus[0], t1, t2, d1, d2, delta);
                        let f_minus = eval_mu2(minus[1] - minus[0], minus[2] - minus[0], t1, t2, d1, d2, delta);
                        let fd = (f_plus - f_minus) / (2.0 * eps);
                        let scale = analytic[axis].abs().max(fd.abs()).max(1.0);
                        assert!(
                            (analytic[axis] - fd).abs() <= 1e-6 * scale,
                            "corner {k} slot {slot} axis {axis}: analytic={} fd={}",
                            analytic[axis],
                            fd
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn optimum_has_zero_gradient_and_exact_unit_newton_step() {
        // 3x3 regular 2:1 grid with center vertex perturbed: Newton step restores exact center.
        let mut pos = Vec::new();
        for r in 0..3 {
            for c in 0..3 {
                pos.push(DVec3::new(f64::from(c) * 0.2, f64::from(r) * 0.1, 0.0));
            }
        }
        let quads = vec![[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6], [4, 5, 8, 7]];
        let targets = TmopTargets::build(&quads, &[], &pos, false, 3.5);
        let normals = vec![DVec3::Z; 9];
        let max_edges = vec![0.2; 9];

        // At the unperturbed 2:1 optimum, center delta is ~0.
        let zero_deltas = targets.compute_raw_deltas(&pos, &normals, &max_edges);
        assert!(zero_deltas[4].length() < 1e-10);

        // Perturb center by a tiny offset and verify exact restoring direction & magnitude.
        let perturb = DVec3::new(0.002, -0.001, 0.0);
        pos[4] += perturb;
        let deltas = targets.compute_raw_deltas(&pos, &normals, &max_edges);
        assert!(
            (deltas[4] + perturb).length() < 1e-4,
            "expected {:?}, got {:?}",
            -perturb,
            deltas[4]
        );
    }

    #[test]
    fn collapsed_edge_and_all_coincident_quads_remain_finite_and_locally_scaled() {
        let pos = vec![
            // Coarse 0.1 m quad (0..4)
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(0.1, 0.0, 0.0),
            DVec3::new(0.1, 0.1, 0.0),
            DVec3::new(0.0, 0.1, 0.0),
            // Collapsed-edge quad: lu = 0.01, lv = 0.0 (4..8)
            DVec3::new(0.5, 0.0, 0.0),
            DVec3::new(0.51, 0.0, 0.0),
            DVec3::new(0.51, 0.0, 0.0),
            DVec3::new(0.5, 0.0, 0.0),
            // All-coincident quad: lu = 0.0, lv = 0.0 (8..12)
            DVec3::new(1.0, 0.0, 0.0),
            DVec3::new(1.0, 0.0, 0.0),
            DVec3::new(1.0, 0.0, 0.0),
            DVec3::new(1.0, 0.0, 0.0),
            // Fine 0.001 m triangle alongside the coarse quad (12..15)
            DVec3::new(1.5, 0.0, 0.0),
            DVec3::new(1.501, 0.0, 0.0),
            DVec3::new(1.5, 0.001, 0.0),
        ];
        let quads = vec![[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11]];
        let tris = vec![vec![12, 13, 14]];
        let targets = TmopTargets::build(&quads, &tris, &pos, false, 3.5);
        // Collapsed-edge quad uses COLLAPSED_EDGE_SCALE * lu^2, not coarse mesh_h2.
        let expected_collapsed_delta = REG_SCALE * COLLAPSED_EDGE_SCALE * 0.01_f64.powi(2);
        assert!((targets.quads[1].delta - expected_collapsed_delta).abs() < 1e-18);
        // All-coincident quad falls back to positive mesh_h2.
        assert!(targets.quads[2].delta > 0.0 && targets.quads[2].delta.is_finite());
        // Fine triangle keeps its own local scale (~1.33e-6) rather than coarse mesh_h2 (~3.4e-3).
        assert!(targets.non_quad_h2[0] < 1e-5);

        let normals = vec![DVec3::Z; pos.len()];
        let max_edges = vec![
            0.1, 0.1, 0.1, 0.1, 0.01, 0.01, 0.01, 0.01, 0.0, 0.0, 0.0, 0.0, 0.002, 0.002, 0.002,
        ];
        let deltas = targets.compute_raw_deltas(&pos, &normals, &max_edges);
        assert!(deltas.iter().all(|d| d.is_finite()));
        for d in &deltas[8..12] {
            assert_eq!(*d, DVec3::ZERO);
        }
    }
}
