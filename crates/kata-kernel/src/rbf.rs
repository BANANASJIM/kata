//! Sparse-landmark 3D RBF + affine spatial warp with analytical Jacobian transport.

use glam::{DMat3, DVec3, Vec3};
use kata_model::{Mesh, Skeleton};
use nalgebra::{DMatrix, Matrix3};
use serde::Serialize;

use crate::field::{carry_rest_with, displace_mesh_with_jacobian, move_joints, referenced, rest_worlds};

const COINCIDENT_TOL: f64 = 1e-10;
const AFFINE_RANK_TOL: f64 = 1e-10;
const RADIAL_EPS: f64 = 1e-12;
const SOLVE_RESIDUAL_TOL: f64 = 1e-5;
const DEFAULT_WENDLAND_BBOX_SCALE: f64 = 1.5;

/// Radial basis kernel family for [`RbfWarp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum RbfKernel {
    ThinPlate,
    Biharmonic,
    Wendland,
}

impl RbfKernel {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::ThinPlate => "thin_plate",
            Self::Biharmonic => "biharmonic",
            Self::Wendland => "wendland",
        }
    }
}

/// Configuration for fitting an [`RbfWarp`].
#[derive(Clone, Copy, Debug)]
pub struct RbfOptions {
    pub kernel: RbfKernel,
    pub smoothing: f64,
    pub support_radius: Option<f64>,
}

impl Default for RbfOptions {
    fn default() -> Self {
        Self {
            kernel: RbfKernel::ThinPlate,
            smoothing: 0.0,
            support_radius: None,
        }
    }
}

/// Diagnostics returned when warping a mesh or skeleton with [`RbfWarp`].
#[derive(Clone, Debug, Serialize)]
pub struct RbfReport {
    pub kernel: String,
    pub landmark_count: usize,
    pub moved: usize,
    pub max_landmark_error: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub support_radius: Option<f64>,
}

/// Fitted 3D RBF + affine spatial warp `F(p) = p + sum_i w_i phi(||(p - c)/s - u_i||) + A (p - c) + b`.
#[derive(Clone, Debug)]
pub struct RbfWarp {
    kernel: RbfKernel,
    center: DVec3,
    scale: f64,
    r_norm: f64,
    resolved_support_radius: Option<f64>,
    centers_norm: Vec<DVec3>,
    weights: Vec<DVec3>,
    affine_linear: DMat3,
    affine_offset: DVec3,
    max_landmark_error: f64,
}

fn eval_phi(kernel: RbfKernel, r: f64, r_norm: f64) -> f64 {
    match kernel {
        RbfKernel::ThinPlate => {
            if r > RADIAL_EPS {
                r * r * r.ln()
            } else {
                0.0
            }
        }
        // Negative sign makes K conditionally positive definite on P^T w = 0 so K + lambda I stays nonsingular.
        RbfKernel::Biharmonic => -r,
        RbfKernel::Wendland => {
            let u = r / r_norm;
            if u < 1.0 {
                (1.0 - u).powi(4) * 4.0_f64.mul_add(u, 1.0)
            } else {
                0.0
            }
        }
    }
}

fn eval_grad_norm(kernel: RbfKernel, diff: DVec3, r_norm: f64) -> DVec3 {
    let r = diff.length();
    match kernel {
        RbfKernel::ThinPlate => {
            if r > RADIAL_EPS {
                diff * 2.0_f64.mul_add(r.ln(), 1.0)
            } else {
                DVec3::ZERO
            }
        }
        RbfKernel::Biharmonic => {
            if r > RADIAL_EPS {
                -diff / r
            } else {
                DVec3::ZERO
            }
        }
        RbfKernel::Wendland => {
            let u = r / r_norm;
            if u < 1.0 {
                diff * (-20.0 * (1.0 - u).powi(3) / (r_norm * r_norm))
            } else {
                DVec3::ZERO
            }
        }
    }
}

fn validate_landmarks(
    source_points: &[[f64; 3]],
    target_points: &[[f64; 3]],
    opts: RbfOptions,
) -> Result<(DVec3, f64, f64), String> {
    let k = source_points.len();
    if k != target_points.len() {
        return Err(format!(
            "source_points ({k}) and target_points ({}) must have the same length",
            target_points.len()
        ));
    }
    if k < 4 {
        return Err(format!(
            "rbf_warp requires at least 4 non-coplanar control points; got {k}"
        ));
    }
    if !opts.smoothing.is_finite() || opts.smoothing < 0.0 {
        return Err(format!(
            "smoothing must be finite and non-negative, got {}",
            opts.smoothing
        ));
    }
    match (opts.kernel, opts.support_radius) {
        (RbfKernel::Wendland, Some(rad)) if !rad.is_finite() || rad <= 0.0 => {
            return Err(format!("support_radius must be finite and positive, got {rad}"));
        }
        (RbfKernel::ThinPlate | RbfKernel::Biharmonic, Some(_)) => {
            return Err(format!(
                "support_radius is only valid for kernel='wendland', not '{}'",
                opts.kernel.as_str()
            ));
        }
        _ => {}
    }
    if source_points.iter().any(|&p| !DVec3::from(p).is_finite()) {
        return Err("source_points contains non-finite coordinates".into());
    }
    if target_points.iter().any(|&p| !DVec3::from(p).is_finite()) {
        return Err("target_points contains non-finite coordinates".into());
    }

    let mut min_p = DVec3::splat(f64::INFINITY);
    let mut max_p = DVec3::splat(f64::NEG_INFINITY);
    let mut sum = DVec3::ZERO;
    for &row in source_points {
        let p = DVec3::from(row);
        min_p = min_p.min(p);
        max_p = max_p.max(p);
        sum += p;
    }
    let bbox_diag = (max_p - min_p).length();
    let dup_tol = COINCIDENT_TOL * bbox_diag.max(1.0);
    for i in 0..k {
        let pi = DVec3::from(source_points[i]);
        for (j, &row_j) in source_points.iter().enumerate().skip(i + 1) {
            if pi.distance(DVec3::from(row_j)) <= dup_tol {
                return Err(format!(
                    "coincident source points at indices {i} and {j}; landmarks must be distinct"
                ));
            }
        }
    }

    #[allow(clippy::cast_precision_loss)]
    let inv_k = (k as f64).recip();
    let center = sum * inv_k;
    let mean_sq: f64 = source_points
        .iter()
        .map(|&p| (DVec3::from(p) - center).length_squared())
        .sum::<f64>()
        * inv_k;
    let scale = mean_sq.sqrt();
    if scale <= COINCIDENT_TOL {
        return Err("source_points collapse to a single point; need 4 non-coplanar landmarks".into());
    }

    let inv_scale2 = (scale * scale).recip();
    let mut cov = Matrix3::<f64>::zeros();
    for &row in source_points {
        let d = (DVec3::from(row) - center) * inv_scale2.sqrt();
        let v = nalgebra::Vector3::new(d.x, d.y, d.z);
        cov += v * v.transpose();
    }
    cov *= inv_k;
    let eigs = cov.symmetric_eigenvalues();
    if eigs.min() <= AFFINE_RANK_TOL * eigs.max().max(1.0) {
        return Err(
            "source_points are rank-deficient (collinear or coplanar); need at least 4 non-coplanar landmarks".into(),
        );
    }

    Ok((center, scale, bbox_diag))
}

impl RbfWarp {
    /// Fit a 3D RBF + affine warp mapping `source_points` to `target_points`.
    pub fn fit(source_points: &[[f64; 3]], target_points: &[[f64; 3]], opts: RbfOptions) -> Result<Self, String> {
        let (center, scale, bbox_diag) = validate_landmarks(source_points, target_points, opts)?;
        let k = source_points.len();
        let resolved_support_radius = match opts.kernel {
            RbfKernel::Wendland => Some(opts.support_radius.unwrap_or(DEFAULT_WENDLAND_BBOX_SCALE * bbox_diag)),
            RbfKernel::ThinPlate | RbfKernel::Biharmonic => None,
        };
        let r_norm = resolved_support_radius.map_or(1.0, |r| r / scale);
        let lambda_norm = match opts.kernel {
            RbfKernel::ThinPlate => opts.smoothing / (scale * scale),
            RbfKernel::Biharmonic => opts.smoothing / scale,
            RbfKernel::Wendland => opts.smoothing,
        };

        let inv_scale = scale.recip();
        let centers_norm: Vec<DVec3> = source_points
            .iter()
            .map(|&p| (DVec3::from(p) - center) * inv_scale)
            .collect();

        let dim = k + 4;
        let mut mat = DMatrix::<f64>::zeros(dim, dim);
        for i in 0..k {
            mat[(i, i)] = eval_phi(opts.kernel, 0.0, r_norm) + lambda_norm;
            for j in (i + 1)..k {
                let val = eval_phi(opts.kernel, centers_norm[i].distance(centers_norm[j]), r_norm);
                mat[(i, j)] = val;
                mat[(j, i)] = val;
            }
            let u = centers_norm[i];
            let poly = [1.0, u.x, u.y, u.z];
            for (c, &p_val) in poly.iter().enumerate() {
                mat[(i, k + c)] = p_val;
                mat[(k + c, i)] = p_val;
            }
        }

        let mut rhs = DMatrix::<f64>::zeros(dim, 3);
        for i in 0..k {
            let disp = DVec3::from(target_points[i]) - DVec3::from(source_points[i]);
            rhs[(i, 0)] = disp.x;
            rhs[(i, 1)] = disp.y;
            rhs[(i, 2)] = disp.z;
        }

        let sol = mat
            .clone()
            .lu()
            .solve(&rhs)
            .ok_or_else(|| "singular RBF saddle-point system; check landmarks or increase smoothing".to_owned())?;

        if !sol.iter().all(|v| v.is_finite()) {
            return Err("non-finite RBF solution; check landmarks or increase smoothing".into());
        }
        let residual = (&mat * &sol - &rhs).norm();
        let rhs_norm = rhs.norm();
        if residual > SOLVE_RESIDUAL_TOL * rhs_norm.max(1.0) {
            return Err(format!(
                "ill-conditioned RBF system (residual {residual:.3e}); check landmarks or increase smoothing"
            ));
        }

        let weights: Vec<DVec3> = (0..k)
            .map(|i| DVec3::new(sol[(i, 0)], sol[(i, 1)], sol[(i, 2)]))
            .collect();
        let affine_offset = DVec3::new(sol[(k, 0)], sol[(k, 1)], sol[(k, 2)]);
        // Affine linear term acts on (p - center), absorbing 1 / scale from u = (p - center) / scale.
        let affine_linear = DMat3::from_cols(
            DVec3::new(sol[(k + 1, 0)], sol[(k + 1, 1)], sol[(k + 1, 2)]) * inv_scale,
            DVec3::new(sol[(k + 2, 0)], sol[(k + 2, 1)], sol[(k + 2, 2)]) * inv_scale,
            DVec3::new(sol[(k + 3, 0)], sol[(k + 3, 1)], sol[(k + 3, 2)]) * inv_scale,
        );

        let mut warp = Self {
            kernel: opts.kernel,
            center,
            scale,
            r_norm,
            resolved_support_radius,
            centers_norm,
            weights,
            affine_linear,
            affine_offset,
            max_landmark_error: 0.0,
        };
        warp.max_landmark_error = source_points
            .iter()
            .zip(target_points)
            .map(|(&s, &t)| warp.eval_point(DVec3::from(s)).distance(DVec3::from(t)))
            .fold(0.0_f64, f64::max);
        Ok(warp)
    }

    #[must_use]
    pub const fn kernel(&self) -> RbfKernel {
        self.kernel
    }

    #[must_use]
    pub const fn landmark_count(&self) -> usize {
        self.weights.len()
    }

    #[must_use]
    pub const fn max_landmark_error(&self) -> f64 {
        self.max_landmark_error
    }

    #[must_use]
    pub const fn support_radius(&self) -> Option<f64> {
        self.resolved_support_radius
    }

    /// Evaluate the displacement `D(p) = F(p) - p`.
    #[must_use]
    pub fn eval_displacement(&self, p: DVec3) -> DVec3 {
        let centered = p - self.center;
        let u = centered / self.scale;
        let mut acc = self.affine_linear * centered + self.affine_offset;
        for (&ci, &wi) in self.centers_norm.iter().zip(&self.weights) {
            let phi = eval_phi(self.kernel, u.distance(ci), self.r_norm);
            if phi != 0.0 {
                acc += wi * phi;
            }
        }
        acc
    }

    /// Evaluate the warped position `F(p) = p + D(p)`.
    #[must_use]
    pub fn eval_point(&self, p: DVec3) -> DVec3 {
        p + self.eval_displacement(p)
    }

    /// Evaluate the analytical spatial Jacobian `J(p) = dF/dp`.
    #[must_use]
    pub fn eval_jacobian(&self, p: DVec3) -> DMat3 {
        let u = (p - self.center) / self.scale;
        let inv_scale = self.scale.recip();
        let mut jac = DMat3::IDENTITY + self.affine_linear;
        for (&ci, &wi) in self.centers_norm.iter().zip(&self.weights) {
            let grad = eval_grad_norm(self.kernel, u - ci, self.r_norm) * inv_scale;
            if grad != DVec3::ZERO {
                jac += DMat3::from_cols(wi * grad.x, wi * grad.y, wi * grad.z);
            }
        }
        jac
    }
}

/// Warp a mesh using the canonical `carry::displace_mesh_with_jacobian` path.
#[must_use]
pub fn warp_mesh(mesh: &Mesh, warp: &RbfWarp, carry_morphs: bool, update_rest: bool) -> (Mesh, RbfReport) {
    let mut working = mesh.clone();
    let saved_morphs = (!carry_morphs).then(|| std::mem::take(&mut working.morphs));
    let stiffness = mesh.stiffness();
    let compliance = |v: usize| stiffness.as_deref().map_or(1., |s| 1. - f64::from(s[v]));
    let shift = |v: usize, p: Vec3| (warp.eval_displacement(p.as_dvec3()) * compliance(v)).as_vec3();
    let jac = |v: usize, p: Vec3| {
        let full = warp.eval_jacobian(p.as_dvec3());
        if let Some(s) = &stiffness
            && s[v] > 0.
        {
            DMat3::IDENTITY + (full - DMat3::IDENTITY) * compliance(v)
        } else {
            full
        }
    };

    let mut out = displace_mesh_with_jacobian(&working, &shift, &jac).unwrap_or(working);
    if update_rest {
        let used = referenced(mesh);
        carry_rest_with(&mut out, &used, &shift);
    }
    if let Some(original_morphs) = saved_morphs {
        out.morphs = original_morphs;
    }

    let moved = mesh
        .positions
        .iter()
        .zip(out.positions.iter())
        .filter(|&(a, b)| a.map(f32::to_bits) != b.map(f32::to_bits))
        .count();
    let report = RbfReport {
        kernel: warp.kernel().as_str().to_owned(),
        landmark_count: warp.landmark_count(),
        moved,
        max_landmark_error: warp.max_landmark_error(),
        support_radius: warp.support_radius(),
    };
    (out, report)
}

/// Warp skeleton joint world positions and recompute local translations and inverse bind matrices.
#[must_use]
pub fn warp_skeleton(skeleton: &Skeleton, warp: &RbfWarp) -> (Skeleton, RbfReport) {
    let worlds = rest_worlds(skeleton);
    let shifts: Vec<Vec3> = worlds
        .iter()
        .map(|w| warp.eval_displacement(w.w_axis.truncate()).as_vec3())
        .collect();
    let moved = shifts.iter().filter(|&&d| d != Vec3::ZERO).count();
    let out = move_joints(skeleton, &shifts);
    let report = RbfReport {
        kernel: warp.kernel().as_str().to_owned(),
        landmark_count: warp.landmark_count(),
        moved,
        max_landmark_error: warp.max_landmark_error(),
        support_radius: warp.support_radius(),
    };
    (out, report)
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Quat;
    use kata_model::{Attribute, Carry, Level, Morph, Values};

    fn cube_landmarks() -> Vec<[f64; 3]> {
        vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 1.0, 0.0],
            [1.0, 0.0, 1.0],
            [0.0, 1.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.5, 0.5, 0.5],
        ]
    }

    fn mat_max_abs(m: DMat3) -> f64 {
        m.to_cols_array().into_iter().map(f64::abs).fold(0.0_f64, f64::max)
    }

    #[test]
    fn all_kernels_interpolate_landmarks_and_reproduce_affine_maps() {
        let src = cube_landmarks();
        let rot = DMat3::from_quat(Quat::from_rotation_y(0.6).as_dquat());
        let scale = DMat3::from_diagonal(DVec3::new(1.3, 0.8, 1.1));
        let linear = rot * scale;
        let shift = DVec3::new(0.2, -0.4, 0.7);
        let dst: Vec<[f64; 3]> = src
            .iter()
            .map(|&p| (linear * DVec3::from(p) + shift).to_array())
            .collect();

        for kernel in [RbfKernel::ThinPlate, RbfKernel::Biharmonic, RbfKernel::Wendland] {
            let warp = RbfWarp::fit(
                &src,
                &dst,
                RbfOptions {
                    kernel,
                    smoothing: 0.0,
                    support_radius: None,
                },
            )
            .expect("fit affine");
            assert!(warp.max_landmark_error() < 1e-10, "{kernel:?}");
            let probe = DVec3::new(0.37, 0.81, 0.24);
            let expected = linear * probe + shift;
            assert!(warp.eval_point(probe).distance(expected) < 1e-10, "{kernel:?}");
            let jac_err = mat_max_abs(warp.eval_jacobian(probe) - linear);
            assert!(jac_err < 1e-10, "{kernel:?} jac_err = {jac_err}");
        }
    }

    #[test]
    fn analytical_jacobian_matches_finite_differences_for_nonlinear_warps() {
        let src = cube_landmarks();
        let mut dst = src.clone();
        dst[8] = [0.65, 0.72, 0.41];
        dst[7] = [1.1, 0.92, 1.18];

        let probes = [DVec3::new(0.25, 0.35, 0.65), DVec3::new(0.75, 0.4, 0.2)];
        let eps = 1e-6;
        for kernel in [RbfKernel::ThinPlate, RbfKernel::Biharmonic, RbfKernel::Wendland] {
            let warp = RbfWarp::fit(
                &src,
                &dst,
                RbfOptions {
                    kernel,
                    smoothing: 1e-4,
                    support_radius: (kernel == RbfKernel::Wendland).then_some(1.8),
                },
            )
            .expect("fit nonlinear");
            for probe in probes {
                let jac = warp.eval_jacobian(probe);
                let mut fd_cols = [DVec3::ZERO; 3];
                for axis in 0..3 {
                    let mut step = DVec3::ZERO;
                    step[axis] = eps;
                    fd_cols[axis] = (warp.eval_point(probe + step) - warp.eval_point(probe - step)) / (2.0 * eps);
                }
                let fd = DMat3::from_cols(fd_cols[0], fd_cols[1], fd_cols[2]);
                let err = mat_max_abs(jac - fd);
                assert!(err < 1e-6, "{kernel:?} fd err = {err}");
            }
        }
    }

    #[test]
    fn rejects_coincident_underdetermined_and_coplanar_landmarks() {
        let mut dup = cube_landmarks();
        dup[5] = dup[1];
        assert!(RbfWarp::fit(&dup, &dup, RbfOptions::default()).is_err());

        let too_few = &cube_landmarks()[..3];
        assert!(RbfWarp::fit(too_few, too_few, RbfOptions::default()).is_err());

        let coplanar = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.5, 0.5, 0.0],
        ];
        assert!(RbfWarp::fit(&coplanar, &coplanar, RbfOptions::default()).is_err());
    }

    #[test]
    fn warp_mesh_carries_morphs_rest_and_jacobian_normals_tangents() {
        let src = cube_landmarks();
        // 90 deg rotation around Z combined with non-uniform X stretch (2x in X).
        let linear = DMat3::from_cols(
            DVec3::new(0.0, 2.0, 0.0),
            DVec3::new(-1.0, 0.0, 0.0),
            DVec3::new(0.0, 0.0, 1.0),
        );
        let dst: Vec<[f64; 3]> = src.iter().map(|&p| (linear * DVec3::from(p)).to_array()).collect();
        let warp = RbfWarp::fit(&src, &dst, RbfOptions::default()).expect("fit");

        let mut attributes = std::collections::BTreeMap::new();
        attributes.insert(
            "shading_normal".into(),
            Attribute {
                level: Level::Corner,
                carry: Carry::Linear,
                width: 3,
                values: Values::F32(vec![1.0, 1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0].into()),
                edges: None,
            },
        );
        attributes.insert(
            "tangent".into(),
            Attribute {
                level: Level::Corner,
                carry: Carry::Linear,
                width: 4,
                values: Values::F32(vec![1.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0, -1.0, 1.0, 0.0, 0.0, -1.0].into()),
                edges: None,
            },
        );
        attributes.insert(
            "rest".into(),
            Attribute {
                level: Level::Point,
                carry: Carry::Linear,
                width: 3,
                values: Values::F32(vec![0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.5, 0.0].into()),
                edges: None,
            },
        );
        let mesh = Mesh {
            positions: vec![[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.5, 0.0]].into(),
            indices: vec![[0, 1, 2]].into(),
            normals: Some(vec![[0.0, 0.0, 1.0]; 3].into()),
            attributes,
            morphs: vec![(
                "lift".into(),
                Morph {
                    positions: vec![[0.1, 0.2, 0.3]; 3].into(),
                    normals: None,
                },
            )],
            ..Mesh::default()
        };

        let (out, report) = warp_mesh(&mesh, &warp, true, true);
        assert_eq!(report.landmark_count, src.len());
        // Morph delta transforms as linear * (0.1, 0.2, 0.3) = (-0.2, 0.2, 0.3).
        let expected_delta = (linear * DVec3::new(0.1, 0.2, 0.3)).as_vec3();
        assert!(Vec3::from(out.morphs[0].1.positions[0]).abs_diff_eq(expected_delta, 1e-5));
        // Tangent (1, 0, 0) transforms via J to (0, 1, 0), preserving w = -1.
        let tan = out.attributes["tangent"].as_floats().expect("tangent");
        assert!(Vec3::new(tan[0], tan[1], tan[2]).abs_diff_eq(Vec3::Y, 1e-5));
        assert!((tan[3] + 1.0).abs() < 1e-5);
        // Shading normal (1, 1, 0) transforms via J^{-T} = [0, 0.5, 0; -1, 0, 0; 0, 0, 1] -> (-1, 0.5, 0) normalized.
        let sh = out.attributes["shading_normal"].as_floats().expect("shading");
        let expected_n = (linear.inverse().transpose() * DVec3::new(1.0, 1.0, 0.0))
            .normalize()
            .as_vec3();
        assert!(Vec3::new(sh[0], sh[1], sh[2]).abs_diff_eq(expected_n, 1e-5));
        // Rest updated too.
        let rest = out.attributes["rest"].as_floats().expect("rest");
        assert!(Vec3::new(rest[3], rest[4], rest[5]).abs_diff_eq(Vec3::new(0.0, 1.0, 0.0), 1e-5));
    }

    #[test]
    fn warp_skeleton_moves_joints_and_rebinds_inverse_binds() {
        let src = cube_landmarks();
        let shift = DVec3::new(0.1, 0.2, -0.05);
        let dst: Vec<[f64; 3]> = src.iter().map(|&p| (DVec3::from(p) + shift).to_array()).collect();
        let warp = RbfWarp::fit(&src, &dst, RbfOptions::default()).expect("fit");

        let mut skel = Skeleton {
            names: vec!["root".into(), "child".into()].into(),
            parents: vec![-1, 0].into(),
            translations: vec![[0.0, 0.0, 0.0], [0.0, 0.5, 0.0]].into(),
            rotations: vec![[0.0, 0.0, 0.0, 1.0]; 2].into(),
            scales: vec![[1.0; 3]; 2].into(),
            ..Skeleton::default()
        };
        skel.inverse_binds = rest_worlds(&skel)
            .iter()
            .map(|w| crate::rows(w.inverse().as_mat4()))
            .collect();

        let (out, report) = warp_skeleton(&skel, &warp);
        assert_eq!(report.moved, 2);
        let worlds = rest_worlds(&out);
        assert!(worlds[0].w_axis.truncate().abs_diff_eq(shift, 1e-5));
        assert!(
            worlds[1]
                .w_axis
                .truncate()
                .abs_diff_eq(DVec3::new(0.0, 0.5, 0.0) + shift, 1e-5)
        );
        for (w, inv) in worlds.iter().zip(out.inverse_binds.iter()) {
            let prod = *w * crate::matrix(inv).as_dmat4();
            assert!(prod.abs_diff_eq(glam::DMat4::IDENTITY, 1e-5));
        }
    }

    #[test]
    fn warp_mesh_reflection_flips_tangent_w_to_match_transformed_bitangent() {
        let src = cube_landmarks();
        let refl = DMat3::from_diagonal(DVec3::new(-1.0, 1.0, 1.0));
        let dst: Vec<[f64; 3]> = src.iter().map(|&p| (refl * DVec3::from(p)).to_array()).collect();
        let warp = RbfWarp::fit(&src, &dst, RbfOptions::default()).expect("fit reflection");

        let mut attributes = std::collections::BTreeMap::new();
        let t_in = DVec3::new(0.6, 0.8, 0.0);
        let n_in = DVec3::new(0.0, 0.0, 1.0);
        let w_in = 1.0_f64;
        let b_in = n_in.cross(t_in) * w_in;
        attributes.insert(
            "tangent".into(),
            Attribute {
                level: Level::Corner,
                carry: Carry::Linear,
                width: 4,
                values: Values::F32([t_in.as_vec3().x, t_in.as_vec3().y, 0.0, 1.0].repeat(3).into()),
                edges: None,
            },
        );
        let mesh = Mesh {
            positions: vec![[0.1, 0.1, 0.1], [0.5, 0.1, 0.1], [0.1, 0.5, 0.1]].into(),
            indices: vec![[0, 1, 2]].into(),
            normals: Some(vec![[0.0, 0.0, 1.0]; 3].into()),
            attributes,
            ..Mesh::default()
        };

        let (out, _) = warp_mesh(&mesh, &warp, true, false);
        let n_out = Vec3::from(out.normals.as_ref().expect("normals")[0]).as_dvec3();
        let tan = out.attributes["tangent"].as_floats().expect("tangent");
        let t_out = DVec3::new(f64::from(tan[0]), f64::from(tan[1]), f64::from(tan[2]));
        let w_out = f64::from(tan[3]);
        assert!((w_out + 1.0).abs() < 1e-5, "w_out = {w_out}");
        let b_reconstructed = n_out.cross(t_out) * w_out;
        let b_expected = (refl * b_in).normalize();
        assert!(b_reconstructed.distance(b_expected) < 1e-5);
    }
}
