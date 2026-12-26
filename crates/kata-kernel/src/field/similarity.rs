use glam::{DMat3, DQuat, DVec3, Vec3};
use nalgebra::Matrix3;

use super::FieldError;

#[derive(Clone, Copy)]
pub struct Similarity {
    center: DVec3,
    translation: DVec3,
    linear: DMat3,
}

impl Similarity {
    // Equal mass per distinct position. Work on displacements so that a
    // translation (including a no-op) is exact even on a point or line.
    pub fn fit(samples: &[(Vec3, Vec3)]) -> Result<Self, FieldError> {
        let count = f64::from(u32::try_from(samples.len()).expect("vertex count fits u32"));
        if samples.is_empty() || samples.iter().any(|(p, d)| !p.is_finite() || !d.is_finite()) {
            return Err(FieldError("a rigid fit needs finite, referenced samples".into()));
        }
        let center = samples.iter().map(|(p, _)| p.as_dvec3()).sum::<DVec3>() / count;
        let translation = samples.iter().map(|(_, d)| d.as_dvec3()).sum::<DVec3>() / count;
        let mut covariance = DMat3::ZERO;
        let mut variance = 0.0;
        for &(p, d) in samples {
            let x = p.as_dvec3() - center;
            let y = x + (d.as_dvec3() - translation);
            covariance += DMat3::from_cols(y * x.x, y * x.y, y * x.z);
            variance += x.length_squared();
        }
        let linear = if variance == 0.0 || samples.iter().all(|(_, d)| *d == samples[0].1) {
            DMat3::ZERO
        } else {
            proper_similarity(covariance / variance) - DMat3::IDENTITY
        };
        Ok(Self {
            center,
            translation,
            linear,
        })
    }

    #[must_use]
    pub fn rigid(mut self) -> Self {
        self.linear = polar_rotation(self.matrix()) - DMat3::IDENTITY;
        self
    }

    #[must_use]
    pub fn shift(&self, point: Vec3) -> Vec3 {
        (self.translation + self.linear * (point.as_dvec3() - self.center)).as_vec3()
    }

    #[must_use]
    pub fn matrix(&self) -> DMat3 {
        DMat3::IDENTITY + self.linear
    }
}

fn polar(covariance: DMat3) -> (DMat3, f64) {
    let svd = Matrix3::from_column_slice(&covariance.to_cols_array()).svd(true, true);
    let matrix = |m: Matrix3<f64>| DMat3::from_cols_slice(m.as_slice());
    let u = matrix(svd.u.expect("requested U"));
    let vt = matrix(svd.v_t.expect("requested V transpose"));
    let s = svd.singular_values;
    if s[0] == 0.0 {
        // All targets coincide. The zero scale is caught by the fold check.
        return (DMat3::IDENTITY, 0.);
    }
    if s[1] <= s[0] * 1e-10 {
        return (DMat3::from_quat(DQuat::from_rotation_arc(vt.row(0), u.x_axis)), s[0]);
    }
    // With a plane, the determinant fixes the missing normal. In full
    // rank this flips the least costly singular direction on reflection.
    let sign = (u * vt).determinant().signum();
    let mut rotation = u * DMat3::from_diagonal(DVec3::new(1.0, 1.0, sign)) * vt;
    let scale = sign.mul_add(s[2], s[0] + s[1]);
    // Prefer no twist when identity is also optimal (e.g. a mirror of a sphere).
    if (scale - (covariance.x_axis.x + covariance.y_axis.y + covariance.z_axis.z)).abs() <= 1e-14 * s[0] {
        rotation = DMat3::IDENTITY;
    }
    (rotation, scale)
}

fn proper_similarity(covariance: DMat3) -> DMat3 {
    let (rotation, scale) = polar(covariance);
    rotation * scale
}

/// Closest proper rotation without stretch or shear.
#[must_use]
pub fn polar_rotation(axes: DMat3) -> DMat3 {
    polar(axes).0
}

#[cfg(test)]
mod tests {
    use super::*;
    fn fit(points: &[Vec3], map: impl Fn(Vec3) -> Vec3) -> Similarity {
        Similarity::fit(&points.iter().map(|&p| (p, map(p) - p)).collect::<Vec<_>>()).expect("fit")
    }
    #[test]
    fn point_line_and_plane() {
        let [x, y, z] = Vec3::AXES;
        let point = fit(&[x], |p| p + y);
        assert_eq!(point.shift(z), y);
        let line = fit(&[x, -x], |p| 2.0 * p.x * y);
        assert!((x + line.shift(x)).abs_diff_eq(2.0 * y, 1e-6));
        assert!((z + line.shift(z)).abs_diff_eq(2.0 * z, 1e-6));
        let plane = fit(&[x, y, Vec3::ZERO], |p| p.x * y + p.y * z + x);
        assert!((z + plane.shift(z)).abs_diff_eq(2.0 * x, 1e-6));
        assert!(plane.matrix().determinant() > 0.0);
    }
    #[test]
    fn trace_scale_and_proper_reflection() {
        let [x, y, z] = Vec3::AXES;
        let points = [x, y, z, -x, -y, -z];
        let stretched = fit(&points, |p| p * Vec3::new(4., 1., 1.));
        let reflected = fit(&points, |p| p * Vec3::new(-1., 1., 1.));
        for p in points {
            assert!(stretched.shift(p).abs_diff_eq(p, 1e-6));
            assert!((p + reflected.shift(p)).abs_diff_eq(p / 3., 1e-6));
        }
        assert!(reflected.matrix().determinant() > 0.0);
    }
}
