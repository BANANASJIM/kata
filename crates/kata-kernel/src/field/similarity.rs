use glam::{DMat3, DVec3, Vec3};
use kata_lib::linalg::{polar, polar_rotation};

use super::FieldError;

#[derive(Clone, Copy)]
pub struct Similarity {
    center: DVec3,
    translation: DVec3,
    linear: DMat3,
}

impl Similarity {
    // Equal mass per distinct position.
    pub fn fit(samples: &[(Vec3, Vec3)]) -> Result<Self, FieldError> {
        Self::fit_weighted(&samples.iter().map(|&(p, d)| (p, d, 1.0)).collect::<Vec<_>>())
    }

    /// Fit positions and their displacements, each with a mass.
    // Work on displacements so that a translation (including a no-op) is exact even on a point or line.
    pub fn fit_weighted(samples: &[(Vec3, Vec3, f64)]) -> Result<Self, FieldError> {
        if samples.is_empty() || samples.iter().any(|(p, d, _)| !p.is_finite() || !d.is_finite()) {
            return Err(FieldError("a rigid fit needs finite, referenced samples".into()));
        }
        let mass: f64 = samples.iter().map(|sample| sample.2).sum();
        let center = samples.iter().map(|&(p, _, m)| p.as_dvec3() * m).sum::<DVec3>() / mass;
        let translation = samples.iter().map(|&(_, d, m)| d.as_dvec3() * m).sum::<DVec3>() / mass;
        let mut covariance = DMat3::ZERO;
        let mut variance = 0.0;
        for &(p, d, m) in samples {
            let x = p.as_dvec3() - center;
            let y = x + (d.as_dvec3() - translation);
            covariance += DMat3::from_cols(y * x.x, y * x.y, y * x.z) * m;
            variance = x.length_squared().mul_add(m, variance);
        }
        let linear = if variance == 0.0 || samples.iter().all(|(_, d, _)| *d == samples[0].1) {
            DMat3::ZERO
        } else {
            let (rotation, scale) = polar(covariance / variance);
            rotation * scale - DMat3::IDENTITY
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
