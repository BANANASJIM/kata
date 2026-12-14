//! Landmark interpolation with the affine tail of a thin-plate spline.
use glam::{DMat3, DVec3};
use nalgebra::DMatrix;
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pair {
    pub source: [f64; 3],
    pub target: [f64; 3],
}

pub struct Spline {
    pub center: DVec3,
    pub radius: f64,
    pub sites: Vec<DVec3>,
    pub weights: Vec<DVec3>,
    pub linear: DMat3,
    pub offset: DVec3,
}

fn kernel(r2: f64) -> f64 {
    if r2 == 0. { 0. } else { 0.5 * r2 * r2.ln() }
}

impl Spline {
    pub fn fit(pairs: &[Pair]) -> Result<Self, String> {
        let n = pairs.len();
        let invalid = "give at least four distinct non-coplanar source points";
        if n < 4 {
            return Err(invalid.into());
        }
        let (low, high) = pairs
            .iter()
            .map(|p| DVec3::from(p.source))
            .fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(low, high), p| {
                (low.min(p), high.max(p))
            });
        let center = (low + high) * 0.5;
        let radius = (high - low).max_element();
        if radius == 0. {
            return Err(invalid.into());
        }
        let sites: Vec<_> = pairs
            .iter()
            .map(|p| (DVec3::from(p.source) - center) / radius)
            .collect();
        let mut system = DMatrix::zeros(n + 4, n + 4);
        let mut values = DMatrix::zeros(n + 4, 3);
        for (i, &p) in sites.iter().enumerate() {
            for (j, &q) in sites[..i].iter().enumerate() {
                let value = kernel(p.distance_squared(q));
                system[(i, j)] = value;
                system[(j, i)] = value;
            }
            for (j, value) in p.extend(1.).to_array().into_iter().enumerate() {
                system[(i, n + j)] = value;
                system[(n + j, i)] = value;
            }
            for (j, value) in pairs[i].target.iter().enumerate() {
                values[(i, j)] = *value;
            }
        }
        let svd = system.svd(true, true);
        let tol =
            f64::EPSILON * f64::from(u32::try_from(n + 4).map_err(|_| "too many pairs")?) * svd.singular_values.max();
        if svd.singular_values.min() <= tol {
            return Err(invalid.into());
        }
        let coeff = svd.solve(&values, tol).map_err(str::to_owned)?;
        let row = |i: usize| DVec3::new(coeff[(i, 0)], coeff[(i, 1)], coeff[(i, 2)]);
        Ok(Self {
            center,
            radius,
            sites,
            weights: (0..n).map(row).collect(),
            linear: DMat3::from_cols(row(n), row(n + 1), row(n + 2)),
            offset: row(n + 3),
        })
    }

    #[must_use]
    pub fn at(&self, x: DVec3) -> DVec3 {
        let p = (x - self.center) / self.radius;
        self.sites
            .iter()
            .zip(&self.weights)
            .fold(self.linear * p + self.offset, |sum, (&site, &w)| {
                sum + w * kernel(p.distance_squared(site))
            })
    }
}
