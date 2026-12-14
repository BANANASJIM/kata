//! Landmark interpolation with the affine tail of a thin-plate spline.
use crate::cuda::{floats, ids, run};
use glam::{DMat3, DVec3};
use serde::Deserialize;
use std::io::Write;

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

pub struct Basis {
    pub center: DVec3,
    pub radius: f64,
    pub sites: Vec<DVec3>,
    pub(super) coefficients: Vec<f64>,
}

impl Basis {
    pub(super) const fn columns(&self) -> usize {
        self.coefficients.len() / (self.sites.len() + 4)
    }

    pub fn fit(pairs: &[Pair], offsets: &[Vec<DVec3>]) -> Result<Self, String> {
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
        let columns = 3 * (1 + offsets.len());
        if offsets.iter().any(|col| col.len() != n) {
            return Err("registration offset count must match site count".into());
        }
        let result = run("spline", |out| {
            ids(out, [n, columns])?;
            floats(out, sites.iter().flat_map(DVec3::to_array))?;
            // Each axis starts with its zero-control targets, then the named displacements.
            for axis in 0..3 {
                floats(out, pairs.iter().map(|p| p.target[axis]))?;
                for col in offsets {
                    floats(out, col.iter().map(|p| p[axis]))?;
                }
            }
            out.flush()
        })?;
        let (_, data) = super::response(&result)?;
        let coefficients = super::doubles(data, (n + 4) * columns)?;
        Ok(Self {
            center,
            radius,
            sites,
            coefficients,
        })
    }
}

impl Spline {
    pub fn fit(pairs: &[Pair]) -> Result<Self, String> {
        let Basis {
            center,
            radius,
            sites,
            coefficients: coeff,
        } = Basis::fit(pairs, &[])?;
        let n = sites.len();
        let row = |i: usize| DVec3::new(coeff[i], coeff[i + n + 4], coeff[i + 2 * (n + 4)]);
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
