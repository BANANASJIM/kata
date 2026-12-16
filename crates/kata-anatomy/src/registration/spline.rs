//! Thin-plate interpolation or a compact Wendland C2 displacement field.
use super::falloff::{Falloff, Ramp};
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
    pub(super) compact: bool,
    pub(super) falloff: Falloff,
    pub sites: Vec<DVec3>,
    pub weights: Vec<DVec3>,
    pub linear: DMat3,
    pub offset: DVec3,
}

pub fn kernel(r2: f64, compact: bool) -> f64 {
    if compact {
        let r = r2.sqrt();
        return (1. - r).max(0.).powi(4) * r.mul_add(4., 1.);
    }
    if r2 == 0. { 0. } else { 0.5 * r2 * r2.ln() }
}

pub struct Basis {
    pub center: DVec3,
    pub radius: f64,
    pub(super) compact: bool,
    pub(super) falloff: Falloff,
    pub sites: Vec<DVec3>,
    pub(super) coefficients: Vec<f64>,
}

fn thin_plate_frame(pairs: &[Pair]) -> Result<(DVec3, f64), String> {
    let (low, high) = pairs
        .iter()
        .map(|p| DVec3::from(p.source))
        .fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(low, high), p| {
            (low.min(p), high.max(p))
        });
    let radius = (high - low).max_element();
    if pairs.len() < 4 || radius == 0. {
        return Err("give at least four distinct non-coplanar source points".into());
    }
    Ok(((low + high) * 0.5, radius))
}

impl Basis {
    pub(super) const fn columns(&self) -> usize {
        self.coefficients.len() / (self.sites.len() + 4)
    }

    pub fn fit(
        pairs: &[Pair],
        offsets: &[Vec<DVec3>],
        support_m: Option<f64>,
        falloff_m: &[Ramp],
    ) -> Result<Self, String> {
        let n = pairs.len();
        let falloff = Falloff::new(falloff_m)?;
        let compact = support_m.is_some();
        let (center, radius) = match support_m {
            Some(r) if r.is_finite() && r > 0. && n > 0 => (DVec3::ZERO, r),
            Some(_) => return Err("provide a positive support_m and at least one site".into()),
            None => thin_plate_frame(pairs)?,
        };
        let sites: Vec<_> = pairs
            .iter()
            .map(|p| (DVec3::from(p.source) - center) / radius)
            .collect();
        let columns = 3 * (1 + offsets.len());
        if offsets.iter().any(|col| col.len() != n) {
            return Err("registration offset count must match site count".into());
        }
        let result = run(&super::job("spline", compact), |out| {
            ids(out, [n, columns])?;
            floats(out, sites.iter().flat_map(DVec3::to_array))?;
            // Each axis starts with its zero-control targets, then the named displacements.
            for axis in 0..3 {
                floats(
                    out,
                    pairs.iter().map(|p| {
                        if compact {
                            p.target[axis] - p.source[axis]
                        } else {
                            p.target[axis]
                        }
                    }),
                )?;
                for col in offsets {
                    floats(out, col.iter().map(|p| p[axis]))?;
                }
            }
            out.flush()
        })?;
        let (_, data) = super::response(&result)?;
        let coefficients = if compact {
            // Only the zero-control column carries the identity map outside the support balls.
            let radial = super::doubles(data, n * columns)?;
            let mut full = Vec::with_capacity((n + 4) * columns);
            for (i, weights) in radial.chunks_exact(n).enumerate() {
                full.extend_from_slice(weights);
                let mut tail = [0.; 4];
                if i.is_multiple_of(1 + offsets.len()) {
                    tail[i / (1 + offsets.len())] = radius;
                }
                full.extend(tail);
            }
            full
        } else {
            super::doubles(data, (n + 4) * columns)?
        };
        Ok(Self {
            center,
            radius,
            compact,
            falloff,
            sites,
            coefficients,
        })
    }
}

impl Spline {
    pub fn fit(pairs: &[Pair], support_m: Option<f64>, falloff_m: &[Ramp]) -> Result<Self, String> {
        let Basis {
            center,
            radius,
            compact,
            falloff,
            sites,
            coefficients: coeff,
        } = Basis::fit(pairs, &[], support_m, falloff_m)?;
        let n = sites.len();
        let row = |i: usize| DVec3::new(coeff[i], coeff[i + n + 4], coeff[i + 2 * (n + 4)]);
        Ok(Self {
            center,
            radius,
            compact,
            falloff,
            sites,
            weights: (0..n).map(row).collect(),
            linear: DMat3::from_cols(row(n), row(n + 1), row(n + 2)),
            offset: row(n + 3),
        })
    }

    #[must_use]
    pub fn at(&self, x: DVec3) -> DVec3 {
        let p = (x - self.center) / self.radius;
        let q = self
            .sites
            .iter()
            .zip(&self.weights)
            .fold(self.linear * p + self.offset, |sum, (&site, &w)| {
                sum + w * kernel(p.distance_squared(site), self.compact)
            });
        self.falloff.apply(x, q)
    }
}
