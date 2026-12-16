//! Affine moving least squares on one shell. A single patch may span supports
//! with different local rotations or stretch, so fit the individual pins.
use glam::{DMat3, DVec3};

pub struct Field {
    sites: Vec<(DVec3, DVec3)>,
    prior: DMat3,
}

fn outer(a: DVec3, b: DVec3) -> DMat3 {
    DMat3::from_cols(a * b.x, a * b.y, a * b.z)
}

impl Field {
    #[must_use]
    pub fn new(sites: impl Iterator<Item = (DVec3, DVec3)>, prior: DMat3) -> Self {
        let mut sites: Vec<_> = sites.collect();
        if prior == DMat3::ZERO && sites.iter().all(|&(_, d)| d == DVec3::ZERO) {
            sites.clear();
        }
        Self { sites, prior }
    }

    #[must_use]
    pub fn shift(&self, point: DVec3) -> DVec3 {
        if self.sites.is_empty() {
            return DVec3::ZERO;
        }
        let mut weight = 0.;
        let mut center = DVec3::ZERO;
        let mut mean = DVec3::ZERO;
        let mut gram = DMat3::ZERO;
        let mut cross = DMat3::ZERO;
        for &(p, shift) in &self.sites {
            let x = p - point;
            let r2 = x.length_squared();
            if r2 == 0. {
                return shift;
            }
            let w = r2.recip();
            let wx = x * w;
            weight += w;
            center += wx;
            mean += shift * w;
            gram += outer(x, wx);
            cross += outer(shift, wx);
        }
        mean /= weight;
        let offset = center / weight;
        // Inverse square weights give each uncentred term unit trace. Retain
        // the support transform along axes that the pin positions cannot span.
        let n = f64::from(u32::try_from(self.sites.len()).expect("mesh indices fit u32"));
        let penalty = f64::EPSILON.sqrt() * n;
        let lhs = gram - outer(offset, center) + DMat3::IDENTITY * penalty;
        let rhs = cross - outer(mean, center) + self.prior * penalty;
        mean - rhs * (lhs.inverse() * offset)
    }
}
