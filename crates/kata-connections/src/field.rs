//! Affine moving least squares on one shell. A single patch may span supports
//! with different local rotations or stretch, so fit the individual pins.
use glam::{DMat3, DVec3};

// Scale-invariant directional leverage regularization for the order-2 spectral
// filter `mu / (mu^2 + lambda^2)` with `lambda = LEVERAGE_REGULARIZATION * W * (offset . axis)^2`.
// Regularizing each eigen-axis by its own leverage preserves thin well-spanned 3D
// shells and unbalanced two-ended attachments while capping single-axis worst-case
// residual amplification everywhere in R^3 at `3^(3/4) / (4 * sqrt(alpha))` (~4.0x).
const LEVERAGE_REGULARIZATION: f64 = 0.02;

pub struct Field {
    sites: Vec<(DVec3, DVec3)>,
    prior: DMat3,
}

fn outer(a: DVec3, b: DVec3) -> DMat3 {
    DMat3::from_cols(a * b.x, a * b.y, a * b.z)
}

/// Eigenvalues (descending) and orthonormal eigenvectors of a symmetric 3x3 matrix.
#[must_use]
pub fn symmetric_eigen(mat: DMat3) -> [(f64, DVec3); 3] {
    let raw = mat.to_cols_array_2d();
    let mut sym = [[0.0_f64; 3]; 3];
    for row in 0..3 {
        sym[row][row] = raw[row][row];
        for col in (row + 1)..3 {
            let avg = f64::midpoint(raw[col][row], raw[row][col]);
            sym[row][col] = avg;
            sym[col][row] = avg;
        }
    }
    let mut vecs = [DVec3::X, DVec3::Y, DVec3::Z];
    for _ in 0..16 {
        let mut converged = true;
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            let off = sym[p][q];
            let scale = sym[p][p].abs() + sym[q][q].abs();
            if off.abs() <= f64::EPSILON * scale {
                continue;
            }
            converged = false;
            let diff = sym[q][q] - sym[p][p];
            let tau = diff / (2.0 * off);
            let root = tau.hypot(1.0);
            let tan = if tau >= 0.0 {
                (tau + root).recip()
            } else {
                -(root - tau).recip()
            };
            let cos = tan.hypot(1.0).recip();
            let sin = tan * cos;
            sym[p][p] = (-tan).mul_add(off, sym[p][p]);
            sym[q][q] = tan.mul_add(off, sym[q][q]);
            sym[p][q] = 0.0;
            sym[q][p] = 0.0;
            let other = 3 - p - q;
            let rp = sym[other][p];
            let rq = sym[other][q];
            let rot_first = cos.mul_add(rp, -(sin * rq));
            let rot_second = sin.mul_add(rp, cos * rq);
            sym[other][p] = rot_first;
            sym[p][other] = rot_first;
            sym[other][q] = rot_second;
            sym[q][other] = rot_second;
            let vp = vecs[p];
            let vq = vecs[q];
            vecs[p] = vp * cos - vq * sin;
            vecs[q] = vp * sin + vq * cos;
        }
        if converged {
            break;
        }
    }
    let mut pairs = [(sym[0][0], vecs[0]), (sym[1][1], vecs[1]), (sym[2][2], vecs[2])];
    if pairs[0].0 < pairs[1].0 {
        pairs.swap(0, 1);
    }
    if pairs[1].0 < pairs[2].0 {
        pairs.swap(1, 2);
    }
    if pairs[0].0 < pairs[1].0 {
        pairs.swap(0, 1);
    }
    pairs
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
        if let &[(site, delta)] = self.sites.as_slice() {
            return delta + self.prior * (point - site);
        }
        let mut weight = 0.;
        let mut center = DVec3::ZERO;
        let mut mean = DVec3::ZERO;
        for &(site, shift) in &self.sites {
            let x = site - point;
            let r2 = x.length_squared();
            if r2 == 0. {
                return shift;
            }
            let w = r2.recip();
            weight += w;
            center += x * w;
            mean += shift * w;
        }
        mean /= weight;
        let offset = center / weight;
        let mut cov = DMat3::ZERO;
        let mut residual = DMat3::ZERO;
        for &(site, shift) in &self.sites {
            let x = site - point;
            let w = x.length_squared().recip();
            let dx = x - offset;
            let dd = (shift - mean) - self.prior * dx;
            let wdx = dx * w;
            cov += outer(dx, wdx);
            residual += outer(dd, wdx);
        }
        // Inverse square weights give each uncentred term unit trace. Retain
        // the support transform along axes that the pin positions poorly span
        // relative to each axis's own query leverage `W * (offset . axis)^2`.
        let count = f64::from(u32::try_from(self.sites.len()).expect("mesh indices fit u32"));
        let floor = f64::EPSILON.sqrt() * count;
        let mut step = DVec3::ZERO;
        for (val, axis) in symmetric_eigen(cov) {
            let mu = val.max(0.0);
            let proj = offset.dot(axis);
            let lambda = LEVERAGE_REGULARIZATION.mul_add(weight * proj * proj, floor);
            let denom = mu.mul_add(mu, lambda * lambda);
            if denom > 0.0 {
                step += axis * (mu * proj / denom);
            }
        }
        mean - self.prior * offset - residual * step
    }
}
