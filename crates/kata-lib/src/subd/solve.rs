//! Matrix-free Gauss-Newton step. A row is a scalar stencil times the
//! identity in XYZ. Project both sides of J' W J onto the allowed motion
//! subspaces, so pins and slides remain exact at every CG iteration.
use glam::{DMat3, DVec3};

use super::{Row, apply};

/// Enough for the small, well held solves of lofts, curves and local smoothing. A fit to curves needs far more.
pub(super) const ITERATIONS: usize = 60;

pub(super) struct Term<'a> {
    pub row: &'a Row,
    pub metric: DMat3,
    pub goal: DVec3,
}

fn dot(a: &[DVec3], b: &[DVec3]) -> f64 {
    a.iter().zip(b).map(|(&x, &y)| x.dot(y)).sum()
}

fn product(terms: &[Term], free: &[DMat3], x: &[DVec3], y: &mut [DVec3]) {
    for (out, &v) in y.iter_mut().zip(x) {
        *out = v * 1e-7;
    }
    for term in terms {
        let g = term.metric * apply(term.row, x);
        for &(i, w) in term.row {
            y[i] += g * w;
        }
    }
    for (v, &p) in y.iter_mut().zip(free) {
        *v = p * *v;
    }
}

// Block Jacobi, including the point-to-plane cross terms within each block.
// A tiny ridge on step size handles unsupported controls in partial scans.
pub(super) fn step(terms: &[Term], free: &[DMat3], x: &[DVec3], iterations: usize) -> Vec<DVec3> {
    let n = x.len();
    let mut inv = vec![DMat3::IDENTITY * 1e-7; n];
    let mut r = vec![DVec3::ZERO; n];
    for term in terms {
        let g = term.metric * (term.goal - apply(term.row, x));
        for &(i, w) in term.row {
            r[i] += g * w;
            inv[i] += term.metric * (w * w);
        }
    }
    for (i, &p) in free.iter().enumerate() {
        r[i] = p * r[i];
        inv[i] = p * (p * inv[i] * p + (DMat3::IDENTITY - p)).inverse() * p;
    }
    let mut dx = vec![DVec3::ZERO; n];
    let mut dir = dx.clone();
    let mut q = dx.clone();
    let target = dot(&r, &r) * 1e-12;
    let mut prev = 0.;
    for k in 0..iterations {
        if dot(&r, &r) <= target {
            break;
        }
        for (i, v) in q.iter_mut().enumerate() {
            *v = inv[i] * r[i];
        }
        let rz = dot(&r, &q);
        if rz <= 0. {
            break;
        }
        let beta = if k == 0 { 0. } else { rz / prev };
        for (v, &z) in dir.iter_mut().zip(&q) {
            *v = z + beta * *v;
        }
        product(terms, free, &dir, &mut q);
        let d = dot(&dir, &q);
        if d <= 0. {
            break;
        }
        let alpha = rz / d;
        for i in 0..n {
            dx[i] += alpha * dir[i];
            r[i] -= alpha * q[i];
        }
        prev = rz;
    }
    dx
}
