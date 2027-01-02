//! Interpolation between cross sections.

pub fn check(axis: &[f64], name: &str) -> Result<(), String> {
    if axis.len() < 2 || axis.windows(2).any(|w| w[1] <= w[0]) {
        return Err(format!("{name} needs at least two strictly increasing stations"));
    }
    Ok(())
}

#[must_use]
pub fn step(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0., 1.);
    t * t * t.mul_add(-2., 3.)
}

/// Cubic Hermite segments with centered secants and stationary ends.
#[must_use]
pub(crate) fn section(knots: &[f64], x: f64) -> Vec<(usize, f64)> {
    hermite(knots, x, false)
}

pub(crate) fn hermite(knots: &[f64], x: f64, end_secants: bool) -> Vec<(usize, f64)> {
    let end = knots.len() - 1;
    let i = knots.partition_point(|&v| v < x).saturating_sub(1).min(end - 1);
    let width = knots[i + 1] - knots[i];
    let t = ((x - knots[i]) / width).clamp(0., 1.);
    let s = 1. - t;
    let mut weights = Vec::with_capacity(4);
    weights.extend([(i, s * s * t.mul_add(2., 1.)), (i + 1, t * t * s.mul_add(2., 1.))]);
    if i > 0 {
        let tangent = s * s * t * width / (knots[i + 1] - knots[i - 1]);
        weights.push((i - 1, -tangent));
        weights[1].1 += tangent;
    } else if end_secants {
        let tangent = s * s * t;
        weights[0].1 -= tangent;
        weights[1].1 += tangent;
    }
    if i + 1 < end {
        let tangent = t * t * s * width / (knots[i + 2] - knots[i]);
        weights.push((i + 2, -tangent));
        weights[0].1 += tangent;
    } else if end_secants {
        let tangent = t * t * s;
        weights[0].1 += tangent;
        weights[1].1 -= tangent;
    }
    weights.retain(|&(_, w)| w != 0.);
    weights
}

/// Uniform periodic cubic B-spline on a unit turn.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub(crate) fn periodic(t: f64, n: usize) -> [(usize, f64); 4] {
    let phase = t.rem_euclid(1.) * n as f64;
    let s = phase.fract();
    let a = 1. - s;
    let weights = [
        a.powi(3),
        3.0f64.mul_add(s.powi(3), (6. * s).mul_add(-s, 4.)),
        3.0f64.mul_add(a.powi(3), (6. * a).mul_add(-a, 4.)),
        s.powi(3),
    ];
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let start = phase as usize + n - 1;
    std::array::from_fn(|i| ((start + i) % n, weights[i] / 6.))
}
