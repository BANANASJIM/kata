//! Scalar blends over an interval of the curve parameter.

#[inline]
pub fn smoothstep01(t: f64) -> f64 {
    let c = t.clamp(0.0, 1.0);
    c * c * 2.0f64.mul_add(-c, 3.0)
}

/// How far `at` has come from `from` to `to`, in `[0, 1]`; a step where the interval has no length.
pub fn interval_share(from: f64, to: f64, at: f64) -> f64 {
    if to > from {
        ((at - from) / (to - from)).clamp(0.0, 1.0)
    } else {
        f64::from(at >= from)
    }
}
