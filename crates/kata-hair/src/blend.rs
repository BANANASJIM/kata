//! Scalar and point blends used to shape the canopy shell.

use glam::DVec3;

const MIN_LEN: f64 = 1e-9;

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

#[inline]
pub fn cosine_flute_weight(x_norm: f64) -> f64 {
    f64::midpoint(1.0, pxfm::f_cos(std::f64::consts::PI * x_norm.clamp(-1.0, 1.0)))
}

/// Evaluates a normal-projected cubic Hermite dome arc between `(p_a, n_a)` and `(p_b, n_b)` at `t in [0, 1]`.
///
/// Reduces identically to linear interpolation on flat fans (`n_a == n_b` perpendicular to `p_b - p_a`) while
/// tracking curved crown domes to fourth order without chord-sagitta faceting.
pub fn hermite_dome_point(p_a: DVec3, n_a: DVec3, p_b: DVec3, n_b: DVec3, t: f64) -> DVec3 {
    let tc = t.clamp(0.0, 1.0);
    let d = p_b - p_a;
    let len = d.length();
    if len <= MIN_LEN || n_a.dot(n_b) <= 0.0 {
        return p_a.lerp(p_b, tc);
    }
    let max_proj = 0.45 * len;
    let da = d.dot(n_a).clamp(-max_proj, max_proj);
    let db = d.dot(n_b).clamp(-max_proj, max_proj);
    let t_a = d - n_a * da;
    let t_b = d - n_b * db;
    hermite(p_a, t_a, p_b, t_b, tc)
}

/// Cubic from `p_a` to `p_b` that starts along `m_a` and arrives along `m_b`.
pub fn hermite(p_a: DVec3, m_a: DVec3, p_b: DVec3, m_b: DVec3, t: f64) -> DVec3 {
    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = 2.0f64.mul_add(t3, (-3.0f64).mul_add(t2, 1.0));
    let h10 = (-2.0f64).mul_add(t2, t3 + t);
    let h01 = (-2.0f64).mul_add(t3, 3.0 * t2);
    let h11 = t3 - t2;
    p_a * h00 + m_a * h10 + p_b * h01 + m_b * h11
}

#[allow(clippy::cast_precision_loss)]
pub fn sample_profile(profile: &[f64], t: f64) -> f64 {
    let n = profile.len();
    if n == 0 {
        return 0.0;
    }
    if n == 1 {
        return profile[0];
    }
    let tc = t.clamp(0.0, 1.0) * ((n - 1) as f64);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let idx = (tc.floor() as usize).min(n - 2);
    let frac = smoothstep01(tc - (idx as f64));
    (profile[idx + 1] - profile[idx]).mul_add(frac, profile[idx])
}
