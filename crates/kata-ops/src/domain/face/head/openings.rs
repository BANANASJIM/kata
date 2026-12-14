use super::design::{Controls, Curve};
use glam::DVec2;
use kata_lib::loft::periodic;
use std::f64::consts::TAU;

pub(super) fn lip(t: f64, n: usize) -> [(usize, f64); 4] {
    let count = 2 * (n - 1);
    periodic(t - 0.25, count).map(|(i, w)| (i.min(count - i), w))
}

pub(super) fn outline(c: &Controls, name: &str, curve: &Curve, t: f64) -> DVec2 {
    let (s, x) = (t * TAU).sin_cos();
    let sample = |axis, phase| {
        periodic(phase, curve.outline)
            .into_iter()
            .map(|(i, w)| c[&format!("{name}.{axis}.{i}")] * w)
            .sum::<f64>()
    };
    if name == "mouth" {
        let detail = lip(t, curve.outline)
            .into_iter()
            .map(|(i, w)| c[&format!("mouth.v.{i}")] * w)
            .sum::<f64>();
        DVec2::new(
            -x * c["mouth.width"] / 2.,
            f64::mul_add(x * x, c["mouth.smile"], c["mouth.level"] + s * c["mouth.gap"] / 2.) + detail,
        )
    } else {
        DVec2::new(
            c["eye.center"] - x * c["eye.width"] / 2. + sample("u", t),
            c["eye.level"] + f64::mul_add(x, -c["eye.tilt"], s * c["eye.height"]) / 2. + sample("v", t),
        )
    }
}
