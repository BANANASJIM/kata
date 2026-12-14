//! Unit-amplitude displacement fields in a surface chart.
use super::curve::{Curve, project_segment};
use glam::{DVec2, DVec3};
use serde::Deserialize;

fn volume([u, v]: [f64; 2], [x, y, w, h]: [f64; 4]) -> f64 {
    (-0.5 * ((v - y) / h).mul_add((v - y) / h, ((u - x) / w).powi(2))).exp()
}

#[must_use]
pub fn point(p: [f64; 2], shape: [f64; 4], symmetric: bool) -> f64 {
    let [x, y, a, b] = shape;
    let w = volume(p, shape);
    if symmetric && x != 0. {
        (w + volume(p, [-x, y, a, b])) / (1. + (-2. * (x / a).powi(2)).exp())
    } else {
        w
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RidgeSpec {
    pub curve: Curve,
    pub sigma: f64,
}

#[derive(Deserialize)]
#[serde(try_from = "RidgeSpec")]
pub struct Ridge {
    line: Vec<DVec3>,
    sigma: f64,
}

impl TryFrom<RidgeSpec> for Ridge {
    type Error = String;
    fn try_from(RidgeSpec { curve, sigma }: RidgeSpec) -> Result<Self, String> {
        let mut line = curve.path()?.points;
        if !curve.linear || line.iter().any(|p| p.z != 0.) || sigma <= 0. {
            return Err("a ridge needs a linear curve in the UV plane and positive sigma".into());
        }
        if curve.closed {
            line.push(line[0]);
        }
        Ok(Self { line, sigma })
    }
}

impl Ridge {
    #[must_use]
    pub fn weight(&self, uv: [f64; 2]) -> f64 {
        let p = DVec2::from(uv).extend(0.);
        let d = self
            .line
            .windows(2)
            .map(|ab| {
                let r = p - ab[0];
                (r - project_segment(r, ab[1] - ab[0])).length_squared()
            })
            .fold(f64::INFINITY, f64::min);
        (-0.5 * d / self.sigma.powi(2)).exp()
    }
}
