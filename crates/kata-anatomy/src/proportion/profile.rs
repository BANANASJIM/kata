//! Cross sections in rest-axis coordinates, independent of shaft length.

use kata_lib::loft;
use serde::{Deserialize, Serialize};

use crate::Error;

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Scale {
    Uniform(f64),
    Stations(Vec<[f64; 2]>),
}

impl Scale {
    fn check(&self, name: &str) -> Result<(), Error> {
        let positive = |v: f64| v.is_finite() && v > 0.;
        let valid = match self {
            Self::Uniform(v) => positive(*v),
            Self::Stations(points) => {
                let axis = points.iter().map(|p| p[0]).collect::<Vec<_>>();
                loft::check(&axis, name).map_err(Error)?;
                points.iter().all(|[x, y]| (0. ..=1.).contains(x) && positive(*y))
            }
        };
        if !valid {
            return Err(Error(format!("{name} needs stations in [0, 1] and positive scales")));
        }
        Ok(())
    }

    fn at(&self, t: f64) -> f64 {
        match self {
            Self::Uniform(v) => *v,
            Self::Stations(points) => {
                let i = points.partition_point(|p| p[0] < t).clamp(1, points.len() - 1);
                let [start, low] = points[i - 1];
                let [end, high] = points[i];
                let weight = loft::step(start, end, t);
                (1. - weight).mul_add(low, weight * high)
            }
        }
    }

    fn unit(&self) -> bool {
        match self {
            Self::Uniform(v) => v.to_bits() == 1f64.to_bits(),
            Self::Stations(points) => points.iter().all(|[_, v]| v.to_bits() == 1f64.to_bits()),
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Profile {
    /// Scale along axis × side.
    pub width: Option<Scale>,
    /// Scale along the transverse projection of side.
    pub depth: Option<Scale>,
}

impl Profile {
    pub(super) fn check(&self, segment: &str) -> Result<(), Error> {
        for (axis, scale) in [("width", &self.width), ("depth", &self.depth)] {
            if let Some(s) = scale {
                s.check(&format!("profiles.{segment}.{axis}"))?;
            }
        }
        Ok(())
    }

    pub(super) fn unit(&self) -> bool {
        self.width.as_ref().is_none_or(Scale::unit) && self.depth.as_ref().is_none_or(Scale::unit)
    }

    pub(super) fn at(&self, t: f64) -> [f64; 2] {
        [&self.width, &self.depth].map(|s| s.as_ref().map_or(1., |v| v.at(t)))
    }
}
