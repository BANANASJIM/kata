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

    pub(super) fn midpoint(&self, other: &Self) -> Self {
        if let (Self::Uniform(a), Self::Uniform(b)) = (self, other) {
            return Self::Uniform(f64::midpoint(*a, *b));
        }
        let valid_stations = |s: &Self| match s {
            Self::Uniform(_) => true,
            Self::Stations(pts) => pts.len() >= 2 && pts.windows(2).all(|w| w[1][0] > w[0][0]),
        };
        if !valid_stations(self) {
            return self.clone();
        }
        if !valid_stations(other) {
            return other.clone();
        }
        let mut ts = Vec::new();
        for s in [self, other] {
            if let Self::Stations(pts) = s {
                ts.extend(pts.iter().map(|p| p[0]));
            }
        }
        ts.sort_by(f64::total_cmp);
        let mut unique_t: Vec<f64> = Vec::with_capacity(ts.len());
        for t in ts {
            if unique_t.last().is_none_or(|&prev| (t - prev).abs() > 1e-12) {
                unique_t.push(t);
            }
        }
        Self::Stations(
            unique_t
                .into_iter()
                .map(|t| [t, f64::midpoint(self.at(t), other.at(t))])
                .collect(),
        )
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

    pub(super) fn midpoint(&self, other: &Self) -> Self {
        let combine = |a: &Option<Scale>, b: &Option<Scale>| match (a, b) {
            (None, None) => None,
            (Some(sa), Some(sb)) => Some(sa.midpoint(sb)),
            (Some(s), None) | (None, Some(s)) => Some(s.midpoint(&Scale::Uniform(1.0))),
        };
        Self {
            width: combine(&self.width, &other.width),
            depth: combine(&self.depth, &other.depth),
        }
    }
}
