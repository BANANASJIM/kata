//! Fit a single star-shaped span. The measurement and the volume discretization
//! are separate so a preset can be rebuilt without the target.
mod fit;
mod mesh;

use glam::DVec3;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, f64::consts::TAU};

pub use fit::{Fit, Registration, fit};
pub use mesh::{Discretization, Piece, build};

#[derive(Deserialize, Serialize, Clone, Copy)]
#[serde(deny_unknown_fields)]
pub struct Axis {
    start: [f64; 3],
    end: [f64; 3],
    lateral: [f64; 3],
}

impl Axis {
    fn basis(self) -> Result<(DVec3, DVec3), String> {
        let axis = (DVec3::from(self.end) - DVec3::from(self.start))
            .try_normalize()
            .ok_or("axis endpoints coincide")?;
        let side = DVec3::from(self.lateral)
            .reject_from_normalized(axis)
            .try_normalize()
            .ok_or("lateral is parallel to axis")?;
        Ok((axis, side))
    }

    fn at(self, t: f64) -> DVec3 {
        DVec3::from(self.start).lerp(self.end.into(), t)
    }

    fn center(self, t: f64, [x, y]: [f64; 2]) -> Result<DVec3, String> {
        let (axis, side) = self.basis()?;
        Ok(self.at(t) + side * x + axis.cross(side) * y)
    }

    fn rays(self, count: u32, offset: f64) -> Result<Vec<DVec3>, String> {
        let (axis, side) = self.basis()?;
        let up = axis.cross(side);
        Ok((0..count)
            .map(|i| {
                let (s, c) = (TAU * (f64::from(i) + offset) / f64::from(count)).sin_cos();
                side * c + up * s
            })
            .collect())
    }
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    axis: Axis,
    rings: Vec<Ring>,
    // One ordered list of interior material spans per sector, between adjacent rings.
    sectors: Vec<Vec<Vec<Span>>>,
    materials: BTreeMap<String, String>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Ring {
    t: f64,
    offset_m: [f64; 2],
    core_m: Vec<f64>,
    fat_m: f64,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Span {
    name: String,
    range: [f64; 2],
}
