//! Smooth half spaces in the rest frame. The same planes limit joint, path and vertex motion.
use crate::cuda::{floats, ids};
use glam::DVec3;
use std::io::{self, Write};

pub type Ramp = [[f64; 3]; 2];

pub(super) struct Falloff(Vec<(DVec3, DVec3)>);

impl Falloff {
    pub(super) fn new(ramps: &[Ramp]) -> Result<Self, String> {
        let mut planes = Vec::with_capacity(ramps.len());
        for &[a, b] in ramps {
            let start = DVec3::from(a);
            let d = DVec3::from(b) - start;
            let axis = d / d.length_squared();
            if !axis.is_finite() || axis == DVec3::ZERO {
                return Err("provide distinct start and end points for each falloff_m ramp".into());
            }
            planes.push((start, axis));
        }
        Ok(Self(planes))
    }

    pub(super) fn apply(&self, point: DVec3, mapped: DVec3) -> DVec3 {
        let mut weight = 1.;
        for &(start, axis) in &self.0 {
            let t = (point - start).dot(axis).clamp(0., 1.);
            weight *= t * t * 2.0f64.mul_add(-t, 3.);
        }
        point.lerp(mapped, weight)
    }

    pub(super) fn write(&self, out: &mut impl Write) -> io::Result<()> {
        ids(out, [self.0.len()])?;
        for (start, axis) in &self.0 {
            floats(out, start.to_array())?;
            floats(out, axis.to_array())?;
        }
        Ok(())
    }
}
