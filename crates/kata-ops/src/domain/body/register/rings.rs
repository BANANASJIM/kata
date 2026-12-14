//! Sample transverse shape controls in an anatomical frame.
use super::{Controls, Pair};
use crate::{Error, input};
use glam::DVec3;
use kata_lib::loft;
use kata_model::MM_PER_M;
use serde::Deserialize;
use std::collections::BTreeMap;
use std::f64::consts::TAU;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Ring {
    center_m: [f64; 3],
    side_m: [f64; 3],
    depth_m: [f64; 3],
    sides: u32,
    #[serde(default)]
    controls: BTreeMap<String, [f64; 4]>,
    #[serde(default)]
    radial_mm: BTreeMap<String, Vec<f64>>,
}

pub(super) fn samples(sides: u32) -> impl Iterator<Item = [f64; 2]> {
    std::iter::once([0., 0.]).chain((0..sides).map(move |i| {
        let (y, x) = (TAU * f64::from(i) / f64::from(sides)).sin_cos();
        [x, y]
    }))
}

pub(super) fn offset(controls: &mut Controls, name: impl Into<String>, i: usize, delta: DVec3) {
    if delta != DVec3::ZERO {
        controls
            .entry(name.into())
            .or_default()
            .push((i, (delta / f64::from(MM_PER_M)).to_array()));
    }
}

impl Ring {
    pub(super) fn expand(&self, pairs: &mut Vec<Pair>, controls: &mut Controls) -> Result<(), Error> {
        let side = DVec3::from(self.side_m);
        let depth = DVec3::from(self.depth_m);
        if self.sides < 3 || side.cross(depth).try_normalize().is_none() {
            return Err(input(
                "give each ring at least three sides and independent side_m and depth_m vectors",
            ));
        }
        let (u, v) = (side.normalize(), depth.normalize());
        if self.radial_mm.values().any(|poles| poles.len() < 3) {
            return Err(input("each radial_mm profile needs at least three poles"));
        }
        for (i, [x, y]) in (0..=self.sides).zip(samples(self.sides)) {
            for (name, &[a, b, w, h]) in &self.controls {
                offset(controls, name, pairs.len(), u * w.mul_add(x, a) + v * h.mul_add(y, b));
            }
            if i > 0 && !self.radial_mm.is_empty() {
                let phase = f64::from(i - 1) / f64::from(self.sides);
                let direction = (side * x + depth * y).normalize();
                for (name, poles) in &self.radial_mm {
                    let gain: f64 = loft::periodic(phase, poles.len())
                        .into_iter()
                        .map(|(j, w)| poles[j] * w)
                        .sum();
                    offset(controls, name, pairs.len(), direction * gain);
                }
            }
            let source = (DVec3::from(self.center_m) + side * x + depth * y).to_array();
            pairs.push(Pair { source, target: source });
        }
        Ok(())
    }
}
