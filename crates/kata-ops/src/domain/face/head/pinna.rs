use super::{design::Controls, step};
use crate::{Error, bundled, input};
use glam::{DVec2, DVec3};
use kata_lib::loft;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;

const DATA: &str = include_str!("../../../../../../assets/ear.json");

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Ears {
    #[serde(default)]
    pub crown: bool,
    #[serde(default)]
    controls: Controls,
    #[serde(default)]
    detail: Vec<[f64; 3]>,
}

#[derive(Deserialize)]
struct Mount {
    window: [f64; 4],
    controls: Controls,
}

#[derive(Deserialize)]
struct Crown {
    #[serde(flatten)]
    mount: Mount,
    sections: Vec<[f64; 2]>,
    join: Vec<[f64; 2]>,
    rotation: f64,
    cup: [f64; 4],
}

#[derive(Deserialize)]
pub(super) struct Profile {
    temple: Mount,
    crown: Crown,
    pub join: Vec<[f64; 2]>,
    pub roll: Vec<[f64; 2]>,
    detail: Vec<f64>,
    helix: [f64; 2],
    ridges: BTreeMap<String, Vec<[f64; 2]>>,
    spreads: Controls,
    pub marks: BTreeMap<String, [f64; 2]>,
}

pub(super) fn specification() -> Result<Value, Error> {
    bundled("ear", DATA)
}

impl Ears {
    pub fn resolve(&mut self) -> Result<Profile, Error> {
        let profile: Profile = bundled("ear", DATA)?;
        let mut controls = profile.mount(self).controls.clone();
        for (key, &value) in &self.controls {
            *controls
                .get_mut(key)
                .ok_or_else(|| input(format!("unknown ear control {key}")))? = value;
        }
        if ["width", "height", "thickness"].iter().any(|&k| controls[k] <= 0.) {
            return Err(input("ear dimensions must be positive"));
        }
        if !self.detail.is_empty() && self.detail.len() != profile.detail.len().pow(2) {
            return Err(input("ear detail needs one xyz offset per tensor station"));
        }
        self.controls = controls;
        Ok(profile)
    }
}

impl Profile {
    const fn mount(&self, ear: &Ears) -> &Mount {
        if ear.crown { &self.crown.mount } else { &self.temple }
    }

    pub const fn window(&self, ear: &Ears) -> [f64; 4] {
        self.mount(ear).window
    }

    pub fn join(&self, ear: &Ears) -> &[[f64; 2]] {
        if ear.crown { &self.crown.join } else { &self.join }
    }

    pub fn sections(&self, ear: &Ears) -> &[[f64; 2]] {
        if ear.crown { &self.crown.sections } else { &self.roll }
    }

    fn relief(&self, c: &Controls, p: DVec2, rim: f64) -> f64 {
        let mut h = c["helix"] * rim;
        for (key, line) in &self.ridges {
            let d = line
                .windows(2)
                .map(|pair| {
                    let a = DVec2::from_array(pair[0]);
                    let v = DVec2::from_array(pair[1]) - a;
                    let r = p - a;
                    (r - v * (r.dot(v) / v.length_squared()).clamp(0., 1.)).length_squared()
                })
                .fold(f64::INFINITY, f64::min);
            let gain = match key.as_str() {
                "crus" => c["antihelix"],
                "concha" => -c["concha"],
                _ => c[key],
            };
            h = gain.mul_add((-0.5 * d / self.spreads[key].powi(2)).exp(), h);
        }
        h
    }

    pub fn weight(&self, p: DVec2) -> Vec<(usize, f64)> {
        loft::tensor(&self.detail, &self.detail, p.to_array())
    }

    pub fn sample(&self, ear: &Ears, unit: DVec2, [a, b]: [f64; 2]) -> (DVec3, DVec2) {
        let c = &ear.controls;
        let [center, width] = self.helix;
        let rim = |x: f64| (-0.5 * ((x - center) / width).powi(2)).exp();
        let (mut point, uv) = if ear.crown {
            let unit = DVec2::from_angle(self.crown.rotation).rotate(unit);
            let [start, full, fade, end] = self.crown.cup;
            let uv = DVec2::new(unit.x, a.mul_add(2., -1.));
            let gain = step(start, full, -unit.y) * step(end, fade, a);
            let h = self.relief(c, uv, rim(unit.x.abs()));
            (
                DVec3::new(
                    c["spread"].mul_add(a, c["width"] * unit.x * b),
                    c["height"] * a,
                    c["lean"].mul_add(a, b * gain.mul_add(h, -c["thickness"] * unit.y)),
                ),
                uv,
            )
        } else {
            let uv = unit * a;
            let [u, v] = uv.to_array();
            let tip = u.max(0.).powi(3);
            let [_, back] = self.roll[0];
            let h = c["thickness"].mul_add(b, step(back, 0., b) * self.relief(c, uv, rim(a)));
            let normal = DVec3::new(c["width"], 0., c["spread"]).normalize();
            (
                DVec3::new(c["lift"], c["level"], c["depth"])
                    + DVec3::new(c["spread"], 0., -c["width"]) * u
                    + DVec3::new(c["tilt"], c["height"], -c["lean"]) * v
                    + DVec3::new(c["point"], c["rise"], -c["sweep"]) * tip
                    + normal * h,
                uv,
            )
        };
        if !ear.detail.is_empty() {
            for (i, w) in self.weight(uv) {
                point += DVec3::from_array(ear.detail[i]) * w;
            }
        }
        (point, uv)
    }
}
