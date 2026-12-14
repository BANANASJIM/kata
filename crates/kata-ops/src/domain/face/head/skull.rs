use super::{
    design::{Controls, Head},
    step,
};
use crate::{Error, bundled};
use glam::DVec2;
use kata_lib::loft;
use serde::Deserialize;
use serde_json::Value;

const DATA: &str = include_str!("../../../../../../assets/skull.json");

#[derive(Deserialize)]
pub(super) struct Skull {
    levels: Vec<Vec<f64>>,
    pitch: Vec<[f64; 2]>,
    pitch_fade: [f64; 2],
    pub shifts: std::collections::BTreeMap<String, [f64; 6]>,
    temple: [[f64; 4]; 2],
    vault: [f64; 4],
    pub lid: Vec<String>,
}

pub(super) fn specification(version: Option<&str>) -> Result<Value, Error> {
    let mut spec = bundled::<Value>("head", super::design::DATA)?;
    if version == spec["version"].as_str() {
        return Ok(spec);
    }
    let mut body = bundled::<Value>("skull", DATA)?;
    spec["form"]
        .as_object_mut()
        .expect("head dimensions")
        .extend(body["form"].take().as_object().expect("skull controls").clone());
    spec["version"] = body["version"].take();
    spec["form"]["skull.height"] = body["height"].take();
    for key in ["u", "v", "radii"] {
        spec["prior"][key] = body[key].take();
    }
    spec["volumes"]
        .as_object_mut()
        .expect("volumes")
        .extend(body["relief"].take().as_object().expect("relief").clone());
    body.as_object_mut().expect("skull").retain(|_, v| !v.is_null());
    spec["skull"] = body;
    Ok(spec)
}

impl Skull {
    pub fn lid_controls(&self) -> impl Iterator<Item = (String, f64)> {
        self.lid
            .iter()
            .flat_map(|name| ["u", "v"].map(|axis| (format!("lid.{name}.{axis}"), 0.)))
    }

    pub fn temple(&self, c: &Controls, p: &mut DVec2) {
        let weight = |[a, b, d, e]: [f64; 4], x| step(a, b, x) * step(e, d, x);
        let gain = weight(self.temple[0], p.x.abs()) * weight(self.temple[1], p.y);
        *p += DVec2::new(c["temple.arc"] * p.x.signum(), c["temple.level"]) * gain;
    }

    pub fn lid_shift(&self, c: &Controls, t: f64) -> DVec2 {
        let mut shift = DVec2::ZERO;
        for (i, w) in loft::periodic(t, self.lid.len()) {
            let name = &self.lid[i];
            shift += DVec2::new(c[&format!("lid.{name}.u")], c[&format!("lid.{name}.v")]) * w;
        }
        shift
    }

    pub fn frame(&self, head: &Head, p: [f64; 2], weights: &[(usize, f64)]) -> (f64, f64) {
        let n = head.prior.grid.width();
        let level = weights.iter().map(|&(k, w)| self.levels[k / n][k % n] * w).sum();
        let [start, end] = self.pitch_fade;
        let j = self
            .pitch
            .partition_point(|k| k[0] < p[1])
            .clamp(1, self.pitch.len() - 1);
        let [a, x] = self.pitch[j - 1];
        let [b, y] = self.pitch[j];
        let tilt = (y - x).mul_add(((p[1] - a) / (b - a)).clamp(0., 1.), x) * step(end, start, p[0]);
        (level, tilt)
    }

    // A lower radial envelope keeps local relief outside the cranial vault.
    pub fn floor(&self, level: f64, angle: f64) -> f64 {
        let [bottom, full, width, depth] = self.vault;
        step(bottom, full, level) / (angle.sin() / width).hypot(angle.cos() / depth)
    }
}
