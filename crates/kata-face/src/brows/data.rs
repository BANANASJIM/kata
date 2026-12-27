use std::collections::BTreeMap;

use serde::Deserialize;
use serde_json::Value;

use crate::{Error, bundled, input, mouth::data::FieldValue, typed};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Data {
    pub design: BTreeMap<String, FieldValue>,
    pub poses: BTreeMap<String, Pose>,
    pub backoff: f32,
}

pub fn data() -> Result<Data, Error> {
    bundled("bundled brows", include_str!("../../../../assets/brows.json"))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pose {
    pub lift: [f32; 3],
    pub furrow: f32,
    pub tilt: f32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Design {
    pub spread: f32,
    pub lift: f32,
    pub furrow: f32,
    pub tilt: f32,
    pub cheek_lift: f32,
    pub cheek_spread: f32,
    pub cheek_station: f32,
}

impl Data {
    pub fn resolve(&self, known: Option<&Value>, patch: Option<&Value>) -> Result<(Design, Value), Error> {
        let mut merged = known.cloned().unwrap_or_else(|| {
            self.design
                .iter()
                .map(|(k, field)| (k.clone(), field.default.clone()))
                .collect()
        });
        if let Some(given) = patch {
            kata_lib::json::merge(&mut merged, given);
        }
        let design: Design = typed("brow design", &merged)?;
        for key in self.design.keys() {
            let value = merged[key].as_f64().expect("numeric design");
            if value < 0.0 || value > f64::from(f32::MAX) {
                return Err(input(format!("brow design {key} must be finite and nonnegative")));
            }
        }
        if design.spread == 0.0 || design.cheek_spread == 0.0 {
            return Err(input("spread and cheek_spread must be positive"));
        }
        if design.cheek_station > 1.0 {
            return Err(input("cheek_station must lie in [0, 1]"));
        }
        Ok((design, merged))
    }
}
