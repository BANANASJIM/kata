//! The bundled chest standard and the footprint a call resolves from it.
use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{Error, bundled, input};

#[derive(Deserialize)]
struct Bundle {
    chest: Standard,
}

#[derive(Deserialize)]
pub struct Standard {
    pub seam: String,
    pub walls: Vec<String>,
    pub footprint: Footprint,
    pub fold: Fold,
    pub release_mm: f32,
    pub clear: Clear,
    pub sources: BTreeMap<String, Value>,
}

#[derive(Deserialize)]
pub struct Fold {
    pub soften_deg: f32,
    pub max_deg: f32,
    pub rings: usize,
    pub smooth: usize,
}

#[derive(Deserialize)]
pub struct Clear {
    pub margin_mm: f32,
    pub iterations: u32,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Ribs {
    pub pattern: String,
    pub first: u32,
    pub last: u32,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Footprint {
    pub ribs: Ribs,
    pub sternum: Vec<String>,
    pub moving_mm: f32,
    #[serde(default, skip_serializing)]
    pub sources: BTreeMap<String, Value>,
}

pub fn standard() -> Result<Standard, Error> {
    Ok(bundled::<Bundle>("chest standard", crate::STANDARD)?.chest)
}

impl Footprint {
    /// The bundled footprint with a call's overrides merged over it.
    pub fn resolve(&self, overrides: Option<&Value>) -> Result<Self, Error> {
        let mut merged = serde_json::to_value(self).map_err(input)?;
        if let Some(Value::Object(over)) = overrides {
            merge(&mut merged, over);
        } else if overrides.is_some_and(|v| !v.is_null()) {
            return Err(input("footprint must be an object of overrides"));
        }
        serde_json::from_value(merged).map_err(input)
    }

    pub fn ribs(&self, side: &str) -> Vec<String> {
        (self.ribs.first..=self.ribs.last)
            .map(|n| self.ribs.pattern.replace("<n>", &n.to_string()).replace("<side>", side))
            .collect()
    }
}

fn merge(base: &mut Value, over: &serde_json::Map<String, Value>) {
    for (key, value) in over {
        match (base.get_mut(key), value) {
            (Some(slot @ Value::Object(_)), Value::Object(inner)) => merge(slot, inner),
            _ => base[key] = value.clone(),
        }
    }
}
