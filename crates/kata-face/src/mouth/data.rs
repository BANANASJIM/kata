use std::collections::BTreeMap;

use serde::{Deserialize, Deserializer, Serialize, de::Error as _};
use serde_json::Value;

use crate::{Error, bundled, input};

const DATA: &str = include_str!("../../../../assets/mouth.json");

const MAX_COLS: usize = 128;
const MAX_RINGS: usize = 64;

pub fn data() -> Result<Data, Error> {
    bundled("bundled mouth", DATA)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tessellation {
    pub cavity_cols: usize,
    pub cavity_rings: usize,
    pub teeth_cols: usize,
    pub teeth_rows: usize,
    pub tongue_cols: usize,
    pub tongue_rows: usize,
}

impl Tessellation {
    pub fn validate(&self) -> Result<(), Error> {
        if !(4..=MAX_COLS).contains(&self.cavity_cols) || !self.cavity_cols.is_multiple_of(2) {
            return Err(input(format!(
                "tessellation.cavity_cols must be an even integer in 4..={MAX_COLS}"
            )));
        }
        if !(2..=MAX_RINGS).contains(&self.cavity_rings) {
            return Err(input(format!("tessellation.cavity_rings must be in 2..={MAX_RINGS}")));
        }
        if !(4..=MAX_COLS).contains(&self.teeth_cols) || !self.teeth_cols.is_multiple_of(2) {
            return Err(input(format!(
                "tessellation.teeth_cols must be an even integer in 4..={MAX_COLS}"
            )));
        }
        if !(1..=MAX_RINGS).contains(&self.teeth_rows) {
            return Err(input(format!("tessellation.teeth_rows must be in 1..={MAX_RINGS}")));
        }
        if !(4..=MAX_COLS).contains(&self.tongue_cols) || !self.tongue_cols.is_multiple_of(2) {
            return Err(input(format!(
                "tessellation.tongue_cols must be an even integer in 4..={MAX_COLS}"
            )));
        }
        if !(2..=MAX_RINGS).contains(&self.tongue_rows) {
            return Err(input(format!("tessellation.tongue_rows must be in 2..={MAX_RINGS}")));
        }
        Ok(())
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TessellationTable {
    pub default: String,
    pub presets: BTreeMap<String, Tessellation>,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct FieldValue {
    pub default: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unit: Option<String>,
    pub doc: String,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Joints {
    pub fixed: String,
    pub moving: String,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct VisemeSpec {
    pub corner_dx: f64,
    pub corner_dy: f64,
    pub corner_dz: f64,
    pub upper_dy: f64,
    pub upper_dz: f64,
    pub lower_dy: f64,
    pub lower_dz: f64,
    pub jaw_deg: f64,
    pub pinch: f64,
    pub sealed: bool,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Motion {
    pub relax: kata_kernel::curves::Relaxation,
    pub symmetry_tol_m: f64,
    pub clearance_iters: usize,
    pub audit_weights: [f32; 4],
    pub sealed_sep_ratio: f64,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LayersConfig {
    pub cavity_chamber_width_min: f64,
    pub cavity_chamber_width_pad: f64,
    pub cavity_chamber_height_min: f64,
    pub cavity_chamber_height_pad_up: f64,
    pub cavity_chamber_height_pad_dn: f64,
    pub cavity_superellipse_exp: f64,
    pub cavity_vestibule_blend: f64,
    pub cavity_arch_curve: f64,
    pub cavity_rear_taper_start: f64,
    pub cavity_rear_cap_depth: f64,
    pub cavity_rear_dome_depth: f64,
    pub cavity_jaw_gain: f64,
    pub cavity_floor_exp: f64,
    pub teeth_lower_width_scale: f64,
    pub teeth_lower_depth_scale: f64,
    pub teeth_lower_height_scale: f64,
    pub teeth_upper_y_base: f64,
    pub teeth_lower_y_top: f64,
    pub teeth_lower_jaw_gain: f64,
    pub tongue_width_clearance: f64,
    pub tongue_y_base: f64,
    pub tongue_y_teeth_scale: f64,
    pub tongue_jaw_gain: f64,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClearanceConfig {
    pub skin_zone_radius: f64,
    pub anterior_depth_factor: f64,
    pub anterior_normal_min_z: f64,
    pub collar_margin_scale: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Data {
    pub joints: Joints,
    pub roles: Vec<String>,
    pub design: BTreeMap<String, FieldValue>,
    pub visemes: BTreeMap<String, VisemeSpec>,
    pub motion: Motion,
    pub layers: LayersConfig,
    pub clearance: ClearanceConfig,
    pub positive: Vec<String>,
    pub nonnegative: Vec<String>,
    pub tessellation: TessellationTable,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Design {
    pub seal_rest: bool,
    pub seal_gap_m: f64,
    pub seal_height: f64,
    pub jaw_pivot_back: f64,
    pub jaw_pivot_up: f64,
    pub spread_upper: f64,
    pub spread_lower: f64,
    pub cavity_depth: f64,
    pub cavity_inset: f64,
    pub collar_vertical_trim: f64,
    pub collar_depth_trim: f64,
    pub cavity_back_scale: f64,
    pub teeth_width: f64,
    pub teeth_height: f64,
    pub teeth_depth: f64,
    pub teeth_thickness: f64,
    pub teeth_setback: f64,
    pub overbite: f64,
    pub fang_drop: f64,
    pub tongue_width: f64,
    pub tongue_length: f64,
    pub tongue_thickness: f64,
    pub tongue_setback: f64,
    pub clearance_margin_m: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum EdgeNames {
    One(String),
    Many(Vec<String>),
}

impl From<&str> for EdgeNames {
    fn from(name: &str) -> Self {
        Self::One(name.to_owned())
    }
}

/// Optional explicit selector for finding the mouth opening on the head mesh.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OpeningSelector {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upper: Option<EdgeNames>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lower: Option<EdgeNames>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edge_region: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cavity_region: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub corners: Option<[String; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mirror: Option<bool>,
}

/// A lip curve in metres from right corner (-X) to left corner (+X): `[x, y]` or `[x, y, z]` per point.
pub type Line = Vec<Vec<f64>>;

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LipPair {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upper: Option<Line>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lower: Option<Line>,
}

/// One line where both lips meet, or separate lines for upper and lower lips.
#[derive(Clone, Debug, Serialize)]
#[serde(untagged)]
pub enum LipSpec {
    Both(Line),
    Each(LipPair),
}

impl<'de> Deserialize<'de> for LipSpec {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = Value::deserialize(deserializer)?;
        let read = if value.is_object() {
            serde_json::from_value(value).map(Self::Each)
        } else {
            serde_json::from_value(value).map(Self::Both)
        };
        read.map_err(|e| {
            D::Error::custom(format!(
                "give one sealed line of points from right corner to left corner, or \
                 {{\"upper\": line, \"lower\": line}} ({e})"
            ))
        })
    }
}

/// Mouth state overrides by name. `None` omits a default state.
pub type Lips = BTreeMap<String, Option<LipSpec>>;

fn defaults(fields: &BTreeMap<String, FieldValue>) -> Value {
    fields
        .iter()
        .map(|(name, field)| (name.clone(), field.default.clone()))
        .collect()
}

impl Data {
    pub fn resolve_tessellation(&self, spec: Option<&Value>) -> Result<Tessellation, Error> {
        let preset = |name: &str| -> Result<Tessellation, Error> {
            self.tessellation.presets.get(name).copied().ok_or_else(|| {
                let names: Vec<_> = self.tessellation.presets.keys().map(String::as_str).collect();
                input(format!(
                    "unknown mouth tessellation preset {name:?}; expected one of {}",
                    names.join(", ")
                ))
            })
        };
        let resolved = match spec {
            None | Some(Value::Null) => preset(&self.tessellation.default)?,
            Some(Value::String(name)) => preset(name)?,
            Some(Value::Object(map)) => {
                let base_name = match map.get("preset") {
                    None | Some(Value::Null) => self.tessellation.default.as_str(),
                    Some(Value::String(name)) => name.as_str(),
                    Some(_) => return Err(input("tessellation.preset must be a preset name string")),
                };
                let mut merged = serde_json::to_value(preset(base_name)?).expect("tessellation serializes");
                let mut patch = map.clone();
                patch.remove("preset");
                kata_lib::json::merge(&mut merged, &Value::Object(patch));
                crate::typed("tessellation", &merged)?
            }
            Some(_) => {
                return Err(input(
                    "tessellation must be a preset name or an object of resolution counts",
                ));
            }
        };
        resolved.validate()?;
        Ok(resolved)
    }

    pub fn resolve(&self, known: Option<&Value>, given: Option<&Value>) -> Result<Design, Error> {
        let standard = defaults(&self.design);
        let mut merged = known.unwrap_or(&standard).clone();
        match given {
            None | Some(Value::Null) => {}
            Some(patch @ Value::Object(own)) => {
                if let Some(key) = own.keys().find(|key| !self.design.contains_key(*key)) {
                    let known: Vec<_> = self.design.keys().map(String::as_str).collect();
                    return Err(input(format!(
                        "design has no {key}. The keys of mouth design are {}",
                        known.join(", ")
                    )));
                }
                kata_lib::json::merge(&mut merged, patch);
            }
            Some(_) => return Err(input("design is an object of mouth dimensions")),
        }
        let design: Design = crate::typed("design", &merged)?;
        if !(0.0..=1.0).contains(&design.seal_height) || !design.seal_height.is_finite() {
            return Err(input("seal_height must be finite and in [0, 1]"));
        }
        if !(0.1..=1.5).contains(&design.cavity_back_scale) || !design.cavity_back_scale.is_finite() {
            return Err(input("cavity_back_scale must be finite and in [0.1, 1.5]"));
        }
        if !design.jaw_pivot_up.is_finite() {
            return Err(input("jaw_pivot_up must be finite"));
        }
        if let Some(obj) = merged.as_object() {
            for name in &self.positive {
                let value = obj.get(name).and_then(Value::as_f64);
                if value.is_none_or(|v| !v.is_finite() || v <= 0.0) {
                    return Err(input(format!(
                        "invalid mouth dimension {name}; use a positive finite number"
                    )));
                }
            }
            for name in &self.nonnegative {
                let value = obj.get(name).and_then(Value::as_f64);
                if value.is_none_or(|v| !v.is_finite() || v < 0.0) {
                    return Err(input(format!(
                        "invalid mouth dimension {name}; use a nonnegative finite number"
                    )));
                }
            }
        }
        if design.teeth_thickness >= design.teeth_depth {
            return Err(input("teeth_thickness must be smaller than teeth_depth"));
        }
        if design.tongue_width >= design.teeth_width {
            return Err(input("tongue_width must be smaller than teeth_width"));
        }
        if design.cavity_depth <= design.teeth_setback + design.teeth_depth * 0.5 {
            return Err(input(
                "cavity_depth must be deep enough to enclose the dental arches behind teeth_setback",
            ));
        }
        Ok(design)
    }
}
