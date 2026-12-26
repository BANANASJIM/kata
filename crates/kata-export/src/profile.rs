use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Number, Value};

use crate::Error;

const BUILTIN: &[(&str, &str)] = &[("vrm1", include_str!("../profiles/vrm1.json"))];

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Profile {
    pub name: String,
    pub source: String,
    pub spec_version: String,
    pub humanoid: Vec<Bone>,
    pub uniform_scale_tolerance: f32,
    pub expressions: Expressions,
    /// The lowest and highest value the format allows in an `MToon` field.
    #[serde(default)]
    pub mtoon_ranges: BTreeMap<String, [Option<Number>; 2]>,
    pub meta: MetaRules,
    pub rest: Rest,
    pub look_at: LookAt,
    pub not_written: Vec<String>,
}

/// The bones and expressions that can turn the gaze, and how far each kind goes at the largest input angle.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LookAt {
    pub head: String,
    pub eyes: [String; 2],
    /// Up, down, left and right in VRM preset names.
    pub expressions: [String; 4],
    pub bone: RangeMap,
    pub expression: RangeMap,
    /// Whether the caller set the bone range, which then has to reach the file.
    #[serde(skip)]
    pub bone_override: bool,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct RangeMap {
    pub input_max_value: f32,
    pub output_scale: f32,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Rest {
    pub name: String,
    pub tolerance: f32,
    pub aims: Vec<Aim>,
    pub plane_tolerance: f32,
    pub planes: Vec<Plane>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plane {
    pub name: String,
    pub bones: [String; 3],
    pub normal: [f32; 3],
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Aim {
    pub bone: String,
    pub toward: String,
    pub direction: [f32; 3],
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Bone {
    pub name: String,
    pub parent: Option<String>,
    pub required: bool,
    pub requires_parent: bool,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Expressions {
    pub preset: Vec<String>,
    pub weight_range: [f32; 2],
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MetaType {
    String,
    Strings,
    Boolean,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetaRules {
    pub required: Vec<String>,
    pub defaults: Map<String, Value>,
    pub types: BTreeMap<String, MetaType>,
    pub enums: BTreeMap<String, Vec<String>>,
}

impl Profile {
    pub fn parse(text: &str) -> Result<Self, Error> {
        serde_json::from_str(text).map_err(|error| Error::Input(format!("profile: {error}")))
    }

    /// Turn the eye joints `degrees` at the largest gaze angle, and no further than that angle.
    pub fn with_look_at_output_scale(mut self, degrees: f32) -> Result<Self, Error> {
        let range = &mut self.look_at.bone;
        if !(degrees > 0.0 && degrees <= range.input_max_value) {
            return Err(Error::Input(format!(
                "look_at_output_scale must be above 0 and at most {} degrees, got {degrees}",
                range.input_max_value
            )));
        }
        range.output_scale = degrees;
        self.look_at.bone_override = true;
        Ok(self)
    }

    #[must_use]
    pub fn builtin(name: &str) -> Option<Self> {
        BUILTIN
            .iter()
            .find(|(known, _)| *known == name)
            .map(|(_, text)| Self::parse(text).expect("built-in profiles parse"))
    }

    #[must_use]
    pub fn builtin_names() -> Vec<&'static str> {
        BUILTIN.iter().map(|(name, _)| *name).collect()
    }
}
