use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::TextureRef;

pub const MM_PER_M: f32 = 1000.0;

/// The `KATA_materials_toon` extension: a material's semantic channels, ramp and outline.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Toon {
    pub class: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub channels: BTreeMap<String, ChannelValue>,
    pub ramp: Option<Ramp>,
    pub outline: Option<Outline>,
}

/// One channel of a material: a constant, a base-colour tint or a texture, decoded as `sample * scale + offset`.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct ChannelValue {
    pub value: Option<Value>,
    pub base_tint: Option<[f32; 3]>,
    pub texture: Option<TextureRef>,
    pub component: Option<Component>,
    pub scale: Option<f32>,
    pub offset: Option<f32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Component {
    R,
    G,
    B,
    A,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Ramp {
    pub stops: Vec<Stop>,
    #[serde(default)]
    pub interpolation: Interpolation,
    /// Sparse class IDs. An absent ID uses the top-level stops.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub rows: BTreeMap<u32, RampRow>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RampRow {
    pub stops: Vec<Stop>,
    #[serde(default)]
    pub interpolation: Interpolation,
}

/// A stop of a ramp: from `at` (in N.L plus bias) on, the colour of the named channel.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Stop {
    pub at: f32,
    pub color: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cool: Option<String>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Interpolation {
    #[default]
    Linear,
    Smooth,
    Step,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Outline {
    pub mode: OutlineMode,
    pub width: Option<f32>,
    #[serde(default)]
    pub unit: OutlineUnit,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutlineMode {
    None,
    Hull,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutlineUnit {
    #[default]
    ScreenRatio,
    WorldMm,
}

impl Toon {
    pub fn textures(&self) -> impl Iterator<Item = (&str, &TextureRef)> {
        self.channels
            .iter()
            .filter_map(|(name, channel)| Some((name.as_str(), channel.texture.as_ref()?)))
    }
}

impl ChannelValue {
    /// This channel's fields, with what it leaves out taken from `lower`; a constant and a tint go together.
    #[must_use]
    pub fn over(&self, lower: &Self) -> Self {
        let own = if self.value.is_some() || self.base_tint.is_some() {
            self
        } else {
            lower
        };
        Self {
            value: own.value.clone(),
            base_tint: own.base_tint,
            texture: self.texture.clone().or_else(|| lower.texture.clone()),
            component: self.component.or(lower.component),
            scale: self.scale.or(lower.scale),
            offset: self.offset.or(lower.offset),
        }
    }
}
