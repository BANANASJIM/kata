use std::collections::BTreeMap;

use kata_model::OutlineUnit;
use serde::{Deserialize, Serialize};

use crate::{Overlay, ShadingChoice};

/// How a character is drawn, whatever the camera.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Recipe {
    /// Draw all but these parts.
    pub hide: Vec<String>,
    /// Draw these parts alone.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub only: Option<Vec<String>>,
    /// None is `options.shading.program`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shading: Option<ShadingChoice>,
    #[serde(skip_serializing)]
    pub highlight: Vec<Mark>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub lighting: Option<LightingChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub outline: Option<OutlineScale>,
    /// Four coverage samples for colour. Picking and raw outputs always use pixel centres.
    pub msaa: bool,
    pub shadows: Shadows,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub present: Option<Present>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Present {
    #[serde(default)]
    pub exposure: f32,
    pub tint: Option<[f32; 3]>,
    pub bloom: Option<Bloom>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bloom {
    pub threshold: f32,
    pub sigma: f32,
    pub strength: f32,
    #[serde(default)]
    pub redistribute: bool,
}

/// A lighting by its name in `options.lighting`, or given in full.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum LightingChoice {
    Named(String),
    Given(Box<Lighting>),
}

/// The character light rig: directional lights that follow a frame, a flat ambient and an optional Fresnel rim.
/// The first light also defines the character shadow maps.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Lighting {
    #[serde(default)]
    pub cool: f32,
    pub lights: Vec<Light>,
    pub ambient: Glow,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub rim: Option<Rim>,
    pub time: f32,
    pub seed: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Light {
    pub frame: Frame,
    pub direction: Aim,
    pub color: [f32; 3],
    pub intensity: f32,
}

/// Toward the light in a frame's (right, up, forward) axes, as a vector or as yaw toward right and pitch toward up.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Aim {
    Vector([f32; 3]),
    Angles { yaw: f32, pitch: f32 },
}

/// What a light turns with: the head joint, the body joint, or the camera, whose forward points at the viewer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Frame {
    Head,
    Body,
    Camera,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Glow {
    pub color: [f32; 3],
    pub intensity: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rim {
    pub color: [f32; 3],
    pub intensity: f32,
    pub power: f32,
}

/// Key-light depth maps. The second follows the head to keep fringe shadows short.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Shadows {
    /// Side in texels, zero disables both maps.
    pub resolution: u16,
    /// Fraction of the key direction in the blend from head forward to the key.
    pub fringe_follow: f32,
}

impl Default for Shadows {
    fn default() -> Self {
        Self {
            resolution: 2048,
            fringe_follow: 0.38,
        }
    }
}

/// How a camera scales outline widths: `screen_ratio` keeps their pixel width over distance and field of view,
/// `world_mm` keeps their size on the model.
#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OutlineScale {
    pub unit: OutlineUnit,
    pub scale: f32,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Site {
    pub path: String,
    #[serde(default)]
    pub faces: Vec<[u32; 2]>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Mark {
    pub kind: String,
    pub a: Site,
    #[serde(default)]
    pub b: Site,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Backend {
    #[default]
    Auto,
    Cpu,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shading {
    /// The program and the lighting a recipe that names none uses.
    pub program: String,
    pub lighting: String,
    pub base: [f32; 3],
    pub background: [f32; 3],
    /// Opacity a BLEND texel needs for the geometry pass (ID, normal, depth) to see it.
    pub blend_pick: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Highlight {
    pub colors: BTreeMap<String, [f32; 3]>,
    pub strength: f32,
    pub min_width: u32,
    pub legend: Overlay,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Options {
    pub size: [u32; 2],
    #[serde(default)]
    pub backend: Backend,
    pub shading: Shading,
    pub lighting: BTreeMap<String, Lighting>,
    /// The joint, by Kata standard name, that each frame follows.
    pub frames: BTreeMap<Frame, String>,
    pub highlight: Highlight,
}

const DEFAULT_OPTIONS: &str = include_str!("../../../assets/recipe.json");

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Bundle {
    options: Options,
}

impl Options {
    /// Bundled renderer defaults from `assets/recipe.json`.
    pub fn bundled() -> Result<Self, crate::Error> {
        serde_json::from_str::<Bundle>(DEFAULT_OPTIONS)
            .map(|bundle| bundle.options)
            .map_err(|error| crate::Error::Manifest(format!("bundled recipe: {error}")))
    }
}
