use std::collections::BTreeMap;

use glam::Vec3;
use kata_model::{OutlineUnit, SemanticPath};
use serde::{Deserialize, Serialize};

use crate::{Camera, Error, Overlay};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Recipe {
    /// Look through this camera instead of framing the target.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub camera: Option<Camera>,
    pub direction: [f32; 3],
    pub up: [f32; 3],
    pub projection: Projection,
    pub target: Target,
    pub margin: f32,
    /// Look here instead of at the target's centre. The target still sets the scale.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<[f32; 3]>,
    /// Enlarges the picture about its centre. The camera stays where it is.
    #[serde(default = "unit", skip_serializing_if = "is_unit")]
    pub zoom: f32,
    #[serde(default)]
    pub isolate: bool,
    /// The shading program, by built-in name; None is `options.shading.program`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shading: Option<String>,
    #[serde(default)]
    pub hide: Vec<String>,
    #[serde(default, skip_serializing)]
    pub highlight: Vec<Mark>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lighting: Option<LightingChoice>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub outline: Option<OutlineScale>,
    /// Four coverage samples for colour. Picking and raw outputs always use pixel centres.
    #[serde(default)]
    pub msaa: bool,
    #[serde(default)]
    pub shadows: Shadows,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub present: Option<Present>,
}

const fn unit() -> f32 {
    1.
}

#[allow(clippy::trivially_copy_pass_by_ref)]
const fn is_unit(value: &f32) -> bool {
    value.to_bits() == unit().to_bits()
}

impl Recipe {
    /// Frame a target at its own scale, dropping the camera, the point and the zoom that went with the one before.
    pub fn frame(&mut self, target: Target) {
        self.camera = None;
        self.target = target;
        self.at = None;
        self.zoom = unit();
    }

    /// The camera's forward, right and up, or an error when direction and up give none.
    pub fn axes(&self) -> Result<[Vec3; 3], Error> {
        let forward = -Vec3::from(self.direction).try_normalize().ok_or(Error::Direction)?;
        let right = forward
            .cross(Vec3::from(self.up))
            .try_normalize()
            .ok_or(Error::Direction)?;
        Ok([forward, right, right.cross(forward)])
    }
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

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Projection {
    Orthographic,
    Perspective { fov: f32 },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Target {
    Whole,
    Part(SemanticPath),
    Point { at: [f32; 3], radius: f32 },
    Bounds { min: [f32; 3], max: [f32; 3] },
    Bone(String),
    BoneSphere(String),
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

#[derive(Clone, Copy, Debug)]
pub enum Shape {
    Box([Vec3; 2]),
    Sphere { center: Vec3, radius: f32 },
}

impl Shape {
    #[must_use]
    pub fn bounds(self) -> [[f32; 3]; 2] {
        match self {
            Self::Box([low, high]) => [low.to_array(), high.to_array()],
            Self::Sphere { center, radius } => [(center - radius).to_array(), (center + radius).to_array()],
        }
    }
}
