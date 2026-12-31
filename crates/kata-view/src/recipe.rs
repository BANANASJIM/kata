use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use crate::{CullFace, Error, Program, ShadingChoice};

pub const MAX_SHADOW_LAYERS: usize = 4;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutlineUnit {
    #[default]
    ScreenRatio,
    WorldMm,
}

/// Which normals shade a mesh.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Normals {
    /// The mesh's own: `shading_normal`, else `normal`. They can hide the shape, as smoothed game faces do.
    #[default]
    Stored,
    /// Worked out from the points, with the mesh's own hard edges.
    Shape,
}

/// How a character is drawn, whatever the camera.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Recipe {
    /// Draw all but these parts.
    pub hide: Vec<String>,
    /// Draw these parts alone.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub only: Option<Vec<String>>,
    /// Leave out the faces seen from this side, whatever the materials say.
    #[serde(skip_serializing_if = "Option::is_none", deserialize_with = "cull_face")]
    pub cull: Option<CullFace>,
    /// Keep world points whose homogeneous coordinates have a nonnegative dot product with this plane.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub clip: Option<[f32; 4]>,
    /// None is `options.shading.program`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub shading: Option<ShadingChoice>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub uv_set: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub checker_tiles: Option<f32>,
    /// None is what the shading program asks for.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub normals: Option<Normals>,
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

fn cull_face<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<Option<CullFace>, D::Error> {
    use serde::de::IntoDeserializer;
    Option::<String>::deserialize(deserializer)?
        .filter(|name| name != "none")
        .map(|name| CullFace::deserialize(name.into_deserializer()))
        .transpose()
}

impl Recipe {
    pub(crate) fn program(&self, options: &Options) -> Result<(Program, Option<&str>), Error> {
        let mut program = self
            .shading
            .as_ref()
            .map_or_else(|| Program::builtin(&options.shading.program), Program::choose)?;
        if program.manifest.name != "uv_checker" || matches!(self.shading, Some(ShadingChoice::Given(_))) {
            if self.uv_set.is_some() || self.checker_tiles.is_some() {
                return Err(Error::Geometry("uv_set and checker_tiles require uv_checker".into()));
            }
            return Ok((program, None));
        }
        let set = self.uv_set.as_deref().unwrap_or("uv");
        if set.trim().is_empty() || set == "point" {
            return Err(Error::Geometry("uv_set must name a corner UV column".into()));
        }
        if let Some(tiles) = self.checker_tiles {
            if !tiles.is_finite() || tiles <= 0. {
                return Err(Error::Geometry("checker_tiles must be finite and positive".into()));
            }
            program
                .manifest
                .params
                .get_mut("tiles")
                .expect("checker parameter")
                .default = tiles.into();
        }
        Ok((program, Some(set)))
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ToneMap {
    #[default]
    None,
    Aces,
    Neutral,
    Reinhard,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Present {
    #[serde(default)]
    pub exposure: f32,
    pub tint: Option<[f32; 3]>,
    pub bloom: Option<Bloom>,
    #[serde(default)]
    pub tone_map: ToneMap,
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

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Light {
    /// The named frame the light turns with; `camera` is always there, and its forward points at the viewer.
    pub frame: String,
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

/// Shadow map configuration: shared texel resolution and up to four selective layers.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Shadows {
    /// Side in texels, zero disables all shadow maps.
    pub resolution: u16,
    /// Selective shadow layers; empty defaults to one key-light layer with `caster_mask = 1`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub layers: Vec<ShadowLayer>,
}

impl Default for Shadows {
    fn default() -> Self {
        Self {
            resolution: 2048,
            layers: Vec::new(),
        }
    }
}

/// One directional shadow map layer.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct ShadowLayer {
    /// Bitmask selecting casters (`(material.draw.cast_shadow & mask) != 0`); defaults to `1 << index`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub caster_mask: Option<u32>,
    /// Optional named frame whose +forward blends toward the key light.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub frame: Option<String>,
    /// Blend in `[0, 1]` from `frame` forward toward the key light.
    pub follow: f32,
    /// Fit orthographic XY tightly to this layer's casters instead of the whole scene.
    pub fit_casters: bool,
}

impl Default for ShadowLayer {
    fn default() -> Self {
        Self {
            caster_mask: None,
            frame: None,
            follow: 1.0,
            fit_casters: false,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Backend {
    #[default]
    Auto,
    Cpu,
}

const fn default_curve_width() -> f32 {
    0.005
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
    /// Normals further apart than this at one position are a hard edge to `Normals::Shape`.
    pub hard_edge_deg: f32,
    /// Fallback world width in metres for faceless edge-curve ribbons without `curve_width`.
    #[serde(default = "default_curve_width")]
    pub curve_width: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Options {
    pub size: [u32; 2],
    #[serde(default)]
    pub backend: Backend,
    pub shading: Shading,
    pub lighting: BTreeMap<String, Lighting>,
}

const DEFAULT_OPTIONS: &str = include_str!("../../../assets/recipe.json");

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Bundle {
    options: Options,
}

impl Options {
    /// Bundled renderer defaults from `assets/recipe.json`.
    pub fn bundled() -> Result<Self, Error> {
        serde_json::from_str::<Bundle>(DEFAULT_OPTIONS)
            .map(|bundle| bundle.options)
            .map_err(|error| Error::Manifest(format!("bundled recipe: {error}")))
    }
}
