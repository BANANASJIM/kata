use std::collections::BTreeMap;

use glam::camera::rh::proj::directx::{orthographic, perspective};
use glam::camera::rh::view::look_to_mat4;
use glam::{Mat4, Vec3, Vec4};
use kata_model::{OutlineUnit, SemanticPath};
use serde::{Deserialize, Serialize};

use crate::{Error, Overlay};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Recipe {
    pub direction: [f32; 3],
    pub up: [f32; 3],
    pub projection: Projection,
    pub near: f32,
    pub target: Target,
    pub margin: f32,
    /// Look here instead of at the target's centre. The target still sets the scale.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at: Option<[f32; 3]>,
    /// Enlarges the picture about its centre. The camera stays where it is.
    #[serde(default = "unit", skip_serializing_if = "is_unit")]
    pub zoom: f32,
    /// An orthographic camera backs off until it cuts nothing drawn. Otherwise it stands on the target's bounding sphere.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub clear: bool,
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
    /// Frame a target, dropping a point looked at before.
    pub fn frame(&mut self, target: Target) {
        self.target = target;
        self.at = None;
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
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crop: Option<[u32; 4]>,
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

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Camera {
    pub eye: [f32; 3],
    pub forward: [f32; 3],
    pub right: [f32; 3],
    pub up: [f32; 3],
    pub lens: Lens,
    pub near: f32,
    pub far: f32,
    pub frame: [u32; 2],
    pub window: [u32; 4],
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Lens {
    Orthographic { half_height: f32 },
    Perspective { tan_half_fov: f32 },
}

impl Camera {
    pub fn fit(recipe: &Recipe, shape: Shape, frame: [u32; 2], window: [u32; 4]) -> Result<Self, Error> {
        let [forward, right, up] = recipe.axes()?;
        #[allow(clippy::cast_precision_loss)]
        let aspect = frame[0] as f32 / frame[1] as f32;
        let scale = 1.0 + recipe.margin;
        let (center, radius, fit) = match shape {
            Shape::Sphere { center, radius } => (center, radius, (radius, radius, 0.0)),
            Shape::Box([low, high]) => {
                let center = (low + high) * 0.5;
                let half = (high - low) * 0.5;
                let extent = |axis: Vec3| half.abs().dot(axis.abs());
                (center, half.length(), (extent(right), extent(up), extent(forward)))
            }
        };
        let (x, y, z) = fit;
        let (lens, distance) = match recipe.projection {
            Projection::Orthographic => (
                Lens::Orthographic {
                    half_height: y.max(x / aspect) * scale / recipe.zoom,
                },
                0.0,
            ),
            Projection::Perspective { fov } => {
                let tan_half_fov = (fov.to_radians() * 0.5).tan();
                let tight = tan_half_fov.min(tan_half_fov * aspect);
                let distance = match shape {
                    Shape::Sphere { .. } => radius * scale / tight.atan().sin(),
                    Shape::Box(_) => (y / tan_half_fov).max(x / (tan_half_fov * aspect)).mul_add(scale, z),
                };
                let tan_half_fov = tan_half_fov / recipe.zoom;
                (Lens::Perspective { tan_half_fov }, distance)
            }
        };
        let distance = distance.max(radius + recipe.near);
        let center = recipe.at.map_or(center, Vec3::from);
        Ok(Self {
            eye: (center - forward * distance).to_array(),
            forward: forward.to_array(),
            right: right.to_array(),
            up: up.to_array(),
            lens,
            near: recipe.near,
            far: distance + radius,
            frame,
            window,
        })
    }

    /// Step back from drawn geometry whose nearest point is `nearest` ahead. The room left lets an edit of it stay in front.
    pub fn back_off(&mut self, nearest: f32) {
        if let Lens::Orthographic { half_height } = self.lens
            && nearest < self.near
        {
            let step = self.near + half_height - nearest;
            self.eye = (Vec3::from(self.eye) - Vec3::from(self.forward) * step).to_array();
        }
    }

    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn matrix(&self) -> Mat4 {
        let [width, height] = self.frame.map(|side| side as f32);
        let [x, y, crop_width, crop_height] = self.window.map(|side| side as f32);
        let aspect = width / height;
        let projection = match self.lens {
            Lens::Orthographic { half_height } => {
                let half_width = half_height * aspect;
                orthographic(-half_width, half_width, -half_height, half_height, self.near, self.far)
            }
            Lens::Perspective { tan_half_fov } => perspective(2.0 * tan_half_fov.atan(), aspect, self.near, self.far),
        };
        let view = look_to_mat4(self.eye.into(), self.forward.into(), self.up.into());
        let (scale_x, scale_y) = (width / crop_width, height / crop_height);
        let center_x = 2.0f32.mul_add(x, crop_width) / width - 1.0;
        let center_y = 1.0 - 2.0f32.mul_add(y, crop_height) / height;
        let crop = Mat4::from_cols(
            Vec4::new(scale_x, 0.0, 0.0, 0.0),
            Vec4::new(0.0, scale_y, 0.0, 0.0),
            Vec4::Z,
            Vec4::new(-scale_x * center_x, -scale_y * center_y, 0.0, 1.0),
        );
        crop * projection * view
    }

    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn pixel(&self, depth: f32) -> f32 {
        let height = self.frame[1] as f32;
        match self.lens {
            Lens::Orthographic { half_height } => 2.0 * half_height / height,
            Lens::Perspective { tan_half_fov } => 2.0 * depth * tan_half_fov / height,
        }
    }

    #[must_use]
    pub fn project(&self, points: &[[f32; 3]]) -> Vec<[f32; 3]> {
        let matrix = self.matrix();
        let eye = Vec3::from(self.eye);
        let forward = Vec3::from(self.forward);
        #[allow(clippy::cast_precision_loss)]
        let (width, height) = (self.window[2] as f32, self.window[3] as f32);
        points
            .iter()
            .map(|&point| {
                let point = Vec3::from(point);
                let clip = matrix * point.extend(1.0);
                let ndc = clip.truncate() / clip.w;
                [
                    ndc.x.mul_add(0.5, 0.5) * width,
                    ndc.y.mul_add(-0.5, 0.5) * height,
                    (point - eye).dot(forward),
                ]
            })
            .collect()
    }
}

impl Camera {
    /// The world point at `pixel` (window coordinates, pixel centres at .5) that lies `depth` along the forward axis.
    #[must_use]
    pub fn unproject(&self, pixel: [f32; 2], depth: f32) -> [f32; 3] {
        let inverse = self.matrix().inverse();
        #[allow(clippy::cast_precision_loss)]
        let [width, height] = [self.window[2] as f32, self.window[3] as f32];
        let ndc = [
            (pixel[0] / width).mul_add(2.0, -1.0),
            (pixel[1] / height).mul_add(-2.0, 1.0),
        ];
        let at = |z: f32| {
            let point = inverse * Vec4::new(ndc[0], ndc[1], z, 1.0);
            point.truncate() / point.w
        };
        let (near, far) = (at(0.0), at(1.0));
        let (eye, forward) = (Vec3::from(self.eye), Vec3::from(self.forward));
        let (low, high) = ((near - eye).dot(forward), (far - eye).dot(forward));
        (near + (far - near) * ((depth - low) / (high - low))).to_array()
    }
}
