use glam::Vec3;
use kata_model::SemanticPath;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Recipe {
    pub direction: [f32; 3],
    pub up: [f32; 3],
    pub projection: Projection,
    pub target: Target,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub window: Option<[[f32; 3]; 2]>,
    pub margin: f32,
    #[serde(default)]
    pub isolate: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Projection {
    Orthographic,
    Perspective { fov: f32, near: f32 },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Target {
    Whole,
    Part(SemanticPath),
    Point { at: [f32; 3], radius: f32 },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Shading {
    pub light: [f32; 3],
    pub ambient: f32,
    pub base: [f32; 3],
    pub background: [f32; 3],
    pub toon: Toon,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Toon {
    pub shade: [f32; 3],
    pub shift: f32,
    pub toony: f32,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Options {
    pub size: [u32; 2],
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub crop: Option<[u32; 4]>,
    pub shading: Shading,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Camera {
    pub eye: [f32; 3],
    pub forward: [f32; 3],
    pub right: [f32; 3],
    pub up: [f32; 3],
    pub lens: Lens,
    pub aspect: f32,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Lens {
    Orthographic { half_height: f32 },
    Perspective { tan_half_fov: f32, near: f32 },
}

impl Camera {
    #[must_use]
    pub fn fit(recipe: &Recipe, bounds: [Vec3; 2], aspect: f32) -> Self {
        let [low, high] = bounds;
        let (low, high) = recipe.window.map_or((low, high), |[from, to]| {
            let span = high - low;
            (low + span * Vec3::from(from), low + span * Vec3::from(to))
        });
        let center = (low + high) * 0.5;
        let forward = -Vec3::from(recipe.direction).normalize();
        let right = forward.cross(Vec3::from(recipe.up)).normalize();
        let up = right.cross(forward);
        let corners = (0..8).map(|corner| {
            let pick = |bit: u32, low: f32, high: f32| if corner >> bit & 1 == 0 { low } else { high };
            let offset = Vec3::new(pick(0, low.x, high.x), pick(1, low.y, high.y), pick(2, low.z, high.z)) - center;
            Vec3::new(offset.dot(right).abs(), offset.dot(up).abs(), offset.dot(forward))
        });
        let scale = 1.0 + recipe.margin;
        let (lens, distance) = match recipe.projection {
            Projection::Orthographic => {
                let half_height = corners.clone().map(|c| c.y.max(c.x / aspect)).fold(0.0, f32::max) * scale;
                let radius = corners.map(Vec3::length).fold(0.0, f32::max);
                (Lens::Orthographic { half_height }, radius)
            }
            Projection::Perspective { fov, near } => {
                let tan_half_fov = (fov.to_radians() * 0.5).tan();
                let distance = corners
                    .map(|c| {
                        (c.y / tan_half_fov)
                            .max(c.x / (tan_half_fov * aspect))
                            .mul_add(scale, -c.z)
                    })
                    .fold(near, f32::max);
                (Lens::Perspective { tan_half_fov, near }, distance)
            }
        };
        Self {
            eye: (center - forward * distance).to_array(),
            forward: forward.to_array(),
            right: right.to_array(),
            up: up.to_array(),
            lens,
            aspect,
        }
    }

    #[must_use]
    pub fn project(&self, point: Vec3) -> [f32; 3] {
        let offset = point - Vec3::from(self.eye);
        let (x, y, depth) = (
            offset.dot(self.right.into()),
            offset.dot(self.up.into()),
            offset.dot(self.forward.into()),
        );
        match self.lens {
            Lens::Orthographic { half_height } => [x / (half_height * self.aspect), y / half_height, depth],
            Lens::Perspective { tan_half_fov, .. } => [
                x / (depth * tan_half_fov * self.aspect),
                y / (depth * tan_half_fov),
                depth,
            ],
        }
    }
}
