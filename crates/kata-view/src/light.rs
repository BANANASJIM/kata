use std::collections::BTreeMap;

use glam::Vec3;
use serde::Serialize;

use crate::recipe::{Aim, Glow, Lighting, LightingChoice, Options, Recipe, Rim};
use crate::{Camera, Error};

/// World axes (right, up, forward) of a frame.
pub type Basis = [[f32; 3]; 3];

/// The posed frames by name, given by the caller. Lights, shadow layers and materials refer to them.
pub type Frames = BTreeMap<String, Basis>;

/// The frame every picture has: the camera's axes, with forward toward the viewer.
pub const CAMERA: &str = "camera";

pub const LIGHTS: usize = 4;

/// The lighting as drawn: where it came from and each light in world space.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Lit {
    pub cool: f32,
    pub name: Option<String>,
    pub lights: Vec<LitLight>,
    pub ambient: Glow,
    pub rim: Option<Rim>,
    pub time: f32,
    pub seed: u32,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct LitLight {
    pub asked: String,
    pub frame: String,
    /// World direction toward the light.
    pub direction: [f32; 3],
    pub color: [f32; 3],
    pub intensity: f32,
}

pub fn resolve(recipe: &Recipe, options: &Options, frames: &Frames, camera: &Camera) -> Result<Lit, Error> {
    let (name, lighting) = match &recipe.lighting {
        Some(LightingChoice::Given(lighting)) => (None, &**lighting),
        Some(LightingChoice::Named(name)) => (Some(name), named(options, name)?),
        None => (
            Some(&options.shading.lighting),
            named(options, &options.shading.lighting)?,
        ),
    };
    if lighting.lights.len() > LIGHTS {
        return Err(Error::Lights {
            count: lighting.lights.len(),
            max: LIGHTS,
        });
    }
    let lights = lighting
        .lights
        .iter()
        .map(|light| {
            let [x, y, z] = match light.direction {
                Aim::Vector(vector) => vector,
                Aim::Angles { yaw, pitch } => {
                    let (yaw, pitch) = (yaw.to_radians(), pitch.to_radians());
                    [yaw.sin() * pitch.cos(), pitch.sin(), yaw.cos() * pitch.cos()]
                }
            };
            let [right, up, forward] = frame_basis(frames, &light.frame, camera).map(Vec3::from);
            let frame = if frames.contains_key(&light.frame) {
                &light.frame
            } else {
                CAMERA
            };
            LitLight {
                asked: light.frame.clone(),
                frame: frame.to_owned(),
                direction: (right * x + up * y + forward * z).normalize().to_array(),
                color: light.color,
                intensity: light.intensity,
            }
        })
        .collect();
    Ok(Lit {
        cool: lighting.cool,
        name: name.cloned(),
        lights,
        ambient: lighting.ambient,
        rim: lighting.rim,
        time: lighting.time,
        seed: lighting.seed,
    })
}

fn named<'a>(options: &'a Options, name: &str) -> Result<&'a Lighting, Error> {
    options.lighting.get(name).ok_or_else(|| Error::Lighting {
        name: name.to_owned(),
        known: options.lighting.keys().cloned().collect::<Vec<_>>().join(", "),
    })
}

/// The basis of a named frame, or the camera's axes where the caller gave none by that name.
pub fn frame_basis(frames: &Frames, name: &str, camera: &Camera) -> Basis {
    frames.get(name).copied().unwrap_or_else(|| facing(camera))
}

/// A note that what is at `path` follows the camera because `frames` lacks the name it asks for.
pub fn fallback(frames: &Frames, path: &str, name: &str) -> Option<String> {
    (name != CAMERA && !frames.contains_key(name)).then(|| format!("{path}: {CAMERA:?}, as frames has no {name:?}"))
}

/// The camera's axes as a frame whose forward points at the viewer.
fn facing(camera: &Camera) -> Basis {
    let [right, up, forward] = camera.basis();
    [right, up, -forward].map(|axis| axis.to_array())
}
