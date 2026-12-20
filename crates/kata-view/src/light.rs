use std::collections::BTreeMap;

use glam::Vec3;
use serde::Serialize;

use crate::recipe::{Aim, Frame, Glow, Lighting, LightingChoice, Options, Recipe, Rim};
use crate::{Camera, Error};

/// World axes (right, up, forward) of a frame.
pub type Basis = [[f32; 3]; 3];

/// The bases of the frames a light can follow, filled by the caller from the posed skeleton.
pub type Frames = BTreeMap<Frame, Basis>;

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

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct LitLight {
    pub asked: Frame,
    pub frame: Frame,
    /// World direction toward the light.
    pub direction: [f32; 3],
    pub color: [f32; 3],
    pub intensity: f32,
}

impl Lit {
    /// The lights that follow another frame than they ask for, and why.
    #[must_use]
    pub fn fallbacks(&self) -> Vec<String> {
        self.lights
            .iter()
            .enumerate()
            .filter(|(_, light)| light.frame != light.asked)
            .map(|(index, light)| {
                format!(
                    "lighting.lights[{index}].frame: {}, as the character has no {} joint",
                    serde_json::json!(light.frame),
                    serde_json::json!(light.asked)
                )
            })
            .collect()
    }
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
            let fallback: &[Frame] = match light.frame {
                Frame::Head => &[Frame::Head, Frame::Body],
                Frame::Body => &[Frame::Body],
                Frame::Camera => &[],
            };
            let (frame, [right, up, forward]) = fallback
                .iter()
                .find_map(|frame| Some((*frame, *frames.get(frame)?)))
                .unwrap_or_else(|| (Frame::Camera, facing(camera)));
            let [x, y, z] = match light.direction {
                Aim::Vector(vector) => vector,
                Aim::Angles { yaw, pitch } => {
                    let (yaw, pitch) = (yaw.to_radians(), pitch.to_radians());
                    [yaw.sin() * pitch.cos(), pitch.sin(), yaw.cos() * pitch.cos()]
                }
            };
            let [right, up, forward] = [right, up, forward].map(Vec3::from);
            LitLight {
                asked: light.frame,
                frame,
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

/// Resolve a frame basis with the same fallback order as directional lights.
pub fn frame_basis(frames: &Frames, frame: Frame, camera: &Camera) -> Basis {
    let fallback: &[Frame] = match frame {
        Frame::Head => &[Frame::Head, Frame::Body],
        Frame::Body => &[Frame::Body],
        Frame::Camera => &[],
    };
    fallback
        .iter()
        .find_map(|candidate| frames.get(candidate).copied())
        .unwrap_or_else(|| facing(camera))
}

/// The head frame, else the body's, else the camera's, for programs that orient effects by the head.
pub fn head(frames: &Frames, camera: &Camera) -> Basis {
    frame_basis(frames, Frame::Head, camera)
}

/// The camera's axes as a frame whose forward points at the viewer.
fn facing(camera: &Camera) -> Basis {
    let [right, up, forward] = camera.basis();
    [right, up, -forward].map(|axis| axis.to_array())
}
