use std::collections::BTreeMap;

use glam::Vec3;
use serde::Serialize;

use crate::recipe::{Aim, Glow, Lighting, LightingChoice, Options, Recipe, Rim, Shadows};
use crate::{Camera, Error};

/// World axes (right, up, forward) of a frame.
pub type Basis = [[f32; 3]; 3];

/// The posed frames by name, given by the caller. Lights, shadow layers and materials refer to them.
pub type Frames = BTreeMap<String, Basis>;

/// The frame every picture has: the camera's axes, with forward toward the viewer.
pub const CAMERA: &str = "camera";

pub const LIGHTS: usize = 4;

/// How far a given frame's axes may be from unit length and from square to each other.
const BASIS_TOLERANCE: f32 = 1e-3;
/// The least `dot(cross(right, up), forward)` of a right-handed frame.
const RIGHT_HANDED: f32 = 0.99;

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

/// Check that every given frame has a usable name and right-handed orthonormal axes.
pub fn validate_frames(frames: &Frames) -> Result<(), Error> {
    for (name, basis) in frames {
        require_name("frames", name)?;
        if name == CAMERA {
            return Err(Error::Frame(format!(
                "frames: {CAMERA:?} is always the camera's own frame; give this one another name"
            )));
        }
        if let Some(fault) = basis_fault(*basis) {
            return Err(Error::Frame(format!(
                "frames[{name:?}] {fault}; give [right, up, forward] as right-handed orthonormal world axes, got \
                 {basis:?}"
            )));
        }
    }
    Ok(())
}

fn basis_fault(basis: Basis) -> Option<&'static str> {
    let axes @ [right, up, forward] = basis.map(Vec3::from);
    if !axes.iter().all(|axis| axis.is_finite()) {
        Some("has an axis that is not finite")
    } else if axes.iter().any(|axis| (axis.length() - 1.0).abs() > BASIS_TOLERANCE) {
        Some("has an axis that is not of unit length")
    } else if [right.dot(up), up.dot(forward), forward.dot(right)]
        .iter()
        .any(|dot| dot.abs() > BASIS_TOLERANCE)
    {
        Some("has axes that are not perpendicular")
    } else if right.cross(up).dot(forward) <= RIGHT_HANDED {
        Some("is left-handed")
    } else {
        None
    }
}

/// Check that every shadow layer that follows a frame names one.
pub fn validate_layers(shadows: &Shadows) -> Result<(), Error> {
    for (index, layer) in shadows.layers.iter().enumerate() {
        if let Some(name) = &layer.frame {
            require_name(&format!("shadows.layers[{index}].frame"), name)?;
        }
    }
    Ok(())
}

pub fn is_name(name: &str) -> bool {
    !name.trim().is_empty()
}

fn require_name(path: &str, name: &str) -> Result<(), Error> {
    if is_name(name) {
        Ok(())
    } else {
        Err(Error::Frame(format!("{path}: a frame needs a name, got {name:?}")))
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
        .enumerate()
        .map(|(index, light)| {
            require_name(&format!("lighting.lights[{index}].frame"), &light.frame)?;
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
            let direction = (right * x + up * y + forward * z).try_normalize().ok_or_else(|| {
                Error::Light(format!(
                    "lighting.lights[{index}].direction must be finite and nonzero, got {:?}",
                    light.direction
                ))
            })?;
            Ok(LitLight {
                asked: light.frame.clone(),
                frame: frame.to_owned(),
                direction: direction.to_array(),
                color: light.color,
                intensity: light.intensity,
            })
        })
        .collect::<Result<_, Error>>()?;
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
    if name == CAMERA {
        return facing(camera);
    }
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
