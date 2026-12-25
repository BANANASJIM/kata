//! Placing a camera: from an eye toward a point, or round what it should hold.
use glam::dcamera::rh::proj::directx;
use glam::dcamera::rh::view::look_to_mat4;
use glam::{DMat4, DQuat, DVec3};
use serde_json::Value;

use super::{Camera, SINGULAR, bad, positive};
use crate::Error;

/// Room left round what a side frames, as a fraction of its size.
pub const FRAME_MARGIN: f64 = 0.05;

/// Vertical angle of a camera given neither an angle nor a height, in degrees.
pub(super) const FOV: f64 = 30.;
/// Where a perspective camera starts to see unless told, in metres.
pub(super) const NEAR: f64 = 0.01;
/// How far an orthographic camera sees in front and behind unless told, so that it cuts nothing of a character.
pub(super) const REACH: f64 = 100.;

/// What framing keeps in the picture, round a centre.
#[derive(Clone, Copy, Debug)]
pub enum Hold {
    /// Any turn keeps its size.
    Sphere(f64),
    /// An upright cylinder, which keeps its size while yaw turns.
    Upright { radius: f64, half: f64 },
}

/// What a camera shows from top to bottom: a vertical angle in degrees, or metres.
#[derive(Clone, Copy, Debug)]
pub enum Lens {
    Fov(f64),
    Height(f64),
}

impl Lens {
    pub(super) fn camera(self, view: DMat4, aspect: f64) -> Result<Camera, Error> {
        match self {
            Self::Fov(fov) if 0. < fov && fov < 180. => Ok(Camera::perspective(view, fov, aspect)),
            Self::Fov(fov) => bad(format!("fov is {fov}; give degrees between 0 and 180")),
            Self::Height(height) => {
                positive("height", Some(height))?;
                Ok(Camera::orthographic(view, height, aspect))
            }
        }
    }
}

/// The up that keeps the horizon level. Looking straight down or up it stays as it was, or is that of the pole.
pub(super) fn level(forward: DVec3, up: DVec3) -> DVec3 {
    let along = |axis: DVec3| forward.normalize_or_zero().cross(axis).length_squared() < SINGULAR;
    match (along(DVec3::Y), along(up)) {
        (false, _) => DVec3::Y * up.y.signum(),
        (true, false) => up,
        (true, true) => DVec3::Z * forward.y.signum(),
    }
}

/// The side a camera looks from and its up, for yaw from +Z toward +X and pitch above the horizon, in degrees.
#[must_use]
pub fn side([yaw, pitch]: [f64; 2]) -> [DVec3; 2] {
    // Rotate up as well, including at the poles.
    let turn = DQuat::from_rotation_y(yaw.to_radians()) * DQuat::from_rotation_x(-pitch.to_radians());
    [turn * DVec3::Z, turn * DVec3::Y]
}

/// Toward a camera and its up, from `[yaw, pitch]` or a vector.
pub fn aim(given: &[f64]) -> Result<[DVec3; 2], Error> {
    let (toward, up) = direction(given)?;
    Ok([toward, up.unwrap_or_else(|| level(-toward, DVec3::Y))])
}

/// A side as `[yaw, pitch]`, which also gives up, or as a vector toward the camera.
pub(super) fn direction(given: &[f64]) -> Result<(DVec3, Option<DVec3>), Error> {
    match *given {
        [yaw, pitch] if yaw.is_finite() && (-90.0..=90.).contains(&pitch) => {
            let [toward, up] = side([yaw, pitch]);
            Ok((toward, Some(up)))
        }
        [x, y, z] if DVec3::new(x, y, z).try_normalize().is_some() => Ok((DVec3::new(x, y, z).normalize(), None)),
        _ => bad(
            "direction is [yaw, pitch] in degrees with pitch within -90..90, or a nonzero [x, y, z] toward the camera",
        ),
    }
}

impl Camera {
    pub(super) fn perspective(view: DMat4, fov: f64, aspect: f64) -> Self {
        Self {
            view,
            projection: directx::perspective_infinite(fov.to_radians(), aspect, NEAR),
            aspect,
            look_at: None,
        }
    }

    fn orthographic(view: DMat4, height: f64, aspect: f64) -> Self {
        let [across, up] = [height * aspect * 0.5, height * 0.5];
        Self {
            view,
            projection: directx::orthographic(-across, across, -up, up, -REACH, REACH),
            aspect,
            look_at: None,
        }
    }

    /// A camera at `eye` looking at `point`: perspective with a vertical angle in degrees, or orthographic.
    pub fn looking(eye: DVec3, point: DVec3, up: DVec3, lens: Lens, aspect: f64) -> Result<Self, Error> {
        positive("aspect", Some(aspect))?;
        let forward = (point - eye).try_normalize();
        let Some(forward) = forward.filter(|forward| forward.cross(up).length_squared() > SINGULAR) else {
            return bad(
                "position and look_at coincide, or up is zero or points along the direction; change up, like \
                 [0, 1, 0] from the side or [0, 0, -1] from above",
            );
        };
        let view = look_to_mat4(eye, forward, up);
        Ok(Self {
            look_at: Some(point),
            ..lens.camera(view, aspect)?
        })
    }

    /// The camera that holds a shape, seen from a side and up: perspective with a vertical angle in degrees, or
    /// orthographic from at least `back` metres away.
    pub fn around(
        center: DVec3,
        hold: Hold,
        [toward, up]: [DVec3; 2],
        fov: Option<f64>,
        aspect: f64,
        back: f64,
    ) -> Result<Self, Error> {
        let [across, along, deep] = match hold {
            Hold::Sphere(radius) => [radius; 3],
            Hold::Upright { radius, half } => {
                let lean = toward.y.abs();
                let level = DVec3::new(toward.x, 0., toward.z).length();
                [
                    radius,
                    radius.mul_add(lean, half * level),
                    radius.mul_add(level, half * lean),
                ]
            }
        };
        let (lens, distance) = fov.map_or_else(
            || {
                let half_height = along.max(across / aspect).max(1e-3);
                let dist = deep.max(back);
                let distance = if dist > 1e-6 { dist } else { half_height };
                (Lens::Height(2. * half_height), distance)
            },
            |fov| {
                let tangent = (fov.to_radians() * 0.5).tan();
                let distance = match hold {
                    Hold::Sphere(radius) => radius.max(1e-3) / (tangent * aspect.min(1.)).atan().sin(),
                    Hold::Upright { .. } => (along / tangent).max(across / (tangent * aspect)).max(1e-3) + deep,
                };
                (Lens::Fov(fov), distance)
            },
        );
        Self::looking(center + toward * distance, center, up, lens, aspect)
    }

    /// Frame `points` from a side as an upright cylinder with `margin` fraction of room around it.
    pub fn frame_points(points: &[[f32; 3]], side: [DVec3; 2], aspect: f64, margin: f64) -> Result<Self, Error> {
        let mut iter = points.iter().map(|point| DVec3::from(point.map(f64::from)));
        let Some(first) = iter.next() else {
            return bad("there is no geometry to frame");
        };
        let (low, high) = iter.fold((first, first), |(lo, hi), point| (lo.min(point), hi.max(point)));
        let center = (low + high) * 0.5;
        let scale = 1. + margin;
        let radius = points
            .iter()
            .map(|point| (DVec3::from(point.map(f64::from)) - center).with_y(0.).length())
            .fold(0., f64::max)
            * scale;
        let half = (high.y - low.y) * 0.5 * scale;
        let back = points
            .iter()
            .map(|point| (DVec3::from(point.map(f64::from)) - center).dot(side[0]))
            .fold(0., f64::max)
            * scale;
        Self::around(center, Hold::Upright { radius, half }, side, None, aspect, back)
    }

    /// A camera from JSON: `null` frames from the front, an array frames from `[yaw, pitch]` or a vector,
    /// and an object sets camera fields directly, with the shape of the picture where it names none.
    pub fn from_value(given: &Value, points: &[[f32; 3]], size: [u32; 2]) -> Result<Self, Error> {
        if size.contains(&0) {
            return Err(Error::Size(size));
        }
        let aspect = f64::from(size[0]) / f64::from(size[1]);
        match given {
            Value::Null => Self::frame_points(points, [DVec3::Z, DVec3::Y], aspect, FRAME_MARGIN),
            Value::Array(_) => {
                let angles: Vec<f64> =
                    serde_json::from_value(given.clone()).map_err(|error| Error::Camera(format!("camera: {error}")))?;
                Self::frame_points(points, aim(&angles)?, aspect, FRAME_MARGIN)
            }
            Value::Object(fields) => {
                // A height or an angle is that of the picture, whatever its shape, unless the camera has one of its own.
                let shaped = ["aspect", "view", "projection", "matrix"]
                    .iter()
                    .any(|&key| fields.get(key).is_some_and(|value| !value.is_null()));
                let mut fields = fields.clone();
                if !shaped {
                    fields.insert("aspect".to_owned(), aspect.into());
                }
                Self::read(&Value::Object(fields))
            }
            _ => bad("camera: give [yaw, pitch] in degrees, a direction vector, or camera fields"),
        }
    }
}
