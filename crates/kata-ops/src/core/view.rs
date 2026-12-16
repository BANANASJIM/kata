//! Where a picture is taken from: a camera, or a side to frame a subject from.
use std::collections::BTreeMap;
use std::sync::Arc;

use glam::DVec3;
use kata_model::{Column, Mapping, PartTree, SemanticPath};
use kata_view::{Camera, Hold};
use serde_json::Value;

use crate::core::render::bone_points;
use crate::{Error, input, typed};

/// Room left round what a side frames, as a fraction of its size.
pub const MARGIN: f64 = 0.05;

type Positions = BTreeMap<SemanticPath, Column<[f32; 3]>>;

/// A camera argument: a camera, or the side to look from, toward it and its up.
#[derive(Clone, Copy, Debug)]
#[allow(clippy::large_enum_variant)]
pub enum View {
    Camera(Camera),
    Side([DVec3; 2]),
}

impl Default for View {
    fn default() -> Self {
        Self::Side([DVec3::Z, DVec3::Y])
    }
}

impl From<Camera> for View {
    fn from(camera: Camera) -> Self {
        Self::Camera(camera)
    }
}

impl View {
    pub fn read(given: &Value) -> Result<Self, Error> {
        Ok(match given {
            Value::Array(_) => Self::Side(kata_view::aim(&typed::<Vec<f64>>("camera", given)?)?),
            Value::Object(_) => Self::Camera(Camera::read(given)?),
            _ => {
                return Err(input(
                    "camera: give a camera, a render or [yaw, pitch] in degrees; kata.frame(character, [30, -10], \
                     part=\"head.face\") and kata.camera(position=..., look_at=...) make one",
                ));
            }
        })
    }

    #[must_use]
    pub fn side([yaw, pitch]: [f64; 2]) -> Self {
        Self::Side(kata_view::side([yaw, pitch]))
    }

    /// This camera, or the one that frames the subject from this side in a picture of this size.
    pub fn round(&self, subject: &Subject, size: [u32; 2]) -> Result<Camera, Error> {
        if size.contains(&0) {
            return Err(kata_view::Error::Size(size).into());
        }
        let [width, height] = size.map(f64::from);
        match *self {
            Self::Camera(camera) => Ok(camera),
            Self::Side(from) => subject.frame(from, None, MARGIN, width / height),
        }
    }
}

/// The cameras to draw from. The subject is only looked for when a side has to frame it.
pub fn cameras(
    views: &[View],
    subject: impl FnOnce() -> Result<Subject, Error>,
    size: [u32; 2],
) -> Result<Vec<Camera>, Error> {
    let framed = views.iter().any(|view| matches!(view, View::Side(_)));
    let subject = framed.then(subject).transpose()?;
    let camera = |view: &View| match (view, &subject) {
        (View::Camera(camera), _) => Ok(*camera),
        (view, Some(subject)) => view.round(subject, size),
        (View::Side(_), None) => unreachable!("a side has its subject"),
    };
    views.iter().map(camera).collect()
}

/// What a camera is placed round.
#[derive(Clone)]
pub struct Subject {
    center: DVec3,
    hold: Hold,
    /// Everything an orthographic camera stands in front of.
    around: Arc<[DVec3]>,
}

pub fn points(positions: &Positions, take: impl Fn(&SemanticPath) -> bool) -> Vec<DVec3> {
    let rows = positions.iter().filter(|(path, _)| take(path));
    let points = rows.flat_map(|(_, rows)| rows.iter());
    points.map(|point| DVec3::from(point.map(f64::from))).collect()
}

impl Subject {
    fn bounds(held: &[DVec3]) -> Result<[DVec3; 2], Error> {
        let reduce = |pick: fn(DVec3, DVec3) -> DVec3| held.iter().copied().reduce(pick);
        match (reduce(DVec3::min), reduce(DVec3::max)) {
            (Some(low), Some(high)) => Ok([low, high]),
            _ => Err(input("there is no geometry to frame")),
        }
    }

    /// A whole character, or several at once, held so that yaw keeps its size.
    pub fn whole(around: Vec<DVec3>) -> Result<Self, Error> {
        let [low, high] = Self::bounds(&around)?;
        let center = (low + high) * 0.5;
        let wide = around.iter().map(|&point| (point - center).with_y(0.).length());
        Ok(Self {
            center,
            hold: Hold::Upright {
                radius: wide.fold(0., f64::max),
                half: (high.y - low.y) * 0.5,
            },
            around: around.into(),
        })
    }

    #[must_use]
    pub const fn center(&self) -> DVec3 {
        self.center
    }

    /// Some of a character, held so that any turn keeps its size.
    pub fn part(held: &[DVec3], around: Vec<DVec3>) -> Result<Self, Error> {
        let [low, high] = Self::bounds(held)?;
        let center = (low + high) * 0.5;
        let reach = held.iter().map(|point| point.distance(center));
        Ok(Self::sphere(center, reach.fold(0., f64::max), around))
    }

    #[must_use]
    pub fn sphere(center: DVec3, radius: f64, around: Vec<DVec3>) -> Self {
        Self {
            center,
            hold: Hold::Sphere(radius),
            around: around.into(),
        }
    }

    /// The vertices that mostly follow a bone, of one character.
    pub fn bone(tree: &PartTree, positions: &Positions, bone: &str) -> Result<Self, Error> {
        Self::part(&follows(tree, positions, bone, None)?, points(positions, |_| true))
    }

    pub fn frame(&self, side: [DVec3; 2], fov: Option<f64>, margin: f64, aspect: f64) -> Result<Camera, Error> {
        let scale = 1. + margin;
        let hold = match self.hold {
            Hold::Sphere(radius) => Hold::Sphere(radius * scale),
            Hold::Upright { radius, half } => Hold::Upright {
                radius: radius * scale,
                half: half * scale,
            },
        };
        let ahead = self.around.iter().map(|&point| (point - self.center).dot(side[0]));
        let back = ahead.fold(0., f64::max) * scale;
        Ok(Camera::around(self.center, hold, side, fov, aspect, back)?)
    }
}

/// The points of the parts a path or pattern names.
pub fn named(tree: &PartTree, positions: &Positions, pattern: &str) -> Result<Vec<DVec3>, Error> {
    let held = points(positions, |path| kata_view::selects(pattern, path));
    if held.is_empty() {
        let known: Vec<&str> = tree.parts.keys().map(SemanticPath::as_str).collect();
        let message = format!("no part {pattern}; parts: {}", known.join(", "));
        return Err(Error::unknown("unknown_part", pattern, known, message));
    }
    Ok(held)
}

/// The points that mostly follow a bone.
pub fn follows(
    tree: &PartTree,
    positions: &Positions,
    bone: &str,
    mapping: Option<&Mapping>,
) -> Result<Vec<DVec3>, Error> {
    let held = bone_points(tree, positions, bone, Some(mapping.unwrap_or(&tree.mapping)))?;
    Ok(held.iter().map(|point| DVec3::from(point.map(f64::from))).collect())
}
