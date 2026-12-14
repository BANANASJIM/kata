//! A camera registered on the face, with latitude rings and reproducible individual views.
use glam::{Quat, Vec3};
use kata_view::{Recipe, Target};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::sequence::Frame;
use super::{Cell, require};
use crate::Error;
use crate::measure::{anatomy_standard, extract};

#[derive(Debug, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Orbit {
    pub steps: u32,
    pub pitches: Vec<f32>,
    pub views: Option<Vec<[f32; 2]>>,
    pub center: [f32; 3],
    pub radius: f32,
    pub padding: f32,
}

impl Default for Orbit {
    fn default() -> Self {
        Self {
            steps: 72,
            pitches: vec![0., 30., 60., 90., -30., -60., -90.],
            views: None,
            center: [0., 1.45, -0.85],
            radius: 2.1,
            padding: 0.,
        }
    }
}

impl Orbit {
    pub(super) fn frames(&self) -> Result<(Vec<Frame>, bool, Value), Error> {
        require(
            self.radius.is_finite() && self.radius > 0. && Vec3::from(self.center).is_finite(),
            "give a finite head center and positive finite radius",
        )?;
        require(
            self.padding.is_finite() && self.padding >= 0.,
            "give nonnegative finite head padding",
        )?;
        let frames = self
            .angles()?
            .into_iter()
            .map(|[yaw, pitch]| {
                let seconds = (self.views.is_none() && pitch.abs() >= 90.).then_some(0.5);
                let (direction, up) = axes(yaw, pitch);
                Frame {
                    direction: Some(direction),
                    up: Some(up),
                    seconds,
                    padding: self.padding,
                    label: format!("Y{yaw:.1} P{pitch:.1}"),
                    values: serde_json::Map::from_iter([
                        ("yaw".into(), json!(yaw)),
                        ("pitch".into(), json!(pitch)),
                        ("direction".into(), json!(direction)),
                        ("up".into(), json!(up)),
                    ]),
                    ..Frame::default()
                }
            })
            .collect();
        Ok((frames, false, json!({"head": self})))
    }

    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn angles(&self) -> Result<Vec<[f32; 2]>, Error> {
        let mut frames = Vec::new();
        let mut add = |yaw: f32, pitch: f32| {
            require(
                yaw.is_finite() && (-90.0..=90.0).contains(&pitch),
                "use finite yaw and pitch between -90 and 90 degrees",
            )?;
            frames.push([yaw, pitch]);
            Ok::<_, Error>(())
        };
        if let Some(views) = &self.views {
            for &[yaw, pitch] in views {
                add(yaw, pitch)?;
            }
        } else {
            require(self.steps > 0, "give at least one yaw step")?;
            for &pitch in &self.pitches {
                if pitch.abs() >= 90. {
                    add(0., pitch)?;
                } else {
                    for i in 0..self.steps {
                        add(360. * i as f32 / self.steps as f32, pitch)?;
                    }
                }
            }
        }
        Ok(frames)
    }

    #[allow(clippy::cast_possible_truncation)]
    pub(super) fn register(&self, cells: &[Cell], recipes: &mut [Recipe]) -> Result<(), Error> {
        let standard = anatomy_standard(None)?;
        for (cell, recipe) in cells.iter().zip(recipes) {
            require(
                self.padding == 0. || recipe.projection == kata_view::Projection::Orthographic,
                "head padding needs an orthographic recipe",
            )?;
            if let Target::Point { at, radius } = recipe.target {
                require(
                    Vec3::from(at).is_finite() && radius.is_finite() && radius > 0.,
                    "give a finite target.point.at and positive radius",
                )?;
                continue;
            }
            let report = extract(cell.tree, "head", None, &kata_anatomy::Hints::default(), &standard);
            let Some(scale) = report.as_ref().ok().and_then(|r| r.scale.known()) else {
                return Err(Error::Input(format!(
                    "cannot register head for {}: check anatomy on head.face or give a recipe with target.point (at and radius)",
                    cell.label
                )));
            };
            let at = Vec3::from(scale.origin.map(|x| x as f32)) + Vec3::from(self.center) * scale.e as f32;
            recipe.target = Target::Point {
                at: at.to_array(),
                radius: self.radius * scale.e as f32,
            };
        }
        Ok(())
    }
}

pub fn axes(yaw: f32, pitch: f32) -> ([f32; 3], [f32; 3]) {
    // Rotate up as well, including at the poles.
    let rotation = Quat::from_rotation_y(yaw.to_radians()) * Quat::from_rotation_x(-pitch.to_radians());
    ((rotation * Vec3::Z).to_array(), (rotation * Vec3::Y).to_array())
}
