//! Looking at a head from rings of sides, or from a list of them.
use glam::DVec3;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::sequence::Frame;
use super::{Cell, require};
use crate::core::view::points;
use crate::measure::{anatomy_standard, extract};
use crate::{Error, Subject};

#[derive(Debug, Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Orbit {
    pub steps: u32,
    pub pitches: Vec<f64>,
    pub views: Option<Vec<[f64; 2]>>,
}

impl Default for Orbit {
    fn default() -> Self {
        Self {
            steps: 72,
            pitches: vec![0., 30., 60., 90., -30., -60., -90.],
            views: None,
        }
    }
}

impl Orbit {
    pub(super) fn frames(&self) -> Result<(Vec<Frame>, Value), Error> {
        let frames = self
            .sides()?
            .into_iter()
            .map(|[yaw, pitch]| {
                let seconds = (self.views.is_none() && pitch.abs() >= 90.).then_some(0.5);
                let [direction, up] = kata_view::side([yaw, pitch]).map(|axis| axis.to_array());
                Frame {
                    side: Some([yaw, pitch]),
                    seconds,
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
        Ok((frames, json!({"head": self})))
    }

    pub(crate) fn sides(&self) -> Result<Vec<[f64; 2]>, Error> {
        let mut frames = Vec::new();
        let mut add = |yaw: f64, pitch: f64| {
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
                        add(360. * f64::from(i) / f64::from(self.steps), pitch)?;
                    }
                }
            }
        }
        Ok(frames)
    }
}

/// The head of a character by its anatomy, in eye-to-chin units from the anatomy's origin.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Head {
    center: [f64; 3],
    radius: f64,
}

impl Head {
    pub fn subject(&self, cell: &Cell) -> Result<Subject, Error> {
        let around = points(&kata_kernel::evaluate(cell.tree), |_| true);
        let report = extract(
            cell.tree,
            "head",
            None,
            &kata_anatomy::Hints::default(),
            &anatomy_standard(None)?,
        );
        let Some(scale) = report.as_ref().ok().and_then(|report| report.scale.known()) else {
            return Err(Error::Input(format!(
                "cannot find the head of {}: check anatomy on head.face, or give a camera with look_at, like \
                 kata.frame(character, bone=\"head\")",
                cell.label
            )));
        };
        let center = DVec3::from(scale.origin) + DVec3::from(self.center) * scale.e;
        Ok(Subject::sphere(center, self.radius * scale.e, around))
    }
}
