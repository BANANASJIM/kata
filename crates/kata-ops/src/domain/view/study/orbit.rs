//! Rings of sides around what a review looks at, or a list of them.
use serde::{Deserialize, Serialize};

use crate::Error;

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
    /// `[yaw, pitch]` of each side: the given views, or each ring with one side at each pole.
    pub fn sides(&self) -> Result<Vec<[f64; 2]>, Error> {
        let mut sides = Vec::new();
        let mut add = |yaw: f64, pitch: f64| {
            if !(yaw.is_finite() && (-90.0..=90.0).contains(&pitch)) {
                return Err(Error::Input(
                    "use finite yaw and pitch between -90 and 90 degrees".into(),
                ));
            }
            sides.push([yaw, pitch]);
            Ok(())
        };
        if let Some(views) = &self.views {
            for &[yaw, pitch] in views {
                add(yaw, pitch)?;
            }
        } else {
            if self.steps == 0 {
                return Err(Error::Input("give at least one yaw step".into()));
            }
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
        Ok(sides)
    }
}
