use super::{Shell, Tet};
use glam::DVec3;
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub iterations: usize,
    pub history: usize,
    pub tolerance_n: f64,
    pub barrier: f64,
    pub armijo: f64,
    pub shape_stop: Option<ShapeStop>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShapeStop {
    pub steps: usize,
    pub tolerance_m: f64,
}

#[derive(Serialize)]
pub struct Progress {
    pub iterations: usize,
    pub converged: bool,
    pub shape_stable: bool,
    pub window_m: Option<f64>,
    pub residual_n: f64,
    pub increment_m: f64,
    pub energy_j: f64,
    pub decrease_j: f64,
}

pub(super) struct Problem<'a> {
    pub settings: &'a Settings,
    pub rest: &'a [DVec3],
    pub fixed: &'a [bool],
    pub mass: &'a [f64],
    pub gravity: DVec3,
    pub scale: &'a [f64],
    pub cells: &'a [Tet],
    pub interfaces: &'a [super::slide::Interface],
    pub wedges: &'a [super::contact::Wedge],
    pub shell: &'a Shell<'a>,
}

pub fn validate(settings: &Settings) -> Result<(), String> {
    if settings
        .shape_stop
        .as_ref()
        .is_some_and(|s| s.steps == 0 || s.tolerance_m <= 0.)
    {
        return Err("shape_stop needs positive steps and tolerance_m".into());
    }
    if settings.tolerance_n <= 0.
        || settings.history == 0
        || !(0.0..1.).contains(&settings.armijo)
        || !(0.0..=1.).contains(&settings.barrier)
    {
        return Err("use positive force tolerance and history, Armijo in [0,1) and barrier in [0,1]".into());
    }
    Ok(())
}
