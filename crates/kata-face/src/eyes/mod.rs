#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::suboptimal_flops
)]
//! Layered eyes: iris, pupil, highlights, sclera, lids and lashes, each a part that follows the face.
pub mod assemble;
mod ball;
pub mod binding;
mod brow;
mod clearance;
mod contour;
pub mod data;
pub mod frame;
pub mod gaze;
mod ink;
mod layers;
pub mod local;
mod math;
pub mod motion;
pub mod opening;
mod patch;
pub mod rim;
mod support;
pub mod surfaces;
use crate::{Error, input};
use kata_model::PartTree;
use serde_json::{Value, json};
use std::collections::BTreeSet;
pub const POSES: [&str; 8] = [
    "eye.wide",
    "eye.squint",
    "eye.angry",
    "eye.sad",
    "eye.wink.L",
    "eye.wink.R",
    "eye.smile.L",
    "eye.smile.R",
];

fn joint(tree: &PartTree, name: &str) -> Result<u16, Error> {
    let target = tree.mapping.bones.get(name).map_or(name, String::as_str);
    tree.skeleton
        .as_ref()
        .and_then(|skeleton| skeleton.names.iter().position(|n| n == target))
        .and_then(|at| u16::try_from(at).ok())
        .ok_or_else(|| input(format!("expected a mapped {name} joint")))
}

#[derive(Debug, Default)]
pub struct FitReport {
    readings: Readings,
    warnings: Vec<String>,
}

fn clearance_mm(mm: f64) -> String {
    if mm < 0.001 {
        "less than 0.001".to_owned()
    } else {
        format!("{mm:.3}")
    }
}

impl FitReport {
    pub fn setback(&mut self, eye: &frame::Eye<'_>) {
        let side = eye.o.side;
        let mm = eye.clearance.setback * eye.o.width * f64::from(kata_model::MM_PER_M);
        if mm > 0. {
            self.readings.effect(&format!("eye.{side} skin setback"), 0, mm, "mm");
            let distance = clearance_mm(mm);
            let reason = if eye.clearance.for_iris {
                "flattened iris clearance"
            } else {
                "skin clearance"
            };
            self.warnings.push(format!(
                "eye.{side} white and optics moved back {distance} mm for {reason}. Check the depth in profile."
            ));
        }
    }

    pub fn deviation(&mut self, eye: &frame::Eye<'_>) {
        if eye.support.ahead().is_some() {
            let mm = eye.support.deviation * eye.o.width * f64::from(kata_model::MM_PER_M);
            self.readings
                .effect(&format!("eye.{} support surface deviation", eye.o.side), 0, mm, "mm");
        }
    }

    pub fn iris(&mut self, eye: &frame::Eye<'_>) {
        let samples = eye.t.probe.iris[0];
        let rings = eye.t.mesh.iris[1];
        let Some((gap, rim)) = eye.support.iris_gap(eye.d, samples) else {
            return;
        };
        if gap < 0. {
            let side = eye.o.side;
            let mm = -gap * eye.o.width * f64::from(kata_model::MM_PER_M);
            self.readings
                .check(&format!("eye.{side} iris centre behind white"), 0, mm, "mm");
            let distance = clearance_mm(mm);
            self.warnings.push(format!(
                "eye.{side} iris centre is {distance} mm behind the white. The pupil may be hidden. Reduce iris_recess or concavity, or increase sclera_depth."
            ));
        } else if rim < 0. {
            let mm = -rim * eye.o.width * f64::from(kata_model::MM_PER_M);
            self.warnings.push(format!(
                "eye.{} iris edge reaches {} mm behind the white. Check iris_slope, iris_side_wrap and sclera_depth.",
                eye.o.side,
                clearance_mm(mm)
            ));
        } else if let Some(overlap) = eye.turn_gap() {
            let mm = overlap * eye.o.width * f64::from(kata_model::MM_PER_M);
            self.warnings.push(format!(
                "eye.{} iris reaches {} mm behind the fitted white on a {} degree turn. Check anatomy.pivot and sclera_depth.",
                eye.o.side, clearance_mm(mm), eye.t.motion.pitch
            ));
        }
        if eye
            .d
            .anatomy
            .as_ref()
            .and_then(|a| a.iris_side_wrap)
            .is_some_and(|widths| widths.iter().any(|&w| w > 0. && w * rings as f64 <= 1.))
        {
            self.warnings.push(format!(
                "eye.{} iris_side_wrap bends a single ring. Widen the band to soften the fold.",
                eye.o.side
            ));
        }
    }

    pub fn socket(&mut self, eye: &frame::Eye<'_>) {
        let side = eye.o.side;
        let mm = eye.clearance.shortfall * eye.o.width * f64::from(kata_model::MM_PER_M);
        if mm > 0. {
            self.readings
                .check(&format!("eye.{side} skin clearance shortfall"), 0, mm, "mm");
            let distance = clearance_mm(mm);
            self.warnings.push(format!(
                "eye.{side} local white lacks {distance} mm of skin clearance. Set sclera_depth, sclera_flare or lid_depth with eye_rig to refit the support."
            ));
        }
    }

    pub fn annotate(self, notes: &mut Value) {
        if !self.readings.is_empty() || !self.warnings.is_empty() {
            notes["readings"] = json!(self.readings);
            notes["warnings"] = json!(self.warnings);
        }
    }
}

/// Only a generated construction has optics and a socket to build.
pub fn generated(shared: &data::Design, groups: &BTreeSet<String>) -> Result<(), Error> {
    if shared.support.is_some()
        && let Some(group) = ["optics", "socket"].into_iter().find(|g| groups.contains(*g))
    {
        return Err(input(format!(
            "{group} builds a generated white and optics, but this rig closes over its support parts. \
             Choose groups from ink and brows"
        )));
    }
    Ok(())
}

#[derive(Debug, Default, serde::Serialize)]
struct Readings {
    effects: Vec<Value>,
    checks: Vec<Value>,
}
impl Readings {
    const fn is_empty(&self) -> bool {
        self.effects.is_empty() && self.checks.is_empty()
    }
    fn effect(&mut self, name: &str, requested: i32, actual: f64, unit: &str) {
        self.effects
            .push(json!({"name":name,"requested":requested,"actual":actual,"unit":unit}));
    }
    fn check(&mut self, name: &str, requested: i32, actual: f64, unit: &str) {
        self.checks
            .push(json!({"name":name,"requested":requested,"actual":actual,"unit":unit,"status":"fail"}));
    }
}
pub mod build;
pub mod measure;
