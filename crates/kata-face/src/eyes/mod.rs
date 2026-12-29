#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::suboptimal_flops
)]
//! Lids that move, and layered eyes: iris, pupil, highlights, sclera and the inner lids, each a part that follows the face.
pub mod assemble;
mod backing;
mod ball;
pub mod binding;
mod clearance;
pub mod data;
pub mod frame;
pub mod gaze;
mod layers;
pub mod lids;
pub mod local;
mod math;
pub mod motion;
pub mod opening;
mod patch;
pub mod rim;
mod support;
pub mod surfaces;
mod travel;
use crate::{Error, input};
use kata_model::PartTree;
use serde_json::{Value, json};
use std::collections::BTreeSet;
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
    /// Targets the face came with that a default state would have replaced.
    pub fn kept(&mut self, names: &[String]) {
        if !names.is_empty() {
            // A pair by the name both sides share.
            let mut told: Vec<_> = names
                .iter()
                .map(|name| match lids::parted(name) {
                    (base, Some(_))
                        if opening::SIDES
                            .iter()
                            .all(|(s, _)| names.contains(&lids::sided(base, s))) =>
                    {
                        base
                    }
                    _ => name.as_str(),
                })
                .collect();
            told.sort_unstable();
            told.dedup();
            self.warnings.push(format!(
                "{} stay as the face has them, on their own lines. Draw them with lids to make them anew.",
                told.join(", ")
            ));
        }
    }

    /// Resting lids drawn across one another.
    pub fn crossed(&mut self, side: &str, [from, to]: [f64; 2], most: f64) {
        self.warnings.push(format!(
            "eye.{side} lids cross at rest from x {from:.4} to {to:.4}, by up to {} mm. Keep the upper line of rest above the lower one there.",
            clearance_mm(most * f64::from(kata_model::MM_PER_M))
        ));
    }

    pub fn setback(&mut self, eye: &frame::Eye<'_>) {
        let side = eye.o.side;
        let mm = eye.clearance.setback * eye.o.width * f64::from(kata_model::MM_PER_M);
        if mm > 0. {
            self.readings.effect(&format!("eye.{side} skin setback"), 0, mm, "mm");
            let distance = clearance_mm(mm);
            let reason = if eye.clearance.for_iris {
                "iris clearance"
            } else {
                "skin clearance"
            };
            self.warnings.push(format!(
                "eye.{side} white and optics moved back {distance} mm for {reason}. Check the depth in profile."
            ));
        }
    }

    /// The white lies deeper than asked, for the iris to turn in front of it.
    pub fn white(&mut self, metres: f64, custom_pivot: bool) {
        let mm = metres * f64::from(kata_model::MM_PER_M);
        let reason = if custom_pivot {
            "white moved back for the pivot"
        } else {
            "white moved back for iris turns and linear blends"
        };
        self.readings.effect(reason, 0, mm, "mm");
    }

    /// What to change about a pivot of one's own that brings the iris out under the skin, for what serves every eye
    /// it is told of.
    pub fn astray(&mut self, eyes: &[(&str, motion::Reach)]) {
        let Some((_, first)) = eyes.first() else { return };
        let place = |p: glam::DVec3| format!("{:?}", p.to_array().map(|x| (x * 100.).round() / 100. + 0.));
        let nearer = eyes.iter().map(|(_, reach)| reach.nearer).collect::<Option<Vec<_>>>();
        let nearer = nearer.and_then(|all| all.into_iter().max_by(|a, b| a.z.total_cmp(&b.z)));
        let turn = eyes.iter().map(|(_, reach)| reach.turn).collect::<Option<Vec<_>>>();
        let turn = turn.and_then(|all| all.into_iter().min_by(f64::total_cmp));
        let ways: Vec<_> = [
            nearer.map(|p| format!("a pivot of {}, nearer on the same line to the iris", place(p))),
            turn.map(|degrees| format!("a turn_deg of {} or less", degrees.floor())),
            Some(format!(
                "no pivot, which is the middle of the ball at {}",
                place(first.middle)
            )),
        ]
        .into_iter()
        .flatten()
        .collect();
        let sides: Vec<_> = eyes.iter().map(|(side, _)| *side).collect();
        self.warnings.push(format!(
            "eye.{} turns about an anatomy.pivot from where the iris comes out under the skin. It stays behind it with {}.",
            sides.join("/"),
            ways.join("; or with ")
        ));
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
        }
        let overlap = eye.turn_gap();
        for (pose, depth) in [("turn", overlap.turn), ("linear gaze blend", overlap.blend)] {
            if depth > 0. {
                let mm = depth * eye.o.width * f64::from(kata_model::MM_PER_M);
                self.warnings.push(format!(
                    "eye.{} iris reaches {} mm behind the fitted white during a {pose} at turn_deg {}. Reduce turn_deg or check anatomy.pivot, anatomy.yaw_track and sclera_depth.",
                    eye.o.side, clearance_mm(mm), eye.d.turn_deg
                ));
            }
        }
        if let Some((yaw, limit)) = eye.hidden_profile() {
            let suggestion = limit.map_or_else(String::new, |angle| {
                format!(" The last front-facing triangle disappears near yaw {angle:.1} degrees.")
            });
            let hint = if eye.d.gaze_mode == data::GazeMode::Morph {
                "turn_deg and iris_side_wrap"
            } else {
                "turn_deg, anatomy.yaw_track and iris_side_wrap"
            };
            self.warnings.push(format!(
                "eye.{} iris has no front-facing triangles in profile at yaw {yaw} degrees.{suggestion} Check {hint}.",
                eye.o.side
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
            notes["warnings"] = json!(paired(self.warnings));
        }
    }
}

/// The warnings with those both eyes have as one, where the numbers of the right eye follow those of the left.
fn paired(warnings: Vec<String>) -> Vec<String> {
    let (left, right) = ("eye.L ", "eye.R ");
    let mut told: Vec<String> = Vec::new();
    for warning in warnings {
        let same = warning.strip_prefix(right).and_then(|text| {
            told.iter_mut()
                .find_map(|other| Some((both(other.strip_prefix(left)?, text)?, other)))
        });
        match same {
            Some((text, other)) => *other = format!("eye.L/R {text}"),
            None => told.push(warning),
        }
    }
    told
}

/// Two texts that differ in numbers alone as one, with both numbers.
fn both(left: &str, right: &str) -> Option<String> {
    let [a, b] = [left, right].map(|text| text.split(' ').collect::<Vec<_>>());
    let number = |word: &str| {
        word.trim_matches(|c: char| !(c.is_ascii_digit() || c == '-'))
            .parse::<f64>()
            .is_ok()
    };
    let words = a.iter().zip(&b).map(|(&p, &q)| match p {
        _ if p == q => Some(p.to_owned()),
        // A mark before or after the numbers stands once.
        _ if number(p) && number(q) => Some(format!(
            "{}/{}",
            p.trim_end_matches(|c: char| !c.is_ascii_digit()),
            q.trim_start_matches('(')
        )),
        _ => None,
    });
    let words: Option<Vec<_>> = words.collect();
    (a.len() == b.len()).then_some(words)?.map(|words| words.join(" "))
}

/// Only a generated construction has optics and a socket to build.
pub fn generated(shared: &data::Design, groups: &BTreeSet<String>) -> Result<(), Error> {
    if shared.support.is_some()
        && let Some(group) = ["optics", "socket"].into_iter().find(|g| groups.contains(*g))
    {
        return Err(input(format!(
            "{group} builds a white and optics, but this rig closes over its support parts, which are the eye already"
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
