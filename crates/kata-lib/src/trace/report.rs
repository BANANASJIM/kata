//! What to tell about a traced line.
use std::collections::BTreeSet;

use serde::Serialize;

use super::{Follow, ground::Strays, slide::Found};

#[derive(Serialize)]
pub struct Pick {
    /// From the pick to the surface.
    pub off_surface_m: f64,
    /// From the pick to the line.
    pub moved_m: f64,
    /// Turn of the cross section where the line passes, positive on a ridge and negative in a groove.
    pub across_deg: Option<f64>,
    /// Distance along the line.
    pub s_m: f64,
}

#[derive(Serialize)]
pub struct Report {
    pub length_m: f64,
    /// Largest distance from the curve to the surface, and the control nearest to it.
    pub off_surface_m: f64,
    pub worst: String,
    /// The same for the mirrored curve.
    pub mirror_off_surface_m: Option<f64>,
    pub reach_m: f64,
    pub picks: Vec<Pick>,
    pub warnings: Vec<String>,
}

fn mm(metres: f64) -> String {
    format!("{:.1} mm", metres * 1e3)
}

impl Report {
    pub(super) fn warn(&mut self, strays: &Strays, depth: f64, tolerance: f64) {
        for (i, pick) in self.picks.iter().enumerate() {
            if pick.off_surface_m > depth {
                self.warnings.push(format!(
                    "point {i} is {} off the surface, so its depth is probably wrong: look from another side, or take it with Picture.pick",
                    mm(pick.off_surface_m)
                ));
            }
        }
        let next = |i: usize| (i + 1) % self.picks.len();
        for (&i, &off) in &strays.turned {
            self.warnings.push(format!(
                "the surface turns away between points {i} and {}, {} from the straight way; add a point between them",
                next(i),
                mm(off)
            ));
        }
        for (&i, &off) in strays.border.iter().filter(|(_, off)| **off > 2. * tolerance) {
            self.warnings.push(format!(
                "between points {i} and {} there is a hole, a gap between parts or the end of the surface, up to {} wide on one side; the line runs along its border there",
                next(i),
                mm(off)
            ));
        }
        if self.off_surface_m > 2. * tolerance {
            self.warnings.push(format!(
                "the curve leaves the surface by {} near {}; look there, and add points if it turns sharply",
                mm(self.off_surface_m),
                self.worst
            ));
        }
        if let Some(off) = self
            .mirror_off_surface_m
            .filter(|&off| off > 2. * tolerance.max(self.off_surface_m))
        {
            self.warnings.push(format!(
                "the mirrored curve is up to {} off the surface, which is not mirrored there; trace the other side on its own if that matters",
                mm(off)
            ));
        }
    }

    pub(super) fn warn_lost(&mut self, follow: Follow, found: &[Found]) {
        let away = |i: usize, s: f64| (self.picks[i].s_m - s).abs();
        let near: BTreeSet<_> = (0..found.len())
            .filter(|&k| found[k] != Found::Turn)
            .map(|k| self.length_m * k as f64 / (found.len() - 1) as f64)
            .filter_map(|s| (0..self.picks.len()).min_by(|&a, &b| away(a, s).total_cmp(&away(b, s))))
            .collect();
        if near.is_empty() {
            return;
        }
        let what = if follow == Follow::Groove { "groove" } else { "ridge" };
        let lost: Vec<_> = found.iter().copied().filter(|&f| f != Found::Turn).collect();
        let advice = if mostly(&lost, Found::Border) {
            "the surface ends within reach there: join its parts with mesh.combine(weld_tolerance_m=...), lower reach_m, or leave follow out and pick the line itself"
        } else {
            "it may fade out there or lie further away: look, then pick closer to it or raise reach_m"
        };
        let left = if mostly(found, Found::Turn) {
            ""
        } else {
            ", so the line was left as picked"
        };
        self.warnings.push(format!(
            "no clear {what} within {} on {}% of the line, near points {}{left}; {advice}",
            mm(self.reach_m),
            100 * lost.len() / found.len(),
            near.iter().map(ToString::to_string).collect::<Vec<_>>().join(", "),
        ));
    }
}

pub(super) fn mostly(found: &[Found], what: Found) -> bool {
    2 * found.iter().filter(|&&f| f == what).count() >= found.len()
}
