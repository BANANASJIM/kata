//! What to tell about a traced line.
use std::collections::BTreeSet;

use glam::DVec3;
use serde::Serialize;

use super::{Follow, ground::Strays, slide::Found};
use crate::subd::TOLERANCE_M;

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
    pub reach_m: f64,
    pub picks: Vec<Pick>,
    pub warnings: Vec<String>,
}

const JOIN: &str = "join its parts with mesh.combine(weld_tolerance_m=...), lower reach_m, or leave follow out and pick the line itself";

fn list(points: &BTreeSet<usize>) -> String {
    points.iter().map(ToString::to_string).collect::<Vec<_>>().join(", ")
}

fn mm(metres: f64) -> String {
    format!("{:.1} mm", metres * 1e3)
}

/// Farther off the surface than a pick from a picture of it, or a corner of the low-poly model it was rounded from.
const DEPTH_M: f64 = 10. * TOLERANCE_M;
/// Part of the way that taking two points the other way round has to save to be worth a word.
const SAVED: f64 = 0.1;
/// Cosine of the turn at a point from which the line runs back on itself.
const BACK: f64 = -0.5;

/// Points that look out of order.
pub(super) fn disorder(points: &[DVec3], closed: bool) -> Vec<String> {
    let count = points.len();
    let at = |i: usize| (closed || i < count).then(|| points[i % count]);
    let mut warnings = Vec::new();
    let mut swapped = BTreeSet::new();
    for i in 0..count {
        let Some([a, b, c, d]) = at(i)
            .zip(at(i + 1))
            .zip(at(i + 2))
            .zip(at(i + 3))
            .map(|(((a, b), c), d)| [a, b, c, d])
        else {
            continue;
        };
        if count > 3 && a.distance(c) + b.distance(d) < (1. - SAVED) * (a.distance(b) + c.distance(d)) {
            let (p, q) = ((i + 1) % count, (i + 2) % count);
            warnings.push(format!(
                "points {p} and {q} look out of order: the other way round the line is shorter"
            ));
            swapped.extend([p, q]);
        }
    }
    if !closed {
        for i in 1..count - 1 {
            let turn = (points[i] - points[i - 1])
                .normalize()
                .dot((points[i + 1] - points[i]).normalize());
            if turn < BACK && !swapped.contains(&i) {
                warnings.push(format!(
                    "the line runs back on itself at point {i}: check the order of the points around it, or, where it is a sharp corner, trace two lines that meet there"
                ));
            }
        }
    }
    warnings
}

impl Report {
    pub(super) fn warn(&mut self, strays: &Strays, mirror_off: Option<f64>, tolerance: f64) {
        for (i, pick) in self.picks.iter().enumerate() {
            if pick.off_surface_m > DEPTH_M {
                self.warnings.push(format!(
                    "point {i} is {} off the surface, so its depth is probably wrong: look from another side, or take it with Picture.points_at",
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
        if let Some(off) = mirror_off.filter(|&off| off > 2. * tolerance.max(self.off_surface_m)) {
            self.warnings.push(format!(
                "the mirrored curve is up to {} off the surface, which is not mirrored there; trace the other side on its own if that matters",
                mm(off)
            ));
        }
    }

    /// `past` holds places along the line, as parts of it, where it slid past an open border.
    pub(super) fn warn_past(&mut self, follow: Follow, past: &[f64]) {
        let near = self.beside(past);
        self.warnings.push(format!(
            "the surface ends nearer to points {} than the {} the line went to, so a gap between parts may be the one you mean: {JOIN}",
            list(&near),
            follow.name(),
        ));
    }

    /// The picks nearest to places along the line, given as parts of it.
    fn beside(&self, places: &[f64]) -> BTreeSet<usize> {
        let away = |i: usize, s: f64| s.mul_add(-self.length_m, self.picks[i].s_m).abs();
        places
            .iter()
            .filter_map(|&s| (0..self.picks.len()).min_by(|&a, &b| away(a, s).total_cmp(&away(b, s))))
            .collect()
    }

    pub(super) fn warn_lost(&mut self, follow: Follow, found: &[Found]) {
        let lost: Vec<_> = (0..found.len()).filter(|&k| found[k] != Found::Turn).collect();
        let places: Vec<_> = lost.iter().map(|&k| k as f64 / (found.len() - 1) as f64).collect();
        let near = self.beside(&places);
        if near.is_empty() {
            return;
        }
        let kinds: Vec<_> = lost.iter().map(|&k| found[k]).collect();
        let advice = if mostly(&kinds, Found::Border) {
            format!("the surface ends within reach there: {JOIN}")
        } else {
            "it may fade out there or lie further away: look, then pick closer to it or raise reach_m".to_owned()
        };
        let left = if mostly(found, Found::Turn) {
            // It is carried there by the parts beside it that found something.
            let most = near.iter().map(|&i| self.picks[i].moved_m).fold(0., f64::max);
            format!(", where the line passes up to {} from them", mm(most))
        } else {
            ", so the line was left as picked".to_owned()
        };
        self.warnings.push(format!(
            "no clear {} within {} on {}% of the line, near points {}{left}; {advice}",
            follow.name(),
            mm(self.reach_m),
            100 * lost.len() / found.len(),
            list(&near),
        ));
    }
}

pub(super) fn mostly(found: &[Found], what: Found) -> bool {
    2 * found.iter().filter(|&&f| f == what).count() >= found.len()
}
