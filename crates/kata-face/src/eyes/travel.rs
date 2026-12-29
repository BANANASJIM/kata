//! Motion of the iris in the eye's outward, up, forward frame.
use glam::{DQuat, DVec3};

use super::{
    frame::Eye,
    gaze, math,
    patch::{disk, disk_points},
};

#[derive(Default)]
pub(super) struct Overlap {
    pub turn: f64,
    pub blend: f64,
    pub adjustment: f64,
}

impl Overlap {
    pub const fn worst(&self) -> f64 {
        self.turn.max(self.blend)
    }
}

struct Travel {
    pivot: DVec3,
    pole: DVec3,
    forward: DVec3,
    points: Vec<(DVec3, f64)>,
}

impl Travel {
    fn new(pivot: DVec3, points: Vec<(DVec3, f64)>) -> Self {
        let pole = points[0].0;
        Self {
            pivot,
            pole,
            forward: (pole - pivot).normalize(),
            points,
        }
    }

    fn turned(&self, turn: DQuat, yaw: f64) -> Vec<DVec3> {
        let tilt = gaze::counter_tilt(self.pole, yaw);
        self.points
            .iter()
            .map(|&(p, gain)| self.pivot + turn * (tilt(p, gain) - self.pivot))
            .collect()
    }

    fn gaze(&self, yaw: f64, pitch: f64) -> Vec<DVec3> {
        self.turned(gaze::turn(self.forward, yaw, pitch), yaw)
    }

    // Named looks turn about fixed model axes. Direct gaze uses the shortest arc to its target.
    fn axial(&self, yaw: f64, pitch: f64) -> Vec<DVec3> {
        self.turned(
            DQuat::from_rotation_y(yaw.to_radians()) * DQuat::from_rotation_x(-pitch.to_radians()),
            yaw,
        )
    }
}

impl Eye<'_> {
    pub(super) fn overlaps(&self, equator: f64, behind: impl Fn(DVec3) -> f64) -> Overlap {
        let [steps, rings] = self.t.probe.iris;
        let travel = Travel::new(
            self.support.pivot,
            self.support.iris_probes(disk_points(steps, rings), self.d),
        );
        let angle = self.d.turn_deg;
        let mut gaps = Overlap::default();
        let mut record = |q: DVec3, worst: &mut f64| {
            let gap = behind(q);
            *worst = worst.max(gap);
            // The white cannot recede past its equator. Keep reporting the crossing without
            // driving the white farther back on every refit.
            if q.z > equator {
                gaps.adjustment = gaps.adjustment.max(gap);
            }
        };
        for yaw in gaze::TRAVEL {
            for pitch in gaze::TRAVEL {
                for q in travel.gaze(yaw * angle, pitch * angle) {
                    record(q, &mut gaps.turn);
                }
            }
        }
        // Midway between separate targets, linear weights follow a chord through the ball.
        for pose in [Travel::gaze, Travel::axial] {
            let ends = [-angle, 0., angle];
            let horizontal = ends.map(|yaw| pose(&travel, yaw, 0.));
            let vertical = ends.map(|pitch| pose(&travel, 0., pitch));
            for points in horizontal.iter().chain(&vertical) {
                for &q in points {
                    record(q, &mut gaps.turn);
                }
            }
            for x in &horizontal {
                for y in &vertical {
                    for (&a, &b) in x.iter().zip(y) {
                        record(a.midpoint(b), &mut gaps.blend);
                    }
                }
            }
        }
        gaps
    }

    /// A failing profile view and the last visible yaw on the way to it, in model coordinates.
    pub(super) fn hidden_profile(&self) -> Option<(f64, Option<f64>)> {
        let [steps, rings] = self.t.mesh.iris;
        let (disk, triangles) = disk(steps, rings);
        let probes = self.support.iris_probes(disk, self.d);
        let travel = Travel::new(self.support.pivot, probes.clone());
        let visible = |yaw| {
            let points = match self.d.gaze_mode {
                super::data::GazeMode::Bone => travel.gaze(yaw, 0.),
                super::data::GazeMode::Morph => probes
                    .iter()
                    .map(|&(p, _)| self.support.slide(p, self.d, yaw, 0.))
                    .collect(),
            };
            triangles.iter().any(|tri| {
                let [a, b, c] = tri.map(|i| points[i as usize]);
                (b - a).cross(c - a).x > 0.
            })
        };
        let yaw = gaze::TRAVEL
            .into_iter()
            .map(|f| f * self.d.turn_deg)
            .find(|&yaw| !visible(yaw))?;
        let limit = math::limit(visible, 0., yaw).map(|angle| self.o.sign * angle);
        Some((yaw * self.o.sign, limit))
    }
}
