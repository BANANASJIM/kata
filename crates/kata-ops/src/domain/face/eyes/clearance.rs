//! Fit raised closures to the turning artwork without moving the resting support.
use glam::{DQuat, DVec3};
use kata_model::{Mesh, Morph};
use std::sync::Arc;

use super::{
    FitReport, clearance_mm,
    frame::{Eye, skin_hit},
    gaze,
    motion::falloff,
    patch::disk_points,
};

fn shift(m: &Morph, i: usize) -> DVec3 {
    DVec3::from(m.positions[i].map(f64::from))
}

#[derive(Default)]
struct Crossing {
    depth: f64,
    pitch: f64,
    yaw: f64,
    weight: f64,
}

impl Crossing {
    fn record(&mut self, depth: f64, pitch: f64, yaw: f64, weight: f64) {
        if depth > self.depth {
            *self = Self {
                depth,
                pitch,
                yaw,
                weight,
            };
        }
    }

    fn warn(&self, report: &mut FitReport, side: &str, pose: &str) {
        if self.depth > 0. {
            let mm = clearance_mm(self.depth * f64::from(kata_model::MM_PER_M));
            report.warnings.push(format!(
                "eye.{side} optics protrude {mm} mm through the skin at {pose} ({:.0}%, yaw {}, pitch {}). Check the opening, pivot and iris depth.",
                self.weight * 100., self.yaw, self.pitch
            ));
        }
    }
}

impl Eye<'_> {
    fn gazes(&self) -> [(f64, Vec<(DVec3, f64)>); 3] {
        let pivot = self.world_pivot();
        let forward = (self.pole() - pivot).normalize();
        let disk: Vec<_> = disk_points(self.t.disk.iris[0], self.t.motion.clearance_steps)
            .map(|p| self.center + self.scale * self.cornea(p) - pivot)
            .collect();
        let white = self.sclera().xyz;
        let rings = self.t.socket.rows;
        let stride = rings.div_ceil(self.t.motion.clearance_steps);
        let angles = [-self.t.motion.pitch, 0., self.t.motion.pitch];
        angles.map(|pitch| {
            let mut points: Vec<_> = white[1..]
                .rchunks_exact(self.t.disk.iris[0])
                .step_by(stride)
                .flatten()
                .chain(&white[..1])
                .map(|&p| (self.center + self.scale * p, 0.))
                .collect();
            for yaw in angles {
                let turn = DQuat::from_rotation_arc(forward, gaze::direction(forward, yaw, pitch));
                points.extend(disk.iter().map(|&v| (pivot + turn * v, yaw)));
            }
            (pitch, points)
        })
    }

    pub fn clear_raised_lids(&self, mesh: &mut Mesh, influence: &[f64], authored: &[&str], report: &mut FitReport) {
        let faces: Vec<_> = mesh
            .indices
            .iter()
            .map(|tri| tri.map(|v| v as usize))
            .filter(|tri| tri.iter().any(|&i| influence[i] > 0.))
            .collect();
        let rest = |i: usize| DVec3::from(mesh.positions[i].map(f64::from));
        let motion = |key: &str| &mesh.morphs.iter().find(|(n, _)| n == key).expect("installed motion").1;
        let mut open = Crossing::default();
        let gazes = self.gazes().map(|(pitch, points)| {
            let follow: &[&str] = if pitch > 0. {
                &["eye.look_up", "eye.lower_lift"]
            } else if pitch < 0. {
                &["eye.look_down"]
            } else {
                &[]
            };
            let offsets: Vec<_> = follow.iter().map(|name| motion(name)).collect();
            let base = |i: usize| offsets.iter().fold(rest(i), |p, m| p + shift(m, i));
            let skin: Vec<_> = faces.iter().map(|tri| tri.map(base)).collect();
            let samples: Vec<_> = points
                .into_iter()
                .map(|(q, yaw)| {
                    let mut limit = q.z + self.o.width * self.d.lid_depth;
                    if let Some((z, _, _)) = skin_hit(&skin, q.truncate()) {
                        open.record(q.z - z, pitch, yaw, 0.);
                        limit = limit.min(z);
                    }
                    (q, yaw, limit)
                })
                .collect();
            (pitch, skin, samples)
        });
        open.warn(report, self.o.side, "open");
        for pose in ["eye.smile", "eye.wink"] {
            let name = format!("{pose}.{}", self.o.side);
            if authored.contains(&name.as_str()) {
                continue;
            }
            let (_, target) = mesh.morphs.iter_mut().find(|(n, _)| *n == name).expect("raised lid");
            let mut lift = vec![0.0_f64; influence.len()];
            let mut contacts = Vec::new();
            for (pitch, base, samples) in &gazes {
                let steps = self.t.motion.clearance_steps;
                for step in 1..=steps {
                    let weight = step as f64 / steps as f64;
                    let skin: Vec<_> = faces
                        .iter()
                        .zip(base)
                        .map(|(tri, start)| std::array::from_fn(|j| start[j] + weight * shift(target, tri[j])))
                        .collect();
                    for &(q, yaw, limit) in samples {
                        if let Some((z, face, bary)) = skin_hit(&skin, q.truncate())
                            && z < limit
                        {
                            // A point newly covered by the lid may start in the opening.
                            // Bound its correction by the local depth range over the sweep.
                            let start = bary.dot(DVec3::from(base[face].map(|p| p.z)));
                            let end = start + (z - start) / weight;
                            let amount = ((limit - z) / weight).min(limit - start.min(end));
                            for i in faces[face] {
                                if influence[i] > 0. {
                                    lift[i] = lift[i].max(amount);
                                }
                            }
                            if q.z > z {
                                contacts.push((face, bary, q.z - z, *pitch, yaw, weight));
                            }
                        }
                    }
                }
            }
            self.spread_lift(target, &mut lift, influence, rest);
            let peak = lift.iter().copied().fold(0., f64::max);
            if peak > 0. {
                report.readings.effect(
                    &format!("{name} lid clearance adjustment"),
                    0,
                    peak * f64::from(kata_model::MM_PER_M),
                    "mm",
                );
            }
            let mut residual = Crossing::default();
            for (face, bary, depth, pitch, yaw, weight) in contacts {
                let change = bary.dot(DVec3::from(faces[face].map(|i| lift[i])));
                residual.record(depth - weight * change, pitch, yaw, weight);
            }
            residual.warn(report, self.o.side, pose);
        }
    }

    fn spread_lift(&self, target: &mut Morph, lift: &mut [f64], influence: &[f64], rest: impl Fn(usize) -> DVec3) {
        // A single smooth field in the closed pose gives both margins the same lift.
        let end = |i| rest(i) + shift(target, i);
        let sources: Vec<_> = lift
            .iter()
            .enumerate()
            .filter(|(_, d)| **d > 0.)
            .map(|(i, &d)| (end(i), d))
            .collect();
        for (i, delta) in Arc::make_mut(&mut target.positions).iter_mut().enumerate() {
            if influence[i] > 0. {
                let p = rest(i) + DVec3::from(delta.map(f64::from));
                let local = sources
                    .iter()
                    .map(|(q, d)| d * falloff(p.distance(*q) / (self.o.width * self.t.motion.spread)))
                    .fold(0., f64::max);
                lift[i] = lift[i].max(influence[i] * local);
                delta[2] += lift[i] as f32;
            }
        }
    }
}
