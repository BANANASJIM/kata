//! Fit raised closures to the turning artwork without moving the resting support.
use glam::{DQuat, DVec3};
use kata_model::{Mesh, Morph};
use std::sync::Arc;

use super::{
    frame::{Eye, skin_hit},
    gaze,
    patch::disk_points,
};

fn shift(m: &Morph, i: usize) -> DVec3 {
    DVec3::from(m.positions[i].map(f64::from))
}

impl Eye<'_> {
    fn gazes(&self) -> [(f64, Vec<DVec3>); 3] {
        let pivot = self.world_pivot();
        let forward = (self.pole() - pivot).normalize();
        let edge: Vec<_> = disk_points(self.t.disk.iris[0], 1)
            .skip(1)
            .map(|p| self.center + self.scale * self.cornea(p) - pivot)
            .collect();
        let white = self.sclera().xyz;
        let boundary = &white[white.len() - self.t.disk.iris[0]..];
        let angles = [-self.t.motion.pitch, 0., self.t.motion.pitch];
        angles.map(|pitch| {
            let mut points: Vec<_> = boundary.iter().map(|&p| self.center + self.scale * p).collect();
            for yaw in angles {
                let turn = DQuat::from_rotation_arc(forward, gaze::direction(forward, yaw, pitch));
                points.extend(edge.iter().map(|&v| pivot + turn * v));
            }
            (pitch, points)
        })
    }

    pub fn clear_raised_lids(&self, mesh: &mut Mesh, influence: &[f64]) {
        let faces: Vec<_> = mesh
            .indices
            .iter()
            .map(|tri| tri.map(|v| v as usize))
            .filter(|tri| tri.iter().any(|&i| influence[i] > 0.))
            .collect();
        let gazes = self.gazes();
        for pose in ["eye.smile", "eye.wink"] {
            let name = format!("{pose}.{}", self.o.side);
            let motion = |key: &str| &mesh.morphs.iter().find(|(n, _)| n == key).expect("installed motion").1;
            let target = motion(&name);
            let mut lift: f64 = 0.;
            for (pitch, points) in &gazes {
                let follow: &[&str] = if *pitch > 0. {
                    &["eye.look_up", "eye.lower_lift"]
                } else if *pitch < 0. {
                    &["eye.look_down"]
                } else {
                    &[]
                };
                let offsets: Vec<_> = follow.iter().map(|name| motion(name)).collect();
                let base = |i: usize| {
                    let rest = DVec3::from(mesh.positions[i].map(f64::from));
                    offsets.iter().fold(rest, |p, m| p + shift(m, i))
                };
                let steps = self.t.motion.clearance_steps;
                for step in 1..=steps {
                    let weight = step as f64 / steps as f64;
                    let skin: Vec<_> = faces
                        .iter()
                        .map(|tri| tri.map(|i| base(i) + weight * shift(target, i)))
                        .collect();
                    for &q in points {
                        if let Some((z, face, bary)) = skin_hit(&skin, q.truncate()) {
                            // Both the expression and the falloff into surrounding skin scale the correction.
                            let gain = bary.dot(DVec3::from(faces[face].map(|i| influence[i])));
                            if gain > 0. {
                                lift = lift.max((q.z + self.o.width * self.d.lid_depth - z) / (weight * gain));
                            }
                        }
                    }
                }
            }
            // Both margins must meet. Fade the same correction into the surrounding skin.
            let (_, target) = mesh.morphs.iter_mut().find(|(n, _)| *n == name).expect("raised lid");
            for (delta, weight) in Arc::make_mut(&mut target.positions).iter_mut().zip(influence) {
                delta[2] += (weight * lift) as f32;
            }
        }
    }
}
