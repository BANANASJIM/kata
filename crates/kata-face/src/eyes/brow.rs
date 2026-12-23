//! A tapered stroke draped separately at rest and at each expression endpoint.
use glam::{DVec2, DVec3};
use kata_model::{Mesh, Morph};

use super::{
    data::Brow,
    frame::{Eye, skin_hit},
    patch::{Follow, Patch, strip},
};

impl Eye<'_> {
    fn brow_points(&self, shape: &Brow, [inner, outer, arch]: [f64; 3]) -> Vec<DVec3> {
        let b = &self.t.brows;
        let samples = self.t.mesh.brow_samples;
        let mut points = Vec::with_capacity(2 * samples);
        let [start, end] = b.taper;
        let peak = start / (start + end);
        let taper = |t: f64| t.powf(start) * (1. - t).powf(end);
        for edge in [-0.5, 0.5] {
            for i in 0..samples {
                let t = i as f64 / (samples - 1) as f64;
                let x = (t - 0.5) * shape.width;
                let y = shape.height
                    + (t - 0.5) * shape.tilt
                    + inner * (1. - t)
                    + outer * t
                    + 4. * t * (1. - t) * (shape.arch + arch);
                // Sample the taper at cell centres so neither tip collapses.
                let width = shape.thickness * taper((i as f64 + 0.5) / samples as f64) / taper(peak);
                points.push(DVec3::new(x, y + edge * width, f64::NEG_INFINITY));
            }
        }
        self.drape(&mut points, b.clearance);
        // A cropped face may end before the eyebrow.
        for p in &mut points {
            if !p.z.is_finite() {
                p.z = self.slope.x * p.x + b.clearance;
            }
        }
        points
    }

    pub(super) fn brow(&self, shape: &Brow) -> Patch {
        let xyz = self.brow_points(shape, [0.; 3]);
        let n = self.t.mesh.brow_samples;
        let uv = (0..2 * n)
            .map(|i| DVec2::new((i % n) as f64 / (n - 1) as f64, (i / n) as f64))
            .collect();
        Patch {
            xyz,
            uv,
            triangles: strip(2, n, false),
            follow: Follow::Vertex(vec![None; 2 * n]),
        }
    }
}

pub fn poses(mesh: &mut Mesh, face: &Mesh, eyes: &[Eye<'_>]) {
    for (j, eye) in eyes.iter().enumerate() {
        let shape = eye.d.brow.as_ref().expect("generated brow");
        let count = mesh.positions.len();
        for (name, &pose) in &eye.t.brows.poses {
            let mut delta = vec![[0.; 3]; count];
            for (i, p) in eye.brow_points(shape, pose).into_iter().enumerate() {
                let id = j * count / 2 + i;
                let target = (eye.center + eye.scale * p).as_vec3();
                delta[id] = (target - glam::Vec3::from(mesh.positions[id])).to_array();
            }
            mesh.morphs.push((
                format!("{name}.{}", eye.o.side),
                Morph {
                    positions: delta.into(),
                    normals: None,
                },
            ));
        }
    }

    follow_skin(mesh, face, eyes);
}

fn clearance_lift(clearance: f64, gap: f64, weight: f64) -> f64 {
    if !weight.is_finite() || weight <= 0.0 {
        return 0.0;
    }
    (clearance - gap) / weight
}

// A single depth target must keep the strip outside the moving skin across
// independent brow poses. Test intermediate weights as the forehead rolls up.
fn follow_skin(mesh: &mut Mesh, face: &Mesh, eyes: &[Eye<'_>]) {
    let first = &eyes[0];
    let steps = first.t.motion.clearance_steps;
    let n = first.t.mesh.brow_samples;
    let step_width = first.d.brow.as_ref().expect("generated brow").width / (n - 1) as f64;
    let poses: Vec<_> = mesh
        .positions
        .iter()
        .enumerate()
        .map(|(i, &rest)| {
            let rest = DVec3::from(rest.map(f64::from));
            std::iter::once(rest)
                .chain(mesh.morphs.iter().filter_map(|(_, m)| {
                    let d = m.positions[i];
                    (d != [0.; 3]).then(|| rest + DVec3::from(d.map(f64::from)))
                }))
                .collect::<Vec<_>>()
        })
        .collect();
    let low = poses.iter().flatten().map(|p| p.y).fold(f64::INFINITY, f64::min);
    for (name, motion) in &face.morphs {
        if !name.starts_with("eye.") {
            continue;
        }
        let mut lift = vec![0_f64; mesh.positions.len()];
        for step in 1..=steps {
            let weight = step as f64 / steps as f64;
            let skin: Vec<_> = face
                .indices
                .iter()
                .filter(|tri| tri.iter().any(|&v| motion.positions[v as usize] != [0.; 3]))
                .map(|tri| {
                    tri.map(|v| {
                        let i = v as usize;
                        DVec3::from(face.positions[i].map(f64::from))
                            + weight * DVec3::from(motion.positions[i].map(f64::from))
                    })
                })
                .filter(|tri| tri.iter().any(|p| p.y >= low))
                .collect();
            for (i, depth) in lift.iter_mut().enumerate() {
                let eye = &eyes[i / (mesh.positions.len() / 2)];
                let gap = poses[i]
                    .iter()
                    .filter_map(|p| skin_hit(&skin, p.truncate()).map(|(z, _, _)| p.z - z))
                    .fold(f64::INFINITY, f64::min);
                *depth = depth.max(clearance_lift(eye.t.brows.clearance * eye.o.width, gap, weight));
            }
        }
        if lift.iter().any(|&d| d > 0.) {
            // Both edges at a station move together so the stroke cannot roll edge-on.
            let mut delta = Vec::with_capacity(lift.len());
            for side in lift.chunks_exact(2 * n) {
                let edge = (0..n).map(|i| {
                    let peak = side
                        .iter()
                        .enumerate()
                        .map(|(j, d)| {
                            let dx = i.abs_diff(j % n) as f64 * step_width;
                            d * super::motion::falloff(dx / first.t.motion.spread)
                        })
                        .fold(0., f64::max);
                    [0., 0., peak as f32]
                });
                delta.extend(edge);
                delta.extend_from_within(delta.len() - n..);
            }
            mesh.morphs.push((
                name.clone(),
                Morph {
                    positions: delta.into(),
                    normals: None,
                },
            ));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::clearance_lift;

    #[test]
    fn clearance_lift_preserves_target_clearance_at_intermediate_weight() {
        let clearance = 0.001_2;
        let weight = 0.2;
        for gap in [0.0, 0.000_4, -0.000_5] {
            let lift = clearance_lift(clearance, gap, weight);
            let effective_gap = weight.mul_add(lift, gap);
            assert!(
                (effective_gap - clearance).abs() < 1e-12,
                "at w={weight}, gap={gap}: effective_gap={effective_gap} != clearance={clearance}"
            );
        }
        assert!(clearance_lift(clearance, clearance + 0.000_1, weight) < 0.0);
        for bad_weight in [0.0, -0.5, f64::NAN, f64::INFINITY] {
            assert_eq!(clearance_lift(clearance, 0.0, bad_weight), 0.0);
        }
    }
}
