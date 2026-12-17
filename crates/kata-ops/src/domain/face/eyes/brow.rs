//! A tapered stroke draped separately at rest and at each expression endpoint.
use glam::{DVec2, DVec3};
use kata_model::{Mesh, Morph, PartTree, SemanticPath};

use super::{
    data::Brow,
    frame::{Eye, skin_hit},
    patch::{Follow, Patch, strip},
};

pub(super) fn authored(tree: &PartTree, path: &SemanticPath) -> bool {
    tree.parts.iter().any(|(key, mesh)| {
        (key == path || matches!(key.as_str(), "brow.L" | "brow.R")) && mesh.params(super::SPEC.name).is_none()
    })
}

pub(super) fn remove(tree: &mut PartTree, face: &str, report: &mut crate::recipe::replay::Replayed) {
    let paths: Vec<_> = tree
        .parts
        .iter()
        .filter(|(_, m)| {
            m.regions.contains_key("brow.L") && m.params(super::SPEC.name).is_some_and(|p| p["face"] == face)
        })
        .map(|(path, _)| path.clone())
        .collect();
    for path in paths {
        report.losses.push(format!("removed {path} and its edits and bindings"));
        tree.parts.remove(&path);
        super::binding::clear(tree, &path);
    }
}

impl Eye<'_> {
    fn brow_points(&self, shape: &Brow, [inner, outer, arch]: [f64; 3]) -> Vec<DVec3> {
        let b = &self.t.brows;
        let mut points = Vec::with_capacity(2 * b.samples);
        let [start, end] = b.taper;
        let peak = start / (start + end);
        let taper = |t: f64| t.powf(start) * (1. - t).powf(end);
        for edge in [-0.5, 0.5] {
            for i in 0..b.samples {
                let t = i as f64 / (b.samples - 1) as f64;
                let x = (t - 0.5) * shape.width;
                let y = shape.height
                    + (t - 0.5) * shape.tilt
                    + inner * (1. - t)
                    + outer * t
                    + 4. * t * (1. - t) * (shape.arch + arch);
                // Sample the taper at cell centres so neither tip collapses.
                let width = shape.thickness * taper((i as f64 + 0.5) / b.samples as f64) / taper(peak);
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

    pub fn brow(&self, shape: &Brow) -> Patch {
        let xyz = self.brow_points(shape, [0.; 3]);
        let n = self.t.brows.samples;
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

pub(super) fn poses(mesh: &mut Mesh, face: &Mesh, eyes: &[Eye<'_>]) {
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

// A single depth target must keep the strip outside the moving skin across
// independent brow poses. Test intermediate weights as the forehead rolls up.
fn follow_skin(mesh: &mut Mesh, face: &Mesh, eyes: &[Eye<'_>]) {
    let first = &eyes[0];
    let steps = first.t.motion.clearance_steps;
    let n = first.t.brows.samples;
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
                *depth = depth.max(eye.t.brows.clearance * eye.o.width - gap / weight);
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
