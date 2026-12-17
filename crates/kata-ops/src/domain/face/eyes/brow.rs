//! A tapered stroke draped separately at rest and at each expression endpoint.
use glam::{DVec2, DVec3};
use kata_model::{Mesh, Morph, PartTree, SemanticPath};

use super::{
    data::Brow,
    frame::Eye,
    patch::{Follow, Patch, strip},
};

pub(super) fn authored(tree: &PartTree, path: &SemanticPath) -> bool {
    tree.parts.iter().any(|(key, mesh)| {
        (key == path || matches!(key.as_str(), "brow.L" | "brow.R")) && mesh.params(super::SPEC.name).is_none()
    })
}

pub(super) fn remove(tree: &mut PartTree, face: &str) {
    let paths: Vec<_> = tree
        .parts
        .iter()
        .filter(|(_, m)| {
            m.regions.contains_key("brow.L") && m.params(super::SPEC.name).is_some_and(|p| p["face"] == face)
        })
        .map(|(path, _)| path.clone())
        .collect();
    for path in paths {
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

pub(super) fn poses(mesh: &mut Mesh, eyes: &[Eye<'_>]) {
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
}
