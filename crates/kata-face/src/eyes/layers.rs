use std::collections::BTreeSet;

use glam::{DVec2, DVec3};
use kata_model::Mesh;

use super::frame::Eye;
use super::patch::{Follow, Patch, strip};

impl Eye<'_> {
    pub(super) fn moving(&self, role: &str) -> bool {
        self.t.moving.iter().any(|m| m == role) && (role != "sclera" || self.support.moving_white())
    }

    /// The patches of each enabled role in the face's own frame, in a fixed order.
    #[must_use]
    pub fn layers(&self, face: &Mesh, groups: &BTreeSet<String>, backing: bool) -> Vec<(String, Vec<Patch>)> {
        let d = self.d;
        let mut layers: Vec<(&str, Vec<Patch>)> = Vec::new();
        if groups.contains("socket") {
            let white = self.sclera();
            if backing && !self.support.moving_white() {
                layers.push(("backing", vec![self.backing(face, &white)]));
            }
            layers.push(("sclera", vec![white]));
            if d.lid_depth > 0. {
                layers.push(("lid", vec![self.wall()]));
            }
            if d.lid_shadow != 0. {
                layers.push(("lid_shadow", vec![self.shadow()]));
            }
        }
        if groups.contains("optics") {
            layers.push(("cornea", vec![self.optics("cornea", None)]));
            layers.push(("iris", vec![self.optics("iris", None)]));
            layers.push(("pupil", vec![self.optics("pupil", None)]));
            if !d.glints.is_empty() {
                let glints = d.glints.iter().map(|g| self.optics("highlight", Some(g)));
                layers.push(("highlight", glints.collect()));
            }
        }
        layers
            .into_iter()
            .map(|(role, mut patches)| {
                let moving = self.moving(role);
                for patch in &mut patches {
                    patch.xyz.iter_mut().for_each(|p| *p = self.center + *p * self.scale);
                    if self.o.sign < 0. && !moving {
                        patch.flip();
                    }
                }
                (role.to_owned(), patches)
            })
            .collect()
    }

    /// A translucent bridge between the lid chains at matching arc fractions.
    fn shadow(&self) -> Patch {
        let s = &self.t.shadow;
        let samples = self.t.mesh.shadow_samples;
        let u: Vec<f64> = (0..samples)
            .map(|i| s.margin + (1. - 2. * s.margin) * i as f64 / (samples - 1) as f64)
            .collect();
        let (top, bottom) = (self.basis(&self.o.upper, &u), self.basis(&self.o.lower, &u));
        let ids: Vec<usize> = self.o.upper.iter().chain(&self.o.lower).copied().collect();
        let weights: Vec<Vec<f64>> = [0., self.d.lid_shadow]
            .iter()
            .flat_map(|&f| {
                top.iter()
                    .zip(&bottom)
                    .map(move |(a, b)| a.iter().map(|w| w * (1. - f)).chain(b.iter().map(|w| w * f)).collect())
            })
            .collect();
        let points: Vec<DVec3> = weights
            .iter()
            .map(|row| {
                let mut p: DVec3 = row.iter().zip(&ids).map(|(&w, &v)| self.xyz[v] * w).sum();
                p.z -= self.d.lid_depth * s.depth;
                p
            })
            .collect();
        let uv = [s.margin, 1. - s.margin]
            .iter()
            .flat_map(|&v| u.iter().map(move |&u| DVec2::new(u, v)))
            .collect();
        let mut patch = Patch {
            xyz: points,
            triangles: strip(2, samples, false),
            uv,
            follow: Follow::Curve { ids, weights },
        };
        patch.flip();
        patch
    }
}
