use std::collections::BTreeSet;

use super::frame::Eye;
use super::patch::Patch;

impl Eye<'_> {
    pub(super) fn moving(&self, role: &str) -> bool {
        self.t.moving.iter().any(|m| m == role) && (role != "sclera" || self.support.moving_white())
    }

    /// The patches of each enabled role in the face's own frame, in a fixed order.
    #[must_use]
    pub fn layers(&self, groups: &BTreeSet<String>) -> Vec<(String, Vec<Patch>)> {
        let d = self.d;
        let mut layers: Vec<(&str, Vec<Patch>)> = Vec::new();
        if groups.contains("socket") {
            layers.push(("sclera", vec![self.sclera()]));
            layers.push(("lid", vec![self.wall()]));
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
        if groups.contains("brows")
            && let Some(shape) = &d.brow
        {
            layers.push(("brow", vec![self.brow(shape)]));
        }
        if groups.contains("ink") {
            layers.extend(self.ink());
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
}
