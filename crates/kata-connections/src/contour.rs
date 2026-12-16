//! Keep free points in the frame of the supports that still drive them.
use super::{Connections, Mesh, Rows, State, Value};
use glam::{DMat3, Vec3};
use std::collections::BTreeMap;

type Offsets = BTreeMap<u64, [f32; 3]>;

#[derive(Default)]
pub struct Contour<'a> {
    saved: Option<&'a Connections>,
    capture: Option<(&'a Mesh, &'a mut Offsets)>,
}

impl Contour<'_> {
    pub(super) fn rotates(&self) -> bool {
        self.capture.is_some() || self.saved.is_some_and(|s| s.local_offsets)
    }

    #[must_use]
    pub fn baseline(&self, id: u64) -> Vec3 {
        self.saved.map_or(Vec3::ZERO, |s| s.baseline(id))
    }

    pub fn shift(&mut self, id: u64, row: usize, rotation: DMat3, position: Vec3) -> Vec3 {
        if let Some((target, offsets)) = &mut self.capture {
            let delta = Vec3::from(target.positions[row]) - position;
            if delta != Vec3::ZERO {
                offsets.insert(id, (rotation.transpose() * delta.as_dvec3()).as_vec3().to_array());
            }
            return Vec3::ZERO;
        }
        if let Some(saved) = self.saved
            && let Some(&offset) = saved.offsets.get(&id)
        {
            let delta = Vec3::from(offset);
            return if saved.local_offsets {
                (rotation * delta.as_dvec3()).as_vec3()
            } else {
                delta
            };
        }
        Vec3::ZERO
    }
}

impl Connections {
    #[must_use]
    pub const fn contour(&self) -> Contour<'_> {
        Contour {
            saved: Some(self),
            capture: None,
        }
    }

    /// Detaching the last patch keeps the current placement as a baseline.
    /// A new source that supplies placement replaces that baseline.
    pub fn clear_detached_placement(&mut self) -> bool {
        if self.baseline.is_empty() || self.groups.iter().any(|g| g.state != State::Detached) {
            return false;
        }
        self.baseline.clear();
        true
    }

    // A nonuniform stretch has no exact similarity inverse. Preserve the
    // reference triangles and measure the residual in the solver's own frame.
    pub fn keep_shape(
        &mut self,
        input: &Mesh,
        output: &Mesh,
        lookup: &Rows,
        solve: impl FnOnce(&Self, Contour<'_>) -> Result<(Mesh, Value), String>,
    ) -> Result<(), String> {
        let mut offsets = BTreeMap::new();
        solve(
            self,
            Contour {
                saved: Some(self),
                capture: Some((output, &mut offsets)),
            },
        )?;
        if !offsets.is_empty() {
            let free = self.free_ids(input, lookup, &self.pinned(None))?;
            // Fully released sheets have no support frame. Their current shape
            // becomes the reference geometry of any subsequent binding.
            for id in free {
                if let Some(offset) = offsets.remove(&id) {
                    self.baseline
                        .insert(id, (self.baseline(id) + Vec3::from(offset)).to_array());
                }
            }
        }
        self.local_offsets = !offsets.is_empty();
        self.offsets = offsets;
        Ok(())
    }
}
