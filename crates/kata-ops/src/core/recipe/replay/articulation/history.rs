//! An input to the next rig edit (or the final live rig) can differ from
//! the output of the last one. Preserve these edits at each boundary,
//! including direct skeleton replacements and retained deform outputs.
use super::rig;
use crate::{Error, input, recipe::JOINT_POSE};
use glam::{DQuat, Vec3};
use kata_model::{PartTree, Skeleton, Step};
use std::{collections::BTreeMap, sync::Arc};

#[derive(Default)]
pub struct Changes(BTreeMap<u64, (Skeleton, Skeleton)>);

pub fn rewind<'a>(
    base: &mut PartTree,
    steps: impl Iterator<Item = (u64, &'a mut Arc<Step>)>,
) -> Result<Changes, Error> {
    let mut result = Changes::default();
    let final_rig = base.skeleton.clone();
    let mut last = None;
    for (at, step) in steps.filter(|(_, s)| s.reads.is_empty()) {
        if step.op == JOINT_POSE && step.stash.get("source").is_none() {
            super::capture(base, Arc::make_mut(step))?;
        }
        let data = &step.stash["rig"];
        if data.is_null() {
            continue;
        }
        let template = final_rig
            .as_ref()
            .ok_or_else(|| input("restore the skeleton used for the saved pose"))?;
        let before = rig::read(template, data)?;
        if let Some((time, prior)) = last {
            result.remember(time, prior, &before);
        } else {
            base.skeleton = Some(before.clone());
        }
        let after = if step.op == JOINT_POSE {
            let mut scratch = PartTree {
                skeleton: Some(before),
                ..PartTree::default()
            };
            rig::advance(&mut scratch, step)?;
            scratch.skeleton.expect("joint pose on a rig")
        } else {
            rig::read(template, &step.stash["result_rig"])?
        };
        last = Some((at, after));
    }
    if let (Some((time, prior)), Some(s)) = (last, final_rig) {
        result.remember(time, prior, &s);
    }
    Ok(result)
}

impl Changes {
    fn remember(&mut self, at: u64, prior: Skeleton, after: &Skeleton) {
        if &prior != after {
            self.0.insert(at, (prior, after.clone()));
        }
    }

    pub fn apply(&self, at: u64, tree: &mut PartTree) -> Result<(), Error> {
        if let Some((original, edited)) = self.0.get(&at) {
            let now = tree
                .skeleton
                .as_ref()
                .ok_or_else(|| input("restore the skeleton to carry the following rig edit"))?;
            tree.skeleton = Some(carry(original, edited, now)?);
        }
        Ok(())
    }
}

// Use the authored local difference when an earlier edit has changed.
// A change of inverse binds carries the skinning transform with it.
pub(super) fn carry(original: &Skeleton, edited: &Skeleton, now: &Skeleton) -> Result<Skeleton, Error> {
    if now == original {
        return Ok(edited.clone());
    }
    if original.names != edited.names || now.names != original.names {
        return Err(input(
            "restore the saved joint hierarchy before replaying the rig edits",
        ));
    }
    let mut moved = now.clone();
    for i in 0..now.names.len() {
        if original.translations[i].map(f32::to_bits) != edited.translations[i].map(f32::to_bits) {
            Arc::make_mut(&mut moved.translations)[i] = (Vec3::from(now.translations[i])
                + (Vec3::from(edited.translations[i]) - Vec3::from(original.translations[i])))
            .to_array();
        }
        if original.rotations[i].map(f32::to_bits) != edited.rotations[i].map(f32::to_bits) {
            let q = |s: &Skeleton| DQuat::from_array(s.rotations[i].map(f64::from)).normalize();
            Arc::make_mut(&mut moved.rotations)[i] = (q(edited) * q(original).inverse() * q(now))
                .normalize()
                .as_quat()
                .to_array();
        }
        if original.scales[i].map(f32::to_bits) != edited.scales[i].map(f32::to_bits) {
            Arc::make_mut(&mut moved.scales)[i] =
                (Vec3::from(now.scales[i]) * Vec3::from(edited.scales[i]) / Vec3::from(original.scales[i])).to_array();
        }
    }
    if original.inverse_binds != edited.inverse_binds {
        let source = if edited.bind_reference.is_some() { now } else { edited };
        moved.inverse_binds.clone_from(&source.inverse_binds);
        moved.bind_reference.clone_from(&source.bind_reference);
        moved = kata_kernel::field::rebind(moved, &kata_kernel::field::rest_worlds(source));
    }
    // A direct rig write invalidates the bind cache, including a rebind
    // computed above. A later scale must start from that new live skin.
    if edited.bind_reference.is_none() {
        moved.bind_reference = None;
    }
    moved.validate().map_err(input)?;
    Ok(moved)
}
