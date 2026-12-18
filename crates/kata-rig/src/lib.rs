//! Skeleton edits that keep every part's skin in step, joint coupling and sliding clearance fits.
pub mod coupling;
mod glide;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use glam::Mat4;
use kata_kernel::weights::merged_row;
use kata_kernel::{matrix, world_matrices};
use kata_model::{Mesh, PartTree, Relations, Skeleton, SkinColumns, SkinRows};

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct Error(String);

pub type Moves = BTreeMap<String, Option<String>>;

/// Resolve every target on the same undeformed surface before moving any joint.
pub fn refit(tree: &mut PartTree, anchors: &BTreeMap<String, kata_kernel::spec::Point>) -> Result<(), Error> {
    if anchors.is_empty() {
        return Ok(());
    }
    let skeleton = skeleton(tree)?;
    let bones = &tree.mapping.bones;
    let rest = kata_kernel::joint_positions(skeleton);
    let mut shifts = vec![glam::Vec3::ZERO; rest.len()];
    let mut seen = BTreeSet::new();
    for (key, anchor) in anchors {
        let name = bones.get(key).unwrap_or(key);
        let index = skeleton
            .index(name)
            .ok_or_else(|| Error(format!("no bone or joint {key} to refit")))?;
        if !seen.insert(index) {
            return Err(Error(format!("give only one anchor for joint {name}")));
        }
        let target =
            kata_kernel::spec::locate(tree, bones, anchor).map_err(|e| Error(format!("anchor for {key}: {e}")))?;
        shifts[index] = target - rest[index];
        if !shifts[index].is_finite() {
            return Err(Error(format!("non-finite shift for {key}, check the anchor")));
        }
    }
    let moved = kata_kernel::field::move_joints(skeleton, &shifts);
    moved.validate().map_err(Error)?;
    tree.skeleton = Some(moved);
    Ok(())
}

pub fn prune(tree: &PartTree, keep: &[String]) -> Result<(PartTree, Moves), Error> {
    let skeleton = skeleton(tree)?;
    known(skeleton, keep.iter())?;
    let kept: Vec<usize> = (0..skeleton.names.len())
        .filter(|&joint| keep.contains(&skeleton.names[joint]))
        .collect();
    let mut slot = vec![None; skeleton.names.len()];
    for (new, &old) in kept.iter().enumerate() {
        slot[old] = Some(new);
    }
    let into: Vec<Option<usize>> = (0..skeleton.names.len())
        .map(|joint| lineage(&skeleton.parents, joint).find_map(|joint| slot[joint]))
        .collect();
    let worlds: Vec<Mat4> = world_matrices(skeleton).iter().map(matrix).collect();
    let mut pruned = Skeleton::default();
    let (mut parents, mut translations, mut rotations, mut scales) = (vec![], vec![], vec![], vec![]);
    for &joint in &kept {
        let above = lineage(&skeleton.parents, joint)
            .skip(1)
            .find(|&joint| slot[joint].is_some());
        parents.push(above.and_then(|joint| slot[joint]).map_or(-1, index));
        if above.map_or(-1, index) == skeleton.parents[joint] {
            translations.push(skeleton.translations[joint]);
            rotations.push(skeleton.rotations[joint]);
            scales.push(skeleton.scales[joint]);
        } else {
            let parent = above.map_or(Mat4::IDENTITY, |above| worlds[above]);
            let (scale, rotation, translation) = (parent.inverse() * worlds[joint]).to_scale_rotation_translation();
            translations.push(translation.to_array());
            rotations.push(rotation.to_array());
            scales.push(scale.to_array());
        }
    }
    pruned.names = kept.iter().map(|&joint| skeleton.names[joint].clone()).collect();
    pruned.inverse_binds = kept.iter().map(|&joint| skeleton.inverse_binds[joint]).collect();
    pruned.parents = parents.into();
    pruned.translations = translations.into();
    pruned.rotations = rotations.into();
    pruned.scales = scales.into();
    let moves: Moves = (0..skeleton.names.len())
        .filter(|&joint| slot[joint].is_none())
        .map(|joint| {
            let to = into[joint].map(|new| pruned.names[new].clone());
            (skeleton.names[joint].clone(), to)
        })
        .collect();
    check_controls(tree, |joint| !moves.contains_key(joint))?;
    let mut pruned = rebind(tree, pruned, &into)?;
    pruned.skeleton = pruned.skeleton.filter(|skeleton| !skeleton.names.is_empty());
    pruned.mapping.bones.retain(|_, joint| !moves.contains_key(joint));
    Ok((with_relations(pruned, &moves), moves))
}

pub fn rename(tree: &PartTree, names: &BTreeMap<String, String>) -> Result<PartTree, Error> {
    let skeleton = skeleton(tree)?;
    known(skeleton, names.keys())?;
    let renamed = Skeleton {
        names: skeleton
            .names
            .iter()
            .map(|name| names.get(name).unwrap_or(name).clone())
            .collect(),
        ..skeleton.clone()
    };
    let moves = names
        .iter()
        .map(|(from, to)| (from.clone(), Some(to.clone())))
        .collect();
    let mut tree = PartTree {
        skeleton: Some(renamed),
        ..tree.clone()
    };
    for joint in tree.mapping.bones.values_mut() {
        if let Some(to) = names.get(joint) {
            joint.clone_from(to);
        }
    }
    let mapped = |name: String| names.get(&name).cloned().unwrap_or(name);
    tree.relations.drivers = tree
        .relations
        .drivers
        .into_iter()
        .map(|(name, mut rule)| {
            rule.source = mapped(rule.source);
            (mapped(name), rule)
        })
        .collect();
    for control in tree.relations.couplings.values_mut() {
        for link in &mut control.chain {
            if let Some(to) = names.get(&link.joint) {
                link.joint.clone_from(to);
            }
        }
    }
    Ok(with_relations(tree, &moves))
}

pub fn retarget(
    tree: &PartTree,
    target: &Skeleton,
    joints: Option<&BTreeMap<String, String>>,
) -> Result<(PartTree, Moves), Error> {
    let skeleton = skeleton(tree)?;
    let same: BTreeMap<String, String> = skeleton
        .names
        .iter()
        .filter(|name| target.names.contains(name))
        .map(|name| (name.clone(), name.clone()))
        .collect();
    let joints = joints.unwrap_or(&same);
    known(skeleton, joints.keys())?;
    if let Some(missing) = joints.values().find(|to| !target.names.contains(to)) {
        return Err(Error(format!(
            "joints maps to {missing}, which the target skeleton lacks; target joints: {}",
            target.names.join(", ")
        )));
    }
    let position = |name: &String| target.index(name);
    let into: Vec<Option<usize>> = (0..skeleton.names.len())
        .map(|joint| {
            lineage(&skeleton.parents, joint).find_map(|joint| joints.get(&skeleton.names[joint]).and_then(position))
        })
        .collect();
    let moves: Moves = skeleton
        .names
        .iter()
        .zip(&into)
        .map(|(name, to)| (name.clone(), to.map(|to| target.names[to].clone())))
        .collect();
    check_controls(tree, |joint| joints.get(joint) == Some(joint))?;
    let mut retargeted = rebind(tree, target.clone(), &into)?;
    retargeted.mapping.bones = tree
        .mapping
        .bones
        .iter()
        .filter_map(|(name, joint)| Some((name.clone(), joints.get(joint)?.clone())))
        .collect();
    Ok((with_relations(retargeted, &moves), moves))
}

fn skeleton(tree: &PartTree) -> Result<&Skeleton, Error> {
    tree.skeleton
        .as_ref()
        .ok_or_else(|| Error("the character has no skeleton; set one with with_skeleton".into()))
}

fn known<'a>(skeleton: &Skeleton, names: impl Iterator<Item = &'a String>) -> Result<(), Error> {
    let unknown: Vec<&String> = names.filter(|name| !skeleton.names.contains(name)).collect();
    if unknown.is_empty() {
        return Ok(());
    }
    Err(Error(format!(
        "no joints {unknown:?}; joints: {}",
        skeleton.names.join(", ")
    )))
}

fn lineage(parents: &[i32], joint: usize) -> impl Iterator<Item = usize> + '_ {
    std::iter::successors(Some(joint), |&joint| usize::try_from(parents[joint]).ok())
}

fn index(slot: usize) -> i32 {
    i32::try_from(slot).expect("joint counts fit u16")
}

fn remap(
    joints: &SkinRows<u16>,
    weights: &SkinRows<f32>,
    into: &[Option<usize>],
    stranded: &mut BTreeSet<usize>,
) -> Result<SkinColumns, Error> {
    if joints.width == 0
        || joints.width != weights.width
        || joints.values.len() != weights.values.len()
        || !joints.values.len().is_multiple_of(joints.width)
    {
        return Err(Error("invalid joint and weight rows in saved skin".into()));
    }
    let mut rows = Vec::with_capacity(joints.len());
    for (src, values) in joints.iter().zip(weights.iter()) {
        let mut mapped = vec![0; joints.width];
        for ((to, &joint), &weight) in mapped.iter_mut().zip(src).zip(values) {
            match into.get(usize::from(joint)) {
                Some(Some(new)) => *to = u16::try_from(*new).expect("joint counts fit u16"),
                Some(None) if weight != 0.0 => {
                    stranded.insert(usize::from(joint));
                }
                Some(None) => {}
                None => return Err(Error(format!("saved skin refers to unknown joint index {joint}"))),
            }
        }
        rows.push(merged_row(&mapped, values));
    }
    Ok(kata_model::skin_columns(rows, joints.width))
}

fn bind_mesh(mesh: &mut Mesh, into: &[Option<usize>], stranded: &mut BTreeSet<usize>) -> Result<(), Error> {
    if let (Some(j), Some(w)) = (&mut mesh.joints, &mut mesh.weights) {
        (*j, *w) = remap(j, w, into, stranded)?;
    }
    Ok(())
}

fn rebind(tree: &PartTree, skeleton: Skeleton, into: &[Option<usize>]) -> Result<PartTree, Error> {
    let mut stranded = BTreeSet::new();
    let mut parts = tree.parts.clone();
    for mesh in parts.values_mut() {
        bind_mesh(mesh, into, &mut stranded)?;
        for step in &mut mesh.recipe {
            let patch = step.skin_override().map_err(Error)?;
            let saved = [&step.before, &step.output]
                .into_iter()
                .flatten()
                .any(|m| m.joints.is_some());
            if !saved && patch.is_none() {
                continue;
            }
            let step = Arc::make_mut(step);
            for state in [&mut step.before, &mut step.output].into_iter().flatten() {
                bind_mesh(Arc::make_mut(state), into, &mut stranded)?;
            }
            if let Some((j, w)) = patch {
                let (j, w) = remap(&j, &w, into, &mut stranded)?;
                step.set_skin_override(Some(&j), Some(&w));
            }
        }
    }
    if !stranded.is_empty() {
        let names = tree.skeleton.as_ref().map_or(&[][..], |skeleton| &skeleton.names);
        let stranded: Vec<&String> = stranded.into_iter().map(|joint| &names[joint]).collect();
        return Err(Error(format!(
            "joints {stranded:?} carry weight, and neither they nor any joint above them is kept; keep one of them or an ancestor"
        )));
    }
    Ok(PartTree {
        parts,
        skeleton: Some(skeleton),
        ..tree.clone()
    })
}

fn check_controls(tree: &PartTree, retained: impl Fn(&String) -> bool) -> Result<(), Error> {
    let joints = tree
        .relations
        .drivers
        .iter()
        .flat_map(|(name, rule)| [name, &rule.source])
        .chain(
            tree.relations
                .couplings
                .values()
                .flat_map(|c| c.chain.iter().map(|l| &l.joint)),
        );
    for joint in joints {
        if !retained(joint) {
            return Err(Error(format!(
                "revise the drivers or couplings using {joint} before remapping it"
            )));
        }
    }
    Ok(())
}

fn with_relations(tree: PartTree, moves: &Moves) -> PartTree {
    let mut relations: Relations = tree.relations.clone();
    for attachment in &mut relations.rigid_attachments {
        if let Some(Some(to)) = moves.get(&attachment.joint) {
            attachment.joint.clone_from(to);
        }
    }
    PartTree { relations, ..tree }
}
