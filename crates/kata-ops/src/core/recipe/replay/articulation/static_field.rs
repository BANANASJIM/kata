//! A static field explicitly locks the rig. Its rigid objects can still
//! supply centres for a subsequent body pose without changing that rig.
use crate::{Error, recipe::JOINT_POSE, reshape};
use glam::{DMat3, DQuat, Vec3};
use kata_kernel::{field::polar_rotation, joints::Joints};
use kata_model::{Mesh, PartTree, SemanticPath, Step};
use std::collections::BTreeSet;

fn owner<'a>(tree: &'a PartTree, path: &SemanticPath, m: &'a Mesh) -> Option<&'a str> {
    if let Some(step) = m.recipe.iter().rev().find(|s| s.op == JOINT_POSE)
        && let Ok(root) = super::super::members::owner(tree, step)
        && let Some((name, _)) = root.params["objects"]
            .as_object()?
            .iter()
            .find(|(_, parts)| parts.as_array().is_some_and(|v| v.iter().any(|p| p == path.as_str())))
    {
        return Some(name);
    }
    let mut indices = m
        .joints
        .as_ref()?
        .values
        .iter()
        .zip(m.weights.as_ref()?.values.iter())
        .filter_map(|(&j, &w)| (w > 0.).then_some(j));
    let first = indices.next()?;
    if !indices.all(|j| j == first) {
        return None;
    }
    tree.skeleton
        .as_ref()?
        .names
        .get(usize::from(first))
        .map(String::as_str)
}

pub fn carry(tree: &PartTree, step: &Step, frames: &mut Joints) -> Result<(), Error> {
    if !step.params["field"]["joints"].as_array().is_some_and(Vec::is_empty)
        || !step.params["controls"].is_null()
        || step.stash.get("blocked").is_some()
    {
        return Ok(());
    }
    let (spec, field) = reshape::group::resolve(tree, step)?;
    let mut seen = BTreeSet::new();
    for path in reshape::group::selection(tree, &spec)?
        .iter()
        .filter(|p| !spec.fixed.contains(p))
    {
        let Some(name) = owner(tree, path, &tree.parts[path]) else {
            continue;
        };
        let Some(frame) = frames.get_mut(name) else { continue };
        if !seen.insert(name) {
            continue;
        }
        let mut local = field.clone();
        local.terms.retain(|t| {
            t.geodesic.is_empty() && t.parts.as_ref().is_none_or(|ps| ps.iter().any(|p| path.is_within(p)))
        });
        let map = local.ambient();
        let p = glam::DVec3::from(frame.pivot).as_vec3();
        let shift = map(p) - p;
        if shift != Vec3::ZERO {
            frame.pivot = (p + shift).as_dvec3().to_array();
        }
        if local.terms.iter().any(|t| t.turn != glam::Mat3::IDENTITY) {
            let h = field.tolerance.max(f32::EPSILON.sqrt() * p.length().max(1.));
            let axes = Vec3::AXES.map(|v| (map(p + h * v) - map(p - h * v)).as_dvec3());
            frame.rotate(DQuat::from_mat3(&polar_rotation(DMat3::from_cols(
                axes[0], axes[1], axes[2],
            ))));
        }
    }
    Ok(())
}
