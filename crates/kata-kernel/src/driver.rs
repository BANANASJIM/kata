//! Local rest-relative rotation and twist constraints, including driven sources.
use glam::{Quat, Vec3};
use kata_model::{
    Skeleton,
    driver::{Axis, Driver},
};
use std::collections::BTreeMap;
use std::sync::Arc;

type Step = (usize, usize, Option<Axis>, f32);

fn order(skeleton: &Skeleton, drivers: &BTreeMap<String, Driver>) -> Result<Vec<Step>, String> {
    let mut steps = Vec::new();
    let mut pending = drivers.clone();
    let id = |joint: &str| {
        skeleton
            .index(joint)
            .ok_or_else(|| format!("unknown driver joint {joint}"))
    };
    while !pending.is_empty() {
        let Some(name) = pending
            .iter()
            .find(|(_, driver)| !pending.contains_key(&driver.source))
            .map(|(k, _)| k.clone())
        else {
            return Err(format!("cycle in joint drivers {:?}", pending.keys()));
        };
        let driver = pending.remove(&name).expect("pending driver");
        if !(0.0..=1.0).contains(&driver.weight) {
            return Err(format!("driver {name} needs a weight in [0,1]"));
        }
        steps.push((id(&name)?, id(&driver.source)?, driver.roll, driver.weight));
    }
    Ok(steps)
}

pub fn apply(rest: &Skeleton, pose: &mut Skeleton, drivers: &BTreeMap<String, Driver>) -> Result<(), String> {
    for (target, source, roll, weight) in order(rest, drivers)? {
        let src = Quat::from_array(rest.rotations[source]);
        let dst = Quat::from_array(rest.rotations[target]);
        let current = Quat::from_array(pose.rotations[source]);
        let delta = roll.map_or_else(
            || src.inverse() * current,
            |axis| {
                let axis = match axis {
                    Axis::X => Vec3::X,
                    Axis::Y => Vec3::Y,
                    Axis::Z => Vec3::Z,
                };
                let rel = (dst.inverse() * current * src.inverse() * dst).normalize();
                Quat::from_rotation_arc(rel * axis, axis) * rel
            },
        );
        let driven = dst * Quat::IDENTITY.slerp(delta.normalize(), weight);
        Arc::make_mut(&mut pose.rotations)[target] = driven.normalize().to_array();
    }
    Ok(())
}
