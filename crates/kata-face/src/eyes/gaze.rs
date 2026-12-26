use std::sync::Arc;

use glam::{DAffine3, DMat3, DMat4, DQuat, DVec3, Mat4, Quat};
use kata_kernel::{Pose, Turn, matrix, rows, skeleton::append_chains, world_matrices};
use kata_model::{PartTree, Skeleton};

use super::data::Data;
use super::joint;
use super::opening::SIDES;
use crate::{Error, input};
pub(super) fn eyes(data: &Data) -> [String; 2] {
    SIDES.map(|(side, _)| format!("{}{side}", data.joints.moving))
}

fn ensure_joints(tree: &mut PartTree, data: &Data, centers: [DVec3; 2]) -> Result<[usize; 2], Error> {
    let mut mapped = |name: String| tree.mapping.bones.entry(name.clone()).or_insert(name).clone();
    let head_name = mapped(data.joints.fixed.clone());
    let names = eyes(data).map(mapped);
    let skeleton = tree.skeleton.get_or_insert_with(|| Skeleton {
        names: [head_name].into(),
        parents: [-1].into(),
        translations: [[0.; 3]].into(),
        rotations: [Quat::IDENTITY.to_array()].into(),
        scales: [[1.; 3]].into(),
        inverse_binds: [rows(Mat4::IDENTITY)].into(),
        bind_reference: None,
    });
    let missing: Vec<_> = names
        .iter()
        .zip(centers)
        .filter(|(name, _)| skeleton.index(name).is_none())
        .map(|(name, point)| vec![(name.clone(), point.as_vec3().to_array())])
        .collect();
    let head = joint(tree, &data.joints.fixed)?;
    if !missing.is_empty() {
        let rig = tree.skeleton.as_mut().expect("head joint");
        let saved = rig.bind_reference.take();
        append_chains(rig, Some(head), &missing).map_err(input)?;
        rig.bind_reference = saved.map(|reference| {
            reference
                .iter()
                .copied()
                .chain(std::iter::repeat_n(DMat4::IDENTITY.to_cols_array_2d(), missing.len()))
                .collect()
        });
    }
    let [left, right] = eyes(data).map(|key| joint(tree, &key).map(usize::from));
    let ids = [left?, right?];
    if ids[0] == ids[1] || ids.contains(&usize::from(head)) {
        return Err(input("map the head and both eyes to distinct joints"));
    }
    Ok(ids)
}

fn uniform_scale(parent: DMat4) -> Option<DVec3> {
    let axes = DMat3::from_mat4(parent);
    let gram = axes.transpose() * axes;
    let squared = gram.x_axis.x;
    let tolerance = squared * f64::from(f32::EPSILON) * 8.;
    if !gram.abs_diff_eq(DMat3::IDENTITY * squared, tolerance) {
        return None;
    }
    let factor = squared.sqrt();
    // Match glam's TRS convention for a reflection without remeasuring the rounded eye axes.
    if axes.determinant() > 0. {
        Some(DVec3::splat(factor))
    } else {
        Some(DVec3::new(-factor, factor, factor))
    }
}

pub(super) fn pivots(tree: &mut PartTree, data: &Data, frames: [(DVec3, DVec3); 2]) -> Result<(), Error> {
    let ids = ensure_joints(tree, data, frames.map(|(center, _)| center))?;
    let rig = tree.skeleton.as_mut().expect("eye joints");
    let mut world: Vec<_> = world_matrices(rig).iter().map(|m| matrix(m).as_dmat4()).collect();
    let reference = rig.bind_reference.get_or_insert_with(|| {
        world
            .iter()
            .zip(rig.inverse_binds.iter())
            .map(|(&m, bind)| (m * matrix(bind).as_dmat4()).to_cols_array_2d())
            .collect()
    });
    for (index, (center, pole)) in ids.into_iter().zip(frames) {
        // Decomposing a rounded rotation feeds a small scale error back into each replay.
        let parent = usize::try_from(rig.parents[index]).ok();
        let scale = if let Some(factor) = parent.map_or(Some(DVec3::ONE), |p| uniform_scale(world[p])) {
            DVec3::from(rig.scales[index].map(f64::from)) * factor
        } else {
            world[index].to_scale_rotation_translation().0
        };
        let rotation = DQuat::from_rotation_arc(DVec3::Z, (pole - center).normalize());
        world[index] = DMat4::from_scale_rotation_translation(scale, rotation, center);
        let target = DAffine3::from_mat4(DMat4::from_cols_array_2d(&reference[index]));
        let bind = DAffine3::from_mat4(world[index]).inverse() * target;
        Arc::make_mut(&mut rig.inverse_binds)[index] = rows(DMat4::from(bind).as_mat4());
    }
    // Keep descendants in place by changing the local frame of each immediate child.
    for (index, &parent) in rig.parents.iter().enumerate() {
        let parent = usize::try_from(parent).ok();
        if !ids.contains(&index) && !parent.is_some_and(|p| ids.contains(&p)) {
            continue;
        }
        let local = parent.map_or(world[index], |p| world[p].inverse() * world[index]);
        let (scale, rotation, translation) = local.to_scale_rotation_translation();
        if !local.is_finite() || !rotation.is_finite() {
            return Err(input("eye pivots need invertible joint frames"));
        }
        let rotation = rotation.normalize();
        let stored = DMat4::from_scale_rotation_translation(scale, rotation, translation);
        if !local.abs_diff_eq(stored, scale.abs().max_element() * f64::from(f32::EPSILON.sqrt())) {
            return Err(input(format!(
                "placing {} would require shear. Apply nonuniform joint scales first",
                rig.names[index]
            )));
        }
        if !ids.contains(&index) || parent.is_some_and(|p| uniform_scale(world[p]).is_none()) {
            Arc::make_mut(&mut rig.scales)[index] = scale.as_vec3().to_array();
        }
        Arc::make_mut(&mut rig.rotations)[index] = rotation.as_quat().to_array();
        Arc::make_mut(&mut rig.translations)[index] = translation.as_vec3().to_array();
    }
    Ok(())
}

pub(super) fn elevation(v: DVec3) -> f64 {
    v.y.atan2(v.x.hypot(v.z)).to_degrees()
}

/// Fractions of the fitted range shared by the skin fit, closure audit and white.
pub(super) const TRAVEL: [f64; 5] = [-1., -0.5, 0., 0.5, 1.];

pub(super) fn turn(forward: DVec3, yaw: f64, pitch: f64) -> DQuat {
    DQuat::from_rotation_arc(forward, direction(forward, yaw, pitch))
}

fn yaw_weights(yaw: f64) -> [f64; 2] {
    let (sin, cos) = yaw.to_radians().sin_cos();
    [-sin, 1. - cos]
}

pub(super) fn yaw_deltas(offset: DVec3, gain: f64) -> [DVec3; 2] {
    let tangent = DVec3::Y.cross(offset) * gain;
    [tangent, DVec3::Y.cross(tangent)]
}

// Clearance must see the same morphs as the mesh, before the joint turns it.
pub(super) fn counter_tilt(pole: DVec3, yaw: f64) -> impl Fn(DVec3, f64) -> DVec3 {
    let [sin, arc] = yaw_weights(yaw);
    move |p, gain| {
        let [tangent, radial] = yaw_deltas(p - pole, gain);
        p + tangent * sin + radial * arc
    }
}

fn direction(forward: DVec3, yaw: f64, pitch: f64) -> DVec3 {
    let azimuth = forward.x.atan2(forward.z) + yaw.to_radians();
    let tilt = (elevation(forward) + pitch).to_radians();
    DQuat::from_rotation_y(azimuth) * DQuat::from_rotation_x(-tilt) * DVec3::Z
}
/// The eyes turned by yaw and pitch, with the lids following in full.
pub fn gaze(tree: &PartTree, data: &Data, [yaw, pitch]: [f64; 2]) -> Result<Pose, Error> {
    let world = tree.skeleton.as_ref().map_or_default(world_matrices);
    let mut pose = Pose {
        name: "gaze".into(),
        ..Pose::default()
    };
    let mut apply = |name: &str, weight: f64| {
        if weight != 0. && tree.mapping.expressions.contains_key(name) {
            pose.expressions.insert(name.to_owned(), weight as f32);
        }
    };
    let [sine, bend] = yaw_weights(yaw);
    for (side, _) in SIDES {
        let [sin, arc] = super::motion::yaw_controls(side);
        apply(&sin, sine);
        apply(&arc, bend);
    }
    if pitch != 0. {
        apply(if pitch > 0. { "eye.look_up" } else { "eye.look_down" }, 1.);
    }
    for key in eyes(data) {
        let rest = matrix(&world[usize::from(joint(tree, &key)?)]).as_dmat4();
        let forward = rest.transform_vector3(DVec3::Z).normalize();
        let (axis, angle) = DQuat::from_rotation_arc(forward, direction(forward, yaw, pitch)).to_axis_angle();
        if angle != 0. {
            let turns = if tree.mapping.bones.contains_key(&key) {
                &mut pose.bones
            } else {
                &mut pose.joints
            };
            turns.insert(
                key,
                Turn {
                    axis: axis.as_vec3().to_array(),
                    degrees: angle.to_degrees() as f32,
                },
            );
        }
    }
    Ok(pose)
}
