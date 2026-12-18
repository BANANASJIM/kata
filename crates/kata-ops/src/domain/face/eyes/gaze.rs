use std::collections::BTreeMap;
use std::sync::Arc;

use glam::{DMat3, DMat4, DQuat, DVec3, Mat4, Quat};
use kata_kernel::{Pose, Turn, matrix, rows, skeleton::append_chains, world_matrices};
use kata_model::{OpSpec, PartTree, Skeleton, Ty};
use serde_json::json;

use super::data::{Data, data};
use super::joint;
use super::opening::SIDES;
use crate::spec::{CHARACTER, op, param};
use crate::{Args, Error, Out, input};

pub(in crate::domain::face) const GAZE: OpSpec = op(
    "eye_gaze",
    "Make an editable pose for pose(). Turn both eyes from their resting directions or converge on a world \
     point. For flattened eyes the pose includes signed morph weights to reduce iris tilt on horizontal \
     turns. The mapped lids track vertical gaze and fade to the blink shape at full closure.",
    &[
        CHARACTER,
        param("yaw", "Horizontal turn toward +X.")
            .of(Ty::Float)
            .unit("degrees")
            .keyword()
            .or("0.0"),
        param("pitch", "Vertical turn toward +Y.")
            .of(Ty::Float)
            .unit("degrees")
            .keyword()
            .or("0.0"),
        param("blink", "Closure from 0 (open) to 1 (shut).")
            .of(Ty::Float)
            .unit("weight")
            .keyword()
            .or("0.0"),
        param(
            "forward_axis",
            "Rest sight direction in each eye joint's local frame. Use the axis pointing through the iris.",
        )
        .of(Ty::Tuple(&[Ty::Float; 3]))
        .unit("direction")
        .keyword()
        .or("[0.0, 0.0, 1.0]"),
        param(
            "target",
            "World point [x,y,z] for both eyes. Leave yaw and pitch at zero.",
        )
        .of(Ty::Tuple(&[Ty::Float; 3]))
        .unit("m")
        .optional()
        .keyword(),
    ],
    &[],
)
.returns(Ty::Object("Pose"))
.errors(&["invalid_input", "bundled_data"])
.examples(&["posed = kata.pose(character, kata.eye_gaze(character, yaw=8, pitch=4, blink=0.2))"]);

fn eyes(data: &Data) -> [String; 2] {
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
        let bind = world[index].inverse() * DMat4::from_cols_array_2d(&reference[index]);
        Arc::make_mut(&mut rig.inverse_binds)[index] = rows(bind.as_mat4());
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

fn elevation(v: DVec3) -> f64 {
    v.y.atan2(v.x.hypot(v.z)).to_degrees()
}

pub(super) fn turn(forward: DVec3, yaw: f64, pitch: f64) -> DQuat {
    DQuat::from_rotation_arc(forward, direction(forward, yaw, pitch))
}

fn direction(forward: DVec3, yaw: f64, pitch: f64) -> DVec3 {
    let azimuth = forward.x.atan2(forward.z) + yaw.to_radians();
    let tilt = (elevation(forward) + pitch).to_radians();
    DQuat::from_rotation_y(azimuth) * DQuat::from_rotation_x(-tilt) * DVec3::Z
}

pub(in crate::domain::face) fn run_gaze(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let data = data()?;
    let yaw: f64 = args.json("yaw")?;
    let pitch: f64 = args.json("pitch")?;
    let blink: f64 = args.json("blink")?;
    let target = args.json_opt::<[f64; 3]>("target")?.map(DVec3::from);
    let forward_axis = DVec3::from(args.json::<[f64; 3]>("forward_axis")?);
    let pose = gaze(tree, &data, [yaw, pitch], blink, target, forward_axis)?;
    let mut result = json!(pose);
    result["bones"] = json!(pose.bones);
    result["expressions"] = json!(pose.expressions);
    Ok(Out::json(&result))
}

pub(super) fn gaze(
    tree: &PartTree,
    data: &Data,
    [yaw, pitch]: [f64; 2],
    blink: f64,
    target: Option<DVec3>,
    forward_axis: DVec3,
) -> Result<Pose, Error> {
    if target.is_some() && (yaw != 0. || pitch != 0.) {
        return Err(input("choose either target or yaw and pitch"));
    }
    if !(0.0..=1.0).contains(&blink) {
        return Err(input("blink must be between 0 and 1"));
    }
    let world = crate::world_matrices(tree);
    let mut bones = BTreeMap::new();
    let mut joints = BTreeMap::new();
    let mut vertical = 0.;
    let mut expressions = BTreeMap::new();
    let mut apply = |name: &str, weight: f64| {
        if weight != 0. && tree.mapping.expressions.contains_key(name) {
            expressions.insert(name.to_owned(), weight as f32);
        }
    };
    for (key, (side, _)) in eyes(data).into_iter().zip(SIDES) {
        let rest = matrix(&world[usize::from(joint(tree, &key)?)]).as_dmat4();
        let forward = rest
            .transform_vector3(forward_axis)
            .try_normalize()
            .ok_or_else(|| input(format!("forward_axis must give a nonzero direction for {key}")))?;
        let direction = if let Some(point) = target {
            let aim = (point - rest.w_axis.truncate())
                .try_normalize()
                .ok_or_else(|| input(format!("target coincides with the {key} pivot")))?;
            vertical += elevation(aim) - elevation(forward);
            aim
        } else {
            vertical += pitch;
            direction(forward, yaw, pitch)
        };
        let turn = if target.is_some() {
            direction.x.atan2(direction.z) - forward.x.atan2(forward.z)
        } else {
            yaw.to_radians()
        };
        let [sin, arc] = super::motion::yaw_controls(side);
        apply(&sin, -turn.sin());
        apply(&arc, 1. - turn.cos());
        let (axis, angle) = DQuat::from_rotation_arc(forward, direction).to_axis_angle();
        if angle != 0. {
            let turns = if tree.mapping.bones.contains_key(&key) {
                &mut bones
            } else {
                &mut joints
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
    let angle = vertical / SIDES.len() as f64;
    let follow = (1. - blink) * angle.abs() / data.motion.pitch;
    apply("eye.blink", blink);
    apply("eye.blink_arc", 4. * blink * (1. - blink));
    if angle > 0. {
        apply("eye.look_up", follow);
        apply("eye.lower_lift", follow);
    } else {
        apply("eye.look_down", follow);
    }
    Ok(Pose {
        name: "gaze".into(),
        bones,
        joints,
        expressions,
        ..Pose::default()
    })
}
