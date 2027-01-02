use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use glam::{Affine3A, DMat3, DQuat, Mat4, Quat, Vec3};
use kata_model::{Column, Mapping, MorphBind, PartTree, SemanticPath, Skeleton};
use serde::{Deserialize, Serialize};

use crate::bake::{bake_with_normals, morphed, skin_points};
use crate::driver;

const SINGULAR: f32 = 1e-12;

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pose {
    pub name: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub bones: BTreeMap<String, Turn>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub joints: BTreeMap<String, Turn>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub expressions: BTreeMap<String, f32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub morphs: Vec<MorphBind>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Turn {
    pub axis: [f32; 3],
    pub degrees: f32,
}

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
pub enum PoseError {
    #[error("{0}")]
    Driver(String),
    #[error("pose {pose} names {names:?}, which the mapping does not name; give a mapping that does")]
    Unmapped { pose: String, names: Vec<String> },
    #[error("pose {pose} names joints {joints:?} and part morphs {morphs:?} that the character lacks")]
    Unresolved {
        pose: String,
        joints: Vec<String>,
        morphs: Vec<String>,
    },
    #[error(
        "pose {pose} turns joints {joints:?} about a zero or non-finite axis or by non-finite degrees; give an axis like [1, 0, 0]"
    )]
    Turn { pose: String, joints: Vec<String> },
    #[error("{0}")]
    Gpu(#[from] kata_gpu::Error),
}

pub fn resolve(pose: &Pose, mapping: Option<&Mapping>) -> Result<Pose, PoseError> {
    let none = Mapping::default();
    let mapping = mapping.unwrap_or(&none);
    let mut joints = pose.joints.clone();
    let mut morphs = pose.morphs.clone();
    let mut missing = Vec::new();
    for (bone, turn) in &pose.bones {
        match mapping.bones.get(bone) {
            Some(joint) => {
                joints.insert(joint.clone(), *turn);
            }
            None => missing.push(format!("bone {bone}")),
        }
    }
    for (expression, weight) in &pose.expressions {
        match mapping.expressions.get(expression) {
            Some(binds) => morphs.extend(binds.iter().map(|bind| MorphBind {
                weight: bind.weight * weight,
                ..bind.clone()
            })),
            None => missing.push(format!("expression {expression}")),
        }
    }
    if !missing.is_empty() {
        return Err(PoseError::Unmapped {
            pose: pose.name.clone(),
            names: missing,
        });
    }
    Ok(Pose {
        name: pose.name.clone(),
        joints,
        morphs,
        ..Pose::default()
    })
}

pub fn pose(tree: &PartTree, pose: &Pose, mapping: Option<&Mapping>) -> Result<PartTree, PoseError> {
    let pose = &resolve(pose, mapping)?;
    let skeleton = posed_skeleton(tree, pose)?;
    Ok(PartTree {
        parts: tree
            .parts
            .iter()
            .map(|(path, mesh)| Ok((path.clone(), morphed(path, mesh, &pose.morphs)?)))
            .collect::<Result<_, kata_gpu::Error>>()?,
        skeleton,
        ..tree.clone()
    })
}

/// Validate a resolved pose and turn the rig once for all affected parts.
pub fn posed_skeleton(tree: &PartTree, pose: &Pose) -> Result<Option<Skeleton>, PoseError> {
    let bad: Vec<_> = pose
        .joints
        .iter()
        .filter(|(_, turn)| rotation(turn).is_none())
        .map(|(joint, _)| joint.clone())
        .collect();
    if !bad.is_empty() {
        return Err(PoseError::Turn {
            pose: pose.name.clone(),
            joints: bad,
        });
    }
    let names = tree.skeleton.as_ref().map_or(&[][..], |skeleton| &skeleton.names);
    let has_morph = |bind: &MorphBind| {
        tree.parts
            .get(&bind.part)
            .is_some_and(|mesh| mesh.morphs.iter().any(|(name, _)| *name == bind.morph))
    };
    let joints: Vec<_> = pose
        .joints
        .keys()
        .filter(|joint| !names.contains(joint))
        .cloned()
        .collect();
    let morphs: Vec<_> = pose
        .morphs
        .iter()
        .filter(|bind| !has_morph(bind))
        .map(|bind| format!("{}/{}", bind.part, bind.morph))
        .collect();
    if !joints.is_empty() || !morphs.is_empty() {
        return Err(PoseError::Unresolved {
            pose: pose.name.clone(),
            joints,
            morphs,
        });
    }
    let mut skeleton = tree.skeleton.as_ref().map(|skeleton| turned(skeleton, &pose.joints));
    if !tree.drivers.is_empty() {
        let (Some(rest), Some(posed)) = (&tree.skeleton, &mut skeleton) else {
            return Err(PoseError::Driver("joint drivers need a skeleton".into()));
        };
        if let Some(name) = pose.joints.keys().find(|name| tree.drivers.contains_key(*name)) {
            return Err(PoseError::Driver(format!("turn the source of driven joint {name}")));
        }
        driver::apply(rest, posed, &tree.drivers).map_err(PoseError::Driver)?;
    }
    Ok(skeleton)
}

#[must_use]
pub fn rotation(turn: &Turn) -> Option<Quat> {
    let axis = Vec3::from(turn.axis).try_normalize()?;
    turn.degrees
        .is_finite()
        .then(|| Quat::from_axis_angle(axis, turn.degrees.to_radians()))
}

pub fn evaluate(tree: &PartTree) -> Result<BTreeMap<SemanticPath, Column<[f32; 3]>>, kata_gpu::Error> {
    let skinning = skinning(tree);
    tree.parts
        .iter()
        .map(|(path, mesh)| Ok((path.clone(), skin_points(mesh, &skinning)?)))
        .collect()
}

/// Linear blend matrices from bind coordinates into the evaluated pose.
#[must_use]
pub fn skinning(tree: &PartTree) -> Vec<Mat4> {
    tree.skeleton.as_ref().map_or_else(Vec::new, |skeleton| {
        worlds(skeleton)
            .into_iter()
            .zip(skeleton.inverse_binds.iter())
            .map(|(world, inverse_bind)| world * matrix(inverse_bind))
            .collect()
    })
}

#[must_use]
pub fn world_matrices(skeleton: &Skeleton) -> Column<[[f32; 4]; 4]> {
    worlds(skeleton).into_iter().map(rows).collect()
}

#[must_use]
pub fn inverse_binds(skeleton: &Skeleton) -> Column<[[f32; 4]; 4]> {
    worlds(skeleton)
        .into_iter()
        .map(|world| rows(Mat4::from(Affine3A::from_mat4(world).inverse())))
        .collect()
}

#[must_use]
pub fn joint_positions(skeleton: &Skeleton) -> Vec<Vec3> {
    worlds(skeleton).iter().map(|world| world.w_axis.truncate()).collect()
}

/// -1 when the character's left joint lies at -X of its right one (it faces -Z), else 1.
#[must_use]
pub fn facing_sign(positions: &[Vec3], [left, right]: [usize; 2]) -> f32 {
    if positions[left].x < positions[right].x {
        -1.0
    } else {
        1.0
    }
}

#[must_use]
pub fn matrix(rows: &[[f32; 4]; 4]) -> Mat4 {
    Mat4::from_cols_array_2d(rows).transpose()
}

#[must_use]
pub fn rows(matrix: Mat4) -> [[f32; 4]; 4] {
    matrix.transpose().to_cols_array_2d()
}

/// The inverse of a joint's world matrix, unless its scale flattens space or it is not finite.
#[must_use]
pub fn inverted(world: Mat4) -> Option<Affine3A> {
    let inverse = Affine3A::from_mat4(world).inverse();
    (world.determinant().abs() > SINGULAR && inverse.is_finite()).then_some(inverse)
}

pub fn worlds(skeleton: &Skeleton) -> Vec<Mat4> {
    fn resolve(joint: usize, skeleton: &Skeleton, done: &mut [Option<Mat4>]) -> Mat4 {
        if let Some(world) = done[joint] {
            return world;
        }
        let local = Mat4::from_scale_rotation_translation(
            skeleton.scales[joint].into(),
            Quat::from_array(skeleton.rotations[joint]),
            skeleton.translations[joint].into(),
        );
        let world =
            usize::try_from(skeleton.parents[joint]).map_or(local, |parent| resolve(parent, skeleton, done) * local);
        done[joint] = Some(world);
        world
    }
    let mut done = vec![None; skeleton.names.len()];
    (0..done.len())
        .map(|joint| resolve(joint, skeleton, &mut done))
        .collect()
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum TurnSpace {
    #[default]
    Model,
    Local,
}

#[must_use]
pub fn turned(skeleton: &Skeleton, turns: &BTreeMap<String, Turn>) -> Skeleton {
    let rotations = turns
        .iter()
        .map(|(name, turn)| (name.clone(), rotation(turn).expect("turns checked in pose")))
        .collect();
    turned_in(skeleton, &rotations, TurnSpace::Model)
}

#[must_use]
pub fn turned_in(skeleton: &Skeleton, turns: &BTreeMap<String, Quat>, space: TurnSpace) -> Skeleton {
    let model = (space == TurnSpace::Model).then(|| worlds(skeleton));
    let rotations = skeleton
        .names
        .iter()
        .enumerate()
        .map(|(joint, name)| {
            let rest = skeleton.rotations[joint];
            turns.get(name).map_or(rest, |&turn| {
                model.as_ref().map_or_else(
                    || (Quat::from_array(rest) * turn).normalize().to_array(),
                    |frames| local(skeleton, frames, joint, turn),
                )
            })
        })
        .collect();
    Skeleton {
        bind_reference: if turns.is_empty() {
            skeleton.bind_reference.clone()
        } else {
            None
        },
        rotations,
        ..skeleton.clone()
    }
}

fn local(skeleton: &Skeleton, worlds: &[Mat4], joint: usize, turn: Quat) -> [f32; 4] {
    let parent = usize::try_from(skeleton.parents[joint]).map_or(Quat::IDENTITY, |parent| {
        let rot = kata_lib::linalg::polar_rotation(DMat3::from_mat4(worlds[parent].as_dmat4()));
        DQuat::from_mat3(&rot).normalize().as_quat()
    });
    (parent.inverse() * turn * parent * Quat::from_array(skeleton.rotations[joint]))
        .normalize()
        .to_array()
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Aimed {
    Turned(f32),
    Within(f32),
    Degenerate,
}

#[must_use]
pub fn aim(skeleton: &Skeleton, aims: &[([usize; 2], [f32; 3])], tolerance: f32) -> (Skeleton, Vec<Aimed>) {
    let mut skeleton = skeleton.clone();
    let aimed = aims
        .iter()
        .map(|&([joint, toward], direction)| {
            let worlds = worlds(&skeleton);
            let Some(from) = (worlds[toward].w_axis - worlds[joint].w_axis)
                .truncate()
                .try_normalize()
            else {
                return Aimed::Degenerate;
            };
            let arc = Quat::from_rotation_arc(from, Vec3::from(direction).normalize());
            let degrees = arc.angle_between(Quat::IDENTITY).to_degrees();
            if degrees <= tolerance {
                return Aimed::Within(degrees);
            }
            let mut rotations = skeleton.rotations.to_vec();
            rotations[joint] = local(&skeleton, &worlds, joint, arc);
            skeleton.rotations = rotations.into();
            Aimed::Turned(degrees)
        })
        .collect();
    (skeleton, aimed)
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum NormalPolicy {
    #[default]
    Transform,
    Recompute,
}

#[derive(Clone, Debug)]
pub struct Rested {
    pub tree: PartTree,
    pub results: Vec<Aimed>,
    pub left: Vec<SemanticPath>,
}

/// Keep intermediate frame nodes (such as proximal twist `{prefix}.frame`) aligned with their roll
/// source's parent orientation after a rest-pose conversion without changing any child's world matrix.
fn realign_roll_frames(rest: &Skeleton, aimed: &mut Skeleton, drivers: &BTreeMap<String, kata_model::driver::Driver>) {
    let mut seen = BTreeSet::new();
    for (target_name, drv) in drivers {
        if drv.roll.is_none() {
            continue;
        }
        let (Some(target), Some(source)) = (aimed.index(target_name), aimed.index(&drv.source)) else {
            continue;
        };
        let parent_target = aimed.parents[target];
        if parent_target < 0 || parent_target == aimed.parents[source] {
            continue;
        }
        let Ok(frame) = usize::try_from(parent_target) else {
            continue;
        };
        if !seen.insert(frame) || drivers.contains_key(&aimed.names[frame]) {
            continue;
        }
        if (Vec3::from_array(aimed.scales[frame]) - Vec3::ONE).length() > 1e-5 {
            continue;
        }
        if driver::world_rot(rest, frame).angle_between(driver::parent_world_rot(rest, source)) > 1e-4 {
            continue;
        }
        let frame_parent_world = driver::parent_world_rot(aimed, frame);
        let want_world = driver::parent_world_rot(aimed, source);
        let q_old = Quat::from_array(aimed.rotations[frame]).normalize();
        let q_new = (frame_parent_world.inverse() * want_world).normalize();
        if q_old.angle_between(q_new) < 1e-6 {
            continue;
        }
        let delta_inv = (q_old.inverse() * q_new).normalize().inverse();
        let children: Vec<usize> = aimed
            .parents
            .iter()
            .enumerate()
            .filter_map(|(idx, &parent)| (parent == parent_target).then_some(idx))
            .collect();
        let rotations = Arc::make_mut(&mut aimed.rotations);
        let translations = Arc::make_mut(&mut aimed.translations);
        rotations[frame] = q_new.to_array();
        for child in children {
            rotations[child] = (delta_inv * Quat::from_array(rotations[child])).normalize().to_array();
            translations[child] = (delta_inv * Vec3::from_array(translations[child])).to_array();
        }
    }
}

pub fn rest_to(
    tree: &PartTree,
    targets: &[([usize; 2], [f32; 3])],
    tolerance: f32,
    normals: NormalPolicy,
) -> Result<Rested, kata_gpu::Error> {
    let Some(skeleton) = &tree.skeleton else {
        return Ok(Rested {
            tree: tree.clone(),
            results: Vec::new(),
            left: Vec::new(),
        });
    };
    let (mut aimed, results) = aim(skeleton, targets, tolerance);
    let mut rested = Rested {
        tree: tree.clone(),
        results,
        left: Vec::new(),
    };
    if !rested.results.iter().any(|result| matches!(result, Aimed::Turned(_))) {
        return Ok(rested);
    }
    let driven = !tree.drivers.is_empty() && driver::apply(skeleton, &mut aimed, &tree.drivers).is_ok();
    rested.tree = bake_with_normals(
        &PartTree {
            skeleton: Some(aimed),
            ..tree.clone()
        },
        normals,
    )?;
    // After the bake, so that the skin bound to a frame node is carried by the turn it had.
    if let (true, Some(aimed)) = (driven, &mut rested.tree.skeleton) {
        realign_roll_frames(skeleton, aimed, &tree.drivers);
        aimed.inverse_binds = inverse_binds(aimed);
    }
    rested.left = tree
        .parts
        .iter()
        .filter(|(_, mesh)| mesh.joints.is_none())
        .map(|(path, _)| path.clone())
        .collect();
    Ok(rested)
}
