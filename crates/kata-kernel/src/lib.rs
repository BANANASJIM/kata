pub mod weights;
pub mod skin;
pub mod strip;

use std::collections::BTreeMap;

use glam::{Mat4, Quat, Vec3};
use kata_model::{Column, Mesh, MorphBind, PartTree, SemanticPath, Skeleton};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pose {
    pub name: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub joints: BTreeMap<String, Turn>,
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
}

pub fn pose(tree: &PartTree, pose: &Pose) -> Result<PartTree, PoseError> {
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
    Ok(PartTree {
        parts: tree
            .parts
            .iter()
            .map(|(path, mesh)| (path.clone(), morphed(path, mesh, &pose.morphs)))
            .collect(),
        skeleton: tree.skeleton.as_ref().map(|skeleton| turned(skeleton, &pose.joints)),
        ..tree.clone()
    })
}

fn rotation(turn: &Turn) -> Option<Quat> {
    let axis = Vec3::from(turn.axis).try_normalize()?;
    turn.degrees
        .is_finite()
        .then(|| Quat::from_axis_angle(axis, turn.degrees.to_radians()))
}

#[must_use]
pub fn evaluate(tree: &PartTree) -> BTreeMap<SemanticPath, Column<[f32; 3]>> {
    let skinning = skinning(tree);
    tree.parts
        .iter()
        .map(|(path, mesh)| {
            (
                path.clone(),
                skinned(mesh, &mesh.positions, &skinning, Mat4::transform_point3),
            )
        })
        .collect()
}

#[must_use]
pub fn evaluate_normals(tree: &PartTree) -> BTreeMap<SemanticPath, Column<[f32; 3]>> {
    let skinning = skinning(tree);
    tree.parts
        .iter()
        .filter_map(|(path, mesh)| {
            let normals = mesh.normals.as_ref()?;
            Some((path.clone(), skinned(mesh, normals, &skinning, Mat4::transform_vector3)))
        })
        .collect()
}

fn skinning(tree: &PartTree) -> Vec<Mat4> {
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
    worlds(skeleton)
        .into_iter()
        .map(|world| world.transpose().to_cols_array_2d())
        .collect()
}

#[must_use]
pub fn carry(points: &[[f32; 3]], from: &[[f32; 4]; 4], to: &[[f32; 4]; 4]) -> Column<[f32; 3]> {
    let motion = matrix(to) * matrix(from).inverse();
    points
        .iter()
        .map(|&point| motion.transform_point3(point.into()).to_array())
        .collect()
}

fn matrix(rows: &[[f32; 4]; 4]) -> Mat4 {
    Mat4::from_cols_array_2d(rows).transpose()
}

fn worlds(skeleton: &Skeleton) -> Vec<Mat4> {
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

fn turned(skeleton: &Skeleton, turns: &BTreeMap<String, Turn>) -> Skeleton {
    let worlds = worlds(skeleton);
    let rotations = skeleton
        .names
        .iter()
        .enumerate()
        .map(|(joint, name)| {
            let local = skeleton.rotations[joint];
            turns.get(name).map_or(local, |turn| {
                let parent = usize::try_from(skeleton.parents[joint]).map_or(Quat::IDENTITY, |parent| {
                    worlds[parent].to_scale_rotation_translation().1
                });
                let turn = rotation(turn).expect("turns checked in pose");
                (parent.inverse() * turn * parent * Quat::from_array(local))
                    .normalize()
                    .to_array()
            })
        })
        .collect();
    Skeleton {
        rotations,
        ..skeleton.clone()
    }
}

fn morphed(path: &SemanticPath, mesh: &Mesh, binds: &[MorphBind]) -> Mesh {
    let active: Vec<_> = binds
        .iter()
        .filter(|bind| bind.part == *path)
        .filter_map(|bind| {
            let (_, morph) = mesh.morphs.iter().find(|(name, _)| *name == bind.morph)?;
            Some((bind.weight, morph))
        })
        .collect();
    if active.is_empty() {
        return mesh.clone();
    }
    let blend = |base: &[[f32; 3]], delta: fn(&kata_model::Morph) -> Option<&Column<[f32; 3]>>| -> Column<[f32; 3]> {
        base.iter()
            .enumerate()
            .map(|(vertex, &value)| {
                active
                    .iter()
                    .filter_map(|(weight, morph)| Some(Vec3::from(delta(morph)?[vertex]) * *weight))
                    .fold(Vec3::from(value), |sum, step| sum + step)
                    .to_array()
            })
            .collect()
    };
    Mesh {
        positions: blend(&mesh.positions, |morph| Some(&morph.positions)),
        normals: mesh
            .normals
            .as_ref()
            .map(|normals| blend(normals, |morph| morph.normals.as_ref())),
        ..mesh.clone()
    }
}

fn skinned(mesh: &Mesh, values: &[[f32; 3]], skinning: &[Mat4], apply: fn(&Mat4, Vec3) -> Vec3) -> Column<[f32; 3]> {
    let (Some(joints), Some(weights)) = (&mesh.joints, &mesh.weights) else {
        return values.into();
    };
    values
        .iter()
        .zip(joints.iter().zip(weights.iter()))
        .map(|(&value, (joints, weights))| {
            joints
                .iter()
                .zip(weights)
                .map(|(&joint, &weight)| apply(&skinning[usize::from(joint)], value.into()) * weight)
                .sum::<Vec3>()
                .to_array()
        })
        .collect()
}
