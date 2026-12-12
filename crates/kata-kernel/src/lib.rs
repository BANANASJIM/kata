use std::collections::BTreeMap;

use glam::{Mat4, Quat, Vec3};
use kata_model::{Column, Mesh, PartTree, SemanticPath, Skeleton};
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pose {
    pub name: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub joints: BTreeMap<SemanticPath, Turn>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub morphs: BTreeMap<String, f32>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Turn {
    pub axis: [f32; 3],
    pub degrees: f32,
}

#[derive(Debug, PartialEq, Eq, thiserror::Error)]
#[error("pose {pose} names joints {joints:?} and morphs {morphs:?} that the character lacks")]
pub struct Unresolved {
    pub pose: String,
    pub joints: Vec<SemanticPath>,
    pub morphs: Vec<String>,
}

pub fn pose(tree: &PartTree, pose: &Pose) -> Result<PartTree, Unresolved> {
    let names = tree.skeleton.as_ref().map_or(&[][..], |skeleton| &skeleton.names);
    let has_morph = |name: &String| {
        tree.parts
            .values()
            .any(|mesh| mesh.morphs.iter().any(|(m, _)| m == name))
    };
    let unresolved = Unresolved {
        pose: pose.name.clone(),
        joints: pose
            .joints
            .keys()
            .filter(|joint| !names.contains(joint))
            .cloned()
            .collect(),
        morphs: pose.morphs.keys().filter(|name| !has_morph(name)).cloned().collect(),
    };
    if !unresolved.joints.is_empty() || !unresolved.morphs.is_empty() {
        return Err(unresolved);
    }
    Ok(PartTree {
        parts: tree
            .parts
            .iter()
            .map(|(path, mesh)| (path.clone(), morphed(mesh, &pose.morphs)))
            .collect(),
        skeleton: tree.skeleton.as_ref().map(|skeleton| turned(skeleton, &pose.joints)),
        ..tree.clone()
    })
}

#[must_use]
pub fn evaluate(tree: &PartTree) -> BTreeMap<SemanticPath, Column<[f32; 3]>> {
    let skinning: Vec<Mat4> = tree.skeleton.as_ref().map_or_else(Vec::new, |skeleton| {
        worlds(skeleton)
            .into_iter()
            .zip(skeleton.inverse_binds.iter())
            .map(|(world, inverse_bind)| world * matrix(inverse_bind))
            .collect()
    });
    tree.parts
        .iter()
        .map(|(path, mesh)| (path.clone(), skinned(mesh, &skinning)))
        .collect()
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

fn turned(skeleton: &Skeleton, turns: &BTreeMap<SemanticPath, Turn>) -> Skeleton {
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
                let turn = Quat::from_axis_angle(Vec3::from(turn.axis).normalize(), turn.degrees.to_radians());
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

fn morphed(mesh: &Mesh, weights: &BTreeMap<String, f32>) -> Mesh {
    let active: Vec<_> = mesh
        .morphs
        .iter()
        .filter_map(|(name, morph)| Some((weights.get(name).copied()?, morph)))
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

fn skinned(mesh: &Mesh, skinning: &[Mat4]) -> Column<[f32; 3]> {
    let (Some(joints), Some(weights)) = (&mesh.joints, &mesh.weights) else {
        return mesh.positions.clone();
    };
    mesh.positions
        .iter()
        .zip(joints.iter().zip(weights.iter()))
        .map(|(&point, (joints, weights))| {
            joints
                .iter()
                .zip(weights)
                .map(|(&joint, &weight)| skinning[usize::from(joint)].transform_point3(point.into()) * weight)
                .sum::<Vec3>()
                .to_array()
        })
        .collect()
}
