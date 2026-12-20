//! Pure algorithms shared across domains: posing, skin weight fitting, fields, curves, least squares, resampling. No domain rules.
pub mod corrective;
pub mod curves;
pub mod driver;
pub mod fair;
pub mod field;
pub mod fit;
pub mod fold;
pub mod gpu;
pub mod graph;
pub mod hinge;
pub mod joints;
pub mod laplacian;
mod lbs;
use lbs::skinned;
pub mod least_squares;
pub mod report;
pub mod resample;
pub mod skeleton;
pub mod spec;
pub mod surface;
pub mod weights;

use std::collections::BTreeMap;
use std::convert::Infallible;

use glam::{Affine3A, Mat3, Mat4, Quat, Vec3};
use kata_model::{Attribute, Column, Mapping, Mesh, Morph, MorphBind, PartTree, SemanticPath, Skeleton, Values};
use serde::{Deserialize, Serialize};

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
    if !tree.relations.drivers.is_empty() {
        let (Some(rest), Some(posed)) = (&tree.skeleton, &mut skeleton) else {
            return Err(PoseError::Driver("joint drivers need a skeleton".into()));
        };
        if let Some(name) = pose
            .joints
            .keys()
            .find(|name| tree.relations.drivers.contains_key(*name))
        {
            return Err(PoseError::Driver(format!("turn the source of driven joint {name}")));
        }
        driver::apply(rest, posed, &tree.relations.drivers).map_err(PoseError::Driver)?;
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

pub fn evaluate_normals(tree: &PartTree) -> Result<BTreeMap<SemanticPath, Column<[f32; 3]>>, kata_gpu::Error> {
    let skinning = skinning(tree);
    tree.parts
        .iter()
        .filter_map(|(path, mesh)| {
            let normals = mesh.normals.as_ref()?;
            Some(skinned(mesh, normals, &normal_matrices(&skinning), 0.).map(|skinned| (path.clone(), skinned)))
        })
        .collect()
}

#[must_use]
pub fn normal_matrices(skinning: &[Mat4]) -> Vec<Mat4> {
    skinning
        .iter()
        .map(|matrix| Mat4::from_mat3(Mat3::from_mat4(*matrix).inverse().transpose()))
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
pub fn carry(points: &[[f32; 3]], from: &[[f32; 4]; 4], to: &[[f32; 4]; 4]) -> Column<[f32; 3]> {
    let motion = matrix(to) * matrix(from).inverse();
    points
        .iter()
        .map(|&point| motion.transform_point3(point.into()).to_array())
        .collect()
}

#[must_use]
pub fn matrix(rows: &[[f32; 4]; 4]) -> Mat4 {
    Mat4::from_cols_array_2d(rows).transpose()
}

#[must_use]
pub fn rows(matrix: Mat4) -> [[f32; 4]; 4] {
    matrix.transpose().to_cols_array_2d()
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

#[must_use]
pub fn turned(skeleton: &Skeleton, turns: &BTreeMap<String, Turn>) -> Skeleton {
    let worlds = worlds(skeleton);
    let rotations = skeleton
        .names
        .iter()
        .enumerate()
        .map(|(joint, name)| {
            turns.get(name).map_or(skeleton.rotations[joint], |turn| {
                local(skeleton, &worlds, joint, rotation(turn).expect("turns checked in pose"))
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
        worlds[parent].to_scale_rotation_translation().1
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

#[derive(Clone, Debug)]
pub struct Rested {
    pub tree: PartTree,
    pub results: Vec<Aimed>,
    pub carried: Vec<SemanticPath>,
    pub left: Vec<SemanticPath>,
}

/// Aims the skeleton and bakes the result into the meshes. Unskinned parts rigidly attached to a moved joint move
/// with it; the other unskinned parts are listed in `left`.
pub fn rest_to(tree: &PartTree, targets: &[([usize; 2], [f32; 3])], tolerance: f32) -> Result<Rested, kata_gpu::Error> {
    let Some(skeleton) = &tree.skeleton else {
        return Ok(Rested {
            tree: tree.clone(),
            results: Vec::new(),
            carried: Vec::new(),
            left: Vec::new(),
        });
    };
    let (aimed, results) = aim(skeleton, targets, tolerance);
    let mut rested = Rested {
        tree: tree.clone(),
        results,
        carried: Vec::new(),
        left: Vec::new(),
    };
    if !rested.results.iter().any(|result| matches!(result, Aimed::Turned(_))) {
        return Ok(rested);
    }
    let before = worlds(skeleton);
    let after = worlds(&aimed);
    rested.tree = bake(&PartTree {
        skeleton: Some(aimed),
        ..tree.clone()
    })?;
    for (path, mesh) in tree.parts.iter().filter(|(_, mesh)| mesh.joints.is_none()) {
        let joint = tree
            .relations
            .rigid_attachments
            .iter()
            .find(|attachment| attachment.part == *path)
            .and_then(|attachment| skeleton.index(&attachment.joint))
            .filter(|&joint| before[joint] != after[joint]);
        let Some(joint) = joint else {
            rested.left.push(path.clone());
            continue;
        };
        let motion = after[joint] * before[joint].inverse();
        let moved = Mesh {
            positions: mesh
                .positions
                .iter()
                .map(|&point| motion.transform_point3(point.into()).to_array())
                .collect(),
            normals: mesh.normals.as_ref().map(|normals| {
                normals
                    .iter()
                    .map(|&normal| motion.transform_vector3(normal.into()).normalize_or_zero().to_array())
                    .collect()
            }),
            ..mesh.clone()
        };
        rested.tree.parts.insert(path.clone(), moved);
        rested.carried.push(path.clone());
    }
    Ok(rested)
}

fn unit_normals(values: &[[f32; 3]]) -> Column<[f32; 3]> {
    values
        .iter()
        .map(|&v| Vec3::from(v).normalize_or_zero().to_array())
        .collect()
}

fn transformed<E>(
    mesh: &Mesh,
    positions: Column<[f32; 3]>,
    vector: impl Fn(&[[f32; 3]]) -> Result<Column<[f32; 3]>, E>,
    normal: impl Fn(&[[f32; 3]]) -> Result<Column<[f32; 3]>, E>,
) -> Result<Mesh, E> {
    let morphs = mesh
        .morphs
        .iter()
        .map(|(name, morph)| {
            let morph = Morph {
                positions: vector(&morph.positions)?,
                normals: morph.normals.as_deref().map(&normal).transpose()?,
            };
            Ok((name.clone(), morph))
        })
        .collect::<Result<_, E>>()?;
    Ok(Mesh {
        positions,
        normals: mesh
            .normals
            .as_deref()
            .map(|v| normal(v).map(|n| unit_normals(&n)))
            .transpose()?,
        morphs,
        ..mesh.clone()
    })
}

#[must_use]
pub fn affine_mesh(mesh: &Mesh, motion: Mat4) -> Mesh {
    if motion == Mat4::IDENTITY {
        return mesh.clone();
    }
    let linear = Mat3::from_mat4(motion);
    let inverse = linear.inverse().transpose();
    let map = |m: Mat3, values: &[[f32; 3]]| values.iter().map(|&v| (m * Vec3::from(v)).to_array()).collect();
    let positions = mesh
        .positions
        .iter()
        .map(|&p| motion.transform_point3(p.into()).to_array())
        .collect();
    transformed(mesh, positions, |v| Ok(map(linear, v)), |v| Ok(map(inverse, v)))
        .unwrap_or_else(|never: Infallible| match never {})
}

pub fn bake_mesh(mesh: &Mesh, skinning: &[Mat4], turning: &[Mat4]) -> Result<Mesh, kata_gpu::Error> {
    transformed(
        mesh,
        skin_points(mesh, skinning)?,
        |values| skinned(mesh, values, skinning, 0.),
        |values| skinned(mesh, values, turning, 0.),
    )
}

pub fn bake(tree: &PartTree) -> Result<PartTree, kata_gpu::Error> {
    let skinning = skinning(tree);
    let turning = normal_matrices(&skinning);
    let parts = tree
        .parts
        .iter()
        .map(|(path, mesh)| {
            if mesh.joints.is_none() || mesh.weights.is_none() {
                return Ok((path.clone(), mesh.clone()));
            }
            Ok((path.clone(), bake_mesh(mesh, &skinning, &turning)?))
        })
        .collect::<Result<_, kata_gpu::Error>>()?;
    Ok(PartTree {
        parts,
        skeleton: tree.skeleton.as_ref().map(|skeleton| Skeleton {
            bind_reference: None,
            inverse_binds: worlds(skeleton)
                .into_iter()
                .map(|world| {
                    Mat4::from(Affine3A::from_mat4(world).inverse())
                        .transpose()
                        .to_cols_array_2d()
                })
                .collect(),
            ..skeleton.clone()
        }),
        ..tree.clone()
    })
}

pub fn morphed(path: &SemanticPath, mesh: &Mesh, binds: &[MorphBind]) -> Result<Mesh, kata_gpu::Error> {
    let active: Vec<_> = binds
        .iter()
        .filter(|bind| bind.part == *path)
        .filter_map(|bind| {
            let (_, morph) = mesh.morphs.iter().find(|(name, _)| *name == bind.morph)?;
            Some((bind.weight, morph))
        })
        .collect();
    blend_mesh(mesh, &active)
}
pub fn morph_positions(mesh: &Mesh, weights: &BTreeMap<String, f32>) -> Result<Mesh, kata_gpu::Error> {
    let active: Vec<_> = mesh
        .morphs
        .iter()
        .filter_map(|(name, m)| Some((*weights.get(name)?, m)))
        .collect();
    blend_mesh(mesh, &active)
}
fn blend_mesh(mesh: &Mesh, active: &[(f32, &Morph)]) -> Result<Mesh, kata_gpu::Error> {
    if active.is_empty() {
        return Ok(mesh.clone());
    }
    let blend = |base: &[[f32; 3]], delta: fn(&kata_model::Morph) -> Option<&Column<[f32; 3]>>| {
        lbs::morph(
            base,
            active
                .iter()
                .filter_map(|(weight, morph)| Some((*weight, delta(morph)?))),
        )
        .map_err(kata_gpu::Error)
    };
    Ok(Mesh {
        positions: blend(&mesh.positions, |morph| Some(&morph.positions))?,
        normals: mesh
            .normals
            .as_ref()
            .map(|normals| blend(normals, |morph| morph.normals.as_ref()))
            .transpose()?,
        ..mesh.clone()
    })
}

pub fn skin_points(mesh: &Mesh, matrices: &[Mat4]) -> Result<Column<[f32; 3]>, kata_gpu::Error> {
    skinned(mesh, &mesh.positions, matrices, 1.)
}

/// Carry extra bind-space directions through the same skin as the mesh, leaving scalar and UV data alone.
pub fn skin_directions(tree: &mut PartTree, normals: &[&str], tangents: &[&str]) -> Result<(), kata_gpu::Error> {
    let matrices = skinning(tree);
    if matrices.is_empty() {
        return Ok(());
    }
    let inverse = normal_matrices(&matrices);
    for mesh in tree.parts.values_mut() {
        for name in normals.iter().chain(tangents) {
            let Some(floats) = mesh
                .attributes
                .get(*name)
                .filter(|a| a.width == 3)
                .and_then(Attribute::as_floats)
            else {
                continue;
            };
            let transforms = if normals.contains(name) { &inverse } else { &matrices };
            let values = skinned(mesh, floats.as_chunks::<3>().0, transforms, 0.)?;
            mesh.attributes.get_mut(*name).expect("direction").values = Values::F32(values.as_flattened().into());
        }
    }
    Ok(())
}

pub fn skin_mesh(mesh: &Mesh, matrices: &[Mat4], bake: bool) -> Result<Mesh, kata_gpu::Error> {
    let turning = normal_matrices(matrices);
    let normal = |values: &[[f32; 3]]| skinned(mesh, values, &turning, 0.).map(|n| unit_normals(&n));
    let mut out = if bake {
        bake_mesh(mesh, matrices, &turning)?
    } else {
        Mesh {
            positions: skin_points(mesh, matrices)?,
            normals: mesh.normals.as_deref().map(normal).transpose()?,
            ..mesh.clone()
        }
    };
    if let Some(attr) = out.attributes.get_mut("outline_normal")
        && attr.width == 3
        && let Some(data) = attr.as_floats()
    {
        let values = normal(data.as_chunks::<3>().0)?;
        attr.values = Values::F32(values.as_flattened().into());
    }
    Ok(out)
}
