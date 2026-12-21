//! Pure algorithms shared across domains: posing, skin weight fitting, fields, curves, least squares, resampling. No domain rules.
pub mod corrective;
pub mod curves;
pub mod driver;
pub mod fair;
pub mod field;
pub mod fit;
pub mod fold;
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
pub mod tet;
pub mod weights;

use std::collections::{BTreeMap, HashMap};

use glam::{Affine3A, DVec3, Mat3, Mat4, Quat, Vec3};
use kata_model::{Column, Level, Mapping, Mesh, Morph, MorphBind, PartTree, SemanticPath, Skeleton, Values};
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
        let rot = field::polar_rotation(glam::DMat3::from_mat4(worlds[parent].as_dmat4()));
        glam::DQuat::from_mat3(&rot).normalize().as_quat()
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
    let (aimed, results) = aim(skeleton, targets, tolerance);
    let mut rested = Rested {
        tree: tree.clone(),
        results,
        left: Vec::new(),
    };
    if !rested.results.iter().any(|result| matches!(result, Aimed::Turned(_))) {
        return Ok(rested);
    }
    rested.tree = bake_with_normals(
        &PartTree {
            skeleton: Some(aimed),
            ..tree.clone()
        },
        normals,
    )?;
    rested.left = tree
        .parts
        .iter()
        .filter(|(_, mesh)| mesh.joints.is_none())
        .map(|(path, _)| path.clone())
        .collect();
    Ok(rested)
}

fn unit_normals(values: &[[f32; 3]]) -> Column<[f32; 3]> {
    values
        .iter()
        .map(|&v| Vec3::from(v).normalize_or_zero().to_array())
        .collect()
}

/// Angle-weighted smooth unit vertex normals over polygons, welded across equal 3D positions.
#[must_use]
pub fn smooth_vertex_normals(mesh: &Mesh) -> Column<[f32; 3]> {
    let n = mesh.positions.len();
    if n == 0 {
        return Column::from([]);
    }
    let key = |p: [f32; 3]| p.map(|c| (c + 0.0_f32).to_bits());
    let mut groups: HashMap<[u32; 3], usize> = HashMap::with_capacity(n);
    let mut group_of = Vec::with_capacity(n);
    for &p in mesh.positions.iter() {
        let next = groups.len();
        group_of.push(*groups.entry(key(p)).or_insert(next));
    }
    let mut sums = vec![DVec3::ZERO; groups.len()];
    let mut fallback: Vec<Option<DVec3>> = vec![None; n];
    for poly in mesh.polygons() {
        let corners = &poly.corners;
        let k = corners.len();
        if k < 3 {
            continue;
        }
        let p0 = Vec3::from(mesh.positions[corners[0] as usize]).as_dvec3();
        let mut face_cross = DVec3::ZERO;
        for i in 0..k {
            let p_cur = Vec3::from(mesh.positions[corners[i] as usize]).as_dvec3();
            let p_next = Vec3::from(mesh.positions[corners[(i + 1) % k] as usize]).as_dvec3();
            face_cross += (p_cur - p0).cross(p_next - p0);
        }
        let Some(face_normal) = face_cross.try_normalize() else {
            continue;
        };
        for i in 0..k {
            let prev = corners[(i + k - 1) % k] as usize;
            let cur = corners[i] as usize;
            let next = corners[(i + 1) % k] as usize;
            let p_prev = Vec3::from(mesh.positions[prev]).as_dvec3();
            let p_cur = Vec3::from(mesh.positions[cur]).as_dvec3();
            let p_next = Vec3::from(mesh.positions[next]).as_dvec3();
            let e_next = p_next - p_cur;
            let e_prev = p_prev - p_cur;
            let angle = e_next.cross(e_prev).length().atan2(e_next.dot(e_prev));
            sums[group_of[cur]] += face_normal * angle;
            fallback[cur].get_or_insert(face_normal);
        }
    }
    (0..n)
        .map(|v| {
            sums[group_of[v]]
                .try_normalize()
                .or(fallback[v])
                .map(DVec3::as_vec3)
                .or_else(|| mesh.normals.as_deref().and_then(|ns| Vec3::from(ns[v]).try_normalize()))
                .unwrap_or(Vec3::Z)
                .to_array()
        })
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

fn transform_normal_attributes(
    mesh: &Mesh,
    out: &mut Mesh,
    skinning: &[Mat4],
    turning: &[Mat4],
) -> Result<(), kata_gpu::Error> {
    let normal = |values: &[[f32; 3]]| skinned(mesh, values, turning, 0.).map(|n| unit_normals(&n));
    for (name, level) in [("outline_normal", Level::Point), ("shading_normal", Level::Corner)] {
        if let Some(attr) = out.attributes.get_mut(name)
            && attr.level == level
            && attr.width == 3
            && let Some(data) = attr.as_floats()
        {
            let values = normal(data.as_chunks::<3>().0)?;
            attr.values = Values::F32(values.as_flattened().into());
        }
    }
    let tangent = |values: &[[f32; 3]]| skinned(mesh, values, skinning, 0.).map(|t| unit_normals(&t));
    for name in ["tangent", "TANGENT"] {
        if let Some(attr) = out.attributes.get_mut(name)
            && matches!(attr.level, Level::Corner | Level::Point)
            && let Some(data) = attr.as_floats()
        {
            if attr.width == 3 {
                let values = tangent(data.as_chunks::<3>().0)?;
                attr.values = Values::F32(values.as_flattened().into());
            } else if attr.width == 4 {
                let rows = data.as_chunks::<4>().0;
                let xyz: Vec<[f32; 3]> = rows.iter().map(|&[x, y, z, _]| [x, y, z]).collect();
                let turned = tangent(&xyz)?;
                let combined: Vec<[f32; 4]> = turned
                    .iter()
                    .zip(rows.iter())
                    .map(|(&[x, y, z], &[_, _, _, w])| [x, y, z, w])
                    .collect();
                attr.values = Values::F32(combined.as_flattened().into());
            }
        }
    }
    Ok(())
}

pub fn bake_mesh(mesh: &Mesh, skinning: &[Mat4], turning: &[Mat4]) -> Result<Mesh, kata_gpu::Error> {
    bake_mesh_with_normals(mesh, skinning, turning, NormalPolicy::Transform)
}

pub fn bake_mesh_with_normals(
    mesh: &Mesh,
    skinning: &[Mat4],
    turning: &[Mat4],
    normals: NormalPolicy,
) -> Result<Mesh, kata_gpu::Error> {
    if normals == NormalPolicy::Transform || mesh.indices.is_empty() {
        let mut out = transformed(
            mesh,
            skin_points(mesh, skinning)?,
            |values| skinned(mesh, values, skinning, 0.),
            |values| skinned(mesh, values, turning, 0.),
        )?;
        transform_normal_attributes(mesh, &mut out, skinning, turning)?;
        return Ok(out);
    }
    let positions = skin_points(mesh, skinning)?;
    let base_mesh = Mesh {
        positions: positions.clone(),
        ..mesh.clone()
    };
    let base_normals = smooth_vertex_normals(&base_mesh);
    let morphs = mesh
        .morphs
        .iter()
        .map(|(name, morph)| {
            let morph_positions = skinned(mesh, &morph.positions, skinning, 0.)?;
            let morph_normals = morph.normals.is_some().then(|| {
                let morphed_positions: Column<[f32; 3]> = positions
                    .iter()
                    .zip(morph_positions.iter())
                    .map(|(&p, &d)| (Vec3::from(p) + Vec3::from(d)).to_array())
                    .collect();
                let morphed_mesh = Mesh {
                    positions: morphed_positions,
                    indices: mesh.indices.clone(),
                    polygon_sizes: mesh.polygon_sizes.clone(),
                    ..Mesh::default()
                };
                let morphed_normals = smooth_vertex_normals(&morphed_mesh);
                morphed_normals
                    .iter()
                    .zip(base_normals.iter())
                    .map(|(&mn, &bn)| (Vec3::from(mn) - Vec3::from(bn)).to_array())
                    .collect()
            });
            Ok((
                name.clone(),
                Morph {
                    positions: morph_positions,
                    normals: morph_normals,
                },
            ))
        })
        .collect::<Result<_, kata_gpu::Error>>()?;
    Ok(Mesh {
        positions,
        normals: Some(base_normals),
        morphs,
        ..mesh.clone()
    })
}

pub fn bake(tree: &PartTree) -> Result<PartTree, kata_gpu::Error> {
    bake_with_normals(tree, NormalPolicy::Transform)
}

pub fn bake_with_normals(tree: &PartTree, normals: NormalPolicy) -> Result<PartTree, kata_gpu::Error> {
    let skinning = skinning(tree);
    let turning = normal_matrices(&skinning);
    let parts = tree
        .parts
        .iter()
        .map(|(path, mesh)| {
            if mesh.joints.is_none() || mesh.weights.is_none() {
                return Ok((path.clone(), mesh.clone()));
            }
            Ok((
                path.clone(),
                bake_mesh_with_normals(mesh, &skinning, &turning, normals)?,
            ))
        })
        .collect::<Result<_, kata_gpu::Error>>()?;
    Ok(PartTree {
        parts,
        skeleton: tree.skeleton.as_ref().map(|skeleton| Skeleton {
            bind_reference: None,
            inverse_binds: inverse_binds(skeleton),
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

pub fn skin_mesh(mesh: &Mesh, matrices: &[Mat4], bake: bool) -> Result<Mesh, kata_gpu::Error> {
    let turning = normal_matrices(matrices);
    if bake {
        return bake_mesh(mesh, matrices, &turning);
    }
    let normal = |values: &[[f32; 3]]| skinned(mesh, values, &turning, 0.).map(|n| unit_normals(&n));
    let mut out = Mesh {
        positions: skin_points(mesh, matrices)?,
        normals: mesh.normals.as_deref().map(normal).transpose()?,
        ..mesh.clone()
    };
    transform_normal_attributes(mesh, &mut out, matrices, &turning)?;
    Ok(out)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use glam::{Mat4, Quat};
    use kata_model::{Attribute, Carry, Level, Mesh, Skeleton, Values};

    use super::{NormalPolicy, Turn, bake_mesh_with_normals, normal_matrices, turned};

    #[test]
    fn turned_handles_mirrored_and_zero_scale_parent_without_panicking() {
        for parent_scale in [[-1.0, 1.0, 1.0], [0.0, 1.0, 1.0]] {
            let skeleton = Skeleton {
                names: vec!["root".into(), "child".into()].into(),
                parents: vec![-1, 0].into(),
                translations: vec![[0.0; 3], [0.0, 1.0, 0.0]].into(),
                rotations: vec![[0.0, 0.0, 0.0, 1.0]; 2].into(),
                scales: vec![parent_scale, [1.0; 3]].into(),
                inverse_binds: vec![Mat4::IDENTITY.to_cols_array_2d(); 2].into(),
                bind_reference: None,
            };
            let turns = BTreeMap::from([(
                "child".to_owned(),
                Turn {
                    axis: [0.0, 0.0, 1.0],
                    degrees: 45.0,
                },
            )]);
            let out = turned(&skeleton, &turns);
            assert!(out.rotations[1].iter().all(|v| v.is_finite()));
            assert!((Quat::from_array(out.rotations[1]).length() - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn bake_mesh_with_normals_rotates_shading_and_outline_normals_on_transform_policy() {
        let mut mesh = Mesh {
            positions: vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]].into(),
            indices: vec![[0, 1, 2]].into(),
            normals: Some(vec![[1.0, 0.0, 0.0]; 3].into()),
            ..Mesh::default()
        };
        let (joints, weights) = kata_model::skin_columns(vec![vec![(0, 1.0)]; 3], 1);
        mesh.joints = Some(joints);
        mesh.weights = Some(weights);
        mesh.attributes.insert(
            "outline_normal".into(),
            Attribute {
                level: Level::Point,
                carry: Carry::Linear,
                width: 3,
                values: Values::F32(vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0].into()),
                edges: None,
            },
        );
        mesh.attributes.insert(
            "shading_normal".into(),
            Attribute {
                level: Level::Corner,
                carry: Carry::Linear,
                width: 3,
                values: Values::F32(vec![0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0].into()),
                edges: None,
            },
        );
        let rot = Mat4::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let turning = normal_matrices(&[rot]);
        let Ok(baked) = bake_mesh_with_normals(&mesh, &[rot], &turning, NormalPolicy::Transform) else {
            return; // skip GPU execution on headless builds without a wgpu adapter
        };
        let outline = baked.attributes["outline_normal"].as_floats().expect("floats");
        let shading = baked.attributes["shading_normal"].as_floats().expect("floats");
        assert!((outline[0]).abs() < 1e-5 && (outline[1] - 1.0).abs() < 1e-5);
        assert!((shading[0] + 1.0).abs() < 1e-5 && (shading[1]).abs() < 1e-5);
    }

    #[test]
    fn bake_mesh_with_normals_rotates_tangent_xyz_and_preserves_w_sign() {
        let mut mesh = Mesh {
            positions: vec![[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]].into(),
            indices: vec![[0, 1, 2]].into(),
            normals: Some(vec![[0.0, 0.0, 1.0]; 3].into()),
            ..Mesh::default()
        };
        let (joints, weights) = kata_model::skin_columns(vec![vec![(0, 1.0)]; 3], 1);
        mesh.joints = Some(joints);
        mesh.weights = Some(weights);
        mesh.attributes.insert(
            "tangent".into(),
            Attribute {
                level: Level::Corner,
                carry: Carry::Linear,
                width: 3,
                values: Values::F32(vec![1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0].into()),
                edges: None,
            },
        );
        mesh.attributes.insert(
            "TANGENT".into(),
            Attribute {
                level: Level::Corner,
                carry: Carry::Linear,
                width: 4,
                values: Values::F32(vec![0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0, 0.0, 1.0, 0.0, -1.0].into()),
                edges: None,
            },
        );
        let rot = Mat4::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let turning = normal_matrices(&[rot]);
        let Ok(baked) = bake_mesh_with_normals(&mesh, &[rot], &turning, NormalPolicy::Transform) else {
            return;
        };
        let tan3 = baked.attributes["tangent"].as_floats().expect("floats");
        assert!((tan3[0]).abs() < 1e-5 && (tan3[1] - 1.0).abs() < 1e-5 && (tan3[2]).abs() < 1e-5);
        let tan4 = baked.attributes["TANGENT"].as_floats().expect("floats");
        assert!((tan4[0] + 1.0).abs() < 1e-5 && (tan4[1]).abs() < 1e-5 && (tan4[3] + 1.0).abs() < 1e-5);
    }
}
