//! Turn a resolved gaze pose into a glTF target in the exported bind frame.
use std::collections::BTreeMap;

use glam::{Mat4, Vec3};
use kata_kernel::{NormalPolicy, Pose, Turn, corrective, morphed, posed_skeleton, skin_mesh, skinning};
use kata_model::{Column, Mesh, Morph, MorphBind, PartTree, SemanticPath, smooth_vertex_normals};

use crate::{Error, Kind, Manifest, ShadingNormalPolicy, entry, invalid, map_part_normals};

#[derive(Default)]
pub struct Source {
    pub tree: PartTree,
    pub normals: NormalPolicy,
    pub shading_normals: ShadingNormalPolicy,
}

struct Skin {
    rest: Vec<Mat4>,
    endpoint: Vec<Mat4>,
    moving: Vec<bool>,
}

impl Skin {
    fn new(tree: &PartTree, source: &PartTree, pose: &Pose) -> Result<Self, Error> {
        let mut posed = PartTree {
            skeleton: posed_skeleton(tree, pose).map_err(|err| Error::Input(err.to_string()))?,
            ..PartTree::default()
        };
        let rest = skinning(tree);
        let moving = rest.iter().zip(skinning(&posed)).map(|(a, b)| *a != b).collect();
        // Rest conversion can rebind the whole rig. Apply the final joint transforms
        // to the original bind geometry once: two blends do not compose per joint.
        if let (Some(skeleton), Some(original)) = (&mut posed.skeleton, &source.skeleton) {
            skeleton.inverse_binds.clone_from(&original.inverse_binds);
        }
        Ok(Self {
            rest,
            endpoint: skinning(&posed),
            moving,
        })
    }

    fn influenced(&self, mesh: &Mesh) -> Vec<bool> {
        let (Some(joints), Some(weights)) = (&mesh.joints, &mesh.weights) else {
            return Vec::new();
        };
        joints
            .iter()
            .zip(weights.iter())
            .map(|(row, weights)| {
                row.iter()
                    .zip(weights)
                    .any(|(&joint, &weight)| weight != 0. && self.moving.get(usize::from(joint)) == Some(&true))
            })
            .collect()
    }
}

impl Source {
    fn original(&self, path: &SemanticPath) -> (Mesh, NormalPolicy) {
        let mut mesh = self.tree.parts[path].clone();
        let policy = if self.shading_normals == ShadingNormalPolicy::BakeToNormal
            && mesh.vertex_column("shading_normal").is_some()
        {
            NormalPolicy::Transform
        } else if mesh.normals.is_none() {
            NormalPolicy::Recompute
        } else {
            self.normals
        };
        if policy == NormalPolicy::Transform {
            map_part_normals(path, &mut mesh, self.shading_normals, &mut Manifest::new());
        }
        (mesh, policy)
    }
}

fn normal_delta(
    mesh: &Mesh,
    rest: &[Mat4],
    end: &[[f32; 3]],
    retained: &[(f32, &[[f32; 3]])],
) -> Result<Column<[f32; 3]>, Error> {
    // The viewer multiplies a direction by the blended rest skin after adding
    // NORMAL targets. Only explicit normal deltas contribute to that sum.
    let pulled = corrective::unskin(rest, mesh, end).map_err(Error::Input)?;
    let base = mesh.normals.as_ref().expect("exported normals");
    let mut delta: Vec<_> = pulled
        .iter()
        .zip(base.iter())
        .map(|(&n, &b)| Vec3::from(n).normalize_or_zero() - Vec3::from(b))
        .collect();
    for &(weight, normals) in retained {
        for (d, &n) in delta.iter_mut().zip(normals) {
            *d -= Vec3::from(n) * weight;
        }
    }
    Ok(delta.into_iter().map(|v| v.to_array()).collect())
}

fn target(
    mesh: &mut Mesh,
    path: &SemanticPath,
    pose: &Pose,
    source: &Source,
    skin: &Skin,
    retained: &mut Vec<MorphBind>,
) -> Result<Option<Morph>, Error> {
    let moving = skin.influenced(mesh);
    let turns = moving.contains(&true);
    if !turns && !pose.morphs.iter().any(|b| b.part == *path && b.weight != 0.) {
        return Ok(None);
    }
    // A morph on turning vertices must itself turn. Keep independent binds (e.g. strokes)
    // and fold signed corrections into the unit-weight target.
    let mut retained_normals = Vec::new();
    let mut folded = false;
    retained.retain(|bind| {
        if bind.part != *path {
            return true;
        }
        let (_, morph) = mesh
            .morphs
            .iter()
            .find(|(name, _)| name == &bind.morph)
            .expect("resolved pose");
        let moves = morph
            .positions
            .iter()
            .zip(&moving)
            .any(|(delta, &turns)| turns && delta.iter().any(|&x| x != 0.));
        let fold = moves || !(0.0..=1.0).contains(&bind.weight);
        if !fold && let Some(delta) = morph.normals.as_deref() {
            retained_normals.push((bind.weight, delta));
        }
        folded |= fold;
        !fold
    });
    let (original, normals) = source.original(path);
    if normals == NormalPolicy::Recompute {
        mesh.normals = Some(smooth_vertex_normals(mesh));
    }
    let full = morphed(path, &original, &pose.morphs)?;
    let posed = skin_mesh(&full, &skin.endpoint, false)?;
    let positions = if folded || turns {
        let base = morphed(path, mesh, retained)?;
        corrective::residual(&skin.rest, &base, &posed.positions, None).map_err(Error::Input)?
    } else {
        vec![[0.; 3]; mesh.positions.len()].into()
    };
    let end = match normals {
        NormalPolicy::Transform => posed.normals,
        NormalPolicy::Recompute => Some(smooth_vertex_normals(&posed)),
    };
    let normals = end
        .as_ref()
        .map(|end| normal_delta(mesh, &skin.rest, end, &retained_normals))
        .transpose()?;
    let delta = Morph { positions, normals };
    Ok((!delta.is_zero()).then_some(delta))
}

pub fn bake(
    tree: &mut PartTree,
    name: &str,
    preset: &str,
    joints: &BTreeMap<String, Turn>,
    source: &Source,
    manifest: &mut Manifest,
) -> Result<(), Error> {
    let pose = Pose {
        name: name.into(),
        joints: joints.clone(),
        morphs: tree.mapping.expressions.remove(name).unwrap_or_default(),
        ..Pose::default()
    };
    let skin = Skin::new(tree, &source.tree, &pose)?;
    let morph = format!("_vrm.{preset}");
    let mut binds = pose.morphs.clone();
    let mut baked = Vec::new();
    for (path, mesh) in &mut tree.parts {
        let Some(delta) = target(mesh, path, &pose, source, &skin, &mut binds)? else {
            continue;
        };
        if mesh.morphs.iter().any(|(existing, _)| *existing == morph) {
            return invalid(format!("part {path} already has morph {morph}, needed to bake {name}"));
        }
        mesh.morphs.push((morph.clone(), delta));
        binds.push(MorphBind {
            part: path.clone(),
            morph: morph.clone(),
            weight: 1.0,
        });
        baked.push(path.as_str());
    }
    let note = if baked.is_empty() {
        format!("the turns of {name} move no exported points")
    } else {
        format!("baked {name} into {morph} on {}", baked.join(", "))
    };
    entry(manifest, Kind::Converted, "lookAt", note);
    if !binds.is_empty() {
        tree.mapping.expressions.insert(name.into(), binds);
    }
    Ok(())
}

// GLTFLoader substitutes the base normal for a missing NORMAL on a primitive
// with normal targets. Make zero contributions explicit only after posing:
// the skin kernel transports normals for a morph with no authored normals.
pub fn complete_normals(tree: &mut PartTree) {
    for mesh in tree.parts.values_mut() {
        if mesh.morphs.iter().any(|(_, morph)| morph.normals.is_some()) {
            let mut zero = None;
            for (_, morph) in &mut mesh.morphs {
                morph.normals.get_or_insert_with(|| {
                    zero.get_or_insert_with(|| Column::from(vec![[0.; 3]; mesh.positions.len()]))
                        .clone()
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normal_only_residual_subtracts_authored_normals_on_shared_binds() {
        let path: SemanticPath = "panel".parse().expect("path");
        let shared = Morph {
            positions: [[0., 0.1, 0.]; 3].into(),
            normals: Some([[0., 0.6, -0.2]; 3].into()),
        };
        let mut mesh = Mesh {
            positions: [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]].into(),
            indices: [[0, 1, 2]].into(),
            normals: Some([[0., 0., 1.]; 3].into()),
            morphs: vec![
                ("shared".into(), shared.clone()),
                (
                    "tilt".into(),
                    Morph {
                        positions: [[0.; 3], [0.; 3], [0., 0., 0.5]].into(),
                        normals: None,
                    },
                ),
            ],
            ..Mesh::default()
        };
        let bind = |name: &str, weight| MorphBind {
            part: path.clone(),
            morph: name.into(),
            weight,
        };
        let pose = Pose {
            morphs: vec![bind("shared", 0.5), bind("tilt", 1.)],
            ..Pose::default()
        };
        let direct = morphed(&path, &mesh, &pose.morphs)
            .expect("pose")
            .normals
            .expect("normals");
        let mut retained = pose.morphs.clone();
        let mut source = Source::default();
        source.tree.parts.insert(path.clone(), mesh.clone());
        let skin = Skin::new(&source.tree, &source.tree, &pose).expect("skin");
        let baked = target(&mut mesh, &path, &pose, &source, &skin, &mut retained)
            .expect("valid")
            .expect("normal correction");
        complete_normals(&mut source.tree);
        let completed = &source.tree.parts[&path].morphs;
        assert_eq!(completed[0].1, shared);
        assert!(
            completed[1]
                .1
                .normals
                .as_ref()
                .expect("zero column")
                .as_flattened()
                .iter()
                .all(|&x| x == 0.)
        );
        assert_eq!(mesh.morphs[0].1, shared);
        assert_eq!(retained, pose.morphs);
        assert!(baked.positions.as_flattened().iter().all(|&x| x == 0.));
        let applied = Vec3::Z
            + Vec3::from(shared.normals.expect("authored")[0]) * 0.5
            + Vec3::from(baked.normals.expect("baked")[0]);
        assert!(applied.abs_diff_eq(Vec3::from(direct[0]), 1e-6));
    }
}
