use super::{Entry, Error, Kind, Manifest, entry};
use kata_lib::{gltf::Built, vrm::spring_bone};
use kata_model::PartTree;
use serde_json::json;

pub fn write(tree: &PartTree, built: &mut Built, manifest: &mut Manifest) -> Result<(), Error> {
    if tree.spring_bones.is_empty() {
        return Ok(());
    }
    let (encoded, diag, warnings) = spring_bone::encode_with_diagnostics(
        tree.skeleton.as_ref(),
        &built.joint_nodes,
        &tree.spring_bones,
        &tree.drivers,
    )
    .map_err(Error::Input)?;
    built
        .root
        .as_object_mut()
        .expect("root is an object")
        .entry("extensions")
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .expect("extensions is an object")
        .insert(spring_bone::NAME.into(), encoded);
    manifest.push(Entry {
        kind: Kind::Converted,
        subject: "spring_bones".into(),
        note: format!(
            "{}: {} springs, {} active spring joints, {} colliders ({} collider groups), {} collision pairs",
            spring_bone::NAME,
            diag.spring_count,
            diag.active_spring_joints,
            diag.collider_count,
            diag.collider_group_count,
            diag.collision_pairs,
        ),
        location: None,
        mapping: None,
        diagnostics: Some(json!({
            "active_spring_joints": diag.active_spring_joints,
            "collider_count": diag.collider_count,
            "collision_pairs": diag.collision_pairs,
            "initial_penetrations": diag.initial_penetrations,
        })),
    });
    for warning in warnings {
        entry(manifest, Kind::Suspect, "spring_bones", warning);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use kata_lib::gltf;
    use kata_lib::vrm::spring_bone::NAME;
    use kata_model::{
        Collider, ColliderShape, Mapping, Mesh, PartTree, SemanticPath, Skeleton, Spring, SpringBones, SpringJoint,
    };
    use serde_json::{Map, Value, json};

    use crate::{Kind, NormalPolicy, Profile, ShadingNormalPolicy, core, export_mtoon};

    fn humanoid_skeleton() -> (Skeleton, BTreeMap<String, String>) {
        let defs: &[(&str, &str, Option<usize>, [f32; 3])] = &[
            ("pelvis", "Hips", None, [0.0, 1.0, 0.0]),
            ("spine", "Spine", Some(0), [0.0, 0.2, 0.0]),
            ("head", "Head", Some(1), [0.0, 0.5, 0.0]),
            ("upper_arm.L", "UpperArm.L", Some(1), [0.2, 0.4, 0.0]),
            ("forearm.L", "LowerArm.L", Some(3), [0.3, 0.0, 0.0]),
            ("hand.L", "Hand.L", Some(4), [0.3, 0.0, 0.0]),
            ("upper_arm.R", "UpperArm.R", Some(1), [-0.2, 0.4, 0.0]),
            ("forearm.R", "LowerArm.R", Some(6), [-0.3, 0.0, 0.0]),
            ("hand.R", "Hand.R", Some(7), [-0.3, 0.0, 0.0]),
            ("thigh.L", "Thigh.L", Some(0), [0.1, -0.05, 0.0]),
            ("shin.L", "Shin.L", Some(9), [0.0, -0.45, 0.0]),
            ("foot.L", "Foot.L", Some(10), [0.0, -0.45, 0.0]),
            ("thigh.R", "Thigh.R", Some(0), [-0.1, -0.05, 0.0]),
            ("shin.R", "Shin.R", Some(12), [0.0, -0.45, 0.0]),
            ("foot.R", "Foot.R", Some(13), [0.0, -0.45, 0.0]),
            ("", "ChainA", Some(2), [0.0, -0.1, -0.1]),
            ("", "ChainB", Some(15), [0.0, -0.1, 0.0]),
        ];
        let count = defs.len();
        let mut world = vec![[0.0_f32; 3]; count];
        for (i, &(_, _, parent, off)) in defs.iter().enumerate() {
            world[i] = parent.map_or(off, |p| {
                [world[p][0] + off[0], world[p][1] + off[1], world[p][2] + off[2]]
            });
        }
        let inverse_binds: Vec<[[f32; 4]; 4]> = world
            .iter()
            .map(|&[x, y, z]| {
                [
                    [1.0, 0.0, 0.0, -x],
                    [0.0, 1.0, 0.0, -y],
                    [0.0, 0.0, 1.0, -z],
                    [0.0, 0.0, 0.0, 1.0],
                ]
            })
            .collect();
        let skeleton = Skeleton {
            names: defs.iter().map(|&(_, j, _, _)| j.to_owned()).collect(),
            parents: defs
                .iter()
                .map(|&(_, _, p, _)| p.map_or(-1, |idx| i32::try_from(idx).expect("small skeleton")))
                .collect(),
            translations: defs.iter().map(|&(_, _, _, off)| off).collect(),
            rotations: vec![[0.0, 0.0, 0.0, 1.0]; count].into(),
            scales: vec![[1.0; 3]; count].into(),
            inverse_binds: inverse_binds.into(),
            bind_reference: None,
        };
        let mut bones = BTreeMap::new();
        for &(kata, joint, _, _) in defs {
            if !kata.is_empty() {
                bones.insert(kata.to_owned(), joint.to_owned());
            }
        }
        (skeleton, bones)
    }

    fn sample_spring_bones() -> SpringBones {
        let mut colliders = BTreeMap::new();
        colliders.insert(
            "head_col".into(),
            Collider {
                joint: "Head".into(),
                shape: ColliderShape::Sphere {
                    offset: [0.0, 0.05, 0.0],
                    radius: 0.1,
                },
            },
        );
        colliders.insert(
            "unused_col".into(),
            Collider {
                joint: "Spine".into(),
                shape: ColliderShape::Capsule {
                    offset: [0.0, 0.0, 0.0],
                    radius: 0.12,
                    tail: [0.0, 0.2, 0.0],
                },
            },
        );
        let mut collider_groups = BTreeMap::new();
        collider_groups.insert("head_grp".into(), vec!["head_col".into()]);
        SpringBones {
            colliders,
            collider_groups,
            springs: vec![Spring {
                name: Some("strand".into()),
                joints: vec![
                    SpringJoint {
                        joint: "ChainA".into(),
                        hit_radius: 0.02,
                        stiffness: 1.0,
                        gravity_power: 0.2,
                        gravity_dir: [0.0, -1.0, 0.0],
                        drag_force: 0.4,
                        limit: None,
                    },
                    SpringJoint {
                        joint: "ChainB".into(),
                        hit_radius: 0.02,
                        stiffness: 1.0,
                        gravity_power: 0.2,
                        gravity_dir: [0.0, -1.0, 0.0],
                        drag_force: 0.4,
                        limit: None,
                    },
                ],
                collider_groups: vec!["head_grp".into()],
                center: Some("Hips".into()),
            }],
        }
    }

    fn humanoid_tree() -> PartTree {
        let (skeleton, bones) = humanoid_skeleton();
        let mut parts = BTreeMap::new();
        parts.insert(
            "mesh".parse::<SemanticPath>().expect("valid path"),
            Mesh {
                positions: vec![[0.0, 1.6, 0.0], [0.1, 1.6, 0.0], [0.0, 1.7, 0.0]].into(),
                indices: vec![[0, 1, 2]].into(),
                ..Mesh::default()
            },
        );
        PartTree {
            parts,
            skeleton: Some(skeleton),
            spring_bones: sample_spring_bones(),
            mapping: Mapping {
                bones,
                ..Mapping::default()
            },
            ..PartTree::default()
        }
    }

    #[test]
    fn vrm_and_glb_write_and_read_back_spring_bones() {
        let tree = humanoid_tree();
        let profile = Profile::builtin("vrm1").expect("builtin vrm1");
        let mut meta = Map::new();
        meta.insert("name".into(), json!("Synthetic"));
        meta.insert("authors".into(), json!(["tests"]));

        let (vrm_bytes, manifest) = export_mtoon(
            &tree,
            &profile,
            &crate::Gaze::default(),
            &meta,
            &BTreeMap::new(),
            NormalPolicy::Transform,
            ShadingNormalPolicy::BakeToNormal,
        )
        .expect("vrm");
        assert!(
            manifest
                .iter()
                .any(|e| matches!(e.kind, Kind::Converted) && e.subject == "spring_bones")
        );
        assert!(
            manifest
                .iter()
                .any(|e| matches!(e.kind, Kind::Suspect) && e.note.contains("unused collider"))
        );
        assert!(
            !manifest
                .iter()
                .any(|e| e.subject == "not written" && e.note.contains("springBone"))
        );

        let (back, report) = gltf::read(&vrm_bytes, None).expect("read vrm");
        assert!(
            !report.losses.iter().any(|l| l.contains(NAME)),
            "unexpected springBone loss: {:?}",
            report.losses
        );
        assert_eq!(back.spring_bones.springs, tree.spring_bones.springs);
        assert_eq!(back.spring_bones.colliders.len(), 2);
        assert!(back.spring_bones.collider_groups.contains_key("head_grp"));

        // Plain GLB export also writes VRMC_springBone 1.0 cleanly and round-trips symmetrically.
        let (glb_bytes, glb_manifest) = core(&tree, ShadingNormalPolicy::BakeToNormal).expect("glb");
        assert!(
            glb_manifest
                .iter()
                .any(|e| matches!(e.kind, Kind::Converted) && e.subject == "spring_bones")
        );
        let (glb_back, glb_report) = gltf::read(&glb_bytes, None).expect("read glb");
        assert!(
            !glb_report.losses.iter().any(|l| l.contains(NAME)),
            "unexpected GLB springBone loss: {:?}",
            glb_report.losses
        );
        assert_eq!(glb_back.spring_bones.springs, tree.spring_bones.springs);
        assert_eq!(glb_back.spring_bones.colliders.len(), 2);
        assert!(glb_back.spring_bones.collider_groups.contains_key("head_grp"));
        let json_len = usize::try_from(u32::from_le_bytes(
            glb_bytes[12..16].try_into().expect("glb chunk length"),
        ))
        .expect("chunk length fits usize");
        let root: Value = serde_json::from_slice(&glb_bytes[20..20 + json_len]).expect("json");
        assert!(root.pointer(&format!("/extensions/{NAME}")).is_some());
        assert!(
            root["extensionsUsed"]
                .as_array()
                .is_some_and(|used| used.iter().any(|v| v == NAME))
        );
    }

    #[test]
    fn vrm_and_glb_round_trip_plane_collider_and_joint_limits_with_extensions_used() {
        use kata_lib::vrm::spring_bone::{EXTENDED_COLLIDER_NAME, LIMIT_NAME};
        use kata_model::JointLimit;

        let mut tree = humanoid_tree();
        tree.spring_bones.colliders.insert(
            "pelvis_plane".into(),
            Collider {
                joint: "Hips".into(),
                shape: ColliderShape::Plane {
                    offset: [0.0, 0.0, 0.05],
                    normal: [0.0, 0.0, 1.0],
                },
            },
        );
        tree.spring_bones
            .collider_groups
            .get_mut("head_grp")
            .expect("head_grp")
            .push("pelvis_plane".into());
        tree.spring_bones.springs[0].joints[0].limit = Some(JointLimit::Cone {
            rotation: [0.0, 0.0, 0.0, 1.0],
            angle: 0.6,
        });

        let profile = Profile::builtin("vrm1").expect("builtin vrm1");
        let mut meta = Map::new();
        meta.insert("name".into(), json!("ExtendedSpring"));
        meta.insert("authors".into(), json!(["tests"]));

        let (vrm_bytes, _) = export_mtoon(
            &tree,
            &profile,
            &crate::Gaze::default(),
            &meta,
            &BTreeMap::new(),
            NormalPolicy::Transform,
            ShadingNormalPolicy::BakeToNormal,
        )
        .expect("vrm");
        let json_len = usize::try_from(u32::from_le_bytes(vrm_bytes[12..16].try_into().expect("len"))).expect("usize");
        let root: Value = serde_json::from_slice(&vrm_bytes[20..20 + json_len]).expect("json");
        let used: Vec<&str> = root["extensionsUsed"]
            .as_array()
            .expect("extensionsUsed")
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert!(used.contains(&NAME));
        assert!(used.contains(&EXTENDED_COLLIDER_NAME));
        assert!(used.contains(&LIMIT_NAME));

        let (back, report) = gltf::read(&vrm_bytes, None).expect("read vrm");
        assert!(
            !report
                .losses
                .iter()
                .any(|l| l.contains("VRMC_springBone") || l.contains("dropped extensions")),
            "unexpected losses: {:?}",
            report.losses
        );
        assert_eq!(back.spring_bones.springs, tree.spring_bones.springs);
        assert!(back.spring_bones.has_extended_colliders());
        assert!(back.spring_bones.has_joint_limits());
    }
}
