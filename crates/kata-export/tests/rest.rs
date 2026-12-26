use glam::Vec3;
use kata_export::{Gaze, Kind, NormalPolicy, Profile, ShadingNormalPolicy, export_mtoon};
use kata_kernel::smooth_vertex_normals;
use kata_lib::gltf;
use kata_model::{Mapping, Mesh, Morph, PartTree, Skeleton, skin_columns};
use serde_json::json;
use std::collections::BTreeMap;

const JOINTS: [(&str, Option<&str>, [f32; 3]); 16] = [
    ("pelvis", None, [0.0, 1.0, 0.0]),
    ("spine", Some("pelvis"), [0.0, 0.2, 0.0]),
    ("head", Some("spine"), [0.0, 0.5, 0.0]),
    ("upper_arm.L", Some("spine"), [0.2, 0.4, 0.0]),
    ("forearm.L", Some("upper_arm.L"), [0.23, -0.19, 0.0]),
    ("hand.L", Some("forearm.L"), [0.23, -0.19, 0.0]),
    ("upper_arm.R", Some("spine"), [-0.2, 0.4, 0.0]),
    ("forearm.R", Some("upper_arm.R"), [-0.23, -0.19, 0.0]),
    ("hand.R", Some("forearm.R"), [-0.23, -0.19, 0.0]),
    ("thigh.L", Some("pelvis"), [0.1, -0.05, 0.0]),
    ("shin.L", Some("thigh.L"), [0.0, -0.45, 0.0]),
    ("foot.L", Some("shin.L"), [0.0, -0.45, 0.0]),
    ("thigh.R", Some("pelvis"), [-0.1, -0.05, 0.0]),
    ("shin.R", Some("thigh.R"), [0.0, -0.45, 0.0]),
    ("foot.R", Some("shin.R"), [0.0, -0.45, 0.0]),
    ("tip", Some("hand.L"), [0.1, 0.0, 0.0]),
];

fn mapping() -> Mapping {
    Mapping {
        bones: JOINTS
            .iter()
            .map(|(name, _, _)| ((*name).to_owned(), (*name).to_owned()))
            .collect(),
        ..Mapping::default()
    }
}

fn skeleton() -> Skeleton {
    let index = |name: &str| JOINTS.iter().position(|(joint, _, _)| *joint == name).expect(name);
    let mut world = vec![Vec3::ZERO; JOINTS.len()];
    for (at, (_, parent, offset)) in JOINTS.iter().enumerate() {
        world[at] = parent.map_or(Vec3::ZERO, |parent| world[index(parent)]) + Vec3::from(*offset);
    }
    Skeleton {
        names: JOINTS.iter().map(|(name, _, _)| (*name).to_owned()).collect(),
        parents: JOINTS
            .iter()
            .map(|(_, parent, _)| parent.map_or(-1, |parent| i32::try_from(index(parent)).expect("fits")))
            .collect(),
        translations: JOINTS.iter().map(|(_, _, offset)| *offset).collect(),
        rotations: vec![[0.0, 0.0, 0.0, 1.0]; JOINTS.len()].into(),
        scales: vec![[1.0; 3]; JOINTS.len()].into(),
        bind_reference: None,
        inverse_binds: world
            .iter()
            .map(|&at| glam::Mat4::from_translation(-at).transpose().to_cols_array_2d())
            .collect(),
    }
}

fn world(skeleton: &Skeleton, joint: &str) -> Vec3 {
    let worlds = kata_kernel::world_matrices(skeleton);
    let at = skeleton.names.iter().position(|name| name == joint).expect(joint);
    Vec3::new(worlds[at][0][3], worlds[at][1][3], worlds[at][2][3])
}

#[test]
fn the_rest_pose_leaves_unskinned_parts_in_place() {
    let skeleton = skeleton();
    let ring = Mesh {
        positions: vec![(world(&skeleton, "hand.L") + Vec3::new(0.0, 0.03, 0.0)).to_array(); 3].into(),
        indices: vec![[0, 1, 2]].into(),
        ..Mesh::default()
    };
    let original = ring.positions[0];
    let tree = PartTree {
        mapping: mapping(),
        parts: std::iter::once(("accessory.hand".parse().expect("path"), ring)).collect(),
        skeleton: Some(skeleton),
        ..PartTree::default()
    };
    let meta = json!({"name": "Synthetic", "authors": ["tests"]});
    let profile = Profile::builtin("vrm1").expect("profile");
    let (bytes, _) = export_mtoon(
        &tree,
        &profile,
        &Gaze::default(),
        meta.as_object().expect("object"),
        &BTreeMap::new(),
        NormalPolicy::Transform,
        ShadingNormalPolicy::BakeToNormal,
    )
    .expect("exports");
    let (back, _) = gltf::read(&bytes, None).expect("reads");
    let skeleton = back.skeleton.as_ref().expect("skeleton");
    let ring = Vec3::from(back.parts.values().next().expect("part").positions[0]);
    let hand = world(skeleton, "hand.L");
    assert_eq!(ring.to_array(), original);
    assert!(hand.y > 1.55, "{hand}");
}

fn skinned_arm_tree() -> PartTree {
    let skeleton = skeleton();
    let spine = u16::try_from(skeleton.index("spine").expect("spine")).expect("u16");
    let upper = u16::try_from(skeleton.index("upper_arm.L").expect("upper_arm.L")).expect("u16");
    let shoulder = world(&skeleton, "upper_arm.L");
    let elbow = world(&skeleton, "forearm.L");
    let axis = (elbow - shoulder).normalize();
    let up = axis.cross(Vec3::Z).normalize();
    let (p0, p1) = (shoulder - up * 0.05, shoulder + up * 0.05);
    let (p2, p3) = (elbow - up * 0.05, elbow + up * 0.05);
    let positions = vec![
        p0.to_array(),
        p1.to_array(),
        p2.to_array(),
        p3.to_array(),
        p0.to_array(),
        (shoulder - axis * 0.1 - up * 0.05).to_array(),
        (shoulder - axis * 0.1 + up * 0.05).to_array(),
    ];
    let (joints, weights) = skin_columns(
        vec![
            vec![(spine, 0.5), (upper, 0.5)],
            vec![(spine, 0.5), (upper, 0.5)],
            vec![(upper, 1.0)],
            vec![(upper, 1.0)],
            vec![(spine, 0.5), (upper, 0.5)],
            vec![(spine, 1.0)],
            vec![(spine, 1.0)],
        ],
        4,
    );
    let arm = Mesh {
        positions: positions.into(),
        indices: vec![[0, 2, 1], [1, 2, 3], [4, 1, 5], [5, 1, 6]].into(),
        normals: Some(vec![Vec3::new(0.6, 0.0, 0.8).normalize().to_array(); 7].into()),
        joints: Some(joints),
        weights: Some(weights),
        ..Mesh::default()
    };
    PartTree {
        mapping: mapping(),
        parts: std::iter::once(("body.arm".parse().expect("path"), arm)).collect(),
        skeleton: Some(skeleton),
        ..PartTree::default()
    }
}

#[test]
fn recompute_normals_writes_smooth_tpose_normals_and_records_manifest() {
    let tree = skinned_arm_tree();
    let meta = json!({"name": "Synthetic", "authors": ["tests"]});
    let profile = Profile::builtin("vrm1").expect("profile");

    let (bytes_tf, manifest_tf) = export_mtoon(
        &tree,
        &profile,
        &Gaze::default(),
        meta.as_object().expect("object"),
        &BTreeMap::new(),
        NormalPolicy::Transform,
        ShadingNormalPolicy::BakeToNormal,
    )
    .expect("transform export");
    let (bytes_rc, manifest_rc) = export_mtoon(
        &tree,
        &profile,
        &Gaze::default(),
        meta.as_object().expect("object"),
        &BTreeMap::new(),
        NormalPolicy::Recompute,
        ShadingNormalPolicy::BakeToNormal,
    )
    .expect("recompute export");

    assert!(
        !manifest_tf
            .iter()
            .any(|e| matches!(e.kind, Kind::Converted) && e.subject == "rest pose normals")
    );
    assert!(manifest_rc.iter().any(|e| {
        matches!(e.kind, Kind::Converted)
            && e.subject == "rest pose normals"
            && e.note.contains("recomputed smooth unit vertex normals")
    }));

    let (back_tf, _) = gltf::read(&bytes_tf, None).expect("read transform");
    let (back_rc, _) = gltf::read(&bytes_rc, None).expect("read recompute");
    let part_tf = back_tf.parts.values().next().expect("part");
    let part_rc = back_rc.parts.values().next().expect("part");
    assert_eq!(part_tf.positions, part_rc.positions);

    let expected = smooth_vertex_normals(part_rc);
    let normals_rc = part_rc.normals.as_ref().expect("recomputed normals");
    let normals_tf = part_tf.normals.as_ref().expect("transformed normals");
    for (actual, want) in normals_rc.iter().zip(expected.iter()) {
        assert!((Vec3::from(*actual) - Vec3::from(*want)).length() < 1e-5);
        assert!((Vec3::from(*actual).length() - 1.0).abs() < 1e-5);
    }
    assert!((Vec3::from(normals_rc[0]) - Vec3::from(normals_rc[4])).length() < 1e-6);
    let max_diff = normals_rc
        .iter()
        .zip(normals_tf.iter())
        .map(|(a, b)| (Vec3::from(*a) - Vec3::from(*b)).length())
        .fold(0.0_f32, f32::max);
    assert!(
        max_diff > 0.2,
        "expected transform vs recompute divergence, got {max_diff}"
    );
}

#[test]
fn recompute_normals_also_recomputes_morph_normal_deltas() {
    let mut tree = skinned_arm_tree();
    let arm = tree.parts.values_mut().next().expect("arm");
    let mut morph_pos = vec![[0.0, 0.0, 0.0]; arm.positions.len()];
    morph_pos[2] = [0.0, 0.0, 0.08];
    morph_pos[3] = [0.0, 0.0, 0.08];
    let stale_deltas = vec![[0.4, -0.3, 0.1]; arm.positions.len()];
    arm.morphs.push((
        "bend".into(),
        Morph {
            positions: morph_pos.into(),
            normals: Some(stale_deltas.into()),
        },
    ));

    let meta = json!({"name": "Synthetic", "authors": ["tests"]});
    let profile = Profile::builtin("vrm1").expect("profile");
    let (bytes_tf, _) = export_mtoon(
        &tree,
        &profile,
        &Gaze::default(),
        meta.as_object().expect("object"),
        &BTreeMap::new(),
        NormalPolicy::Transform,
        ShadingNormalPolicy::BakeToNormal,
    )
    .expect("transform export");
    let (bytes_rc, _) = export_mtoon(
        &tree,
        &profile,
        &Gaze::default(),
        meta.as_object().expect("object"),
        &BTreeMap::new(),
        NormalPolicy::Recompute,
        ShadingNormalPolicy::BakeToNormal,
    )
    .expect("recompute export");

    let (back_tf, _) = gltf::read(&bytes_tf, None).expect("read transform");
    let (back_rc, _) = gltf::read(&bytes_rc, None).expect("read recompute");
    let part_tf = back_tf.parts.values().next().expect("part");
    let part_rc = back_rc.parts.values().next().expect("part");
    let base_rc = part_rc.normals.as_ref().expect("recomputed base normals");
    let morph_rc = &part_rc.morphs[0].1;
    let morph_tf = &part_tf.morphs[0].1;
    let morph_n_rc = morph_rc.normals.as_ref().expect("recomputed morph normals");
    let morph_n_tf = morph_tf.normals.as_ref().expect("transformed morph normals");

    let morphed_positions: Vec<[f32; 3]> = part_rc
        .positions
        .iter()
        .zip(morph_rc.positions.iter())
        .map(|(&p, &d)| (Vec3::from(p) + Vec3::from(d)).to_array())
        .collect();
    let morphed_mesh = Mesh {
        positions: morphed_positions.into(),
        indices: part_rc.indices.clone(),
        polygon_sizes: part_rc.polygon_sizes.clone(),
        ..Mesh::default()
    };
    let expected_morphed = smooth_vertex_normals(&morphed_mesh);
    for (v, expected) in expected_morphed.iter().enumerate() {
        let actual = Vec3::from(base_rc[v]) + Vec3::from(morph_n_rc[v]);
        assert!(
            (actual - Vec3::from(*expected)).length() < 1e-5,
            "vertex {v}: actual {actual:?} != expected {expected:?}"
        );
    }
    let max_delta_diff = morph_n_rc
        .iter()
        .zip(morph_n_tf.iter())
        .map(|(a, b)| (Vec3::from(*a) - Vec3::from(*b)).length())
        .fold(0.0_f32, f32::max);
    assert!(
        max_delta_diff > 0.2,
        "expected morph normal delta divergence, got {max_delta_diff}"
    );
}

#[test]
fn export_maps_rest_rotated_shading_normals_and_preserves_outline_attributes() {
    let mut tree = skinned_arm_tree();
    let arm = tree.parts.values_mut().next().expect("arm");
    let n = arm.positions.len();
    let stylized = Vec3::new(0.0, 1.0, 0.0);
    let outline = Vec3::new(0.0, 0.0, 1.0);
    let mut shading_attr = kata_model::Attribute::floats(3, stylized.to_array().repeat(n));
    shading_attr.level = kata_model::Level::Corner;
    let mut outline_dir_attr = kata_model::Attribute::floats(3, outline.to_array().repeat(n));
    outline_dir_attr.level = kata_model::Level::Point;
    let widths: Vec<f32> = (0..n)
        .map(|i| f32::from(u16::try_from(i).expect("u16")) / f32::from(u16::try_from(n).expect("u16")))
        .collect();
    let last_width = *widths.last().expect("non-empty widths");
    let mut outline_scale_attr = kata_model::Attribute::floats(1, widths);
    outline_scale_attr.level = kata_model::Level::Point;
    arm.attributes.insert("shading_normal".into(), shading_attr);
    arm.attributes.insert("outline_normal".into(), outline_dir_attr);
    arm.attributes.insert("outline_width".into(), outline_scale_attr);

    let meta = json!({"name": "Synthetic", "authors": ["tests"]});
    let profile = Profile::builtin("vrm1").expect("profile");

    let (baked_bytes, baked_manifest) = export_mtoon(
        &tree,
        &profile,
        &Gaze::default(),
        meta.as_object().expect("object"),
        &BTreeMap::new(),
        NormalPolicy::Transform,
        ShadingNormalPolicy::BakeToNormal,
    )
    .expect("bake_to_normal export");
    assert!(
        baked_manifest
            .iter()
            .any(|e| matches!(e.kind, Kind::Converted) && e.note.contains("bake_to_normal"))
    );
    assert!(
        baked_manifest
            .iter()
            .any(|e| matches!(e.kind, Kind::Converted) && e.note.contains("_OUTLINE_NORMAL"))
    );

    let (kept_bytes, kept_manifest) = export_mtoon(
        &tree,
        &profile,
        &Gaze::default(),
        meta.as_object().expect("object"),
        &BTreeMap::new(),
        NormalPolicy::Transform,
        ShadingNormalPolicy::Keep,
    )
    .expect("keep export");
    assert!(
        kept_manifest
            .iter()
            .any(|e| matches!(e.kind, Kind::Converted) && e.note.contains("_SHADING_NORMAL"))
    );

    let (baked_back, _) = gltf::read(&baked_bytes, None).expect("read baked");
    let (kept_back, _) = gltf::read(&kept_bytes, None).expect("read kept");
    let baked_part = baked_back.parts.values().next().expect("part");
    let kept_part = kept_back.parts.values().next().expect("part");

    // In bake_to_normal, glTF NORMAL carries the rest-rotated shading_normal (which differs from unrotated [0, 1, 0]
    // on vertices skinned to the rotated upper_arm.L, e.g. vertex 2).
    let baked_n = baked_part.normals.as_ref().expect("baked normals");
    let kept_geo_normals = kept_part.normals.as_ref().expect("kept normals");
    let kept_shading_attr = kept_part
        .attributes
        .get("shading_normal")
        .expect("shading_normal present");
    assert_eq!(kept_shading_attr.level, kata_model::Level::Corner);
    let kept_shading_floats = kept_shading_attr.as_floats().expect("shading_normal f32");
    assert!(!baked_part.attributes.contains_key("shading_normal"));

    // Vertex 2 is 100% skinned to upper_arm.L, which rest_to() rotates ~40 deg upward into T-pose.
    let baked_v2 = Vec3::from(baked_n[2]);
    let kept_sn_v2 = Vec3::new(kept_shading_floats[6], kept_shading_floats[7], kept_shading_floats[8]);
    let kept_geo_v2 = Vec3::from(kept_geo_normals[2]);
    assert!(
        (baked_v2 - kept_sn_v2).length() < 1e-5,
        "bake NORMAL must match kept _SHADING_NORMAL: {baked_v2:?} vs {kept_sn_v2:?}"
    );
    assert!(
        (baked_v2 - stylized).length() > 0.2,
        "shading_normal must be rotated by rest_to() before baking: {baked_v2:?}"
    );
    assert!(
        (baked_v2 - kept_geo_v2).length() > 0.2,
        "keep mode must preserve geometric NORMAL distinct from _SHADING_NORMAL"
    );

    // outline_normal and outline_width round-trip to canonical names in both modes.
    for part in [baked_part, kept_part] {
        let normal_attr = part.attributes.get("outline_normal").expect("outline_normal present");
        let width_attr = part.attributes.get("outline_width").expect("outline_width present");
        assert_eq!(
            (normal_attr.level, width_attr.level),
            (kata_model::Level::Point, kata_model::Level::Point)
        );
        let on = normal_attr.as_floats().expect("outline_normal f32");
        let ow = width_attr.as_floats().expect("outline_width f32");
        assert_eq!((on.len(), ow.len()), (n * 3, n));
        assert!((ow[0] - 0.0).abs() < 1e-6 && (ow[n - 1] - last_width).abs() < 1e-6);
    }
}

#[test]
fn export_preserves_signed_outline_z() {
    let mut tree = skinned_arm_tree();
    let arm = tree.parts.values_mut().next().expect("arm");
    let n = arm.positions.len();
    let z_offsets: Vec<f32> = (0..n)
        .map(|i| (f32::from(u16::try_from(i).expect("u16")) - 1.0) * 0.002)
        .collect();
    arm.attributes
        .insert("outline_z".into(), kata_model::Attribute::floats(1, z_offsets.clone()));

    let meta = json!({"name": "Synthetic", "authors": ["tests"]});
    let profile = Profile::builtin("vrm1").expect("profile");
    let (bytes, manifest) = export_mtoon(
        &tree,
        &profile,
        &Gaze::default(),
        meta.as_object().expect("object"),
        &BTreeMap::new(),
        NormalPolicy::Transform,
        ShadingNormalPolicy::BakeToNormal,
    )
    .expect("vrm export");
    assert!(
        manifest
            .iter()
            .any(|e| matches!(e.kind, Kind::Converted) && e.note.contains("_OUTLINE_Z"))
    );

    let (back, _) = gltf::read(&bytes, None).expect("read vrm");
    let part = back.parts.values().next().expect("part");
    let oz = part
        .attributes
        .get("outline_z")
        .and_then(kata_model::Attribute::as_floats)
        .expect("outline_z present");
    assert_eq!(part.attributes["outline_z"].level, kata_model::Level::Point);
    assert_eq!(oz, z_offsets);
}

#[test]
fn export_rejects_invalid_outline_z() {
    let mut tree = skinned_arm_tree();
    let n = tree.parts.values().next().expect("arm").positions.len();
    for (width, offsets) in [(1, vec![f32::NAN; n]), (1, vec![0.; n - 1]), (2, vec![0.; 2 * n])] {
        let arm = tree.parts.values_mut().next().expect("arm");
        arm.attributes
            .insert("outline_z".into(), kata_model::Attribute::floats(width, offsets));
        let err = kata_export::core(&tree, ShadingNormalPolicy::default()).expect_err("invalid outline");
        assert!(err.to_string().contains("outline_z"));
    }
}

#[test]
fn export_bake_strips_stale_shading_normal_and_keep_without_geo_normal_records_accurate_note() {
    let mut mesh = Mesh {
        positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]].into(),
        indices: vec![[0, 1, 2]].into(),
        normals: None,
        ..Mesh::default()
    };
    let mut shading_attr = kata_model::Attribute::floats(3, [0.0_f32, 1.0, 0.0].repeat(3));
    shading_attr.level = kata_model::Level::Corner;
    let mut stale_attr = kata_model::Attribute::floats(3, [1.0_f32, 0.0, 0.0].repeat(3));
    stale_attr.level = kata_model::Level::Corner;
    mesh.attributes.insert("shading_normal".into(), shading_attr);
    mesh.attributes.insert("_SHADING_NORMAL".into(), stale_attr);

    let tree = PartTree {
        parts: std::iter::once(("part.panel".parse().expect("path"), mesh)).collect(),
        ..PartTree::default()
    };

    let (baked_bytes, _) = kata_export::core(&tree, ShadingNormalPolicy::BakeToNormal).expect("bake");
    let (baked_back, _) = gltf::read(&baked_bytes, None).expect("read baked");
    let baked_part = baked_back.parts.values().next().expect("part");
    assert!(!baked_part.attributes.contains_key("shading_normal"));
    let baked_n = baked_part.normals.as_ref().expect("baked NORMAL");
    assert!((Vec3::from(baked_n[0]) - Vec3::Y).length() < 1e-5);

    let (kept_bytes, kept_manifest) = kata_export::core(&tree, ShadingNormalPolicy::Keep).expect("keep");
    assert!(
        kept_manifest
            .iter()
            .any(|e| matches!(e.kind, Kind::Defaulted) && e.note.contains("computed smooth unit vertex normals"))
    );
    assert!(
        kept_manifest
            .iter()
            .any(|e| matches!(e.kind, Kind::Converted) && e.note.contains("computed smooth geometric NORMAL"))
    );
    let (kept_back, _) = gltf::read(&kept_bytes, None).expect("read kept");
    let kept_part = kept_back.parts.values().next().expect("part");
    let kept_geo_n = kept_part.normals.as_ref().expect("auto-computed geometric NORMAL");
    assert!((Vec3::from(kept_geo_n[0]) - Vec3::Z).length() < 1e-5);
    assert!(kept_part.attributes.contains_key("shading_normal"));
}

#[test]
fn export_maps_corner_flow_to_custom_gltf_vec2_attribute_and_sanitizes_nonfinite() {
    let mut tree = skinned_arm_tree();
    let arm = tree.parts.values_mut().next().expect("arm");
    let n = arm.positions.len();
    let mut flow_vals = Vec::with_capacity(n * 2);
    for i in 0..n {
        if i == 1 {
            flow_vals.extend_from_slice(&[f32::NAN, f32::INFINITY]);
        } else {
            flow_vals.extend_from_slice(&[0.6, 0.8]);
        }
    }
    let mut flow_attr = kata_model::Attribute::floats(2, flow_vals);
    flow_attr.level = kata_model::Level::Corner;
    arm.attributes.insert("flow".into(), flow_attr);

    let (glb_bytes, glb_manifest) = kata_export::core(&tree, ShadingNormalPolicy::BakeToNormal).expect("glb");
    assert!(
        glb_manifest
            .iter()
            .any(|e| matches!(e.kind, Kind::Converted) && e.note.contains("_FLOW (VEC2)"))
    );
    assert!(
        !glb_manifest
            .iter()
            .any(|e| matches!(e.kind, Kind::Dropped) && e.note.contains("flow"))
    );

    let meta = json!({"name": "Synthetic", "authors": ["tests"]});
    let profile = Profile::builtin("vrm1").expect("profile");
    let (vrm_bytes, vrm_manifest) = export_mtoon(
        &tree,
        &profile,
        &Gaze::default(),
        meta.as_object().expect("object"),
        &BTreeMap::new(),
        NormalPolicy::Transform,
        ShadingNormalPolicy::BakeToNormal,
    )
    .expect("vrm");
    assert!(
        vrm_manifest
            .iter()
            .any(|e| matches!(e.kind, Kind::Converted) && e.note.contains("_FLOW (VEC2)"))
    );
    assert!(
        !vrm_manifest
            .iter()
            .any(|e| matches!(e.kind, Kind::Dropped) && e.note.contains("flow"))
    );

    for bytes in [&glb_bytes, &vrm_bytes] {
        let (back, _) = gltf::read(bytes, None).expect("read back");
        let part = back.parts.values().next().expect("part");
        let flow = part.attributes.get("flow").expect("flow present");
        assert_eq!(flow.level, kata_model::Level::Corner);
        assert_eq!(flow.width, 2);
        let vals = flow.as_floats().expect("flow f32");
        assert_eq!(vals.len(), n * 2);
        assert!((vals[0] - 0.6).abs() < 1e-6);
        assert!((vals[1] - 0.8).abs() < 1e-6);
        assert_eq!(vals[2], 0.0);
        assert_eq!(vals[3], 0.0);
        assert!(vals.iter().all(|v| v.is_finite()));
    }
}
