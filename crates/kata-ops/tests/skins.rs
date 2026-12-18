use std::collections::BTreeMap;

use glam::{Mat4, Vec3};
use kata_kernel::{matrix, rows};
use kata_lib::gltf;
use kata_model::{Mesh, PartTree, Report, SemanticPath, Skeleton};
use serde_json::json;

const TOLERANCE: f32 = 1e-6;

fn quad(joints: [u16; 4], weights: [f32; 4]) -> Mesh {
    Mesh {
        positions: [[0.0, 1.0, 0.0], [0.1, 1.0, 0.0], [0.0, 1.1, 0.0], [0.1, 1.1, 0.0]].into(),
        indices: [[0, 1, 2], [2, 1, 3]].into(),
        joints: Some([joints; 4].into()),
        weights: Some([weights; 4].into()),
        ..Mesh::default()
    }
}

fn tree() -> PartTree {
    let hips = Mat4::from_translation(Vec3::new(0.0, 1.0, 0.0));
    let spine = hips * Mat4::from_translation(Vec3::new(0.0, 0.2, 0.0));
    let toe = hips * Mat4::from_translation(Vec3::new(0.0, 0.0, 0.1)) * Mat4::from_translation(Vec3::X);
    PartTree {
        skeleton: Some(Skeleton {
            names: ["hips".into(), "spine".into(), "toe1-1.L".into()].into(),
            parents: [-1, 0, 0].into(),
            translations: [[0.0, 1.0, 0.0], [0.0, 0.2, 0.0], [1.0, 0.0, 0.0]].into(),
            rotations: [[0.0, 0.0, 0.0, 1.0]; 3].into(),
            scales: [[1.0; 3]; 3].into(),
            bind_reference: None,
            inverse_binds: [hips, spine, toe].map(|world| rows(world.inverse())).into(),
        }),
        parts: BTreeMap::from([
            ("body".parse().expect("path"), quad([0, 1, 0, 0], [0.5, 0.5, 0.0, 0.0])),
            ("shoe".parse().expect("path"), quad([0, 1, 0, 0], [0.5, 0.5, 0.0, 0.0])),
        ]),
        ..PartTree::default()
    }
}

fn append(built: &mut gltf::Built, matrices: &[[[f32; 4]; 4]]) -> usize {
    built.bin.resize(built.bin.len().next_multiple_of(4), 0);
    let root = &mut built.root;
    let view = root["bufferViews"].as_array().map_or(0, Vec::len);
    root["bufferViews"]
        .as_array_mut()
        .expect("views")
        .push(json!({"buffer": 0, "byteOffset": built.bin.len(), "byteLength": matrices.len() * 64}));
    let columns: Vec<f32> = matrices.iter().flat_map(|m| matrix(m).to_cols_array()).collect();
    built.bin.extend(columns.iter().flat_map(|value| value.to_le_bytes()));
    root["buffers"][0]["byteLength"] = json!(built.bin.len());
    let accessors = root["accessors"].as_array_mut().expect("accessors");
    accessors.push(json!({"bufferView": view, "componentType": 5126, "count": matrices.len(), "type": "MAT4"}));
    accessors.len() - 1
}

fn two_skins() -> (PartTree, Report) {
    let tree = tree();
    let binds = tree.skeleton.as_ref().expect("skeleton").inverse_binds.clone();
    let mut built = gltf::build(&tree).expect("build");
    let moved = rows(matrix(&binds[0]) * Mat4::from_translation(Vec3::Y));
    let first = append(&mut built, &[moved, binds[1]]);
    let second = append(&mut built, &[binds[2], binds[0]]);
    let root = &mut built.root;
    root["skins"] = json!([
        {"joints": [0, 1], "inverseBindMatrices": first},
        {"joints": [2, 0], "inverseBindMatrices": second},
    ]);
    let shoe = built.part_nodes[&"shoe".parse::<SemanticPath>().expect("path")];
    root["nodes"][shoe]["skin"] = json!(1);
    root["nodes"][shoe]["name"] = json!("Shoe | Left");
    root["nodes"][shoe].as_object_mut().map(|node| node.remove("extras"));
    let socket = root["nodes"].as_array().map_or(0, Vec::len);
    root["nodes"][0]["children"] = json!([1, socket]);
    root["nodes"]
        .as_array_mut()
        .expect("nodes")
        .push(json!({"name": "toe socket", "translation": [0.0, 0.0, 0.1], "children": [2]}));
    let body = built.part_nodes[&"body".parse::<SemanticPath>().expect("path")];
    let mesh = root["nodes"][body]["mesh"].as_u64().expect("mesh");
    let primitives = &mut root["meshes"][usize::try_from(mesh).expect("index")]["primitives"];
    primitives[0]["material"] = json!(0);
    let copy = primitives[0].clone();
    primitives.as_array_mut().expect("primitives").push(copy);
    root["materials"] = json!([{"name": "skin"}]);
    gltf::read(&built.to_glb().expect("glb"), None).expect("read")
}

#[test]
fn skins_merge_into_one_skeleton_keeping_each_meshes_binds() {
    let (tree, report) = two_skins();
    let skeleton = tree.skeleton.as_ref().expect("skeleton");
    assert_eq!(&*skeleton.names, ["hips", "spine", "toe1-1.L", "hips@skin1"]);
    assert_eq!(&*skeleton.parents, [-1, 0, 0, 0]);
    assert_eq!(skeleton.translations[3], [0.0; 3]);
    assert_eq!(skeleton.translations[2], [1.0, 0.0, 0.1]);
    let shoe = &tree.parts[&"Shoe_Left".parse::<SemanticPath>().expect("path")];
    // Only the first two slots carry weight. The second skin's joint 0 maps to 2, its padding stays 0.
    assert_eq!(shoe.joints.as_ref().expect("joints")[0], [2, 3, 0, 0]);
    assert_eq!(shoe.weights.as_ref().expect("weights")[0], [0.5, 0.5, 0.0, 0.0]);
    let rest = kata_ops::evaluate(&tree).expect("GPU");
    for (path, part) in &tree.parts {
        let moved = rest[path]
            .iter()
            .zip(part.positions.iter())
            .map(|(a, b)| Vec3::from(*a).distance(Vec3::from(*b)))
            .fold(0.0, f32::max);
        let expected = if path.as_str().starts_with("body") { 0.5 } else { 0.0 };
        assert!((moved - expected).abs() < TOLERANCE, "{path} moved {moved}");
    }
    let has = |notes: &[String], text: &str| notes.iter().any(|note| note.contains(text));
    assert!(
        has(&report.defaults, r#"skin 1 binds joints ["hips"] differently"#),
        "{report:?}"
    );
    assert!(has(
        &report.defaults,
        r#"part path Shoe_Left derived from glTF name "Shoe | Left""#
    ));
    assert!(has(
        &report.defaults,
        "part path body.skin is taken; named this part body.skin.1"
    ));
    assert!(has(
        &report.losses,
        r#"nodes "toe socket" between it and its parent joint folded"#
    ));
}

#[test]
fn merged_skins_round_trip_bit_identically() {
    let (tree, _) = two_skins();
    let bytes = gltf::write(&tree).expect("write");
    let (again, report) = gltf::read(&bytes, None).expect("read");
    assert_eq!((report.defaults, report.losses), (vec![], vec![]));
    assert_eq!(kata_ops::diff(&tree, &again), kata_model::Diff::default());
    assert_eq!(gltf::write(&again).expect("write"), bytes);
}

#[test]
fn an_unskinned_unnamed_node_loses_its_joints_and_says_so() {
    let mut built = gltf::build(&tree()).expect("build");
    let shoe = built.part_nodes[&"shoe".parse::<SemanticPath>().expect("path")];
    let node = built.root["nodes"][shoe].as_object_mut().expect("node");
    for key in ["skin", "extras", "name"] {
        node.remove(key);
    }
    let (loaded, report) = gltf::read(&built.to_glb().expect("glb"), None).expect("read");
    let shoe = &loaded.parts[&"shoe".parse::<SemanticPath>().expect("path")];
    assert_eq!((shoe.joints.as_ref(), shoe.weights.as_ref()), (None, None));
    assert!(
        report
            .losses
            .iter()
            .any(|note| note.contains("dropped joints and weights of part shoe"))
    );
    assert!(
        report
            .defaults
            .iter()
            .any(|note| note.contains("has no name; named its part \"shoe\""))
    );
}

#[test]
fn a_node_cycle_above_a_joint_is_refused() {
    let mut built = gltf::build(&tree()).expect("build");
    let nodes = built.root["nodes"].as_array_mut().expect("nodes");
    let first = nodes.len();
    nodes.push(json!({"children": [0, first + 1]}));
    nodes.push(json!({"children": [first]}));
    let error = gltf::read(&built.to_glb().expect("glb"), None)
        .expect_err("cycle")
        .to_string();
    assert!(error.contains("form a cycle"), "{error}");
}
