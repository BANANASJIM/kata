use std::collections::BTreeMap;

use kata_lib::gltf;
use kata_model::{Image, Material, Mesh, Morph, MorphBind, PartTree, Report, SemanticPath, Skeleton};
use serde_json::{Value, json};

const IDENTITY: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

fn path(text: &str) -> SemanticPath {
    text.parse().expect(text)
}

fn quad(material: &str, morphs: &[(&str, f32)]) -> Mesh {
    Mesh {
        positions: vec![[0.0, 1.5, 0.0], [0.1, 1.5, 0.0], [0.0, 1.6, 0.0], [0.1, 1.6, 0.0]].into(),
        indices: vec![[0, 1, 2], [2, 1, 3]].into(),
        joints: Some(vec![[1, 0, 0, 0]; 4].into()),
        weights: Some(vec![[1.0, 0.0, 0.0, 0.0]; 4].into()),
        morphs: morphs
            .iter()
            .map(|&(name, delta)| {
                let morph = Morph {
                    positions: vec![[0.0, delta, 0.0]; 4].into(),
                    normals: None,
                };
                (name.to_owned(), morph)
            })
            .collect(),
        material: Some(material.into()),
        ..Mesh::default()
    }
}

fn tree() -> PartTree {
    PartTree {
        parts: BTreeMap::from([
            (path("Face"), quad("skin", &[("blink", -0.01), ("aa", 0.02)])),
            (path("FaceEye"), quad("eyes", &[("blink", -0.01), ("aa", 0.0)])),
            (path("Face_Brow"), quad("skin", &[("smile", 0.01)])),
        ]),
        skeleton: Some(Skeleton {
            names: vec!["Root".to_owned(), "Head".to_owned()].into(),
            parents: vec![-1, 0].into(),
            translations: vec![[0.0; 3], [0.0, 1.4, 0.0]].into(),
            rotations: vec![[0.0, 0.0, 0.0, 1.0]; 2].into(),
            scales: vec![[1.0; 3]; 2].into(),
            bind_reference: None,
            inverse_binds: vec![IDENTITY; 2].into(),
        }),
        materials: BTreeMap::from([
            ("eyes".to_owned(), Material::default()),
            ("skin".to_owned(), Material::default()),
        ]),
        images: BTreeMap::from([(
            "albedo".to_owned(),
            Image {
                mime_type: "image/png".into(),
                data: vec![137, 80, 78, 71].into(),
            },
        )]),
        ..PartTree::default()
    }
}

fn vrm0(extension: &Value) -> (PartTree, Report) {
    let mut built = gltf::build(&tree()).expect("builds");
    let root = &mut built.root;
    let eye = root["meshes"][1]["primitives"][0].clone();
    root["meshes"][0]["primitives"]
        .as_array_mut()
        .expect("primitives")
        .push(eye);
    let node = built.part_nodes[&path("FaceEye")];
    root["nodes"][node] = json!({"name": "Unused"});
    root["textures"] = json!([{"source": 0}]);
    root["extensions"] = json!({"VRM": extension});
    root["extensionsUsed"] = json!(["VRM"]);
    gltf::read(&built.to_glb().expect("glb"), None).expect("reads")
}

fn bind(part: &str, morph: &str, weight: f32) -> MorphBind {
    MorphBind {
        part: path(part),
        morph: morph.into(),
        weight,
    }
}

#[test]
fn vrm0_binds_land_on_the_parts_of_the_bound_mesh_only() {
    let (tree, report) = vrm0(&json!({
        "humanoid": {"humanBones": [
            {"bone": "hips", "node": 0},
            {"bone": "head", "node": 1},
            {"bone": "leftEye", "node": 2},
        ]},
        "blendShapeMaster": {"blendShapeGroups": [
            {"name": "Blink", "presetName": "blink", "binds": [{"mesh": 0, "index": 0, "weight": 100}]},
            {"name": "A", "presetName": "a", "binds": [{"mesh": 0, "index": 1, "weight": 50}]},
            {"name": "Smile", "presetName": "unknown", "binds": [{"mesh": 2, "index": 0, "weight": 100}],
             "materialValues": [{"materialName": "skin", "propertyName": "_Color", "targetValue": [1, 0, 0, 1]}]},
            {"name": "Surprised", "presetName": "unknown", "binds": [{"mesh": 2, "index": 0, "weight": 100}]},
        ]},
        "firstPerson": {},
    }));
    assert_eq!(
        tree.mapping.bones,
        BTreeMap::from([("pelvis".into(), "Root".into()), ("head".into(), "Head".into())])
    );
    let expressions = &tree.mapping.expressions;
    assert_eq!(
        expressions["eye.blink"],
        [bind("Face.skin", "blink", 1.0), bind("Face.eyes", "blink", 1.0)]
    );
    assert_eq!(expressions["mouth.aa"], [bind("Face.skin", "aa", 0.5)]);
    assert_eq!(expressions["extra.Smile"], [bind("Face_Brow", "smile", 1.0)]);
    assert_eq!(expressions["surprised"], [bind("Face_Brow", "smile", 1.0)]);
    for lost in [
        "dropped VRM humanoid bone leftEye (eye.L): its node is not a skin joint",
        "VRM expression Smile (extra.Smile): dropped materialValues; Kata expressions are morph binds",
        "dropped VRM firstPerson: Kata keeps the humanoid, expressions and materials",
    ] {
        assert!(
            report.losses.iter().any(|loss| loss == lost),
            "{lost}: {:?}",
            report.losses
        );
    }
}

#[test]
fn vrm0_mtoon_converts_as_three_vrm_does() {
    let gamma = |value: f32| value.powf(2.2);
    let (tree, report) = vrm0(&json!({
        "materialProperties": [
            {"name": "eyes", "shader": "VRM/UnlitTransparent", "renderQueue": 3000,
             "vectorProperties": {"_Color": [1.0, 0.5, 0.25, 0.5]}},
            {"name": "skin", "shader": "VRM/MToon", "renderQueue": 3001,
             "keywordMap": {"_ALPHABLEND_ON": true},
             "floatProperties": {"_ShadeToony": 0.5, "_ShadeShift": -0.2, "_IndirectLightIntensity": 0.3,
                                 "_OutlineWidth": 0.25, "_OutlineWidthMode": 1, "_UvAnimScrollY": 0.4,
                                 "_CullMode": 0, "_OutlineColorMode": 1, "_OutlineLightingMix": 0.6},
             "vectorProperties": {"_Color": [0.5, 0.5, 0.5, 0.8], "_ShadeColor": [0.6, 0.4, 0.3, 1.0],
                                  "_MainTex": [0.25, 0.0, 0.5, 0.5]},
             "textureProperties": {"_MainTex": 0, "_ShadeTexture": 0}},
        ],
    }));
    assert!(
        report
            .defaults
            .iter()
            .any(|note| note.contains("eyes, skin converted to MToon 1.0"))
    );
    let skin = serde_json::to_value(&tree.materials["skin"]).expect("serializes");
    let mtoon = &skin["mtoon"];
    let close = |value: &Value, expected: f32| (value.as_f64().expect("number") - f64::from(expected)).abs() < 1e-6;
    let base = &skin["pbrMetallicRoughness"]["baseColorFactor"];
    assert!(close(&base[0], gamma(0.5)) && close(&base[3], 0.8), "{base}");
    let shade = &mtoon["shadeColorFactor"];
    assert!(close(&shade[0], gamma(0.6)) && close(&shade[1], gamma(0.4)) && close(&shade[2], gamma(0.3)));
    let toony = 0.5f32.mul_add(0.5f32.mul_add(-0.2, 0.5), 0.5);
    let shift = 0.2 - (1.0 - toony);
    assert!(close(&mtoon["shadingToonyFactor"], toony));
    assert!(close(&mtoon["shadingShiftFactor"], shift));
    assert!(close(&mtoon["giEqualizationFactor"], 0.7));
    assert!(close(&mtoon["outlineWidthFactor"], 0.0025));
    assert_eq!(mtoon["outlineWidthMode"], json!("worldCoordinates"));
    assert!(close(&mtoon["uvAnimationScrollYSpeedFactor"], -0.4));
    assert!(close(&mtoon["outlineLightingMixFactor"], 0.6));
    assert_eq!(
        (skin["alphaMode"].as_str(), skin["doubleSided"].as_bool()),
        (Some("BLEND"), Some(true))
    );
    assert_eq!(mtoon["transparentWithZWrite"], false);
    assert_eq!(mtoon["renderQueueOffsetNumber"], 0);
    let texture = &skin["pbrMetallicRoughness"]["baseColorTexture"];
    assert_eq!(texture["image"], "albedo");
    assert_eq!(
        texture["extensions"]["KHR_texture_transform"],
        json!({"offset": [0.25, 0.5], "scale": [0.5, 0.5]})
    );
    assert_eq!(mtoon["shadeMultiplyTexture"]["image"], "albedo");
    let eyes = serde_json::to_value(&tree.materials["eyes"]).expect("serializes");
    let color = &eyes["pbrMetallicRoughness"]["baseColorFactor"];
    assert!(close(&color[1], gamma(0.5)) && close(&color[3], 0.5), "{color}");
    assert_eq!(eyes["mtoon"]["renderQueueOffsetNumber"], -1);
    assert_eq!(eyes["alphaMode"], "BLEND");
    assert!(close(&eyes["mtoon"]["shadeColorFactor"][2], gamma(0.25)));
}

#[test]
fn first_person_follows_each_imported_primitive_and_reports_bad_annotations() {
    let mut built = gltf::build(&tree()).expect("build");
    let node = built.part_nodes[&path("Face")];
    let root = &mut built.root;
    let extra = root["meshes"][1]["primitives"][0].clone();
    root["meshes"][0]["primitives"]
        .as_array_mut()
        .expect("primitives")
        .push(extra);
    root["extensions"] = json!({"VRMC_vrm": {"firstPerson": {"meshAnnotations": [
        {"node": node, "type": "thirdPersonOnly"},
        {"node": 0, "type": "auto"},
        {"node": node, "type": "unknown"}
    ]}}});
    root["extensionsUsed"] = json!(["VRMC_vrm"]);
    let (back, report) = gltf::read(&built.to_glb().expect("glb"), None).expect("import");
    assert_eq!(
        back.first_person,
        BTreeMap::from([
            (path("Face.skin"), kata_model::FirstPersonType::ThirdPersonOnly),
            (path("Face.eyes"), kata_model::FirstPersonType::ThirdPersonOnly),
        ])
    );
    assert!(report.losses.iter().any(|note| note.contains("node 0: no mesh")));
    assert!(report.losses.iter().any(|note| note.contains("meshAnnotations[2]")));
}
