use std::collections::BTreeMap;

use kata_lib::gltf;
use kata_model::{
    AllowedContact, Anchor, Attachment, Attribute, Carry, Image, Level, Mapping, Material, Mesh, MinFilter, Morph,
    MorphBind, PartTree, Relations, RigidAttachment, Sampler, SemanticPath, Skeleton, Step, Values, Wrap,
};
use serde_json::json;

fn path(text: &str) -> SemanticPath {
    text.parse().expect(text)
}

fn materials() -> BTreeMap<String, Material> {
    let texture = |image: &str| json!({"image": image, "texCoord": 1});
    let full = json!({
        "pbrMetallicRoughness": {
            "baseColorFactor": [0.1, 0.2, 0.3, 0.5],
            "baseColorTexture": {"image": "albedo", "extensions": {"KHR_texture_transform": {"offset": [0.5, 0.0]}}},
            "metallicFactor": 0.0,
            "roughnessFactor": 0.85,
            "metallicRoughnessTexture": texture("albedo"),
        },
        "normalTexture": {"image": "normal", "scale": 0.7, "sampler": {"magFilter": "nearest", "wrapS": "clamp_to_edge"}},
        "occlusionTexture": {"image": "albedo", "strength": 0.4},
        "emissiveTexture": texture("albedo"),
        "emissiveFactor": [0.0, 0.5, 1.0],
        "alphaMode": "MASK",
        "alphaCutoff": 0.25,
        "doubleSided": true,
        "toon": {
            "class": "skin",
            "channels": {
                "shade": {"value": [0.9, 0.8, 0.7], "texture": texture("albedo")},
                "shadow_bias": {"texture": {"image": "normal", "texCoord": 1}, "component": "g", "scale": -0.25},
                "studio.fuzz": {"value": 0.5},
                "matcap": {"value": [1.0, 0.9, 0.8], "texture": texture("normal")},
                "rim.color": {"value": [0.1, 0.1, 0.1], "texture": texture("normal")},
                "outline.width": {"texture": texture("albedo"), "component": "g"},
                "order.queue_offset": {"value": -3},
            },
            "ramp": {"stops": [{"at": -0.235, "color": "shade"}, {"at": 0.145, "color": "base"}], "interpolation": "smooth"},
            "outline": {"mode": "hull", "width": 0.0015, "unit": "screen_ratio"},
        },
    });
    let sparse = json!({"pbrMetallicRoughness": {"roughnessFactor": 0.5}});
    BTreeMap::from([
        ("skin".to_owned(), serde_json::from_value(full).expect("full material")),
        (
            "plain".to_owned(),
            serde_json::from_value(sparse).expect("sparse material"),
        ),
        ("empty".to_owned(), Material::default()),
    ])
}

fn images() -> BTreeMap<String, Image> {
    let image = |mime_type: &str, data: &[u8]| Image {
        mime_type: mime_type.into(),
        data: data.into(),
    };
    BTreeMap::from([
        ("albedo".to_owned(), image("image/png", &[137, 80, 78, 71, 1, 2, 3])),
        ("normal".to_owned(), image("image/jpeg", &[255, 216, 255, 0])),
    ])
}

fn skinned_character() -> PartTree {
    let mesh = Mesh {
        positions: [[0.0, 0.0, 0.0], [1.0, -0.0, 0.1], [0.0, 1.0, 1e-30], [1.5, 1.25, -3.75]].into(),
        indices: [[0, 1, 2], [2, 1, 3]].into(),
        normals: Some([[0.0, 0.0, 1.0]; 4].into()),
        uvs: Some([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.3, 0.7]].into()),
        joints: Some([[0, 1, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0], [1, 0, 0, 0]].into()),
        weights: Some(
            [
                [0.75, 0.25, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.6, 0.4, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
            ]
            .into(),
        ),
        attributes: BTreeMap::from([("_face_source".into(), Attribute::floats(2, [1.0, 0.5].repeat(4)))]),
        morphs: vec![
            (
                "blink".into(),
                Morph {
                    positions: [[0.0, -0.01, 0.0]; 4].into(),
                    normals: None,
                },
            ),
            (
                "aa".into(),
                Morph {
                    positions: [[0.1, 0.2, 0.3]; 4].into(),
                    normals: Some([[0.0, 0.1, -0.1]; 4].into()),
                },
            ),
        ],
        regions: BTreeMap::from([("scalp".into(), [1u32].into())]),
        material: Some("skin".into()),
        landmarks: BTreeMap::from([(
            "brow".into(),
            Anchor {
                face: 1,
                barycentric: [0.2, 0.3, 0.5],
            },
        )]),
        ..Mesh::default()
    };
    let skeleton = Skeleton {
        names: ["hips".into(), "spine".into(), "head".into()].into(),
        parents: [-1, 0, 1].into(),
        translations: [[0.0, 1.0, 0.0], [0.0, 0.2, 0.01], [0.0, 0.3, 0.0]].into(),
        rotations: [
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.382_683_43, 0.923_879_5],
            [0.0, 0.0, 0.0, 1.0],
        ]
        .into(),
        scales: [[1.0; 3], [1.0, 1.0, 1.0], [0.5, 0.5, 0.5]].into(),
        bind_reference: None,
        inverse_binds: [
            [
                [1.0, 0.0, 0.0, 0.1],
                [0.0, 1.0, 0.0, -1.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, -1.2],
                [0.0, 0.0, 1.0, 0.3],
                [0.0, 0.0, 0.0, 1.0],
            ],
            [
                [2.0, 0.0, 0.0, 0.0],
                [0.0, 2.0, 0.0, -3.0],
                [0.0, 0.0, 2.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        ]
        .into(),
    };
    PartTree {
        parts: BTreeMap::from([(path("head.face"), mesh.clone()), (path("hair.bangs.L"), mesh)]),
        skeleton: Some(skeleton),
        materials: materials(),
        images: images(),
        relations: relations(),
        mapping: mapping(),
        standard: Some(1),
    }
}

fn mapping() -> Mapping {
    Mapping {
        bones: BTreeMap::from([("head".into(), "head".into())]),
        expressions: BTreeMap::from([(
            "eye.blink".into(),
            vec![MorphBind {
                part: path("head.face"),
                morph: "blink".into(),
                weight: 1.0,
            }],
        )]),
    }
}

fn relations() -> Relations {
    Relations {
        allowed_contacts: vec![AllowedContact {
            a: path("hair"),
            b: path("head.face"),
        }],
        rigid_attachments: vec![RigidAttachment {
            part: path("hair.bangs.L"),
            region: Some("scalp".into()),
            joint: "head".into(),
            tolerance: 0.001,
        }],
        attachments: vec![Attachment {
            part: path("hair.bangs.L"),
            surface: path("head.face"),
        }],
        ..Relations::default()
    }
}

#[test]
fn skinned_morphed_mesh_round_trips_bit_identically() {
    let tree = skinned_character();
    let bytes = gltf::write(&tree).expect("write");
    let (back, report) = gltf::read(&bytes, None).expect("read");
    assert_eq!(format!("{tree:?}"), format!("{back:?}"));
    assert!(report.losses.is_empty() && report.defaults.is_empty(), "{report:?}");
    assert_eq!(gltf::write(&back).expect("rewrite"), bytes);
}

#[test]
fn a_polygon_cage_round_trips_bit_identically() {
    let mut tree = skinned_character();
    let face = tree.parts.get_mut(&path("head.face")).expect("face");
    face.indices = [[0, 1, 3], [0, 3, 2]].into();
    face.polygon_sizes = Some([4].into());
    face.point_ids = Some([3, 0, u64::MAX, 2].into());
    face.face_ids = Some([1 << 63].into());
    face.validate().expect("valid cage");
    let bytes = gltf::write(&tree).expect("write");
    let (back, report) = gltf::read(&bytes, None).expect("read");
    assert_eq!(format!("{tree:?}"), format!("{back:?}"));
    assert!(report.losses.is_empty() && report.defaults.is_empty(), "{report:?}");
    assert_eq!(gltf::write(&back).expect("rewrite"), bytes);
}

#[test]
fn dangling_material_names_the_part_and_fix() {
    let mut tree = skinned_character();
    tree.materials.remove("skin");
    let error = gltf::write(&tree).expect_err("dangling").to_string();
    assert!(
        error.contains("uses material \"skin\"") && error.contains("with_material"),
        "{error}"
    );
}

#[test]
fn material_values_are_kept_as_written() {
    let tree = skinned_character();
    let bytes = gltf::write(&tree).expect("write");
    let (back, _) = gltf::read(&bytes, None).expect("read");
    assert_eq!(back.materials, tree.materials);
    assert_eq!(back.images, tree.images);
    assert_eq!(back.parts[&path("hair.bangs.L")].material.as_deref(), Some("skin"));
}

#[test]
fn attributes_of_every_level_and_type_round_trip_bit_identically() {
    let mut tree = skinned_character();
    let part = tree.parts.get_mut(&path("head.face")).expect("part");
    let typed = |level, carry, width, values| Attribute {
        level,
        carry,
        width,
        values,
        edges: None,
    };
    part.attributes.extend([
        ("plain name".into(), Attribute::floats(1, [0.0, -0.0, 1.5, f32::MIN])),
        (
            "_CORNER".into(),
            typed(Level::Corner, Carry::LinearInIsland, 2, Values::F32([0.5; 8].into())),
        ),
        (
            "material_id".into(),
            typed(Level::Face, Carry::Majority, 1, Values::I32([3, -7].into())),
        ),
        ("wide".into(), Attribute::floats(5, [1.0; 20])),
        (
            "ring".into(),
            Attribute {
                edges: Some([[1, 2], [0, u64::MAX]].into()),
                ..typed(Level::Edge, Carry::Derive, 1, Values::I32([1, 2].into()))
            },
        ),
        (
            "style".into(),
            typed(Level::Part, Carry::Recompute, 2, Values::F32([0.25, 4.0].into())),
        ),
    ]);
    part.validate().expect("valid attributes");
    let bytes = gltf::write(&tree).expect("write");
    let (back, report) = gltf::read(&bytes, None).expect("read");
    assert_eq!(format!("{tree:?}"), format!("{back:?}"));
    assert!(report.losses.is_empty() && report.defaults.is_empty(), "{report:?}");
    assert_eq!(gltf::write(&back).expect("rewrite"), bytes);
}

fn read_json(value: &serde_json::Value) -> Result<(PartTree, kata_model::Report), gltf::Error> {
    gltf::read(value.to_string().as_bytes(), None)
}

#[test]
fn texture_extensions_survive_and_are_declared() {
    let bytes = gltf::write(&skinned_character()).expect("write");
    let built = gltf::build(&skinned_character()).expect("build");
    assert_eq!(
        built.root["extensionsUsed"],
        json!(["KATA_materials_toon", "KHR_texture_transform"])
    );
    assert!(built.root.get("extensionsRequired").is_none());
    let (_, report) = gltf::read(&bytes, None).expect("read");
    assert!(report.losses.is_empty(), "{report:?}");
}

#[test]
fn valid_files_with_unkept_data_load_with_losses_and_renames() {
    let file = json!({
        "asset": {"version": "2.0"},
        "images": [{"uri": "a.png"}],
        "textures": [{"source": 0}],
        "materials": [
            {"name": "m", "extras": {"a": 1}, "pbrMetallicRoughness": {"baseColorTexture": {"index": 0, "extras": {}}},
             "extensions": {"VRMC_materials_mtoon": {"specVersion": "1.1", "extras": {}, "shadeMultiplyTexture": {"index": 0}}}},
            {"name": "m"}
        ],
        "extensionsUsed": ["VRMC_materials_mtoon"]
    });
    let (tree, report) = read_json(&file).expect("loads");
    assert_eq!(tree.materials.keys().collect::<Vec<_>>(), ["m", "m.1"]);
    assert!(tree.images.is_empty());
    let text = report.losses.join("\n");
    for expected in [
        "image \"image0\" not read from a.png",
        "extras inside material",
        "material \"m\": dropped pbrMetallicRoughness.baseColorTexture, as image \"image0\" was not read",
        "material \"m\": dropped toon.channels.shade.texture, as image \"image0\" was not read",
        "specVersion \"1.1\"",
    ] {
        assert!(text.contains(expected), "{expected}: {text}");
    }
    assert!(
        report
            .defaults
            .iter()
            .any(|note| note.contains("two materials are named")),
        "{report:?}"
    );
}

#[test]
fn texture_index_out_of_range_names_material_and_count() {
    let file = json!({
        "asset": {"version": "2.0"},
        "materials": [{"name": "m", "extensions": {"VRMC_materials_mtoon": {"specVersion": "1.0", "matcapTexture": {"index": 5}}}}],
    });
    let error = read_json(&file).expect_err("bad index").to_string();
    assert!(
        error.contains("material \"m\"") && error.contains("texture 5") && error.contains("0 textures"),
        "{error}"
    );
}

#[test]
fn the_toon_extension_is_read_back_whole_and_a_bad_one_is_named() {
    let bytes = gltf::write(&skinned_character()).expect("write");
    let (tree, report) = gltf::read(&bytes, None).expect("read");
    assert!(report.losses.is_empty(), "{report:?}");
    assert_eq!(tree.materials["skin"].toon, skinned_character().materials["skin"].toon);
    assert!(tree.materials["skin"].toon.is_some());
    let file = json!({
        "asset": {"version": "2.0"},
        "materials": [{"name": "m", "extensions": {"KATA_materials_toon": {"specVersion": "0.1", "channels": {"shadow_bais": {}}}}}],
    });
    let error = read_json(&file).expect_err("no such channel").to_string();
    assert!(
        error.contains("material \"m\"") && error.contains("/channels/shadow_bais"),
        "{error}"
    );
    let file = json!({
        "asset": {"version": "2.0"},
        "materials": [{"name": "m", "extensions": {"KATA_materials_toon": {"specVersion": "9"}}}],
    });
    let (_, report) = read_json(&file).expect("reads");
    assert!(
        report
            .losses
            .iter()
            .any(|loss| loss.contains("specVersion \"9\" is written as 0.1")),
        "{report:?}"
    );
}

#[test]
fn one_image_can_have_several_samplers_and_texture_indices_are_not_image_indices() {
    let tree = skinned_character();
    let built = gltf::build(&tree).expect("build");
    let sources: Vec<_> = built.root["textures"]
        .as_array()
        .expect("textures")
        .iter()
        .map(|texture| (texture["source"].as_u64(), texture.get("sampler").is_some()))
        .collect();
    assert!(sources.len() > tree.images.len(), "{sources:?}");
    assert_eq!(built.root["samplers"], json!([{"magFilter": 9728, "wrapS": 33071}]));
    let (back, report) = gltf::read(&built.to_glb().expect("glb"), None).expect("read");
    assert!(report.losses.is_empty(), "{report:?}");
    assert_eq!(back.materials, tree.materials);
}

#[test]
fn a_file_with_shuffled_textures_reads_each_reference_to_its_image_and_sampler() {
    let file = json!({
        "asset": {"version": "2.0"},
        "images": [{"bufferView": 0, "mimeType": "image/png", "name": "a"}, {"bufferView": 0, "mimeType": "image/png", "name": "b"}],
        "bufferViews": [{"buffer": 0, "byteLength": 1}],
        "buffers": [{"byteLength": 1, "uri": "data:application/octet-stream;base64,AA=="}],
        "samplers": [{"wrapS": 33648, "wrapT": 33071, "minFilter": 9987}],
        "textures": [{"source": 1}, {"source": 0, "sampler": 0}, {"source": 0}],
        "materials": [{
            "name": "m",
            "pbrMetallicRoughness": {"baseColorTexture": {"index": 1, "texCoord": 1}, "metallicRoughnessTexture": {"index": 2}},
            "normalTexture": {"index": 0}
        }],
    });
    let (tree, report) = read_json(&file).expect("loads");
    assert!(report.losses.is_empty(), "{report:?}");
    let material = &tree.materials["m"];
    let base = material
        .pbr_metallic_roughness
        .as_ref()
        .and_then(|pbr| pbr.base_color_texture.as_ref())
        .expect("base");
    assert_eq!((base.image.as_str(), base.tex_coord), ("a", Some(1)));
    assert_eq!(
        base.sampler,
        Some(Sampler {
            wrap_s: Some(Wrap::MirroredRepeat),
            wrap_t: Some(Wrap::ClampToEdge),
            min_filter: Some(MinFilter::LinearMipmapLinear),
            mag_filter: None,
        })
    );
    assert_eq!(
        material.normal_texture.as_ref().map(|texture| texture.image.as_str()),
        Some("b")
    );
    let rewritten = gltf::build(&tree).expect("build");
    assert_eq!(rewritten.root["textures"].as_array().map(Vec::len), Some(3));
    assert_eq!(rewritten.root["samplers"].as_array().map(Vec::len), Some(1));
}

#[test]
fn a_second_uv_set_and_the_texcoord_that_names_it_round_trip() {
    let mut tree = skinned_character();
    let mesh = tree.parts.values_mut().next().expect("part");
    mesh.attributes
        .insert("TEXCOORD_1".into(), Attribute::floats(2, [0.25, 0.75].repeat(4)));
    let (back, report) = gltf::read(&gltf::write(&tree).expect("write"), None).expect("read");
    assert!(report.losses.is_empty(), "{report:?}");
    assert_eq!(
        back.parts.values().next().expect("part").attributes["TEXCOORD_1"],
        tree.parts.values().next().expect("part").attributes["TEXCOORD_1"]
    );
    let toon = back.materials["skin"].toon.as_ref().expect("toon");
    assert_eq!(
        toon.channels["shadow_bias"]
            .texture
            .as_ref()
            .and_then(|texture| texture.tex_coord),
        Some(1)
    );
}

#[test]
fn required_material_extensions_load_with_diffuse_kept_as_base_colour() {
    let file = json!({
        "asset": {"version": "2.0"},
        "materials": [{
            "name": "m",
            "extensions": {"KHR_materials_pbrSpecularGlossiness": {
                "diffuseFactor": [0.5, 0.25, 1.0, 1.0],
                "glossinessFactor": 0.4,
                "specularFactor": [1.0, 1.0, 1.0]
            }}
        }],
        "extensionsUsed": ["KHR_materials_pbrSpecularGlossiness"],
        "extensionsRequired": ["KHR_materials_pbrSpecularGlossiness"]
    });
    let (tree, report) = read_json(&file).expect("loads");
    let pbr = tree.materials["m"].pbr_metallic_roughness.as_ref().expect("pbr");
    assert_eq!(pbr.base_color_factor, Some([0.5, 0.25, 1.0, 1.0]));
    let text = report.losses.join("\n");
    assert!(
        text.contains("glossinessFactor") && text.contains("specularFactor"),
        "{text}"
    );
}

#[test]
fn recipes_save_as_a_step_list_and_nested_sources_of_old_files_read_as_steps() {
    let mut tree = skinned_character();
    let face = path("head.face");
    tree.parts.get_mut(&face).expect("face").recipe = vec![
        Step::new("agent", json!({})).into(),
        Step::new("sculpt", json!({"layers": []})).into(),
    ];
    let mut built = gltf::build(&tree).expect("build");
    let node = built.root["nodes"]
        .as_array_mut()
        .expect("nodes")
        .iter_mut()
        .find(|node| node["extras"]["kata"]["path"] == "head.face")
        .expect("face node");
    let kata = &mut node["extras"]["kata"];
    assert!(kata.get("source").is_none());
    assert_eq!(kata["recipe"].as_array().map(Vec::len), Some(2));
    kata.as_object_mut().expect("extras").remove("recipe");
    kata["source"] = json!({"op": "sculpt", "params": {"layers": [], "on": {"op": "agent", "params": {}}}});
    let (back, _) = gltf::read(&built.to_glb().expect("GLB"), None).expect("read");
    assert_eq!(back.parts[&face].recipe, tree.parts[&face].recipe);
}
