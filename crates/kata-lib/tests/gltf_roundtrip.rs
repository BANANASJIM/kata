use std::collections::BTreeMap;

use kata_lib::gltf;
use kata_model::{
    Attribute, Carry, Image, Level, Material, Mesh, MinFilter, Morph, PartTree, Sampler, SemanticPath, Skeleton, Wrap,
    insert_column,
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
        "mtoon": {
            "shadeColorFactor": [0.9, 0.8, 0.7],
            "shadeMultiplyTexture": texture("albedo"),
            "shadingShiftFactor": -0.05,
            "shadingShiftTexture": {"image": "normal", "texCoord": 1, "scale": -0.25},
            "shadingToonyFactor": 0.8,
            "matcapFactor": [1.0, 0.9, 0.8],
            "matcapTexture": texture("normal"),
            "parametricRimColorFactor": [0.1, 0.1, 0.1],
            "rimMultiplyTexture": texture("normal"),
            "outlineWidthMode": "screenCoordinates",
            "outlineWidthFactor": 0.0015,
            "outlineWidthMultiplyTexture": texture("albedo"),
            "renderQueueOffsetNumber": -3,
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
    let mut uv1 = Attribute::floats(2, [0.1, 0.2].repeat(4));
    uv1.level = kata_model::Level::Corner;
    uv1.carry = kata_model::Carry::LinearInIsland;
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
        attributes: BTreeMap::from([
            ("_face_source".into(), Attribute::floats(2, [1.0, 0.5].repeat(4))),
            ("uv1".into(), uv1),
        ]),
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
        material: Some("skin".into()),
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
        ..PartTree::default()
    }
}

#[test]
fn skinned_morphed_mesh_round_trips_bit_identically() {
    let tree = skinned_character();
    let built = gltf::build(&tree).expect("build");
    assert!(built.root.get("extras").is_none());
    assert!(
        built.root["nodes"]
            .as_array()
            .expect("nodes")
            .iter()
            .all(|node| node.get("extras").is_none())
    );
    let bytes = built.to_glb().expect("write");
    let (back, report) = gltf::read(&bytes, None).expect("read");
    assert_eq!(format!("{tree:?}"), format!("{back:?}"));
    assert!(report.losses.is_empty() && report.defaults.is_empty(), "{report:?}");
    assert_eq!(gltf::build(&back).expect("build").to_glb().expect("rewrite"), bytes);
}

#[test]
fn dangling_material_names_the_part_and_fix() {
    let mut tree = skinned_character();
    tree.materials.remove("skin");
    let error = gltf::build(&tree).err().expect("dangling").to_string();
    assert!(
        error.contains("uses material \"skin\"") && error.contains("materials:"),
        "{error}"
    );
}

#[test]
fn material_values_are_kept_as_written() {
    let tree = skinned_character();
    let bytes = gltf::build(&tree).expect("build").to_glb().expect("write");
    let (back, _) = gltf::read(&bytes, None).expect("read");
    assert_eq!(back.materials, tree.materials);
    assert_eq!(back.images, tree.images);
    assert_eq!(back.parts[&path("hair.bangs.L")].material.as_deref(), Some("skin"));
}

fn read_json(value: &serde_json::Value) -> Result<(PartTree, kata_model::Report), gltf::Error> {
    gltf::read(value.to_string().as_bytes(), None)
}

#[test]
fn texture_extensions_survive_and_are_declared() {
    let bytes = gltf::build(&skinned_character())
        .expect("build")
        .to_glb()
        .expect("write");
    let built = gltf::build(&skinned_character()).expect("build");
    assert_eq!(
        built.root["extensionsUsed"],
        json!(["KHR_texture_transform", "VRMC_materials_mtoon"])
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
        "material \"m\": dropped mtoon.shadeMultiplyTexture, as image \"image0\" was not read",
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
fn the_mtoon_extension_is_read_back_whole_and_a_bad_one_is_named() {
    let bytes = gltf::build(&skinned_character())
        .expect("build")
        .to_glb()
        .expect("write");
    let (tree, report) = gltf::read(&bytes, None).expect("read");
    assert!(report.losses.is_empty(), "{report:?}");
    assert_eq!(
        tree.materials["skin"].mtoon,
        skinned_character().materials["skin"].mtoon
    );
    assert!(tree.materials["skin"].mtoon.is_some());
    let file = json!({
        "asset": {"version": "2.0"},
        "materials": [{"name": "m", "extensions": {"VRMC_materials_mtoon": {"specVersion": "1.0", "unknownField": 1}}}],
    });
    let error = read_json(&file).expect_err("unknown mtoon field").to_string();
    assert!(
        error.contains("material \"m\"") && error.contains("unknownField"),
        "{error}"
    );
    let file = json!({
        "asset": {"version": "2.0"},
        "materials": [{"name": "m", "extensions": {"VRMC_materials_mtoon": {"specVersion": "9"}}}],
    });
    let (_, report) = read_json(&file).expect("reads");
    assert!(
        report
            .losses
            .iter()
            .any(|loss| loss.contains("specVersion \"9\" is written as 1.0")),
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
    mesh.attributes.remove("uv1");
    mesh.attributes
        .insert("TEXCOORD_1".into(), Attribute::floats(2, [0.25, 0.75].repeat(4)));
    let (back, report) = gltf::read(&gltf::build(&tree).expect("build").to_glb().expect("write"), None).expect("read");
    assert!(report.losses.is_empty(), "{report:?}");
    let uv1 = &back.parts.values().next().expect("part").attributes["uv1"];
    assert_eq!(uv1.level, kata_model::Level::Corner);
    assert_eq!(uv1.carry, kata_model::Carry::LinearInIsland);
    assert_eq!(
        uv1.as_floats().expect("floats"),
        tree.parts.values().next().expect("part").attributes["TEXCOORD_1"]
            .as_floats()
            .expect("floats")
    );
    let mtoon = back.materials["skin"].mtoon.as_ref().expect("mtoon");
    assert_eq!(
        mtoon
            .shading_shift_texture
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
fn drifted_affine_inverse_binds_serialize_with_exact_affine_last_row() {
    let mut tree = skinned_character();
    let skeleton = tree.skeleton.as_mut().expect("skeleton");
    let mut binds = skeleton.inverse_binds.to_vec();
    binds[0][3] = [-0.0, 1e-7, -2e-7, f32::from_bits(1.0_f32.to_bits() - 2)];
    binds[1][3] = [0.0, -0.0, 0.0, 1.000_000_1];
    skeleton.inverse_binds = binds.into();

    let built = gltf::build(&tree).expect("build");
    let accessor_index = built.root["skins"][0]["inverseBindMatrices"]
        .as_u64()
        .expect("ibm accessor");
    let accessor = &built.root["accessors"][usize::try_from(accessor_index).expect("accessor index")];
    let view_index = accessor["bufferView"].as_u64().expect("bufferView");
    let view = &built.root["bufferViews"][usize::try_from(view_index).expect("view index")];
    let start = usize::try_from(view["byteOffset"].as_u64().expect("byteOffset")).expect("offset");
    let len = usize::try_from(view["byteLength"].as_u64().expect("byteLength")).expect("length");
    let expected = [0.0_f32, 0.0, 0.0, 1.0].map(f32::to_bits);
    let words: Vec<u32> = built.bin[start..start + len]
        .as_chunks::<4>()
        .0
        .iter()
        .copied()
        .map(u32::from_le_bytes)
        .collect();
    assert_eq!(words.len(), 3 * 16);
    for matrix in words.as_chunks::<16>().0 {
        assert_eq!([matrix[3], matrix[7], matrix[11], matrix[15]], expected);
    }

    let (back, report) = gltf::read(&built.to_glb().expect("glb"), None).expect("read");
    assert!(report.losses.is_empty(), "{report:?}");
    let back_skeleton = back.skeleton.expect("skeleton");
    let reference = skinned_character().skeleton.expect("skeleton");
    for (actual, original) in back_skeleton.inverse_binds.iter().zip(reference.inverse_binds.iter()) {
        assert_eq!(actual[..3], original[..3]);
        assert_eq!(actual[3].map(f32::to_bits), expected);
    }
}

#[test]
fn non_affine_or_non_finite_inverse_binds_are_rejected_on_export() {
    let mut non_affine = skinned_character();
    let skeleton = non_affine.skeleton.as_mut().expect("skeleton");
    let mut binds = skeleton.inverse_binds.to_vec();
    binds[1][3] = [0.0, 0.0, 0.5, 1.0];
    skeleton.inverse_binds = binds.into();
    let error = gltf::build(&non_affine).err().expect("non-affine").to_string();
    assert!(error.contains("spine") && error.contains("non-affine"), "{error}");

    let mut non_finite = skinned_character();
    let skeleton = non_finite.skeleton.as_mut().expect("skeleton");
    let mut binds = skeleton.inverse_binds.to_vec();
    binds[2][0][0] = f32::NAN;
    skeleton.inverse_binds = binds.into();
    let error = gltf::build(&non_finite).err().expect("non-finite").to_string();
    assert!(error.contains("head") && error.contains("non-finite"), "{error}");
}

#[test]
fn lowercase_kata_corner_attributes_map_to_gltf_semantics() {
    let mut tree = skinned_character();
    let mesh = tree.parts.values_mut().next().expect("part");
    mesh.attributes
        .insert("tangent".into(), Attribute::floats(3, [2.0, 0.0, 0.0].repeat(4)));
    mesh.attributes
        .insert("uv1".into(), Attribute::floats(2, [0.25, 0.75].repeat(4)));
    mesh.attributes
        .insert("color".into(), Attribute::floats(4, [0.5, 0.25, 1.0, 0.8].repeat(4)));

    let built = gltf::build(&tree).expect("build");
    let prim_attrs = &built.root["meshes"][0]["primitives"][0]["attributes"];
    assert!(prim_attrs.get("TANGENT").is_some(), "{prim_attrs}");
    assert!(prim_attrs.get("TEXCOORD_1").is_some(), "{prim_attrs}");
    assert!(prim_attrs.get("COLOR_0").is_some(), "{prim_attrs}");

    let (back, report) = gltf::read(&built.to_glb().expect("glb"), None).expect("read");
    assert!(report.losses.is_empty(), "{report:?}");
    let back_mesh = back.parts.values().next().expect("part");
    assert_eq!(back_mesh.attributes["tangent"].level, kata_model::Level::Corner);
    assert_eq!(back_mesh.attributes["tangent"].width, 4);
    assert_eq!(
        back_mesh.attributes["tangent"].as_floats().expect("floats"),
        &[1.0, 0.0, 0.0, 1.0].repeat(4)[..]
    );
    assert_eq!(back_mesh.attributes["uv1"].level, kata_model::Level::Corner);
    assert_eq!(
        back_mesh.attributes["uv1"].as_floats().expect("floats"),
        &[0.25, 0.75].repeat(4)[..]
    );
    assert_eq!(back_mesh.attributes["color"].level, kata_model::Level::Corner);
    assert_eq!(
        back_mesh.attributes["color"].as_floats().expect("floats"),
        &[0.5, 0.25, 1.0, 0.8].repeat(4)[..]
    );
}

#[test]
fn columns_of_several_levels_write_one_vertex_attribute_under_the_bare_name() {
    let column = |level, width, rows: usize, value: f32| Attribute {
        level,
        carry: Carry::Majority,
        ..Attribute::floats(width, vec![value; width * rows])
    };
    let mut mesh = Mesh {
        positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]].into(),
        indices: vec![[0, 1, 2]].into(),
        uvs: Some(vec![[0.0; 2]; 3].into()),
        ..Mesh::default()
    };
    for (name, width) in [("color", 4), ("uv1", 2), ("_FOO", 1)] {
        for (level, rows, value) in [(Level::Point, 3, 0.25), (Level::Corner, 3, 0.75), (Level::Face, 1, 0.5)] {
            insert_column(&mut mesh.attributes, name, column(level, width, rows, value));
        }
    }
    // Only a point column fits the attribute here.
    insert_column(&mut mesh.attributes, "tangent", column(Level::Point, 3, 3, 1.0));
    insert_column(&mut mesh.attributes, "tangent", column(Level::Corner, 1, 3, 1.0));
    let tree = PartTree {
        parts: [(path("sheet"), mesh)].into(),
        ..PartTree::default()
    };
    let built = gltf::build(&tree).expect("built");
    let written = built.root["meshes"][0]["primitives"][0]["attributes"]
        .as_object()
        .expect("attributes");
    assert_eq!(
        written.keys().collect::<std::collections::BTreeSet<_>>(),
        ["COLOR_0", "POSITION", "TANGENT", "TEXCOORD_0", "TEXCOORD_1", "_FOO"]
            .map(String::from)
            .iter()
            .collect()
    );
    let (read, _) = gltf::read(&built.to_glb().expect("glb"), None).expect("read");
    let read = &read.parts[&path("sheet")];
    for name in ["color", "uv1", "_FOO"] {
        let values = read.vertex_column(name).expect(name).as_floats().expect("floats");
        assert!(
            values.iter().all(|&v| (v - 0.75).abs() < f32::EPSILON),
            "{name}: {values:?}"
        );
    }
}
