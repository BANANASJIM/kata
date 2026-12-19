use std::collections::BTreeMap;

use kata_model::{ColorSpace, Mesh};
use kata_view::{Error, Frames, Options, PartInput, Recipe, SceneInput, ShadingChoice, TextureData, render_values};
use serde_json::json;

fn quad() -> Mesh {
    Mesh {
        positions: vec![[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.5, 0.5, 0.0], [-0.5, 0.5, 0.0]].into(),
        indices: vec![[0, 1, 2], [0, 2, 3]].into(),
        uvs: Some(vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]].into()),
        ..Mesh::default()
    }
}

fn textured_material(image: &str) -> serde_json::Value {
    json!({"open_pbr":{"base_color":{"image":image}}})
}

#[test]
fn render_values_supports_slash_names_raw_textures_and_only_filter() {
    let left = quad();
    let mut right = quad();
    right.positions = vec![[2.0, -0.5, 0.0], [3.0, -0.5, 0.0], [3.0, 0.5, 0.0], [2.0, 0.5, 0.0]].into();

    let mut materials = BTreeMap::new();
    materials.insert("material/tex".to_owned(), textured_material("image/albedo"));
    materials.insert(
        "material/solid".to_owned(),
        json!({"open_pbr":{"base_color":[0.,0.,1.]}}),
    );

    let mut images = BTreeMap::new();
    images.insert(
        "image/albedo".to_owned(),
        TextureData::Rgba8 {
            size: [2, 2],
            pixels: [255, 0, 0, 255].repeat(4),
            color_space: ColorSpace::Srgb,
        },
    );

    let mut options = Options::bundled().expect("bundled options");
    options.size = [32, 32];
    let recipe = Recipe {
        only: Some(vec!["body/left".to_owned()]),
        shading: Some(ShadingChoice::Named("flat".to_owned())),
        ..Recipe::default()
    };
    let solid = ["material/solid".into()];
    let tex = ["material/tex".into()];
    let input = SceneInput {
        parts: vec![
            PartInput {
                name: "body/left",
                mesh: &left,
                slots: &tex,
                assignments: &[0, 0],
                positions: &left.positions,
                normals: None,
            },
            PartInput {
                name: "body/right",
                mesh: &right,
                slots: &solid,
                assignments: &[0, 0],
                positions: &right.positions,
                normals: None,
            },
        ],
        materials: &materials,
        images: &images,
    };

    let out = render_values(&input, &json!([0.0, 0.0]), &recipe, &options, &Frames::new()).expect("render_values");
    assert_eq!(out.parts, vec!["body/left"]);
    assert_eq!(out.hidden, vec!["body/right"]);
    let center = out.color[16 * 32 + 16];
    assert!(center[0] > 240 && center[1] < 15 && center[2] < 15, "{center:?}");
    let png = out.png().expect("png");
    assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
}

#[test]
fn linear_rgba16_texture_encodes_properly_for_srgb_base_color() {
    let mesh = quad();
    let materials = BTreeMap::from([("material/tex".to_owned(), textured_material("image/half"))]);
    let half = u16::MAX / 2;
    let images = BTreeMap::from([(
        "image/half".to_owned(),
        TextureData::Rgba16 {
            size: [2, 2],
            pixels: [half, half, half, u16::MAX].repeat(4),
            color_space: ColorSpace::Linear,
        },
    )]);
    let mut options = Options::bundled().expect("bundled options");
    options.size = [16, 16];
    let recipe = Recipe {
        shading: Some(ShadingChoice::Named("flat".to_owned())),
        ..Recipe::default()
    };
    let tex = ["material/tex".into()];
    let input = SceneInput {
        parts: vec![PartInput {
            name: "quad",
            mesh: &mesh,
            slots: &tex,
            assignments: &[0, 0],
            positions: &mesh.positions,
            normals: None,
        }],
        materials: &materials,
        images: &images,
    };
    let out = render_values(&input, &json!([0.0, 0.0]), &recipe, &options, &Frames::new()).expect("render_values");
    let center = out.color[8 * 16 + 8];
    // 0.5 linear encodes to ~188 in 8-bit sRGB (not 128).
    assert!((i32::from(center[0]) - 188).abs() <= 2, "{center:?}");
}

#[test]
fn raw_texture_rejects_zero_size_or_mismatched_length() {
    let mesh = quad();
    let materials = BTreeMap::from([("material/tex".to_owned(), textured_material("image/bad"))]);
    let mut options = Options::bundled().expect("bundled options");
    options.size = [16, 16];
    let recipe = Recipe {
        shading: Some(ShadingChoice::Named("flat".to_owned())),
        ..Recipe::default()
    };
    for bad in [
        TextureData::Rgba8 {
            size: [0, 2],
            pixels: vec![],
            color_space: ColorSpace::Srgb,
        },
        TextureData::Rgba8 {
            size: [2, 2],
            pixels: vec![255; 4],
            color_space: ColorSpace::Srgb,
        },
        TextureData::Rgba16 {
            size: [2, 2],
            pixels: vec![u16::MAX; 8],
            color_space: ColorSpace::Linear,
        },
    ] {
        let images = BTreeMap::from([("image/bad".to_owned(), bad)]);
        let tex = ["material/tex".into()];
        let input = SceneInput {
            parts: vec![PartInput {
                name: "quad",
                mesh: &mesh,
                slots: &tex,
                assignments: &[0, 0],
                positions: &mesh.positions,
                normals: None,
            }],
            materials: &materials,
            images: &images,
        };
        let err = render_values(&input, &json!([0.0, 0.0]), &recipe, &options, &Frames::new())
            .expect_err("invalid raw texture");
        assert!(matches!(err, Error::Image(_)), "{err:?}");
    }
}
