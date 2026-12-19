use std::collections::BTreeMap;

use kata_model::{ColorSpace, Material, Mesh, Pbr, TextureRef};
use kata_view::{Error, Frames, Options, PartInput, Recipe, SceneInput, ShadingChoice, TextureData, render_values};
use serde_json::json;

fn quad(material: Option<&str>) -> Mesh {
    Mesh {
        positions: vec![[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.5, 0.5, 0.0], [-0.5, 0.5, 0.0]].into(),
        indices: vec![[0, 1, 2], [0, 2, 3]].into(),
        uvs: Some(vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]].into()),
        material: material.map(str::to_owned),
        ..Mesh::default()
    }
}

fn textured_material(image: &str) -> Material {
    Material {
        pbr_metallic_roughness: Some(Pbr {
            base_color_factor: Some([1.0, 1.0, 1.0, 1.0]),
            base_color_texture: Some(TextureRef::new(image.to_owned())),
            ..Pbr::default()
        }),
        ..Material::default()
    }
}

#[test]
fn render_values_supports_slash_names_raw_textures_and_only_filter() {
    let left = quad(Some("tex"));
    let mut right = quad(Some("solid"));
    right.positions = vec![[2.0, -0.5, 0.0], [3.0, -0.5, 0.0], [3.0, 0.5, 0.0], [2.0, 0.5, 0.0]].into();

    let mut materials = BTreeMap::new();
    materials.insert("tex".to_owned(), textured_material("albedo"));
    materials.insert(
        "solid".to_owned(),
        Material {
            pbr_metallic_roughness: Some(Pbr {
                base_color_factor: Some([0.0, 0.0, 1.0, 1.0]),
                ..Pbr::default()
            }),
            ..Material::default()
        },
    );

    let mut images = BTreeMap::new();
    images.insert(
        "albedo".to_owned(),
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
    let input = SceneInput {
        parts: vec![
            PartInput {
                name: "body/left",
                mesh: &left,
                positions: &left.positions,
                normals: None,
            },
            PartInput {
                name: "body/right",
                mesh: &right,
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
    let mesh = quad(Some("tex"));
    let materials = BTreeMap::from([("tex".to_owned(), textured_material("half"))]);
    let half = u16::MAX / 2;
    let images = BTreeMap::from([(
        "half".to_owned(),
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
    let input = SceneInput {
        parts: vec![PartInput {
            name: "quad",
            mesh: &mesh,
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
    let mesh = quad(Some("tex"));
    let materials = BTreeMap::from([("tex".to_owned(), textured_material("bad"))]);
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
        let images = BTreeMap::from([("bad".to_owned(), bad)]);
        let input = SceneInput {
            parts: vec![PartInput {
                name: "quad",
                mesh: &mesh,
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
