use std::collections::BTreeMap;

use kata_model::{Material, Mesh, Pbr, TextureRef};
use kata_view::{Frames, Options, PartInput, Recipe, SceneInput, ShadingChoice, TextureData, render_values};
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

#[test]
fn render_values_supports_slash_names_raw_textures_and_only_filter() {
    let left = quad(Some("tex"));
    let mut right = quad(Some("solid"));
    right.positions = vec![[2.0, -0.5, 0.0], [3.0, -0.5, 0.0], [3.0, 0.5, 0.0], [2.0, 0.5, 0.0]].into();

    let mut materials = BTreeMap::new();
    materials.insert(
        "tex".to_owned(),
        Material {
            pbr_metallic_roughness: Some(Pbr {
                base_color_factor: Some([1.0, 1.0, 1.0, 1.0]),
                base_color_texture: Some(TextureRef::new("albedo".to_owned())),
                ..Pbr::default()
            }),
            ..Material::default()
        },
    );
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
