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
                edges: &[],
                triangle_colors: &[],
                edge_colors: &[],
            },
            PartInput {
                name: "body/right",
                mesh: &right,
                slots: &solid,
                assignments: &[0, 0],
                positions: &right.positions,
                normals: None,
                edges: &[],
                triangle_colors: &[],
                edge_colors: &[],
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
            edges: &[],
            triangle_colors: &[],
            edge_colors: &[],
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
                edges: &[],
                triangle_colors: &[],
                edge_colors: &[],
            }],
            materials: &materials,
            images: &images,
        };
        let err = render_values(&input, &json!([0.0, 0.0]), &recipe, &options, &Frames::new())
            .expect_err("invalid raw texture");
        assert!(matches!(err, Error::Image(_)), "{err:?}");
    }
}

#[test]
fn faceless_edge_curves_render_as_camera_facing_ribbons_with_pick_invariance() {
    let mut curve_mesh = Mesh {
        positions: vec![[0.0, -0.5, 0.0], [0.0, 0.0, 0.0], [0.0, 0.5, 0.0]].into(),
        indices: vec![].into(),
        ..Mesh::default()
    };
    curve_mesh.attributes.insert(
        "curve_width".to_owned(),
        kata_model::Attribute::floats(1, vec![0.12, 0.12, 0.12]),
    );
    let edges = [[0u32, 1], [1, 2]];
    let materials = BTreeMap::new();
    let images = BTreeMap::new();
    let mut options = Options::bundled().expect("bundled options");
    options.size = [48, 48];
    let cam = json!({"position": [0.0, 0.0, 2.0], "look_at": [0.0, 0.0, 0.0], "height": 1.2});
    let input = SceneInput {
        parts: vec![PartInput {
            name: "guides/line",
            mesh: &curve_mesh,
            slots: &[],
            assignments: &[],
            positions: &curve_mesh.positions,
            normals: None,
            edges: &edges,
            triangle_colors: &[],
            edge_colors: &[],
        }],
        materials: &materials,
        images: &images,
    };

    let clay = render_values(
        &input,
        &cam,
        &Recipe {
            shading: Some(ShadingChoice::Named("clay".to_owned())),
            ..Recipe::default()
        },
        &options,
        &Frames::new(),
    )
    .expect("clay curve render");
    let flat = render_values(
        &input,
        &cam,
        &Recipe {
            shading: Some(ShadingChoice::Named("flat".to_owned())),
            ..Recipe::default()
        },
        &options,
        &Frames::new(),
    )
    .expect("flat curve render");
    assert_eq!(clay.parts, vec!["guides/line"]);
    assert!(clay.defaults.iter().all(|d| !d.contains("curve_width")));
    // Measurement channels are identical across shaders.
    assert_eq!(clay.id, flat.id);
    assert_eq!(clay.depth, flat.depth);
    assert_eq!(clay.normal, flat.normal);
    // Upper and lower halves of the vertical curve map cleanly to edges 1 and 0.
    let lower = clay.id[34 * 48 + 24];
    let upper = clay.id[14 * 48 + 24];
    assert_eq!(lower, [0, 0]);
    assert_eq!(upper, [0, 1]);
    assert!((clay.depth[24 * 48 + 24] - 2.0).abs() < 1e-3);

    // Omitting curve_width uses default width (5 mm) and records it in output.defaults.
    let default_curve = Mesh {
        positions: vec![[0.0, -0.05, 0.0], [0.0, 0.05, 0.0]].into(),
        indices: vec![].into(),
        ..Mesh::default()
    };
    let single_edge = [[0u32, 1]];
    let input_default = SceneInput {
        parts: vec![PartInput {
            name: "guides/default",
            mesh: &default_curve,
            slots: &[],
            assignments: &[],
            positions: &default_curve.positions,
            normals: None,
            edges: &single_edge,
            triangle_colors: &[],
            edge_colors: &[],
        }],
        materials: &materials,
        images: &images,
    };
    let auto = render_values(
        &input_default,
        &json!(null),
        &Recipe::default(),
        &options,
        &Frames::new(),
    )
    .expect("default curve auto-frame render");
    assert!(auto.defaults.iter().any(|d| d.contains("curve_width")));
    assert!(auto.id.iter().any(|&[p, e]| p == 0 && e == 0));
}

#[test]
fn attribute_shader_uses_vertex_and_triangle_colors_without_altering_measurements() {
    let mesh = quad();
    let tri_colors = [[1.0f32, 0.0, 0.0, 1.0], [0.0, 0.0, 1.0, 1.0]];
    let materials = BTreeMap::new();
    let images = BTreeMap::new();
    let mut options = Options::bundled().expect("bundled options");
    options.size = [32, 32];
    let cam = json!({"position": [0.0, 0.0, 2.0], "look_at": [0.0, 0.0, 0.0], "height": 1.0});
    let plain_input = SceneInput {
        parts: vec![PartInput {
            name: "panel",
            mesh: &mesh,
            slots: &[],
            assignments: &[],
            positions: &mesh.positions,
            normals: None,
            edges: &[],
            triangle_colors: &[],
            edge_colors: &[],
        }],
        materials: &materials,
        images: &images,
    };
    let colored_input = SceneInput {
        parts: vec![PartInput {
            name: "panel",
            mesh: &mesh,
            slots: &[],
            assignments: &[],
            positions: &mesh.positions,
            normals: None,
            edges: &[],
            triangle_colors: &tri_colors,
            edge_colors: &[],
        }],
        materials: &materials,
        images: &images,
    };
    let base = render_values(
        &plain_input,
        &cam,
        &Recipe {
            shading: Some(ShadingChoice::Named("clay".to_owned())),
            ..Recipe::default()
        },
        &options,
        &Frames::new(),
    )
    .expect("clay render");
    let attr = render_values(
        &colored_input,
        &cam,
        &Recipe {
            shading: Some(ShadingChoice::Named("attribute".to_owned())),
            ..Recipe::default()
        },
        &options,
        &Frames::new(),
    )
    .expect("attribute render");
    assert_eq!(base.id, attr.id);
    assert_eq!(base.depth, attr.depth);
    assert_eq!(base.normal, attr.normal);
    // Triangle 0 (bottom-right) is red; triangle 1 (top-left) is blue.
    let px_t0 = attr.color[24 * 32 + 24];
    let px_t1 = attr.color[8 * 32 + 8];
    assert!(px_t0[0] > 240 && px_t0[2] < 15, "{px_t0:?}");
    assert!(px_t1[2] > 240 && px_t1[0] < 15, "{px_t1:?}");
}

#[test]
fn polygroup_shader_shades_triangle_colors_with_lighting_and_preserves_measurements() {
    let mesh = quad();
    let tri_colors = [[0.75f32, 0.38, 0.36, 1.0], [0.35, 0.56, 0.72, 1.0]];
    let materials = BTreeMap::new();
    let images = BTreeMap::new();
    let mut options = Options::bundled().expect("bundled options");
    options.size = [32, 32];
    let cam = json!({"position": [0.0, 0.0, 2.0], "look_at": [0.0, 0.0, 0.0], "height": 1.0});
    let input = SceneInput {
        parts: vec![PartInput {
            name: "panel",
            mesh: &mesh,
            slots: &[],
            assignments: &[],
            positions: &mesh.positions,
            normals: None,
            edges: &[],
            triangle_colors: &tri_colors,
            edge_colors: &[],
        }],
        materials: &materials,
        images: &images,
    };
    let clay = render_values(
        &input,
        &cam,
        &Recipe {
            shading: Some(ShadingChoice::Named("clay".to_owned())),
            ..Recipe::default()
        },
        &options,
        &Frames::new(),
    )
    .expect("clay render");
    let lit = render_values(
        &input,
        &cam,
        &Recipe {
            shading: Some(ShadingChoice::Named("polygroup".to_owned())),
            ..Recipe::default()
        },
        &options,
        &Frames::new(),
    )
    .expect("polygroup render");
    let dark_light = serde_json::from_value(json!({
        "lights": [{"frame": "camera", "direction": [0.0, 0.0, -1.0], "color": [1.0, 1.0, 1.0], "intensity": 1.0}],
        "ambient": {"color": [1.0, 1.0, 1.0], "intensity": 0.25},
        "time": 0.0,
        "seed": 0
    }))
    .expect("lighting");
    let dim = render_values(
        &input,
        &cam,
        &Recipe {
            shading: Some(ShadingChoice::Named("polygroup".to_owned())),
            lighting: Some(dark_light),
            ..Recipe::default()
        },
        &options,
        &Frames::new(),
    )
    .expect("dim polygroup render");

    assert_eq!(clay.id, lit.id);
    assert_eq!(clay.depth, lit.depth);
    assert_eq!(clay.normal, lit.normal);
    // Warm rose triangle vs cool blue triangle remain distinct and respond to lighting.
    let px_t0 = lit.color[24 * 32 + 24];
    let px_t1 = lit.color[8 * 32 + 8];
    assert!(px_t0[0] > px_t0[2] + 30, "{px_t0:?}");
    assert!(px_t1[2] > px_t1[0] + 30, "{px_t1:?}");
    let dim_t0 = dim.color[24 * 32 + 24];
    assert!(px_t0[0] > dim_t0[0] + 40, "lit={px_t0:?} dim={dim_t0:?}");
}

#[test]
fn polygroup_shader_handles_zero_normals_without_nan() {
    let mesh = quad();
    let tri_colors = [[0.75f32, 0.38, 0.36, 1.0], [0.35, 0.56, 0.72, 1.0]];
    let materials = BTreeMap::new();
    let images = BTreeMap::new();
    let mut options = Options::bundled().expect("bundled options");
    options.size = [32, 32];
    let cam = json!({"position": [0.0, 0.0, 2.0], "look_at": [0.0, 0.0, 0.0], "height": 1.0});
    let zero_normals = kata_model::Column::from(vec![[0.0f32; 3]; mesh.positions.len()]);
    let zero_input = SceneInput {
        parts: vec![PartInput {
            name: "panel",
            mesh: &mesh,
            slots: &[],
            assignments: &[],
            positions: &mesh.positions,
            normals: Some(zero_normals),
            edges: &[],
            triangle_colors: &tri_colors,
            edge_colors: &[],
        }],
        materials: &materials,
        images: &images,
    };
    let zero_poly = render_values(
        &zero_input,
        &cam,
        &Recipe {
            shading: Some(ShadingChoice::Named("polygroup".to_owned())),
            ..Recipe::default()
        },
        &options,
        &Frames::new(),
    )
    .expect("zero-normal polygroup render");
    let z_px = zero_poly.color[24 * 32 + 24];
    assert!(z_px[0] > 90 && z_px[0] > z_px[2] + 15, "zero-normal={z_px:?}");
}

#[test]
fn matcap_shader_renders_view_space_shading_without_nan_on_zero_normals() {
    let mesh = quad();
    let materials = BTreeMap::new();
    let images = BTreeMap::new();
    let mut options = Options::bundled().expect("bundled options");
    options.size = [32, 32];
    let cam = json!({"position": [0.0, 0.0, 2.0], "look_at": [0.0, 0.0, 0.0], "height": 1.0});
    let input = SceneInput {
        parts: vec![PartInput {
            name: "panel",
            mesh: &mesh,
            slots: &[],
            assignments: &[],
            positions: &mesh.positions,
            normals: None,
            edges: &[],
            triangle_colors: &[],
            edge_colors: &[],
        }],
        materials: &materials,
        images: &images,
    };
    let rendered = render_values(
        &input,
        &cam,
        &Recipe {
            shading: Some(ShadingChoice::Named("matcap".to_owned())),
            ..Recipe::default()
        },
        &options,
        &Frames::new(),
    )
    .expect("matcap render");
    let center = rendered.color[16 * 32 + 16];
    assert!(center[0] > 80 && center[1] > 80 && center[2] > 80, "{center:?}");

    let zero_normals = kata_model::Column::from(vec![[0.0f32; 3]; mesh.positions.len()]);
    let zero_input = SceneInput {
        parts: vec![PartInput {
            name: "panel",
            mesh: &mesh,
            slots: &[],
            assignments: &[],
            positions: &mesh.positions,
            normals: Some(zero_normals),
            edges: &[],
            triangle_colors: &[],
            edge_colors: &[],
        }],
        materials: &materials,
        images: &images,
    };
    let zero_rendered = render_values(
        &zero_input,
        &cam,
        &Recipe {
            shading: Some(ShadingChoice::Named("matcap".to_owned())),
            ..Recipe::default()
        },
        &options,
        &Frames::new(),
    )
    .expect("zero-normal matcap render");
    let z_px = zero_rendered.color[16 * 32 + 16];
    assert!(
        z_px[0] > 80 && z_px[1] > 80 && z_px[2] > 80 && z_px[3] == 255,
        "zero-normal matcap={z_px:?}"
    );
}
