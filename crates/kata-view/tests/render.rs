use std::collections::BTreeMap;

use kata_model::{AlphaMode, Image, Material, Mesh, PartTree, Pbr, SemanticPath, TextureRef};
use kata_view::{Basis, Channel, Frame, Frames, Geometry, Options, Recipe, Render, Setup, render, render_through};

const RECIPE: &str = r#"{
    "direction": [0, 0, 1], "up": [0, 1, 0], "projection": "orthographic",
    "near": 0.01, "target": "whole", "margin": 0.0
}"#;
const OPTIONS: &str = r#"{
    "size": [8, 8], "backend": "cpu",
    "shading": {
        "program": "toon", "lighting": "key", "base": [0.5, 0.5, 0.5], "background": [0.5, 0.5, 0.5],
        "blend_pick": 0.5
    },
    "lighting": {"key": {
        "lights": [{"frame": "camera", "direction": [0, 0, 1], "color": [1, 1, 1], "intensity": 1.0}],
        "ambient": {"color": [1, 1, 1], "intensity": 0.2}, "time": 0, "seed": 0
    }},
    "frames": {},
    "highlight": {
        "colors": {"intersection": [1, 0, 0]}, "strength": 1.0, "min_width": 2,
        "legend": {"scale": 1, "margin": 0, "padding": 0, "color": [0, 0, 0], "backdrop": [255, 255, 255]}
    }
}"#;

fn quad(z: f32) -> Mesh {
    Mesh {
        positions: vec![[0.0, 0.0, z], [2.0, 0.0, z], [0.0, 1.0, z], [2.0, 1.0, z]].into(),
        indices: vec![[0, 1, 2], [2, 1, 3]].into(),
        ..Mesh::default()
    }
}

fn scene(parts: &[(&str, Mesh)]) -> (PartTree, BTreeMap<SemanticPath, Geometry>) {
    let parts: BTreeMap<SemanticPath, Mesh> = parts
        .iter()
        .map(|(path, mesh)| (path.parse().expect("path"), mesh.clone()))
        .collect();
    let positions = parts
        .iter()
        .map(|(path, mesh)| {
            (
                path.clone(),
                Geometry {
                    positions: mesh.positions.clone(),
                    normals: None,
                },
            )
        })
        .collect();
    (
        PartTree {
            parts,
            ..PartTree::default()
        },
        positions,
    )
}

fn draw(parts: &[(&str, Mesh)], recipe: &str, options: &str) -> Render {
    let (tree, positions) = scene(parts);
    render(
        &tree,
        &positions,
        &serde_json::from_str::<Recipe>(recipe).expect("recipe"),
        &serde_json::from_str::<Options>(options).expect("options"),
    )
    .expect("render")
}

#[test]
fn a_known_quad_renders_to_the_expected_ids() {
    let image = draw(&[("quad", quad(0.0))], RECIPE, OPTIONS);
    assert_eq!(image.size, [8, 8]);
    for y in 0..8_u8 {
        for x in 0..8_u8 {
            let (cx, cy) = (f64::from(x) + 0.5, f64::from(y) + 0.5);
            let expected = if !(2..6).contains(&y) {
                [-1, -1]
            } else if cy > 0.5f64.mul_add(cx, 2.0) {
                [0, 0]
            } else {
                [0, 1]
            };
            assert_eq!(image.id[usize::from(y) * 8 + usize::from(x)], expected, "pixel {x},{y}");
        }
    }
    assert_eq!(image.pixels, [32]);
    assert!(
        image.normal[3 * 8 + 3]
            .iter()
            .zip([0.0, 0.0, 1.0])
            .all(|(a, b)| (a - b).abs() < f32::EPSILON)
    );
    assert!(image.depth[0].is_infinite() && image.depth[3 * 8 + 3].is_finite());
}

#[test]
fn the_nearer_part_wins_each_pixel() {
    let image = draw(&[("far", quad(0.0)), ("near", quad(0.5))], RECIPE, OPTIONS);
    let covered = image.id.iter().filter(|id| id[0] >= 0);
    assert!(
        covered
            .clone()
            .all(|id| image.parts[usize::try_from(id[0]).expect("part")].as_str() == "near")
    );
    assert_eq!(image.pixels, [0, 32]);
}

#[test]
fn the_same_input_gives_identical_bytes() {
    let perspective = RECIPE.replace(r#""orthographic""#, r#"{"perspective": {"fov": 30}}"#);
    for recipe in [RECIPE, perspective.as_str()] {
        let parts = [("a", quad(0.0)), ("b", quad(0.3))];
        let (first, second) = (draw(&parts, recipe, OPTIONS), draw(&parts, recipe, OPTIONS));
        for channel in [Channel::Color, Channel::Depth, Channel::Normal, Channel::Id] {
            assert_eq!(first.png(channel).expect("png"), second.png(channel).expect("png"));
        }
        assert_eq!(first.id, second.id);
    }
}

#[test]
fn a_crop_is_the_same_pixels_as_the_full_frame() {
    let parts = [("quad", quad(0.0))];
    let full = draw(&parts, RECIPE, OPTIONS);
    let cropped = draw(
        &parts,
        RECIPE,
        &OPTIONS.replace(r#""size": [8, 8],"#, r#""size": [8, 8], "crop": [2, 3, 4, 2],"#),
    );
    for y in 0..2 {
        for x in 0..4 {
            assert_eq!(cropped.id[y * 4 + x], full.id[(y + 3) * 8 + x + 2]);
        }
    }
}

#[test]
fn a_part_target_frames_and_isolates_that_part() {
    let parts = [("a.left", quad(0.0)), ("b", quad(-5.0))];
    let image = draw(&parts, &RECIPE.replace(r#""whole""#, r#"{"part": "a"}"#), OPTIONS);
    assert_eq!(image.pixels, [32, 0]);
    let isolated = draw(
        &parts,
        &RECIPE
            .replace(r#""whole""#, r#"{"part": "a"}"#)
            .replace(r#""margin""#, r#""isolate": true, "margin""#),
        OPTIONS,
    );
    assert_eq!(isolated.parts.len(), 1);
}

#[test]
fn an_unknown_target_names_the_parts() {
    let (tree, positions) = scene(&[("quad", quad(0.0))]);
    let recipe = serde_json::from_str::<Recipe>(&RECIPE.replace(r#""whole""#, r#"{"part": "hair"}"#)).expect("recipe");
    let options = serde_json::from_str::<Options>(OPTIONS).expect("options");
    let message = render(&tree, &positions, &recipe, &options)
        .expect_err("no hair")
        .to_string();
    assert!(message.contains("quad"), "{message}");
}

#[test]
fn a_direction_parallel_to_up_asks_to_change_up() {
    let (tree, positions) = scene(&[("quad", quad(0.0))]);
    let recipe =
        serde_json::from_str::<Recipe>(&RECIPE.replace(r#""up": [0, 1, 0]"#, r#""up": [0, 0, 1]"#)).expect("recipe");
    let options = serde_json::from_str::<Options>(OPTIONS).expect("options");
    let message = render(&tree, &positions, &recipe, &options)
        .expect_err("parallel")
        .to_string();
    assert!(message.contains("change up"), "{message}");
}

#[test]
fn normals_stay_unflipped_and_depth_is_metric() {
    let back = RECIPE.replace(r#""direction": [0, 0, 1]"#, r#""direction": [0, 0, -1]"#);
    let image = draw(&[("quad", quad(0.0))], &back, OPTIONS);
    let hit = image.id.iter().position(|id| id[0] == 0).expect("a hit");
    assert!((image.normal[hit][2] - 1.0).abs() < 1e-6);
    assert!((image.depth[hit] - image.camera.eye[2].abs()).abs() < 1e-4);
}

#[test]
fn project_maps_a_world_point_to_its_pixel() {
    let image = draw(&[("quad", quad(0.0))], RECIPE, OPTIONS);
    let [x, y, depth] = image.project(&[[0.0, 0.0, 0.0]])[0];
    assert!((x - 0.0).abs() < 1e-3 && (y - 6.0).abs() < 1e-3, "{x} {y}");
    assert!((depth - image.camera.eye[2]).abs() < 1e-4);
}

fn textured(alpha_mode: Option<AlphaMode>) -> (PartTree, BTreeMap<SemanticPath, Geometry>) {
    let mut data = Vec::new();
    let mut encoder = png::Encoder::new(&mut data, 2, 1);
    encoder.set_color(png::ColorType::Rgba);
    encoder.set_depth(png::BitDepth::Eight);
    encoder
        .write_header()
        .and_then(|mut writer| writer.write_image_data(&[255, 0, 0, 255, 0, 255, 0, 0]))
        .expect("png");
    let mut mesh = quad(0.0);
    mesh.uvs = Some(vec![[0.0, 1.0], [1.0, 1.0], [0.0, 0.0], [1.0, 0.0]].into());
    mesh.material = Some("m".into());
    let (mut tree, positions) = scene(&[("quad", mesh)]);
    tree.images.insert(
        "t".into(),
        Image {
            mime_type: "image/png".into(),
            data: data.into(),
        },
    );
    tree.materials.insert(
        "m".into(),
        Material {
            pbr_metallic_roughness: Some(Pbr {
                base_color_texture: Some(TextureRef::new("t".into())),
                ..Pbr::default()
            }),
            alpha_mode,
            ..Material::default()
        },
    );
    (tree, positions)
}

fn draw_textured(alpha_mode: Option<AlphaMode>) -> Render {
    let (tree, positions) = textured(alpha_mode);
    render(
        &tree,
        &positions,
        &serde_json::from_str::<Recipe>(RECIPE).expect("recipe"),
        &serde_json::from_str::<Options>(OPTIONS).expect("options"),
    )
    .expect("render")
}

#[test]
fn a_base_color_texture_is_sampled() {
    let image = draw_textured(None);
    let (left, right) = (image.color[3 * 8], image.color[3 * 8 + 7]);
    assert!(left[0] > left[1] && right[1] > right[0], "{left:?} {right:?}");
}

#[test]
fn a_nearest_sampler_gives_hard_texel_edges_where_the_default_blends() {
    let blended = |sampler: Option<kata_model::Sampler>| {
        let (mut tree, positions) = textured(None);
        tree.materials
            .get_mut("m")
            .and_then(|material| material.pbr_metallic_roughness.as_mut())
            .and_then(|pbr| pbr.base_color_texture.as_mut())
            .expect("texture")
            .sampler = sampler;
        render(
            &tree,
            &positions,
            &serde_json::from_str::<Recipe>(RECIPE).expect("recipe"),
            &serde_json::from_str::<Options>(OPTIONS).expect("options"),
        )
        .expect("render")
        .color[3 * 8..4 * 8]
            .iter()
            .filter(|pixel| pixel[0] > 0 && pixel[1] > 0)
            .count()
    };
    let nearest = kata_model::Sampler {
        mag_filter: Some(kata_model::MagFilter::Nearest),
        ..kata_model::Sampler::default()
    };
    assert!(blended(None) > 0);
    assert_eq!(blended(Some(nearest)), 0);
}

#[test]
fn a_masked_texel_leaves_the_pixel_empty() {
    let image = draw_textured(Some(AlphaMode::Mask));
    assert!(image.id[3 * 8][0] >= 0);
    assert_eq!(image.id[3 * 8 + 7], [-1, -1]);
}

fn with(recipe: &str, field: &str) -> String {
    recipe.replace(r#""margin""#, &format!(r#"{field}, "margin""#))
}

#[test]
fn the_background_is_the_configured_grey_and_a_second_light_brightens_a_face() {
    let image = draw(&[("quad", quad(0.0))], RECIPE, OPTIONS);
    assert_eq!(image.color[0][..3], [128; 3]);
    let lit = image.color[3 * 8 + 3];
    let lights = |lights: &str| {
        let options = OPTIONS.replace(
            r#"{"frame": "camera", "direction": [0, 0, 1], "color": [1, 1, 1], "intensity": 1.0}"#,
            lights,
        );
        draw(&[("quad", quad(0.0))], RECIPE, &options).color[3 * 8 + 3]
    };
    let one = r#"{"frame": "camera", "direction": [0, 0, 1], "color": [1, 1, 1], "intensity": 0.2}"#;
    let key = lights(one);
    let split = lights(&format!("{one}, {one}"));
    assert!(split[0] > key[0] && lit[0] > split[0], "{key:?} {split:?} {lit:?}");
}

#[test]
fn more_lights_than_the_renderer_holds_is_refused() {
    let (tree, positions) = scene(&[("quad", quad(0.0))]);
    let light = r#"{"frame": "camera", "direction": [0, 0, 1], "color": [1, 1, 1], "intensity": 0.1}"#;
    let options = OPTIONS.replace(
        r#"{"frame": "camera", "direction": [0, 0, 1], "color": [1, 1, 1], "intensity": 1.0}"#,
        &[light; 5].join(", "),
    );
    let message = render(
        &tree,
        &positions,
        &serde_json::from_str(RECIPE).expect("recipe"),
        &serde_json::from_str(&options).expect("options"),
    )
    .expect_err("five lights")
    .to_string();
    assert!(message.contains("5 lights"), "{message}");
}

#[test]
fn clay_ignores_the_material_and_matches_an_untextured_part_of_the_clay_colour() {
    let (tree, positions) = textured(None);
    let draw_clay = |options: &str| {
        render(
            &tree,
            &positions,
            &serde_json::from_str(&with(RECIPE, r#""shading": "clay""#)).expect("recipe"),
            &serde_json::from_str(options).expect("options"),
        )
        .expect("render")
    };
    let clay = draw_clay(OPTIONS);
    assert_eq!(clay.color[3 * 8], clay.color[3 * 8 + 7]);
    let plain = draw(
        &[("quad", quad(0.0))],
        RECIPE,
        &OPTIONS.replace(r#""base": [0.5, 0.5, 0.5]"#, r#""base": [0.62, 0.62, 0.62]"#),
    );
    assert_eq!(clay.color[3 * 8], plain.color[3 * 8]);
}

#[test]
fn hiding_by_glob_leaves_the_parts_out_and_a_glob_matching_nothing_is_refused() {
    let parts = [
        ("hair.bangs", quad(0.0)),
        ("hair.tail", quad(0.2)),
        ("face", quad(-0.2)),
    ];
    let image = draw(&parts, &with(RECIPE, r#""hide": ["hair.*"]"#), OPTIONS);
    assert_eq!(
        image.parts.iter().map(SemanticPath::as_str).collect::<Vec<_>>(),
        ["face"]
    );
    assert_eq!(image.hidden.len(), 2);
    assert_eq!(image.pixels, [32]);
    let all = draw(&parts, &with(RECIPE, r#""hide": ["hair"]"#), OPTIONS);
    assert_eq!(all.parts.len(), 1);
    let (tree, positions) = scene(&parts);
    let message = render(
        &tree,
        &positions,
        &serde_json::from_str(&with(RECIPE, r#""hide": ["coat*"]"#)).expect("recipe"),
        &serde_json::from_str(OPTIONS).expect("options"),
    )
    .expect_err("no coat")
    .to_string();
    assert!(message.contains("coat") && message.contains("hair.bangs"), "{message}");
}

#[test]
fn a_highlighted_face_is_coloured_counted_and_listed_in_a_legend() {
    let mark = r#""highlight": [{"kind": "intersection", "a": {"path": "quad", "faces": [[0, 0]]}}]"#;
    let image = draw(&[("quad", quad(0.0))], &with(RECIPE, mark), OPTIONS);
    let plain = draw(&[("quad", quad(0.0))], RECIPE, OPTIONS);
    let face_pixels = image.id.iter().filter(|id| **id == [0, 0]).count();
    assert!(face_pixels > 0);
    assert_eq!(image.highlights.len(), 1);
    assert_eq!((image.highlights[0].findings, image.highlights[0].faces), (1, 1));
    assert_eq!(image.highlights[0].pixels, face_pixels);
    let coloured = image
        .color
        .iter()
        .zip(&image.id)
        .filter(|(color, id)| **id == [0, 0] && color[..3] == [255, 0, 0])
        .count();
    assert!(
        coloured >= face_pixels - image.size[0] as usize,
        "{coloured} of {face_pixels}"
    );
    assert_eq!(plain.color[0][..3], [128; 3]);
    assert_eq!(image.color[0][3], u8::MAX);
    let message = render(
        &scene(&[("quad", quad(0.0))]).0,
        &scene(&[("quad", quad(0.0))]).1,
        &serde_json::from_str(&with(RECIPE, &mark.replace("intersection", "gap"))).expect("recipe"),
        &serde_json::from_str(OPTIONS).expect("options"),
    )
    .expect_err("no colour for gap")
    .to_string();
    assert!(message.contains("intersection"), "{message}");
}

#[test]
fn the_linear_channel_holds_the_unencoded_light_and_the_colour_channel_is_its_srgb_preview() {
    let clay = with(RECIPE, r#""shading": "clay""#);
    let image = draw(&[("quad", quad(0.0))], &clay, OPTIONS);
    for (channel, expected) in image.linear[3 * 8 + 3].iter().zip([0.62, 0.62, 0.62, 1.0]) {
        assert!((channel - expected).abs() < 1e-3, "{:?}", image.linear[3 * 8 + 3]);
    }
    let background = image.linear[0][0];
    assert!((background - 0.214_041).abs() < 1e-4, "{background}");
    let encoded = image.color[3 * 8 + 3][0];
    assert!((i32::from(encoded) - 206).abs() <= 1, "{encoded}");
}

#[test]
fn shading_never_changes_what_the_geometry_pass_sees() {
    let clay = draw(
        &[("a", quad(0.0)), ("b", quad(0.3))],
        &with(RECIPE, r#""shading": "clay""#),
        OPTIONS,
    );
    let lit = draw(
        &[("a", quad(0.0)), ("b", quad(0.3))],
        RECIPE,
        &OPTIONS.replace(r#""intensity": 0.2}"#, r#""intensity": 0.9}"#),
    );
    assert_eq!(clay.id, lit.id);
    assert_eq!(clay.normal, lit.normal);
    assert_eq!(clay.depth, lit.depth);
    assert_ne!(clay.linear, lit.linear);
}

#[test]
fn a_blend_texel_is_picked_by_the_configured_opacity_and_keeps_its_alpha_mode_as_data() {
    let blend = |pick: &str| {
        let (mut tree, positions) = textured(Some(AlphaMode::Blend));
        let material = tree.materials.get_mut("m").expect("material");
        if let Some(pbr) = material.pbr_metallic_roughness.as_mut() {
            pbr.base_color_factor = Some([1.0, 1.0, 1.0, 0.4]);
        }
        let options = OPTIONS.replace(r#""blend_pick": 0.5"#, &format!(r#""blend_pick": {pick}"#));
        render(
            &tree,
            &positions,
            &serde_json::from_str::<Recipe>(RECIPE).expect("recipe"),
            &serde_json::from_str::<Options>(&options).expect("options"),
        )
        .expect("render")
        .id[3 * 8]
    };
    assert_eq!(blend("0.5"), [-1, -1]);
    assert_eq!(blend("0.2")[0], 0);
}

#[test]
fn a_blend_layer_composites_with_its_alpha_over_what_lies_behind_while_the_geometry_pass_ignores_it() {
    let mut tree = PartTree::default();
    let mut positions = BTreeMap::new();
    let layer = |z: f32, color: [f32; 4], mode: Option<AlphaMode>| {
        let mesh = Mesh {
            material: Some(format!("m{z}")),
            ..quad(z)
        };
        let material = Material {
            pbr_metallic_roughness: Some(Pbr {
                base_color_factor: Some(color),
                ..Pbr::default()
            }),
            alpha_mode: mode,
            ..Material::default()
        };
        (mesh, material)
    };
    for (path, (mesh, material)) in [
        ("back", layer(0.0, [1.0, 0.0, 0.0, 1.0], None)),
        ("front", layer(0.1, [0.0, 0.0, 1.0, 0.3], Some(AlphaMode::Blend))),
    ] {
        positions.insert(
            path.parse::<SemanticPath>().expect("path"),
            Geometry {
                positions: mesh.positions.clone(),
                normals: None,
            },
        );
        tree.materials
            .insert(mesh.material.clone().expect("material"), material);
        tree.parts.insert(path.parse().expect("path"), mesh);
    }
    let image = render(
        &tree,
        &positions,
        &serde_json::from_str::<Recipe>(RECIPE).expect("recipe"),
        &serde_json::from_str::<Options>(OPTIONS).expect("options"),
    )
    .expect("render");
    let hit = 3 * 8 + 3;
    assert_eq!(image.id[hit][0], 0, "the geometry pass sees only the opaque part");
    let [red, green, blue, alpha] = image.linear[hit];
    for (found, expected) in [(red, 0.7), (green, 0.0), (blue, 0.3), (alpha, 1.0)] {
        assert!((found - expected).abs() < 2e-3, "{:?}", image.linear[hit]);
    }
}

#[test]
fn a_light_turns_with_its_frame_and_falls_back_to_the_camera() {
    let (tree, positions) = scene(&[("quad", quad(0.0))]);
    let lighting = r#"{"lights": [{"frame": "head", "direction": {"yaw": 90, "pitch": 0}, "color": [1, 1, 1],
        "intensity": 1.0}], "ambient": {"color": [1, 1, 1], "intensity": 0.2}, "time": 0, "seed": 0}"#;
    let recipe: Recipe = serde_json::from_str(&with(RECIPE, &format!(r#""lighting": {lighting}"#))).expect("recipe");
    let options: Options = serde_json::from_str(OPTIONS).expect("options");
    let lit = |frames: Frames| {
        let setup = Setup {
            frames,
            ..Setup::default()
        };
        render_through(&tree, &positions, &recipe, &options, &setup).expect("render")
    };
    let turned: Basis = [[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]];
    let upright: Basis = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let head = lit(Frames::from([(Frame::Head, turned), (Frame::Body, upright)]));
    assert_eq!(head.lit.lights[0].frame, Frame::Head);
    assert!(close(head.lit.lights[0].direction, [0.0, 0.0, -1.0]), "{:?}", head.lit);
    assert_eq!(head.defaults, Vec::<String>::new());
    let body = lit(Frames::from([(Frame::Body, turned)]));
    assert_eq!(body.lit.lights[0].frame, Frame::Body);
    assert_eq!(
        body.defaults,
        ["lighting.lights[0].frame: \"body\", as the character has no \"head\" joint"]
    );
    let camera = lit(Frames::new());
    assert_eq!(camera.lit.lights[0].frame, Frame::Camera);
    assert!(
        close(camera.lit.lights[0].direction, [1.0, 0.0, 0.0]),
        "{:?}",
        camera.lit
    );
}

fn close(a: [f32; 3], b: [f32; 3]) -> bool {
    a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-6)
}

#[test]
fn a_named_lighting_must_exist_and_a_rim_lights_the_silhouette() {
    let (tree, positions) = scene(&[("quad", quad(0.0))]);
    let options: Options = serde_json::from_str(OPTIONS).expect("options");
    let missing: Recipe = serde_json::from_str(&with(RECIPE, r#""lighting": "dusk""#)).expect("recipe");
    let message = render(&tree, &positions, &missing, &options)
        .expect_err("unknown")
        .to_string();
    assert!(
        message.contains("no lighting dusk; options.lighting names: key"),
        "{message}"
    );
    let rim = OPTIONS.replace(
        r#""time": 0"#,
        r#""rim": {"color": [1, 0, 0], "intensity": 1.0, "power": 1}, "time": 0"#,
    );
    let tilted = with(RECIPE, r#""direction": [0, 0.8, 0.6]"#).replacen(r#""direction": [0, 0, 1], "#, "", 1);
    let [plain, rimmed] = [OPTIONS, rim.as_str()].map(|options| draw(&[("quad", quad(0.0))], &tilted, options));
    let center = 3 * 8 + 3;
    assert!(
        rimmed.linear[center][0] > plain.linear[center][0] + 0.1,
        "{:?}",
        rimmed.linear[center]
    );
    assert_eq!(rimmed.linear[center][1..3], plain.linear[center][1..3]);
}

#[test]
fn a_texture_without_its_image_names_the_material_field_and_the_images() {
    let (mut tree, positions) = textured(None);
    tree.materials.get_mut("m").expect("m").toon = Some(
        serde_json::from_value(serde_json::json!({"channels": {"shade": {"texture": {"image": "gone"}}}}))
            .expect("toon"),
    );
    let message = render(
        &tree,
        &positions,
        &serde_json::from_str(RECIPE).expect("recipe"),
        &serde_json::from_str(OPTIONS).expect("options"),
    )
    .expect_err("missing image")
    .to_string();
    assert_eq!(
        message,
        "image: material m: /toon/channels/shade/texture: no image gone; images: t"
    );
}

#[test]
fn an_agent_input_reads_its_texture_decoded_by_scale_and_offset() {
    let manifest = serde_json::json!({
        "abi": "kata.shading/1", "name": "studio.probe", "source": "probe.wgsl",
        "inputs": {"level": {"semantic": "studio.level", "type": "f32", "default": 0.25, "sampling": "nearest"}},
        "passes": [{"id": "surface", "entry": "shade"}]
    });
    let source = "fn shade(g: Geometry, s: Surface, ctx: ShadingContext) -> ShadeResult {\n    \
                  return ShadeResult(vec3<f32>(read_level(g.uv0)), 1.0);\n}\n";
    let program = kata_view::Program::load(&manifest, source).expect("program");
    let (mut tree, positions) = textured(None);
    let draw = |tree: &PartTree| {
        let setup = Setup {
            program: Some(&program),
            ..Setup::default()
        };
        let options = serde_json::from_str(OPTIONS).expect("options");
        render_through(
            tree,
            &positions,
            &serde_json::from_str(RECIPE).expect("recipe"),
            &options,
            &setup,
        )
        .expect("render")
    };
    let constant = draw(&tree);
    assert!((constant.linear[3 * 8 + 3][0] - 0.25).abs() < 1e-3);
    assert_eq!(constant.coverage[0].defaults[0].source, kata_view::Source::Manifest);
    tree.materials.get_mut("m").expect("m").toon = Some(
        serde_json::from_value(serde_json::json!({"channels": {"studio.level": {
            "texture": {"image": "t"}, "component": "g", "scale": 0.5, "offset": 0.1
        }}}))
        .expect("toon"),
    );
    let textured = draw(&tree);
    let [left, right] = [3 * 8 + 1, 3 * 8 + 6].map(|pixel| textured.linear[pixel][0]);
    assert!(
        (left - 0.1).abs() < 1e-3 && (right - 0.6).abs() < 1e-3,
        "{left} {right}"
    );
    assert_eq!(textured.coverage[0].defaults, []);
}
