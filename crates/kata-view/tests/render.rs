mod common;
use common::{Fixture, OPTIONS, RECIPE, front, quad, render, scene};
use kata_model::{ColorSpace, Mesh};
use kata_view::{Basis, Channel, Frame, Frames, Options, Output, Recipe, TextureData};
use serde_json::{Value, json};

fn camera(fields: &str) -> Value {
    serde_json::from_str(fields).expect("camera")
}
fn draw(parts: &[(&str, Mesh)], recipe: &str, options: &str) -> Output {
    let fixture = scene(parts);
    render(
        &fixture,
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
    let fixture = scene(&[("a", quad(0.0)), ("b", quad(0.3))]);
    let options = serde_json::from_str::<Options>(OPTIONS).expect("options");
    let perspective = camera(r#"{"position": [1, 0.5, 4], "look_at": [1, 0.5, 0], "fov": 30}"#);
    for camera in [front(), perspective] {
        let draw = || {
            let recipe = Recipe::default();
            fixture
                .draw(&camera, &recipe, &options, &Frames::new())
                .expect("render")
        };
        let (first, second) = (draw(), draw());
        for channel in [Channel::Color, Channel::Depth, Channel::Normal, Channel::Id] {
            assert_eq!(
                first.channel_png(channel).expect("png"),
                second.channel_png(channel).expect("png")
            );
        }
        assert_eq!(first.id, second.id);
    }
}

#[test]
fn only_leaves_the_rest_undrawn() {
    let parts = [("a.left", quad(0.0)), ("b", quad(-5.0))];
    assert_eq!(draw(&parts, RECIPE, OPTIONS).pixels, [32, 0]);
    let alone = draw(&parts, &with(RECIPE, r#""only": ["a"]"#), OPTIONS);
    assert_eq!(alone.parts.len(), 1);
    assert_eq!(alone.hidden.len(), 1);
}

#[test]
fn normals_stay_unflipped_and_depth_is_metric() {
    let fixture = scene(&[("quad", quad(0.0))]);
    let options = serde_json::from_str::<Options>(OPTIONS).expect("options");
    let back = camera(r#"{"position": [1, 0.5, -3], "look_at": [1, 0.5, 0], "height": 2}"#);
    let image = fixture.draw(&back, &Recipe::default(), &options, &Frames::new());
    let image = image.expect("render");
    let hit = image.id.iter().position(|id| id[0] == 0).expect("a hit");
    assert!((image.normal[hit][2] - 1.0).abs() < 1e-6);
    assert!((image.depth[hit] - image.camera.eye().as_vec3().z.abs()).abs() < 1e-4);
}

#[test]
fn project_maps_a_world_point_to_its_pixel() {
    let image = draw(&[("quad", quad(0.0))], RECIPE, OPTIONS);
    let [x, y, depth] = image.project(&[[0.0, 0.0, 0.0]])[0];
    assert!((x - 0.0).abs() < 1e-3 && (y - 6.0).abs() < 1e-3, "{x} {y}");
    assert!((depth - image.camera.eye().as_vec3().z).abs() < 1e-4);
}

fn textured(mode: &str) -> Fixture {
    let mut mesh = quad(0.);
    mesh.uvs = Some(vec![[0., 1.], [1., 1.], [0., 0.], [1., 0.]].into());
    mesh.material = Some("material/m".into());
    let mut scene = scene(&[("quad", mesh)]);
    scene.images.insert(
        "image/t".into(),
        TextureData::Rgba8 {
            size: [2, 1],
            pixels: vec![255, 0, 0, 255, 0, 255, 0, 0],
            color_space: ColorSpace::Srgb,
        },
    );
    scene.materials.insert(
        "material/m".into(),
        json!({"open_pbr":{"base_color":{"image":"image/t"}},"draw":{"alpha_mode":mode}}),
    );
    scene
}
fn draw_textured(alpha_mode: &str) -> Output {
    let fixture = textured(alpha_mode);
    render(
        &fixture,
        &serde_json::from_str::<Recipe>(RECIPE).expect("recipe"),
        &serde_json::from_str::<Options>(OPTIONS).expect("options"),
    )
    .expect("render")
}

#[test]
fn a_base_color_texture_is_sampled() {
    let image = draw_textured("opaque");
    let (left, right) = (image.color[3 * 8], image.color[3 * 8 + 7]);
    assert!(left[0] > left[1] && right[1] > right[0], "{left:?} {right:?}");
}

#[test]
fn a_masked_texel_leaves_the_pixel_empty() {
    let image = draw_textured("mask");
    assert!(image.id[3 * 8][0] >= 0);
    assert_eq!(image.id[3 * 8 + 7], [-1, -1]);
}

fn with(recipe: &str, field: &str) -> String {
    recipe.replace(r#""msaa""#, &format!(r#"{field}, "msaa""#))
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
    let fixture = scene(&[("quad", quad(0.0))]);
    let light = r#"{"frame": "camera", "direction": [0, 0, 1], "color": [1, 1, 1], "intensity": 0.1}"#;
    let options = OPTIONS.replace(
        r#"{"frame": "camera", "direction": [0, 0, 1], "color": [1, 1, 1], "intensity": 1.0}"#,
        &[light; 5].join(", "),
    );
    let message = render(
        &fixture,
        &serde_json::from_str(RECIPE).expect("recipe"),
        &serde_json::from_str(&options).expect("options"),
    )
    .expect_err("five lights")
    .to_string();
    assert!(message.contains("5 lights"), "{message}");
}

#[test]
fn clay_ignores_the_material_and_matches_an_untextured_part_of_the_clay_colour() {
    let fixture = textured("opaque");
    let draw_clay = |options: &str| {
        render(
            &fixture,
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
    assert_eq!(image.parts, ["face"]);
    assert_eq!(image.hidden.len(), 2);
    assert_eq!(image.pixels, [32]);
    let all = draw(&parts, &with(RECIPE, r#""hide": ["hair"]"#), OPTIONS);
    assert_eq!(all.parts.len(), 1);
    let fixture = scene(&parts);
    let message = render(
        &fixture,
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
        &scene(&[("quad", quad(0.0))]),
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
        let mut fixture = textured("blend");
        fixture.materials.get_mut("material/m").expect("material")["open_pbr"]["geometry_opacity"] = json!(0.4);
        let options = OPTIONS.replace(r#""blend_pick": 0.5"#, &format!(r#""blend_pick": {pick}"#));
        render(
            &fixture,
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
    let mut fixture = Fixture::default();
    for (name, z, rgb, alpha, mode) in [
        ("back", 0., [1, 0, 0], 1., "opaque"),
        ("front", 0.1, [0, 0, 1], 0.3, "blend"),
    ] {
        let slot = format!("material/{name}");
        let mut mesh = quad(z);
        mesh.material = Some(slot.clone());
        fixture.materials.insert(
            slot,
            json!({"open_pbr":{"base_color":rgb,"geometry_opacity":alpha},"draw":{"alpha_mode":mode}}),
        );
        fixture.parts.insert(name.into(), mesh);
    }
    let image = render(
        &fixture,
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
    let fixture = scene(&[("quad", quad(0.0))]);
    let lighting = r#"{"lights": [{"frame": "head", "direction": {"yaw": 90, "pitch": 0}, "color": [1, 1, 1],
        "intensity": 1.0}], "ambient": {"color": [1, 1, 1], "intensity": 0.2}, "time": 0, "seed": 0}"#;
    let recipe: Recipe = serde_json::from_str(&with(RECIPE, &format!(r#""lighting": {lighting}"#))).expect("recipe");
    let options: Options = serde_json::from_str(OPTIONS).expect("options");
    let lit = |frames: Frames| fixture.draw(&front(), &recipe, &options, &frames).expect("render");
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
    let fixture = scene(&[("quad", quad(0.0))]);
    let options: Options = serde_json::from_str(OPTIONS).expect("options");
    let missing: Recipe = serde_json::from_str(&with(RECIPE, r#""lighting": "dusk""#)).expect("recipe");
    let message = render(&fixture, &missing, &options).expect_err("unknown").to_string();
    assert!(
        message.contains("no lighting dusk; options.lighting names: key"),
        "{message}"
    );
    let rim = OPTIONS.replace(
        r#""time": 0"#,
        r#""rim": {"color": [1, 0, 0], "intensity": 1.0, "power": 1}, "time": 0"#,
    );
    let fixture = scene(&[("quad", quad(0.0))]);
    let tilted = camera(r#"{"position": [1, 2.9, 1.8], "look_at": [1, 0.5, 0], "height": 2}"#);
    let [plain, rimmed] = [OPTIONS, rim.as_str()].map(|options| {
        let options = serde_json::from_str::<Options>(options).expect("options");
        let recipe = Recipe::default();
        fixture
            .draw(&tilted, &recipe, &options, &Frames::new())
            .expect("render")
    });
    let center = 3 * 8 + 3;
    assert!(
        rimmed.linear[center][0] > plain.linear[center][0] + 0.1,
        "{:?}",
        rimmed.linear[center]
    );
    assert_eq!(rimmed.linear[center][1..3], plain.linear[center][1..3]);
}

#[test]
fn missing_shade_texture_reports_the_image_slot() {
    let mut fixture = textured("opaque");
    fixture.materials.get_mut("material/m").expect("material")["kata_toon"] =
        json!({"shade_color":{"image":"image/gone"}});
    let out = render(
        &fixture,
        &serde_json::from_str(RECIPE).expect("recipe"),
        &serde_json::from_str(OPTIONS).expect("options"),
    )
    .expect("render");
    assert_eq!(out.missing, ["image/gone"]);
}
