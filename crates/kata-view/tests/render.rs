mod common;
use common::{Fixture, OPTIONS, RECIPE, front, quad, render, scene};
use kata_model::{ColorSpace, Mesh};
use kata_view::{Basis, Frames, Options, Output, Recipe, TextureData};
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
        assert_eq!(first.color, second.color);
        assert_eq!(first.depth, second.depth);
        assert_eq!(first.normal, second.normal);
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
    let lighting = r#"{"lights": [{"frame": "lamp", "direction": {"yaw": 90, "pitch": 0}, "color": [1, 1, 1],
        "intensity": 1.0}], "ambient": {"color": [1, 1, 1], "intensity": 0.2}, "time": 0, "seed": 0}"#;
    let recipe: Recipe = serde_json::from_str(&with(RECIPE, &format!(r#""lighting": {lighting}"#))).expect("recipe");
    let options: Options = serde_json::from_str(OPTIONS).expect("options");
    let lit = |frames: Frames| fixture.draw(&front(), &recipe, &options, &frames).expect("render");
    let turned: Basis = [[0.0, 0.0, -1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]];
    let upright: Basis = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let named = lit(Frames::from([("lamp".into(), turned), ("other".into(), upright)]));
    assert_eq!(named.lit.lights[0].frame, "lamp");
    assert!(
        close(named.lit.lights[0].direction, [0.0, 0.0, -1.0]),
        "{:?}",
        named.lit
    );
    assert_eq!(named.defaults, Vec::<String>::new());
    let camera = lit(Frames::from([("other".into(), turned)]));
    assert_eq!(camera.lit.lights[0].frame, "camera");
    assert_eq!(
        camera.defaults,
        ["lighting.lights[0].frame: \"camera\", as frames has no \"lamp\""]
    );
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

fn rect(x0: f32, x1: f32, z: f32) -> Mesh {
    Mesh {
        positions: vec![[x0, 0.0, z], [x1, 0.0, z], [x0, 1.0, z], [x1, 1.0, z]].into(),
        indices: vec![[0, 1, 2], [2, 1, 3]].into(),
        uvs: Some(vec![[0.0, 1.0], [1.0, 1.0], [0.0, 0.0], [1.0, 0.0]].into()),
        ..Mesh::default()
    }
}

#[test]
fn uv_checker_counts_tiles_and_keeps_both_axes_oriented() {
    let mut options: Options = serde_json::from_str(OPTIONS).expect("options");
    options.size = [128, 128];
    let mut panel = rect(0.0, 2.0, 0.0);
    let mut scaled = kata_model::Attribute::floats(2, vec![0., 1., 2., 1., 0., 0., 2., 0.]);
    scaled.level = kata_model::Level::Corner;
    panel.attributes.insert("uv2".into(), scaled);
    let checker = |mesh: &Mesh, tiles, set: &str| {
        let recipe = Recipe {
            shading: Some(kata_view::ShadingChoice::Named("uv_checker".into())),
            checker_tiles: Some(tiles),
            uv_set: Some(set.into()),
            ..Recipe::default()
        };
        render(&scene(&[("panel", mesh.clone())]), &recipe, &options).expect("checker")
    };
    let transitions = |picture: Output| {
        picture.color[60 * 128..61 * 128]
            .windows(2)
            .filter(|pair| (pair[0][0] > 128) != (pair[1][0] > 128))
            .count()
    };
    assert_eq!(transitions(checker(&panel, 2., "uv")), 1);
    assert_eq!(transitions(checker(&panel, 4., "uv")), 3);
    assert_eq!(transitions(checker(&panel, 2., "uv2")), 3);

    let direct = checker(&panel, 1., "uv");
    let orange = |out: &Output, x: usize, y: usize| {
        let [r, g, b, _] = out.color[y * 128 + x];
        r > 220 && g < 160 && b < 90
    };
    let green = |out: &Output, x: usize| {
        let [r, g, b, _] = out.color[60 * 128 + x];
        r < 80 && g > 200 && b > 140
    };
    assert!(green(&direct, 28));
    assert!(!green(&direct, 99));
    assert!(orange(&direct, 36, 46));
    assert!(!orange(&direct, 36, 81));
    panel.uvs = Some(vec![[1., 1.], [0., 1.], [1., 0.], [0., 0.]].into());
    assert!(green(&checker(&panel, 1., "uv"), 99));
    panel.uvs = Some(vec![[0., 0.], [1., 0.], [0., 1.], [1., 1.]].into());
    assert!(orange(&checker(&panel, 1., "uv"), 36, 81));

    let absent = checker(&panel, 1., "uv1");
    assert_eq!(absent.id, direct.id);
    assert_eq!(absent.color, checker(&quad(0.), 1., "uv").color);
    assert!(
        absent.color[64 * 128..65 * 128]
            .iter()
            .all(|&[r, g, b, _]| r == g && g == b)
    );
}

#[test]
fn uv_checker_rejects_invalid_coordinates_and_scales() {
    let options = Options::bundled().expect("options");
    let mut panel = quad(0.);
    let mut scalar = kata_model::Attribute::floats(1, vec![0.; 4]);
    scalar.level = kata_model::Level::Corner;
    panel.attributes.insert("scalar".into(), scalar);
    let fixture = scene(&[("panel", panel)]);
    let mut recipe = Recipe {
        shading: Some(kata_view::ShadingChoice::Named("uv_checker".into())),
        ..Recipe::default()
    };
    for tiles in [0., -1., f32::NAN, f32::INFINITY] {
        recipe.checker_tiles = Some(tiles);
        assert!(
            render(&fixture, &recipe, &options)
                .expect_err("invalid checker setting")
                .to_string()
                .contains("checker_tiles")
        );
    }
    recipe.checker_tiles = None;
    for name in ["", " ", "point", "scalar"] {
        recipe.uv_set = Some(name.into());
        assert!(
            render(&fixture, &recipe, &options)
                .expect_err("invalid checker setting")
                .to_string()
                .contains("uv_set")
        );
    }
    assert!(serde_json::from_value::<Recipe>(json!({"checker_tiles": true})).is_err());
    assert!(serde_json::from_value::<Recipe>(json!({"uv_set": 0})).is_err());
}

#[test]
fn generic_stencil_overlay_blends_only_behind_occluder() {
    let mut front_mesh = rect(0.0, 1.0, 0.2);
    front_mesh.material = Some("material/front".into());
    let mut back_mesh = rect(0.0, 2.0, 0.0);
    back_mesh.material = Some("material/back".into());
    let mut fixture = scene(&[("front", front_mesh), ("back", back_mesh)]);
    fixture.materials.insert(
        "material/front".into(),
        json!({
            "open_pbr": {"base_color": [0.0, 0.0, 1.0]},
            "draw": {
                "stencil": {"ref": 1, "write_mask": 1, "pass_op": "replace"}
            }
        }),
    );
    fixture.materials.insert(
        "material/back".into(),
        json!({
            "open_pbr": {"base_color": [1.0, 0.0, 0.0]},
            "draw": {
                "stencil": {
                    "ref": 2,
                    "write_mask": 2,
                    "pass_op": "replace",
                    "passes": {
                        "see_through": {
                            "enabled": true,
                            "ref": 1,
                            "read_mask": 1,
                            "write_mask": 0,
                            "compare": "equal"
                        }
                    }
                }
            }
        }),
    );
    let shading = json!({
        "manifest": {
            "abi": "kata.shading/1",
            "name": "stencil_probe",
            "source": "stencil_probe.wgsl",
            "passes": [
                {"id": "surface", "entry": "shade", "phase": "surface"},
                {
                    "id": "see_through",
                    "entry": "overlay",
                    "phase": "overlay",
                    "depth_compare": "greater",
                    "depth_write": false,
                    "blend": "alpha",
                    "require": "stencil_opt_in"
                }
            ]
        },
        "source": "fn shade(g: Geometry, s: Surface, ctx: ShadingContext) -> ShadeResult { return ShadeResult(s.base.rgb, s.base.a); }\n\
                   fn overlay(g: Geometry, s: Surface, ctx: ShadingContext) -> ShadeResult { return ShadeResult(s.base.rgb, 0.5); }\n"
    });
    let recipe: Recipe = serde_json::from_value(json!({"shading": shading, "msaa": false})).expect("recipe");
    let options: Options = serde_json::from_str(OPTIONS).expect("options");
    let out = render(&fixture, &recipe, &options).expect("render");
    let overlap = out.linear[3 * 8 + 2];
    let exposed = out.linear[3 * 8 + 5];
    assert!(
        (overlap[0] - 0.5).abs() < 0.02 && overlap[1] < 0.02 && (overlap[2] - 0.5).abs() < 0.02,
        "overlap should blend 50/50 red+blue: {overlap:?}"
    );
    assert!(
        (exposed[0] - 1.0).abs() < 0.02 && exposed[1] < 0.02 && exposed[2] < 0.02,
        "exposed back quad must stay pure red with zero bleed: {exposed:?}"
    );
}

/// Blue in front writes the stencil; red behind draws an opaque extra pass over it with `overlay`'s settings.
fn over_occluder(blend: &str, overlay: &serde_json::Value) -> Result<Output, kata_view::Error> {
    let mut front_mesh = rect(0.0, 1.0, 0.2);
    front_mesh.material = Some("material/front".into());
    let mut back_mesh = rect(0.0, 2.0, 0.0);
    back_mesh.material = Some("material/back".into());
    let mut fixture = scene(&[("front", front_mesh), ("back", back_mesh)]);
    fixture.materials.insert(
        "material/front".into(),
        json!({
            "open_pbr": {"base_color": [0.0, 0.0, 1.0]},
            "draw": {"stencil": {"ref": 1, "pass_op": "replace"}}
        }),
    );
    let mut config = json!({"ref": 1, "write_mask": 0, "compare": "equal"});
    for (key, value) in overlay.as_object().expect("settings") {
        config[key] = value.clone();
    }
    fixture.materials.insert(
        "material/back".into(),
        json!({
            "open_pbr": {"base_color": [1.0, 0.0, 0.0]},
            "draw": {"stencil": {"passes": {"over": config}}}
        }),
    );
    let mut over = json!({
        "id": "over", "entry": "shade", "phase": "overlay", "depth_compare": "always", "depth_write": false,
        "require": "stencil_opt_in"
    });
    if blend != "none" {
        over["blend"] = blend.into();
    }
    let shading = json!({
        "manifest": {
            "abi": "kata.shading/1",
            "name": "opacity_probe",
            "source": "opacity_probe.wgsl",
            "passes": [{"id": "surface", "entry": "shade", "phase": "surface"}, over]
        },
        "source": "fn shade(g: Geometry, s: Surface, ctx: ShadingContext) -> ShadeResult { return ShadeResult(s.base.rgb, s.base.a); }"
    });
    let recipe: Recipe = serde_json::from_value(json!({"shading": shading, "msaa": false})).expect("recipe");
    let options: Options = serde_json::from_str(OPTIONS).expect("options");
    render(&fixture, &recipe, &options)
}

#[test]
fn stencil_pass_opacity_scales_the_pass_and_leaves_the_surface() {
    for (blend, full, half) in [
        ("alpha", [1.0, 0.0, 0.0], [0.5, 0.0, 0.5]),
        ("premultiplied", [1.0, 0.0, 0.0], [0.5, 0.0, 0.5]),
        ("add", [1.0, 0.0, 1.0], [0.5, 0.0, 1.0]),
        ("multiply", [0.0, 0.0, 0.0], [0.0, 0.0, 0.5]),
    ] {
        for (settings, want) in [
            (json!({}), full),
            (json!({"opacity": 1.0}), full),
            (json!({"opacity": 0.5}), half),
            (json!({"opacity": 0}), [0.0, 0.0, 1.0]),
        ] {
            let out = over_occluder(blend, &settings).expect("render");
            for (pixel, want) in [(3 * 8 + 2, want), (3 * 8 + 5, [1.0, 0.0, 0.0])] {
                let got = out.linear[pixel];
                assert!(
                    got[..3].iter().zip(want).all(|(got, want)| (got - want).abs() < 0.01),
                    "{blend} {settings} at {pixel}: got {got:?}, want {want:?}"
                );
            }
            assert!(out.coverage.iter().all(|found| found.losses.is_empty()));
        }
    }
}

#[test]
fn stencil_pass_opacity_is_strict_and_reports_a_pass_that_cannot_blend() {
    for bad in [json!(-0.1), json!(1.01), json!("half"), json!(null), json!(true)] {
        let error = over_occluder("alpha", &json!({"opacity": bad})).expect_err("refused");
        assert!(error.to_string().contains("material/back"), "{error}");
    }
    let solid = over_occluder("none", &json!({})).expect("render");
    assert_eq!(solid.color[3 * 8 + 2], [255, 0, 0, 255]);
    for opacity in [0.5, 0.0, -0.0] {
        let out = over_occluder("none", &json!({"opacity": opacity})).expect("render");
        let lost: Vec<(&str, &str)> = out
            .coverage
            .iter()
            .flat_map(|found| &found.losses)
            .map(|loss| (loss.semantic.as_str(), loss.reason))
            .collect();
        assert_eq!(lost, [("draw.stencil.passes.over.opacity", "unread")]);
        // Only the composited color shows a lost alpha: `linear` comes back opaque.
        assert_eq!(out.color, solid.color, "opacity {opacity}");
        assert_eq!(out.linear, solid.linear, "opacity {opacity}");
    }
}

#[test]
fn generic_additive_coat_overlay_adds_only_on_visible_stenciled_fragments() {
    let mut blocker = rect(0.0, 1.0, 0.2);
    blocker.material = Some("material/blocker".into());
    let mut coated = rect(0.0, 2.0, 0.0);
    coated.material = Some("material/coated".into());
    let mut fixture = scene(&[("blocker", blocker), ("coated", coated)]);
    fixture.materials.insert(
        "material/blocker".into(),
        json!({
            "open_pbr": {"base_color": [0.0, 0.0, 0.4]},
            "draw": {"stencil": {"ref": 1, "write_mask": 1, "pass_op": "replace"}}
        }),
    );
    fixture.materials.insert(
        "material/coated".into(),
        json!({
            "open_pbr": {"base_color": [0.0, 0.4, 0.0]},
            "draw": {
                "stencil": {
                    "ref": 2,
                    "write_mask": 2,
                    "pass_op": "replace",
                    "passes": {
                        "coat": {
                            "enabled": true,
                            "ref": 2,
                            "read_mask": 2,
                            "write_mask": 0,
                            "compare": "equal"
                        }
                    }
                }
            }
        }),
    );
    let shading = json!({
        "manifest": {
            "abi": "kata.shading/1",
            "name": "coat_probe",
            "source": "coat_probe.wgsl",
            "passes": [
                {"id": "surface", "entry": "shade", "phase": "surface"},
                {
                    "id": "coat",
                    "entry": "coat",
                    "phase": "overlay",
                    "depth_compare": "less_equal",
                    "depth_write": false,
                    "blend": "add",
                    "require": "stencil_opt_in"
                }
            ]
        },
        "source": "fn shade(g: Geometry, s: Surface, ctx: ShadingContext) -> ShadeResult { return ShadeResult(s.base.rgb, s.base.a); }\n\
                   fn coat(g: Geometry, s: Surface, ctx: ShadingContext) -> ShadeResult { return ShadeResult(vec3<f32>(0.5, 0.0, 0.0), 1.0); }\n"
    });
    let recipe: Recipe = serde_json::from_value(json!({"shading": shading, "msaa": false})).expect("recipe");
    let options: Options = serde_json::from_str(OPTIONS).expect("options");
    let out = render(&fixture, &recipe, &options).expect("render");
    let occluded = out.linear[3 * 8 + 2];
    let visible = out.linear[3 * 8 + 5];
    assert!(
        occluded[0] < 0.02 && occluded[1] < 0.02 && (occluded[2] - 0.4).abs() < 0.02,
        "occluded region must not receive coat: {occluded:?}"
    );
    assert!(
        (visible[0] - 0.5).abs() < 0.02 && (visible[1] - 0.4).abs() < 0.02 && visible[2] < 0.02,
        "visible region must receive additive coat: {visible:?}"
    );
}

#[test]
fn generic_blend_modes_alpha_multiply_and_add_match_linear_math() {
    let run = |mode: &str| -> [f32; 4] {
        let mut back = quad(0.0);
        back.material = Some("material/back".into());
        let mut front = quad(0.1);
        front.material = Some("material/front".into());
        let mut fixture = scene(&[("back", back), ("front", front)]);
        fixture.materials.insert(
            "material/back".into(),
            json!({"open_pbr": {"base_color": [0.8, 0.6, 0.4]}}),
        );
        fixture.materials.insert(
            "material/front".into(),
            json!({
                "open_pbr": {"base_color": [0.5, 0.25, 1.0], "geometry_opacity": 0.5},
                "draw": {"alpha_mode": "blend", "blend_mode": mode, "depth_write": false}
            }),
        );
        let recipe: Recipe = serde_json::from_value(json!({"shading": "flat", "msaa": false})).expect("recipe");
        let options: Options = serde_json::from_str(OPTIONS).expect("options");
        render(&fixture, &recipe, &options).expect("render").linear[3 * 8 + 3]
    };
    let check = |got: [f32; 4], expected: [f32; 3], label: &str| {
        for (a, b) in got[..3].iter().zip(expected) {
            assert!((a - b).abs() < 0.02, "{label}: got {got:?}, expected {expected:?}");
        }
    };
    check(run("alpha"), [0.65, 0.425, 0.7], "alpha");
    check(run("multiply"), [0.6, 0.375, 0.4], "multiply");
    check(run("add"), [1.05, 0.725, 0.9], "add");
}

#[test]
fn generic_selective_shadow_layers_isolate_caster_and_receiver_masks() {
    let mut recv0 = rect(0.0, 1.0, 0.0);
    recv0.material = Some("material/recv0".into());
    let mut recv1 = rect(1.0, 2.0, 0.0);
    recv1.material = Some("material/recv1".into());
    let mut caster = rect(0.1, 1.9, 0.35);
    caster.material = Some("material/caster".into());
    let mut fixture = scene(&[("recv0", recv0), ("recv1", recv1), ("caster", caster)]);
    fixture.materials.insert(
        "material/recv0".into(),
        json!({
            "open_pbr": {"base_color": [0.9, 0.9, 0.9]},
            "kata_toon": {"shade_color": [0.1, 0.1, 0.1]},
            "draw": {"receive_shadow": {"layer": 0, "weight": 1.0}}
        }),
    );
    fixture.materials.insert(
        "material/recv1".into(),
        json!({
            "open_pbr": {"base_color": [0.9, 0.9, 0.9]},
            "kata_toon": {"shade_color": [0.1, 0.1, 0.1]},
            "draw": {"receive_shadow": {"layer": 1, "weight": 1.0}}
        }),
    );
    fixture.materials.insert(
        "material/caster".into(),
        json!({
            "open_pbr": {"base_color": [0.5, 0.5, 0.5]},
            "draw": {"cast_shadow": 2}
        }),
    );
    let mut recipe: Recipe = serde_json::from_value(json!({
        "shading": "hybrid",
        "msaa": false,
        "shadows": {
            "resolution": 256,
            "layers": [
                {"caster_mask": 1},
                {"caster_mask": 2, "frame": "caster", "follow": 0.8, "fit_casters": true}
            ]
        }
    }))
    .expect("recipe");
    let mut small_caster = rect(0.2, 1.8, 0.5);
    small_caster.positions = vec![[0.2, 0.60, 0.5], [1.8, 0.60, 0.5], [0.2, 0.95, 0.5], [1.8, 0.95, 0.5]].into();
    small_caster.material = Some("material/caster".into());
    fixture.parts.insert("caster".into(), small_caster);

    let lighting = json!({
        "lights": [{"frame": "camera", "direction": [0.0, 0.8, 0.6], "color": [1, 1, 1], "intensity": 1.0}],
        "ambient": {"color": [1, 1, 1], "intensity": 0.0},
        "time": 0,
        "seed": 0
    });
    recipe.lighting = Some(serde_json::from_value(lighting).expect("lighting"));
    let mut options: Options = serde_json::from_str(OPTIONS).expect("options");
    options.size = [64, 64];
    let out = render(&fixture, &recipe, &options).expect("render");
    assert_eq!(
        out.defaults,
        ["shadows.layers[1].frame: \"camera\", as frames has no \"caster\""]
    );
    let lit_layer0 = out.linear[38 * 64 + 20][0];
    let shadowed_layer1 = out.linear[38 * 64 + 44][0];
    assert!(
        shadowed_layer1 + 0.15 < lit_layer0,
        "layer 1 receiver must be shadowed while layer 0 receiver stays lit: layer0={lit_layer0}, layer1={shadowed_layer1}"
    );
}

#[test]
fn direct_open_pbr_and_kata_toon_binding_supports_independent_textures_ramp_and_specular_band() {
    let mut mesh = rect(0.0, 2.0, 0.0);
    mesh.material = Some("material/m".into());
    mesh.attributes.insert(
        "tangent".into(),
        kata_model::Attribute::floats(3, [1.0, 0.0, 0.0].repeat(4)),
    );
    mesh.attributes
        .insert("flow".into(), kata_model::Attribute::floats(2, [0.0, 1.0].repeat(4)));
    mesh.attributes.insert(
        "uv1".into(),
        kata_model::Attribute::floats(2, vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 1.0]),
    );
    let mut fixture = scene(&[("quad", mesh)]);
    fixture.images.insert(
        "image/rough".into(),
        TextureData::Rgba8 {
            size: [2, 1],
            pixels: vec![64, 64, 64, 255, 220, 220, 220, 255],
            color_space: ColorSpace::Linear,
        },
    );
    fixture.images.insert(
        "image/metal".into(),
        TextureData::Rgba8 {
            size: [4, 4],
            pixels: vec![180; 4 * 4 * 4],
            color_space: ColorSpace::Linear,
        },
    );
    fixture.materials.insert(
        "material/m".into(),
        json!({
            "open_pbr": {
                "base_color": [0.8, 0.5, 0.4],
                "specular_roughness": {"image": "image/rough", "texcoord": 0, "component": "r"},
                "base_metalness": {"image": "image/metal", "texcoord": 1, "component": "r"},
                "coat_weight": 0.4,
                "coat_roughness": 0.2
            },
            "kata_toon": {
                "shade_color": [0.3, 0.2, 0.25],
                "ramp": {
                    "stops": [
                        {"at": -0.2, "color": "shade"},
                        {"at": 0.0, "color": "mid"},
                        {"at": 0.3, "color": "base"}
                    ],
                    "interpolation": "smooth"
                },
                "specular_band": {
                    "strength": 0.6,
                    "width": 0.3,
                    "shift": 0.0,
                    "color": [1.0, 0.9, 0.8],
                    "sharpness": 0.7
                },
                "outline": {"mode": "hull", "width": 2.0, "unit": "world_mm"}
            }
        }),
    );
    let options: Options = serde_json::from_str(OPTIONS).expect("options");
    let hybrid: Recipe = serde_json::from_value(json!({"shading": "hybrid", "msaa": false})).expect("recipe");
    let clay: Recipe = serde_json::from_value(json!({"shading": "clay", "msaa": false})).expect("recipe");
    let out = render(&fixture, &hybrid, &options).expect("render");
    let base = render(&fixture, &clay, &options).expect("clay");
    assert!(out.losses.is_empty(), "unexpected losses: {:?}", out.losses);
    assert!(out.missing.is_empty(), "unexpected missing: {:?}", out.missing);
    assert_eq!(out.id, base.id);
    assert_eq!(out.depth, base.depth);
    assert_eq!(out.normal, base.normal);
}

#[test]
fn textured_pbr_factors_are_applied_once_without_squaring() {
    let run = |material: serde_json::Value, lighting: serde_json::Value| -> [f32; 4] {
        let mut mesh = quad(0.0);
        mesh.material = Some("material/m".into());
        let mut fixture = scene(&[("quad", mesh)]);
        for (name, space) in [
            ("image/white_srgb", ColorSpace::Srgb),
            ("image/white_lin", ColorSpace::Linear),
        ] {
            fixture.images.insert(
                name.into(),
                TextureData::Rgba8 {
                    size: [2, 2],
                    pixels: vec![255; 2 * 2 * 4],
                    color_space: space,
                },
            );
        }
        fixture.materials.insert("material/m".into(), material);
        let recipe: Recipe =
            serde_json::from_value(json!({"shading": "pbr", "lighting": lighting, "msaa": false})).expect("recipe");
        let options: Options = serde_json::from_str(OPTIONS).expect("options");
        render(&fixture, &recipe, &options).expect("render").linear[3 * 8 + 3]
    };

    let dark = json!({"lights": [], "ambient": {"color": [0, 0, 0], "intensity": 0.0}, "time": 0, "seed": 0});
    let emitted = run(
        json!({"open_pbr": {
            "base_color": [0.0, 0.0, 0.0],
            "emission_color": {"image": "image/white_srgb", "factor": [0.5, 0.25, 0.0]},
            "emission_luminance": 1.0
        }}),
        dark,
    );
    assert!(
        (emitted[0] - 0.5).abs() < 0.02 && (emitted[1] - 0.25).abs() < 0.02 && emitted[2] < 0.02,
        "textured emission factor must apply once, not squared: {emitted:?}"
    );

    let key = json!({
        "lights": [{"frame": "camera", "direction": [0.0, 0.0, 1.0], "color": [1, 1, 1], "intensity": 2.0}],
        "ambient": {"color": [0, 0, 0], "intensity": 0.0},
        "time": 0,
        "seed": 0
    });
    let rough_mat = |rough: serde_json::Value| json!({"open_pbr": {"base_color": [0.2, 0.2, 0.2], "specular_roughness": rough, "base_metalness": 0.0}});
    let rough_tex = run(
        rough_mat(json!({"image": "image/white_lin", "factor": 0.5})),
        key.clone(),
    );
    let rough_scalar = run(rough_mat(json!(0.5)), key.clone());
    let rough_sq = run(rough_mat(json!(0.25)), key.clone());
    assert!(
        (rough_tex[0] - rough_scalar[0]).abs() < 0.02 && (rough_tex[0] - rough_sq[0]).abs() > 0.05,
        "textured roughness must match 0.5 ({rough_scalar:?}), not 0.25 ({rough_sq:?}): got {rough_tex:?}"
    );

    let metal_mat = |metal: serde_json::Value| json!({"open_pbr": {"base_color": [0.8, 0.4, 0.2], "specular_roughness": 0.5, "base_metalness": metal}});
    let metal_tex = run(
        metal_mat(json!({"image": "image/white_lin", "factor": 0.5})),
        key.clone(),
    );
    let metal_scalar = run(metal_mat(json!(0.5)), key.clone());
    let metal_sq = run(metal_mat(json!(0.25)), key);
    assert!(
        (metal_tex[0] - metal_scalar[0]).abs() < 0.02 && (metal_tex[0] - metal_sq[0]).abs() > 0.03,
        "textured metalness must match 0.5 ({metal_scalar:?}), not 0.25 ({metal_sq:?}): got {metal_tex:?}"
    );
}

#[test]
fn pass_level_multiply_blend_premultiplies_and_stencil_opt_in_inherits_pass_defaults() {
    let mut masked = rect(0.0, 1.0, 0.0);
    masked.material = Some("material/masked".into());
    let mut plain = rect(1.0, 2.0, 0.0);
    plain.material = Some("material/plain".into());
    let mut fixture = scene(&[("masked", masked), ("plain", plain)]);
    fixture.materials.insert(
        "material/masked".into(),
        json!({
            "open_pbr": {"base_color": [0.8, 0.6, 0.4]},
            "draw": {
                "stencil": {
                    "ref": 1,
                    "write_mask": 1,
                    "pass_op": "replace",
                    "passes": {"tint": {"enabled": true}}
                }
            }
        }),
    );
    fixture.materials.insert(
        "material/plain".into(),
        json!({"open_pbr": {"base_color": [0.8, 0.6, 0.4]}}),
    );
    let shading = json!({
        "manifest": {
            "abi": "kata.shading/1",
            "name": "multiply_stencil_probe",
            "source": "probe.wgsl",
            "passes": [
                {"id": "surface", "entry": "shade", "phase": "surface"},
                {
                    "id": "tint",
                    "entry": "tint",
                    "phase": "overlay",
                    "depth_compare": "less_equal",
                    "depth_write": false,
                    "blend": "multiply",
                    "require": "stencil_opt_in",
                    "stencil": {
                        "ref": 1,
                        "read_mask": 1,
                        "write_mask": 0,
                        "compare": "equal"
                    }
                }
            ]
        },
        "source": "fn shade(g: Geometry, s: Surface, ctx: ShadingContext) -> ShadeResult { return ShadeResult(s.base.rgb, 1.0); }\n\
                   fn tint(g: Geometry, s: Surface, ctx: ShadingContext) -> ShadeResult { return ShadeResult(vec3<f32>(0.5, 0.25, 1.0), 0.5); }\n"
    });
    let recipe: Recipe = serde_json::from_value(json!({"shading": shading, "msaa": false})).expect("recipe");
    let options: Options = serde_json::from_str(OPTIONS).expect("options");
    let out = render(&fixture, &recipe, &options).expect("render");
    let tinted = out.linear[3 * 8 + 2];
    let untouched = out.linear[3 * 8 + 5];
    for (got, want) in tinted[..3].iter().zip([0.6, 0.375, 0.4]) {
        assert!(
            (got - want).abs() < 0.02,
            "pass-level multiply must premultiply RGB by alpha on stenciled region: got {tinted:?}, want {want}"
        );
    }
    for (got, want) in untouched[..3].iter().zip([0.8, 0.6, 0.4]) {
        assert!(
            (got - want).abs() < 0.02,
            "unmasked region must stay untouched: got {untouched:?}"
        );
    }
}

#[test]
fn outline_unit_falls_back_to_recipe_when_omitted_in_material() {
    let box_mesh = Mesh {
        positions: vec![
            [-0.4, -0.4, 0.4],
            [0.4, -0.4, 0.4],
            [0.4, 0.4, 0.4],
            [-0.4, 0.4, 0.4],
            [-0.4, -0.4, -0.4],
            [0.4, -0.4, -0.4],
            [0.4, 0.4, -0.4],
            [-0.4, 0.4, -0.4],
        ]
        .into(),
        indices: vec![
            [0, 1, 2],
            [0, 2, 3],
            [5, 4, 7],
            [5, 7, 6],
            [4, 0, 3],
            [4, 3, 7],
            [1, 5, 6],
            [1, 6, 2],
            [3, 2, 6],
            [3, 6, 7],
            [4, 5, 1],
            [4, 1, 0],
        ]
        .into(),
        ..Mesh::default()
    };
    let slots = ["material/ink".to_owned()];
    let assignments = [0usize; 12];
    let materials = std::collections::BTreeMap::from([(
        "material/ink".to_owned(),
        json!({
            "open_pbr": {"base_color": [0.9, 0.9, 0.9]},
            "kata_toon": {
                "outline": {"mode": "hull", "width": 0.1, "color": [1.0, 0.0, 0.0], "lighting_mix": 0.0}
            }
        }),
    )]);
    let images = std::collections::BTreeMap::new();
    let cam = json!({"position": [0, 0, 3], "look_at": [0, 0, 0], "height": 2});
    let count_red = |unit: &str| {
        let input = kata_view::SceneInput {
            parts: vec![kata_view::PartInput {
                name: "cube",
                mesh: &box_mesh,
                positions: &box_mesh.positions,
                normals: None,
                slots: &slots,
                assignments: &assignments,
                edges: &[],
                triangle_colors: &[],
                edge_colors: &[],
            }],
            materials: &materials,
            images: &images,
        };
        let recipe: Recipe = serde_json::from_value(json!({
            "shading": "hybrid",
            "outline": {"scale": 1.0, "unit": unit},
            "msaa": false
        }))
        .expect("recipe");
        let mut options: Options = serde_json::from_str(OPTIONS).expect("options");
        options.size = [32, 32];
        kata_view::render_values(&input, &cam, &recipe, &options, &Frames::new())
            .expect("render")
            .linear
            .iter()
            .filter(|px| px[0] > 0.7 && px[1] < 0.1 && px[2] < 0.1)
            .count()
    };
    let screen_px = count_red("screen_ratio");
    let world_px = count_red("world_mm");
    assert!(
        screen_px > world_px + 20,
        "recipe outline.unit must apply when material omits unit: screen_px={screen_px}, world_px={world_px}"
    );
}

#[test]
fn front_facing_rotated_proxy_normal_is_not_inverted_while_back_facing_flips() {
    let angle = 110.0_f32.to_radians();
    let rotated = [angle.sin(), 0.0, angle.cos()];
    let run = |smooth_grazing: bool, light_x: f32, from_back: bool| -> [f32; 4] {
        let mut mesh = quad(0.0);
        mesh.material = Some("material/m".into());
        mesh.smooth_grazing = Some(smooth_grazing);
        if !from_back {
            mesh.attributes.insert(
                "shading_normal".into(),
                kata_model::Attribute::floats(3, rotated.repeat(4)),
            );
        }
        let mut fixture = scene(&[("quad", mesh)]);
        fixture.materials.insert(
            "material/m".into(),
            json!({
                "open_pbr": {"base_color": [0.9, 0.9, 0.9]},
                "kata_toon": {"shade_color": [0.0, 0.0, 0.0]},
                "draw": {"double_sided": true}
            }),
        );
        let light_dir = if from_back {
            [0.0, 0.0, -1.0]
        } else {
            [light_x, 0.0, 0.0]
        };
        let lighting = json!({
            "lights": [{"frame": "camera", "direction": light_dir, "color": [1, 1, 1], "intensity": 1.0}],
            "ambient": {"color": [0, 0, 0], "intensity": 0.0},
            "time": 0,
            "seed": 0
        });
        let recipe: Recipe = serde_json::from_value(json!({
            "shading": "hybrid",
            "lighting": lighting,
            "msaa": false
        }))
        .expect("recipe");
        let options: Options = serde_json::from_str(OPTIONS).expect("options");
        let cam = if from_back {
            camera(r#"{"position": [1, 0.5, -3], "look_at": [1, 0.5, 0], "height": 2}"#)
        } else {
            front()
        };
        fixture
            .draw(&cam, &recipe, &options, &Frames::new())
            .expect("render")
            .linear[3 * 8 + 3]
    };

    for smooth in [false, true] {
        let lit_right = run(smooth, 1.0, false);
        let dark_left = run(smooth, -1.0, false);
        assert!(
            lit_right[0] > 0.7,
            "front-facing 110 deg proxy normal must stay lit under +X light (smooth={smooth}): {lit_right:?}"
        );
        assert!(
            dark_left[0] < 0.05,
            "front-facing 110 deg proxy normal must shadow under -X light (smooth={smooth}): {dark_left:?}"
        );
    }

    // Back-facing quad viewed from -Z with camera light from -Z (direction [0, 0, -1] in camera frame is [0,0,+1] world?
    // Wait: camera at -Z looking +Z has camera +Z pointing toward -Z world, so direction [0, 0, 1] in camera frame
    // points from surface toward the camera at -Z.)
    let mut back_mesh = quad(0.0);
    back_mesh.material = Some("material/m".into());
    let mut fixture = scene(&[("quad", back_mesh)]);
    fixture.materials.insert(
        "material/m".into(),
        json!({
            "open_pbr": {"base_color": [0.9, 0.9, 0.9]},
            "kata_toon": {"shade_color": [0.0, 0.0, 0.0]},
            "draw": {"double_sided": true}
        }),
    );
    let cam_light = json!({
        "lights": [{"frame": "camera", "direction": [0, 0, 1], "color": [1, 1, 1], "intensity": 1.0}],
        "ambient": {"color": [0, 0, 0], "intensity": 0.0},
        "time": 0,
        "seed": 0
    });
    let recipe: Recipe = serde_json::from_value(json!({
        "shading": "hybrid",
        "lighting": cam_light,
        "msaa": false
    }))
    .expect("recipe");
    let options: Options = serde_json::from_str(OPTIONS).expect("options");
    let back_cam = camera(r#"{"position": [1, 0.5, -3], "look_at": [1, 0.5, 0], "height": 2}"#);
    let back_px = fixture
        .draw(&back_cam, &recipe, &options, &Frames::new())
        .expect("render")
        .linear[3 * 8 + 3];
    assert!(
        back_px[0] > 0.7,
        "back-facing quad normal must flip toward camera: {back_px:?}"
    );
}

#[test]
fn specular_band_uses_vertex_tangent_basis_when_uvs_collapse_and_falls_back_otherwise() {
    let run = |collapsed_uv: bool, tangent: Option<[f32; 4]>, flow: [f32; 2], shift: f32| -> [f32; 4] {
        let mut mesh = rect(0.0, 2.0, 0.0);
        if collapsed_uv {
            mesh.uvs = Some(vec![[0.5, 0.5]; 4].into());
        }
        mesh.material = Some("material/m".into());
        if let Some(t) = tangent {
            mesh.attributes
                .insert("tangent".into(), kata_model::Attribute::floats(4, t.repeat(4)));
        }
        mesh.attributes
            .insert("flow".into(), kata_model::Attribute::floats(2, flow.repeat(4)));
        let mut fixture = scene(&[("quad", mesh)]);
        fixture.materials.insert(
            "material/m".into(),
            json!({
                "open_pbr": {"base_color": [0.5, 0.5, 0.5]},
                "kata_toon": {
                    "specular_band": {
                        "strength": 1.0,
                        "width": 0.35,
                        "shift": shift,
                        "color": [1.0, 1.0, 1.0],
                        "sharpness": 0.8
                    }
                }
            }),
        );
        let lighting = json!({
            "lights": [{"frame": "camera", "direction": [0.0, 0.4, 0.9165], "color": [1, 1, 1], "intensity": 1.0}],
            "ambient": {"color": [0, 0, 0], "intensity": 0.0},
            "time": 0,
            "seed": 0
        });
        let recipe: Recipe = serde_json::from_value(json!({
            "shading": "debug.anisotropy",
            "lighting": lighting,
            "msaa": false
        }))
        .expect("recipe");
        let options: Options = serde_json::from_str(OPTIONS).expect("options");
        render(&fixture, &recipe, &options).expect("render").linear[3 * 8 + 3]
    };

    // Collapsed UV with vertex tangent + flow=[0, 1] produces bright clean anisotropic band.
    let vertex_collapsed = run(true, Some([1.0, 0.0, 0.0, 1.0]), [0.0, 1.0], 0.0);
    assert!(
        vertex_collapsed[0] > 0.7,
        "vertex tangent basis must produce specular band even when UVs collapse: {vertex_collapsed:?}"
    );
    // Flipping tangent.w changes shifted band intensity along bitangent; non-unit |w| normalizes to unit sign.
    let pos_w = run(true, Some([1.0, 0.0, 0.0, 1.0]), [0.0, 1.0], 0.9);
    let pos_scaled = run(true, Some([1.0, 0.0, 0.0, 0.25]), [0.0, 1.0], 0.9);
    let neg_w = run(true, Some([1.0, 0.0, 0.0, -1.0]), [0.0, 1.0], 0.9);
    let neg_scaled = run(true, Some([1.0, 0.0, 0.0, -0.25]), [0.0, 1.0], 0.9);
    assert!(
        (pos_w[0] - neg_w[0]).abs() > 0.2,
        "tangent.w handedness must orient bitangent: pos_w={pos_w:?}, neg_w={neg_w:?}"
    );
    assert!(
        (pos_w[0] - pos_scaled[0]).abs() < 1e-4 && (neg_w[0] - neg_scaled[0]).abs() < 1e-4,
        "non-unit tangent.w must normalize via sign: pos={pos_w:?}/{pos_scaled:?}, neg={neg_w:?}/{neg_scaled:?}"
    );
    // Without vertex tangent, valid UVs fall back to screen-space derivatives cleanly.
    let uv_fallback = run(false, None, [0.0, 1.0], 0.0);
    assert!(
        uv_fallback[0] > 0.7,
        "screen-space UV derivative fallback must work without vertex tangent: {uv_fallback:?}"
    );
}

#[test]
fn vertex_color_modulates_hybrid_base_and_defaults_to_identity() {
    let run = |color_attr: Option<(usize, Vec<f32>)>| -> Output {
        let mut mesh = quad(0.0);
        mesh.material = Some("material/m".into());
        if let Some((width, data)) = color_attr {
            mesh.attributes
                .insert("color".into(), kata_model::Attribute::floats(width, data));
        }
        let mut fixture = scene(&[("quad", mesh)]);
        fixture.materials.insert(
            "material/m".into(),
            json!({
                "open_pbr": {"base_color": [1.0, 1.0, 1.0]},
                "kata_toon": {"shade_color": [0.2, 0.2, 0.2]}
            }),
        );
        let recipe: Recipe = serde_json::from_value(json!({"shading": "hybrid", "msaa": false})).expect("recipe");
        let options: Options = serde_json::from_str(OPTIONS).expect("options");
        render(&fixture, &recipe, &options).expect("render")
    };

    let plain = run(None);
    let white = run(Some((4, [1.0, 1.0, 1.0, 1.0].repeat(4))));
    assert_eq!(plain.linear, white.linear);
    assert_eq!(plain.color, white.color);

    let rgb3 = run(Some((3, [1.0, 0.25, 0.0].repeat(4))));
    let px = rgb3.linear[3 * 8 + 3];
    assert!(
        px[0] > 0.8 && px[1] > 0.15 && px[1] < 0.35 && px[2] < 0.02,
        "RGB3 vertex color must tint base color: {px:?}"
    );
}

#[test]
fn msaa_alpha_to_coverage_smooths_masked_edges_without_validation_errors() {
    let mut mesh = rect(0.0, 2.0, 0.0);
    mesh.material = Some("material/m".into());
    let mut fixture = scene(&[("quad", mesh)]);
    let mut pixels = Vec::with_capacity(16 * 4);
    for x in 0..16_u8 {
        let alpha = x * 17;
        pixels.extend_from_slice(&[255, 255, 255, alpha]);
    }
    fixture.images.insert(
        "image/grad".into(),
        TextureData::Rgba8 {
            size: [16, 1],
            pixels,
            color_space: ColorSpace::Srgb,
        },
    );
    fixture.materials.insert(
        "material/m".into(),
        json!({
            "open_pbr": {"base_color": {"image": "image/grad"}},
            "draw": {"alpha_mode": "mask", "alpha_cutoff": 0.5}
        }),
    );
    let mut options: Options = serde_json::from_str(OPTIONS).expect("options");
    options.size = [32, 32];
    options.shading.background = [0.0, 0.0, 0.0];
    let run = |msaa: bool| {
        let recipe: Recipe = serde_json::from_value(json!({"shading": "flat", "msaa": msaa})).expect("recipe");
        render(&fixture, &recipe, &options).expect("render")
    };
    let hard = run(false);
    let soft = run(true);
    let row = 16 * 32;
    // Far left is transparent background, far right is solid white foreground in both modes.
    assert!(soft.linear[row + 1][0] < 0.01 && hard.linear[row + 1][0] < 0.01);
    assert!(soft.linear[row + 30][0] > 0.95 && hard.linear[row + 30][0] > 0.95);
    // Hard mask is strictly binary (0 or 1); MSAA alpha-to-coverage produces intermediate coverage values.
    let hard_mid = (0..32)
        .filter(|&x| (0.05..0.95).contains(&hard.linear[row + x][0]))
        .count();
    let soft_mid = (0..32)
        .filter(|&x| (0.05..0.95).contains(&soft.linear[row + x][0]))
        .count();
    assert_eq!(hard_mid, 0, "non-MSAA mask should be binary");
    assert!(
        soft_mid >= 1,
        "MSAA alpha-to-coverage should produce intermediate edge coverage"
    );
}

#[test]
fn hybrid_builtin_opt_in_overlay_pass_activates_only_on_stencil_opt_in() {
    let run = |opt_in: bool| -> Output {
        let mut front_mesh = rect(0.0, 1.0, 0.2);
        front_mesh.material = Some("material/front".into());
        let mut back_mesh = rect(0.0, 2.0, 0.0);
        back_mesh.material = Some("material/back".into());
        let mut fixture = scene(&[("front", front_mesh), ("back", back_mesh)]);
        fixture.materials.insert(
            "material/front".into(),
            json!({
                "open_pbr": {"base_color": [0.0, 0.0, 1.0]},
                "kata_toon": {"shade_color": [0.0, 0.0, 1.0]},
                "draw": {"stencil": {"ref": 1, "write_mask": 1, "pass_op": "replace"}}
            }),
        );
        let mut back_draw = json!({"alpha_mode": "opaque"});
        if opt_in {
            back_draw["stencil"] = json!({
                "passes": {
                    "overlay": {
                        "enabled": true,
                        "ref": 1,
                        "read_mask": 1,
                        "write_mask": 0,
                        "compare": "equal"
                    }
                }
            });
        }
        fixture.materials.insert(
            "material/back".into(),
            json!({
                "open_pbr": {"base_color": [1.0, 0.0, 0.0], "geometry_opacity": 0.5},
                "kata_toon": {"shade_color": [1.0, 0.0, 0.0]},
                "draw": back_draw
            }),
        );
        let recipe: Recipe = serde_json::from_value(json!({"shading": "hybrid", "msaa": false})).expect("recipe");
        let options: Options = serde_json::from_str(OPTIONS).expect("options");
        render(&fixture, &recipe, &options).expect("render")
    };

    let off = run(false);
    let on = run(true);
    let overlap_off = off.linear[3 * 8 + 2];
    let overlap_on = on.linear[3 * 8 + 2];
    let exposed_on = on.linear[3 * 8 + 5];
    assert!(
        overlap_off[0] < 0.05 && overlap_off[2] > 0.7,
        "without stencil opt-in, occluded area must stay pure front occluder: {overlap_off:?}"
    );
    assert!(
        overlap_on[0] > 0.35 && overlap_on[2] > 0.35,
        "with stencil opt-in, hybrid overlay pass must blend back over front: {overlap_on:?}"
    );
    assert!(
        exposed_on[0] > 0.7 && exposed_on[2] < 0.05,
        "exposed back region must remain unblended pure red: {exposed_on:?}"
    );
}

#[test]
fn vertex_color_alpha_cutout_discards_picking_and_shadows() {
    let mut front_q = quad(0.2);
    front_q.material = Some("material/front".into());
    front_q.attributes.insert(
        "color".into(),
        kata_model::Attribute::floats(4, [1.0, 0.0, 0.0, 0.0].repeat(4)),
    );
    let mut back_q = quad(0.0);
    back_q.material = Some("material/back".into());
    let mut pick_fixture = scene(&[("back", back_q), ("front", front_q)]);
    pick_fixture.materials.insert(
        "material/front".into(),
        json!({
            "open_pbr": {"base_color": [1.0, 0.0, 0.0]},
            "draw": {"alpha_mode": "mask", "alpha_cutoff": 0.5, "cast_shadow": 1}
        }),
    );
    pick_fixture.materials.insert(
        "material/back".into(),
        json!({
            "open_pbr": {"base_color": [0.0, 0.0, 1.0]},
            "kata_toon": {"shade_color": [0.0, 0.0, 0.5]},
            "draw": {"receive_shadow": {"layer": 0, "weight": 1.0}}
        }),
    );
    let options: Options = serde_json::from_str(OPTIONS).expect("options");
    for msaa in [false, true] {
        let recipe: Recipe = serde_json::from_value(json!({"shading": "hybrid", "msaa": msaa})).expect("recipe");
        let out = render(&pick_fixture, &recipe, &options).expect("render");
        let hit = 3 * 8 + 3;
        assert_eq!(out.parts[usize::try_from(out.id[hit][0]).expect("part")], "back");
        assert!(
            out.linear[hit][2] > 0.7 && out.linear[hit][0] < 0.05,
            "msaa={msaa}: {:?}",
            out.linear[hit]
        );
    }

    let shadow_recipe: Recipe = serde_json::from_value(json!({
        "shading": "debug.cast",
        "msaa": false,
        "shadows": {"resolution": 128, "layers": [{"caster_mask": 1}]}
    }))
    .expect("recipe");
    let cast = render(&pick_fixture, &shadow_recipe, &options).expect("shadow render");
    assert!(
        cast.linear[3 * 8 + 3][0] < 0.01,
        "masked color.a=0 caster must not cast shadow: {:?}",
        cast.linear[3 * 8 + 3]
    );
}

#[test]
fn vertex_color_alpha_cutout_discards_outline_hull() {
    let mut box_mesh = Mesh {
        positions: vec![
            [-0.4, -0.4, 0.4],
            [0.4, -0.4, 0.4],
            [0.4, 0.4, 0.4],
            [-0.4, 0.4, 0.4],
            [-0.4, -0.4, -0.4],
            [0.4, -0.4, -0.4],
            [0.4, 0.4, -0.4],
            [-0.4, 0.4, -0.4],
        ]
        .into(),
        indices: vec![
            [0, 1, 2],
            [0, 2, 3],
            [5, 4, 7],
            [5, 7, 6],
            [4, 0, 3],
            [4, 3, 7],
            [1, 5, 6],
            [1, 6, 2],
            [3, 2, 6],
            [3, 6, 7],
            [4, 5, 1],
            [4, 1, 0],
        ]
        .into(),
        ..Mesh::default()
    };
    box_mesh.attributes.insert(
        "color".into(),
        kata_model::Attribute::floats(4, [1.0, 0.0, 0.0, 0.0].repeat(8)),
    );
    let slots = ["material/ink".to_owned()];
    let assignments = [0usize; 12];
    let materials = std::collections::BTreeMap::from([(
        "material/ink".to_owned(),
        json!({
            "open_pbr": {"base_color": [0.9, 0.9, 0.9]},
            "kata_toon": {"outline": {"mode": "hull", "width": 0.1, "color": [0.0, 0.0, 0.0], "lighting_mix": 0.0}},
            "draw": {"alpha_mode": "mask", "alpha_cutoff": 0.5}
        }),
    )]);
    let images = std::collections::BTreeMap::new();
    let cam = json!({"position": [0, 0, 3], "look_at": [0, 0, 0], "height": 2});
    let mut bg_opts: Options = serde_json::from_str(OPTIONS).expect("options");
    bg_opts.size = [32, 32];
    bg_opts.shading.background = [0.0, 0.0, 1.0];
    let input = kata_view::SceneInput {
        parts: vec![kata_view::PartInput {
            name: "cube",
            mesh: &box_mesh,
            positions: &box_mesh.positions,
            normals: None,
            slots: &slots,
            assignments: &assignments,
            edges: &[],
            triangle_colors: &[],
            edge_colors: &[],
        }],
        materials: &materials,
        images: &images,
    };
    let recipe: Recipe = serde_json::from_value(json!({"shading": "hybrid", "msaa": false})).expect("recipe");
    let out = kata_view::render_values(&input, &cam, &recipe, &bg_opts, &Frames::new()).expect("outline render");
    assert!(
        out.color.iter().all(|px| px[0] == 0 && px[1] == 0 && px[2] == 255),
        "masked color.a=0 outline hull must discard completely without leaving dark pixels"
    );
}

fn directional_threshold_fixture() -> (Mesh, std::collections::BTreeMap<String, TextureData>) {
    let quad = Mesh {
        positions: vec![[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]].into(),
        normals: Some(vec![[0.0, 0.0, 1.0]; 4].into()),
        uvs: Some(vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]].into()),
        indices: vec![[0, 1, 2], [0, 2, 3]].into(),
        ..Mesh::default()
    };
    let size = 64_u8;
    let mut threshold_rgba = Vec::with_capacity(usize::from(size) * usize::from(size) * 4);
    let mut mask_rgba = Vec::with_capacity(usize::from(size) * usize::from(size) * 4);
    for y in 0..size {
        let mask_val = u8::try_from((u16::from(y) * 255 + 31) / 63).expect("u8");
        for x in 0..size {
            let t_val = u8::try_from((u16::from(x) * 255 + 31) / 63).expect("u8");
            threshold_rgba.extend_from_slice(&[t_val, t_val, t_val, 255]);
            mask_rgba.extend_from_slice(&[mask_val, mask_val, mask_val, 255]);
        }
    }
    let images = std::collections::BTreeMap::from([
        (
            "image/sdf".to_owned(),
            TextureData::Rgba8 {
                size: [u32::from(size), u32::from(size)],
                pixels: threshold_rgba,
                color_space: ColorSpace::Linear,
            },
        ),
        (
            "image/mask".to_owned(),
            TextureData::Rgba8 {
                size: [u32::from(size), u32::from(size)],
                pixels: mask_rgba,
                color_space: ColorSpace::Linear,
            },
        ),
    ]);
    (quad, images)
}

#[test]
fn hybrid_directional_threshold_uses_filtered_ramp_elevation_fallback_and_mask() {
    let (quad, images) = directional_threshold_fixture();
    let slots = ["material/face".to_owned()];
    let assignments = [0usize; 2];

    // 3-stop ramp with a bright green mid-tone terminator at at=0.0 so passing through filtered_ramp is unmistakable.
    let materials = std::collections::BTreeMap::from([(
        "material/face".to_owned(),
        json!({
            "open_pbr": {"base_color": [1.0, 0.0, 0.0], "specular_weight": 0.0},
            "kata_toon": {
                "shade_color": [0.0, 0.0, 1.0],
                "gi_equalization": 0.0,
                "ramp": {
                    "stops": [
                        {"at": -0.1, "color": "shade"},
                        {"at": 0.0, "color": [0.0, 1.0, 0.0]},
                        {"at": 0.1, "color": "base"}
                    ],
                    "interpolation": "linear"
                },
                "shadow_threshold": {"image": "image/sdf"},
                "shadow_threshold_mask": {"image": "image/mask"}
            }
        }),
    )]);

    let cam = json!({"position": [0, 0, 3], "look_at": [0, 0, 0], "height": 2});
    let mut opts: Options = serde_json::from_str(OPTIONS).expect("options");
    opts.size = [64, 64];
    let input = kata_view::SceneInput {
        parts: vec![kata_view::PartInput {
            name: "face",
            mesh: &quad,
            positions: &quad.positions,
            normals: None,
            slots: &slots,
            assignments: &assignments,
            edges: &[],
            triangle_colors: &[],
            edge_colors: &[],
        }],
        materials: &materials,
        images: &images,
    };

    let render_dir = |dir: [f32; 3]| {
        let recipe: Recipe = serde_json::from_value(json!({
            "shading": "hybrid",
            "msaa": false,
            "lighting": {
                "lights": [{"frame": "camera", "direction": dir, "color": [1.0, 1.0, 1.0], "intensity": 1.0}],
                "ambient": {"color": [0.0, 0.0, 0.0], "intensity": 0.0},
                "time": 0,
                "seed": 0
            }
        }))
        .expect("recipe");
        kata_view::render_values(&input, &cam, &recipe, &opts, &Frames::new()).expect("render")
    };
    let px = |out: &Output, x: usize, y: usize| out.color[y * 64 + x];

    // 1. Side light (+X, yaw=0.5): bottom row (mask=1) uses filtered_ramp; top row (mask=0) falls back to N.L=0.
    let side = render_dir([1.0, 0.0, 0.0]);
    let (bot_left, bot_mid, bot_right) = (px(&side, 8, 60), px(&side, 32, 60), px(&side, 56, 60));
    assert!(
        bot_left[2] > 180 && bot_left[0] < 40,
        "expected blue shadow on left: {bot_left:?}"
    );
    assert!(
        bot_mid[1] > 140,
        "expected green mid-stop from filtered_ramp at SDF terminator: {bot_mid:?}"
    );
    assert!(
        bot_right[0] > 180 && bot_right[2] < 40,
        "expected red base on right: {bot_right:?}"
    );
    let (top_left, top_right) = (px(&side, 8, 2), px(&side, 56, 2));
    assert!(
        top_left[1] > 150 && top_right[1] > 150,
        "mask=0 must fall back to N.L: {top_left:?}, {top_right:?}"
    );

    // 2. Overhead (+Y) and under-chin (-Y) light smoothly fall back to normal N.L without curtain flip or washout.
    for dir in [[0.0, 1.0, 0.0], [0.0, -1.0, 0.0]] {
        let vert = render_dir(dir);
        let (v_left, v_right) = (px(&vert, 8, 60), px(&vert, 56, 60));
        assert!(
            v_left[1] > 150 && v_right[1] > 150 && (i16::from(v_left[0]) - i16::from(v_right[0])).abs() <= 4,
            "vertical light {dir:?} must smoothly fall back to normal N.L without curtain flip: {v_left:?}, {v_right:?}"
        );
    }

    // 3. Angle-adaptive transition width: front-grazing yaw produces a wider transition band than pure side light.
    let grazing = render_dir([0.342_020_14, 0.0, 0.939_692_6]);
    let green_integral = |out: &Output| -> f32 { (0..64).map(|x| out.linear[63 * 64 + x][1]).sum() };
    let (side_width, grazing_width) = (green_integral(&side), green_integral(&grazing));
    assert!(
        side_width > 0.5 && grazing_width > side_width * 1.4,
        "expected smooth AA band at side ({side_width:.3}) and wider adaptive band near front ({grazing_width:.3})"
    );
}

fn threshold_material(toon: &serde_json::Value) -> serde_json::Value {
    let mut material = json!({
        "open_pbr": {"base_color": [1.0, 0.0, 0.0], "specular_weight": 0.0},
        "kata_toon": {
            "shade_color": [0.0, 0.0, 1.0],
            "gi_equalization": 0.0,
            "ramp": {
                "stops": [
                    {"at": -0.1, "color": "shade"},
                    {"at": 0.0, "color": [0.0, 1.0, 0.0]},
                    {"at": 0.1, "color": "base"}
                ]
            },
            "shadow_threshold": {"image": "image/sdf"}
        }
    });
    let fields = toon.as_object().expect("toon fields").clone();
    material["kata_toon"].as_object_mut().expect("kata_toon").extend(fields);
    material
}

/// Two threshold-mapped quads side by side, each with its own material.
fn threshold_pair(left: &serde_json::Value, right: &serde_json::Value) -> Fixture {
    let (quad, images) = directional_threshold_fixture();
    let mut fixture = Fixture {
        images,
        ..Fixture::default()
    };
    for (name, x, toon) in [("left", -1.0, left), ("right", 1.0, right)] {
        let mut part = quad.clone();
        part.positions = quad.positions.iter().map(|&[px, py, pz]| [px + x, py, pz]).collect();
        part.material = Some(format!("material/{name}"));
        fixture.parts.insert(name.into(), part);
        fixture
            .materials
            .insert(format!("material/{name}"), threshold_material(toon));
    }
    fixture
}

/// The middle row of each quad of a pair, lit from `direction` in the frame named `light`.
fn threshold_rows(
    fixture: &Fixture,
    light: &str,
    direction: [f32; 3],
    frames: &Frames,
) -> (Output, [Vec<[f32; 4]>; 2]) {
    let recipe: Recipe = serde_json::from_value(json!({
        "shading": "hybrid",
        "lighting": {
            "lights": [{"frame": light, "direction": direction, "color": [1, 1, 1], "intensity": 1.0}],
            "ambient": {"color": [0, 0, 0], "intensity": 0.0},
            "time": 0,
            "seed": 0
        }
    }))
    .expect("recipe");
    let mut options: Options = serde_json::from_str(OPTIONS).expect("options");
    options.size = [128, 64];
    let camera = json!({"position": [0, 0, 3], "look_at": [0, 0, 0], "height": 2, "aspect": 2});
    let out = fixture.draw(&camera, &recipe, &options, frames).expect("render");
    let row = &out.linear[32 * 128..33 * 128];
    let rows = [row[..64].to_vec(), row[64..].to_vec()];
    (out, rows)
}

fn same_row<'a>(a: impl IntoIterator<Item = &'a [f32; 4]>, b: impl IntoIterator<Item = &'a [f32; 4]>) -> bool {
    a.into_iter()
        .zip(b)
        .all(|(a, b)| a.iter().zip(b).all(|(a, b)| (a - b).abs() < 0.02))
}

fn axes(turn: glam::Quat) -> Basis {
    [glam::Vec3::X, glam::Vec3::Y, glam::Vec3::Z].map(|axis| (turn * axis).to_array())
}

#[test]
fn each_material_shades_by_the_frame_it_names() {
    let fixture = threshold_pair(
        &json!({"reference_frame": "crate"}),
        &json!({"reference_frame": "lamp.B"}),
    );
    let upright = axes(glam::Quat::IDENTITY);
    let about = axes(glam::Quat::from_rotation_y(std::f32::consts::PI));
    let frames = |right| Frames::from([("crate".into(), upright), ("lamp.B".into(), right)]);

    let (out, [left, right]) = threshold_rows(&fixture, "camera", [1.0, 0.0, 0.0], &frames(upright));
    assert_eq!(out.defaults, Vec::<String>::new());
    assert!(left[8][2] > 0.9 && left[56][0] > 0.9, "{left:?}");
    assert!(same_row(&left, &right));

    // Turned about, the second object has the light on its left, which reads the map mirrored about u = 0.5.
    let (_, [still, turned]) = threshold_rows(&fixture, "camera", [1.0, 0.0, 0.0], &frames(about));
    assert!(same_row(&left, &still), "one object's frame must not shade another");
    assert!(same_row(&left, turned.iter().rev()), "{turned:?}");
}

#[test]
fn a_threshold_map_depends_only_on_the_light_in_its_frame() {
    let toon = json!({"reference_frame": "prop"});
    let fixture = threshold_pair(&toon, &toon);
    let posed = |turn| Frames::from([("prop".into(), axes(turn))]);
    let direction = [0.6, 0.2, 0.7];
    let (_, [rest, _]) = threshold_rows(&fixture, "prop", direction, &posed(glam::Quat::IDENTITY));
    let turn = glam::Quat::from_euler(glam::EulerRot::YXZ, 2.1, 0.5, -0.8);
    let (_, [posed_with_light, _]) = threshold_rows(&fixture, "prop", direction, &posed(turn));
    assert!(same_row(&rest, &posed_with_light));
    let (_, [posed_alone, _]) = threshold_rows(&fixture, "camera", direction, &posed(turn));
    assert!(!same_row(&rest, &posed_alone));
}

#[test]
fn a_material_frame_the_caller_lacks_follows_the_camera_and_is_reported() {
    let fixture = threshold_pair(&json!({"reference_frame": "gone"}), &json!({}));
    let (out, [named, unnamed]) = threshold_rows(&fixture, "camera", [1.0, 0.0, 0.0], &Frames::new());
    assert!(same_row(&named, &unnamed));
    assert_eq!(
        out.defaults,
        ["material/left: kata_toon.reference_frame: \"camera\", as frames has no \"gone\""]
    );
    let [left, right] = &out.coverage[..] else {
        panic!("{:?}", out.coverage)
    };
    let defaulted = |coverage: &kata_view::Coverage| {
        let mut found = coverage.defaults.iter();
        found.any(|entry| entry.semantic == "kata_toon.reference_frame" && entry.value == "camera")
    };
    assert!(!defaulted(left) && defaulted(right));

    // A program that never reads the frame leaves the name unread instead.
    let recipe: Recipe = serde_json::from_value(json!({"shading": "toon"})).expect("recipe");
    let options: Options = serde_json::from_str(OPTIONS).expect("options");
    let toon = render(&fixture, &recipe, &options).expect("render");
    assert_eq!(toon.defaults, Vec::<String>::new());
    let losses = &toon.losses;
    assert!(
        losses.iter().any(|loss| loss.contains("kata_toon.reference_frame")),
        "{losses:?}"
    );
}

/// Why a hybrid picture of `fixture` is refused, with `fields` added to its recipe.
fn refusal(fixture: &Fixture, fields: Value, frames: &Frames) -> String {
    let mut recipe = json!({"shading": "hybrid"});
    let Value::Object(fields) = fields else {
        panic!("fields")
    };
    recipe.as_object_mut().expect("recipe").extend(fields);
    let recipe: Recipe = serde_json::from_value(recipe).expect("recipe");
    let options: Options = serde_json::from_str(OPTIONS).expect("options");
    let drawn = fixture.draw(&front(), &recipe, &options, frames);
    drawn.expect_err("must be refused").to_string()
}

fn key_light(frame: &str, direction: &Value) -> Value {
    json!({
        "lights": [{"frame": frame, "direction": direction, "color": [1, 1, 1], "intensity": 1.0}],
        "ambient": {"color": [0, 0, 0], "intensity": 0.0},
        "time": 0,
        "seed": 0
    })
}

#[test]
fn a_reference_frame_must_be_a_name() {
    for (value, shown) in [(json!(3), "3"), (json!(""), "\"\""), (json!(" \t"), "\" \\t\"")] {
        let fixture = threshold_pair(&json!({"reference_frame": value}), &json!({}));
        let error = refusal(&fixture, json!({}), &Frames::new());
        let expected = format!("kata_toon.reference_frame must name a frame, got {shown}");
        assert!(error.contains(&expected), "{error}");
    }
}

#[test]
fn a_given_frame_must_be_right_handed_and_orthonormal() {
    let fixture = scene(&[("quad", quad(0.0))]);
    let [x, y, z] = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let refused: [(&str, Basis, &str); 8] = [
        ("zero", [[0.0; 3]; 3], "unit length"),
        ("scaled", [x, [0.0, 2.0, 0.0], z], "unit length"),
        ("nearly unit", [x, y, [0.0, 0.0, 1.002]], "unit length"),
        ("collinear", [x, x, z], "perpendicular"),
        ("skewed", [x, [0.6, 0.8, 0.0], z], "perpendicular"),
        ("left-handed", [x, y, [0.0, 0.0, -1.0]], "left-handed"),
        ("nan", [x, y, [0.0, 0.0, f32::NAN]], "not finite"),
        ("infinite", [[f32::INFINITY, 0.0, 0.0], y, z], "not finite"),
    ];
    for (name, basis, why) in refused {
        let error = refusal(&fixture, json!({}), &Frames::from([(name.into(), basis)]));
        assert!(
            error.contains(&format!("frames[{name:?}]")) && error.contains(why),
            "{error}"
        );
    }

    // Rounding in a posed skeleton stays within the tolerance.
    let recipe: Recipe = serde_json::from_str(RECIPE).expect("recipe");
    let options: Options = serde_json::from_str(OPTIONS).expect("options");
    let rounded = Frames::from([("prop".into(), [x, y, [0.0, 5e-4, 1.0005]])]);
    fixture.draw(&front(), &recipe, &options, &rounded).expect("render");
}

#[test]
fn the_camera_frame_is_reserved_and_every_frame_needs_a_name() {
    let fixture = scene(&[("quad", quad(0.0))]);
    let upright = axes(glam::Quat::IDENTITY);
    let error = refusal(&fixture, json!({}), &Frames::from([("camera".into(), upright)]));
    assert!(error.contains("\"camera\" is always the camera's own frame"), "{error}");
    for name in ["", "  "] {
        let none = Frames::new();
        let light = json!({"lighting": key_light(name, &json!([0, 0, 1]))});
        for (path, error) in [
            (
                "frames",
                refusal(&fixture, json!({}), &Frames::from([(name.into(), upright)])),
            ),
            ("lighting.lights[0].frame", refusal(&fixture, light, &none)),
            (
                "shadows.layers[0].frame",
                refusal(&fixture, json!({"shadows": {"layers": [{"frame": name}]}}), &none),
            ),
        ] {
            assert_eq!(error, format!("{path}: a frame needs a name, got {name:?}"));
        }
    }
}

#[test]
fn a_light_needs_a_direction() {
    let fixture = scene(&[("quad", quad(0.0))]);
    for direction in [json!([0, 0, 0]), json!([1e40, 0, 0]), json!({"yaw": 1e40, "pitch": 0})] {
        let error = refusal(
            &fixture,
            json!({"lighting": key_light("camera", &direction)}),
            &Frames::new(),
        );
        assert!(
            error.contains("lighting.lights[0].direction must be finite and nonzero"),
            "{error}"
        );
    }
}

#[test]
fn a_shadow_layer_halfway_between_opposite_directions_keeps_its_frame() {
    let fixture = scene(&[("quad", quad(0.0)), ("caster", quad(0.5))]);
    let draw = |follow: f32| {
        let recipe: Recipe = serde_json::from_value(json!({
            "shading": "hybrid",
            "lighting": key_light("camera", &json!([0, 0, 1])),
            "shadows": {"resolution": 64, "layers": [{"caster_mask": 1, "frame": "back", "follow": follow}]}
        }))
        .expect("recipe");
        let options: Options = serde_json::from_str(OPTIONS).expect("options");
        let back = Frames::from([("back".into(), axes(glam::Quat::from_rotation_y(std::f32::consts::PI)))]);
        fixture.draw(&front(), &recipe, &options, &back).expect("render")
    };
    let halfway = draw(0.5);
    assert!(halfway.linear.iter().flatten().all(|channel| channel.is_finite()));
    assert!(same_row(&halfway.linear, &draw(0.0).linear));
}

#[test]
fn a_shadow_layer_that_is_not_drawn_reports_no_frame() {
    let fixture = scene(&[("quad", quad(0.0))]);
    let options: Options = serde_json::from_str(OPTIONS).expect("options");
    let defaults = |shading: &str, resolution: u16, lights: bool| {
        let mut lighting = key_light("camera", &json!([0, 0, 1]));
        if !lights {
            lighting["lights"] = json!([]);
        }
        let recipe: Recipe = serde_json::from_value(json!({
            "shading": shading,
            "lighting": lighting,
            "shadows": {"resolution": resolution, "layers": [{"frame": "gone"}]}
        }))
        .expect("recipe");
        render(&fixture, &recipe, &options).expect("render").defaults
    };
    assert_eq!(
        defaults("hybrid", 64, true),
        ["shadows.layers[0].frame: \"camera\", as frames has no \"gone\""]
    );
    for (shading, resolution, lights) in [("hybrid", 0, true), ("flat", 64, true), ("hybrid", 64, false)] {
        assert_eq!(defaults(shading, resolution, lights), Vec::<String>::new());
    }
}

#[test]
fn shadow_transition_values_are_checked() {
    let number = "must be a finite number";
    let order = "needs 0 <= horizontal_start < horizontal_end <= 1";
    let sdf = json!({"image": "image/sdf"});
    for (value, why) in [
        (json!(0.1), "must be an object"),
        (json!({"width": "0.1"}), number),
        (json!({"width": true}), number),
        (json!({"width": null}), number),
        (json!({"width": {"factor": 0.1}}), number),
        (json!({"width": 1e40}), number),
        (json!({"horizontal_end": 1e40}), number),
        (json!({"width": 0.0}), ".width must be positive"),
        (json!({"width": 1e-60}), ".width must be positive"),
        (json!({"grazing_width": -0.1}), ".grazing_width must be positive"),
        (json!({"horizontal_start": -0.1}), order),
        (json!({"horizontal_end": 1.1}), order),
        (json!({"horizontal_start": 0.6, "horizontal_end": 0.4}), order),
        (json!({"horizontal_start": 0.5, "horizontal_end": 0.5}), order),
        // The end left out keeps its default, 0.85.
        (json!({"horizontal_start": 0.9}), order),
        (json!({"horizontal_start": 1.0, "horizontal_end": sdf}), order),
    ] {
        let fixture = threshold_pair(&json!({"shadow_transition": value}), &json!({}));
        let error = refusal(&fixture, json!({}), &Frames::new());
        assert!(
            error.contains("material/left: kata_toon.shadow_transition") && error.contains(why),
            "{value}: {error}"
        );
    }
}

#[test]
fn a_textured_shadow_transition_reads_its_own_uv_set_and_keeps_the_fade_in_order() {
    let transition =
        |start: Value, end: Value| json!({"shadow_transition": {"horizontal_start": start, "horizontal_end": end}});
    let textured =
        |texcoord: u32| json!({"image": "image/split", "texcoord": texcoord, "sampler": {"magFilter": "nearest"}});
    let draw = |left: &Value, right: &Value, direction| {
        let mut fixture = threshold_pair(left, right);
        fixture.images.insert(
            "image/split".into(),
            TextureData::Rgba8 {
                size: [2, 1],
                pixels: vec![0, 0, 0, 255, 255, 255, 255, 255],
                color_space: ColorSpace::Linear,
            },
        );
        for part in fixture.parts.values_mut() {
            part.attributes
                .insert("uv1".into(), kata_model::Attribute::floats(2, [0.25, 0.5].repeat(4)));
        }
        threshold_rows(&fixture, "camera", direction, &Frames::new()).1
    };

    // UV1 pins the start to the black texel, so it must match the scalar 0, whatever the threshold map's UV0 does.
    let raised = [0.5, 0.866_025_4, 0.0];
    let [own, scalar] = draw(
        &transition(textured(1), json!(0.85)),
        &transition(json!(0.0), json!(0.85)),
        raised,
    );
    assert!(same_row(&own, &scalar), "{own:?} {scalar:?}");
    let [first, _] = draw(&transition(textured(0), json!(0.85)), &json!({}), raised);
    assert!(!same_row(&first, &scalar));

    // Over the right half the start, 1, is above the end, 0. There the fade is a step the light does not reach.
    let [crossed, step] = draw(
        &transition(textured(0), textured(1)),
        &transition(json!(0.0), json!(0.01)),
        raised,
    );
    assert!(same_row(&crossed[..28], &step[..28]), "{crossed:?}");
    assert!(crossed[56][1] > 0.9, "{:?}", crossed[56]);
}

#[test]
fn shadow_transition_sets_the_edge_width_and_the_elevation_fade() {
    let green = |row: &[[f32; 4]]| -> f32 { row.iter().map(|pixel| pixel[1]).sum() };
    let fixture = threshold_pair(&json!({}), &json!({"shadow_transition": {"width": 0.15}}));
    let (_, [narrow, wide]) = threshold_rows(&fixture, "camera", [1.0, 0.0, 0.0], &Frames::new());
    assert!(green(&wide) > 2.0 * green(&narrow));

    // At 60 degrees up the unit light direction is 0.5 long on the horizontal plane.
    let fixture = threshold_pair(&json!({}), &json!({"shadow_transition": {"horizontal_end": 0.3}}));
    let (_, [faded, full]) = threshold_rows(&fixture, "camera", [0.5, 0.866_025_4, 0.0], &Frames::new());
    assert!(full[8][2] > 0.9 && faded[8][2] < 0.7, "{:?} {:?}", full[8], faded[8]);
}

#[test]
fn hybrid_directional_threshold_closeup_step_ramp_is_not_overblurred() {
    let (quad, images) = directional_threshold_fixture();
    let slots = ["material/face".to_owned()];
    let assignments = [0usize; 2];
    let step_materials = std::collections::BTreeMap::from([(
        "material/face".to_owned(),
        json!({
            "open_pbr": {"base_color": [1.0, 0.0, 0.0], "specular_weight": 0.0},
            "kata_toon": {
                "shade_color": [0.0, 0.0, 1.0],
                "gi_equalization": 0.0,
                "ramp": {
                    "stops": [
                        {"at": -0.1, "color": "shade"},
                        {"at": 0.0, "color": [0.0, 1.0, 0.0]},
                        {"at": 0.1, "color": "base"}
                    ],
                    "interpolation": "step"
                },
                "shadow_threshold": {"image": "image/sdf"},
                "shadow_threshold_mask": 1.0
            }
        }),
    )]);
    let input = kata_view::SceneInput {
        parts: vec![kata_view::PartInput {
            name: "face",
            mesh: &quad,
            positions: &quad.positions,
            normals: None,
            slots: &slots,
            assignments: &assignments,
            edges: &[],
            triangle_colors: &[],
            edge_colors: &[],
        }],
        materials: &step_materials,
        images: &images,
    };
    let mut opts: Options = serde_json::from_str(OPTIONS).expect("options");
    opts.size = [64, 64];
    let close_cam = json!({"position": [0, 0, 3], "look_at": [0, 0, 0], "height": 0.25});
    let step_recipe: Recipe = serde_json::from_value(json!({
        "shading": "hybrid",
        "msaa": false,
        "lighting": {
            "lights": [{"frame": "camera", "direction": [1.0, 0.0, 0.0], "color": [1.0, 1.0, 1.0], "intensity": 1.0}],
            "ambient": {"color": [0.0, 0.0, 0.0], "intensity": 0.0},
            "time": 0,
            "seed": 0
        }
    }))
    .expect("step recipe");
    let close = kata_view::render_values(&input, &close_cam, &step_recipe, &opts, &Frames::new()).expect("close");
    let pure_green_mid = (33..38).filter(|&x| close.linear[32 * 64 + x][1] > 0.9).count();
    assert!(
        pure_green_mid >= 3,
        "close-up multi-stop step ramp must not be over-blurred by adaptive_width; pure green count={pure_green_mid}"
    );
}

#[test]
fn a_corner_color_is_drawn_beside_point_and_face_columns_of_its_name() {
    let column = |level, rows: usize, rgba: [f32; 4]| kata_model::Attribute {
        level,
        ..kata_model::Attribute::floats(4, rgba.repeat(rows))
    };
    let corner = (kata_model::Level::Corner, 4, [0.1, 0.8, 0.2, 1.0]);
    let point = (kata_model::Level::Point, 4, [1.0, 0.0, 0.0, 1.0]);
    let face = (kata_model::Level::Face, 2, [0.0, 0.0, 1.0, 1.0]);
    let drawn = |columns: &[(kata_model::Level, usize, [f32; 4])]| {
        let mut mesh = rect(-1.0, 1.0, 0.0);
        for &(level, rows, rgba) in columns {
            kata_model::insert_column(&mut mesh.attributes, "color", column(level, rows, rgba));
        }
        draw(&[("quad", mesh)], r#"{"shading": "hybrid", "msaa": false}"#, OPTIONS).linear
    };
    let expected = drawn(&[corner]);
    assert_ne!(expected, drawn(&[point]));
    assert_eq!(expected, drawn(&[corner, face]));
    assert_eq!(expected, drawn(&[face, corner, point]));
    assert_eq!(drawn(&[]), drawn(&[face]));
}

#[test]
fn geometry_opacity_texture_drives_mask_blend_and_shadow_cutouts() {
    let mut mesh = quad(0.0);
    mesh.uvs = Some(vec![[0.0, 1.0], [1.0, 1.0], [0.0, 0.0], [1.0, 0.0]].into());
    mesh.material = Some("material/cutout".into());
    let mut fixture = scene(&[("quad", mesh)]);
    // Opaque blue base texture (alpha = 255 everywhere); separate green-channel opacity map cuts out right half.
    fixture.images.insert(
        "image/base".into(),
        TextureData::Rgba8 {
            size: [2, 1],
            pixels: vec![0, 0, 255, 255, 0, 0, 255, 255],
            color_space: ColorSpace::Srgb,
        },
    );
    fixture.images.insert(
        "image/opacity".into(),
        TextureData::Rgba8 {
            size: [2, 1],
            pixels: vec![0, 255, 0, 255, 0, 0, 0, 255],
            color_space: ColorSpace::Linear,
        },
    );
    fixture.materials.insert(
        "material/cutout".into(),
        json!({
            "open_pbr": {
                "base_color": {"image": "image/base"},
                "geometry_opacity": {
                    "image": "image/opacity",
                    "component": "g",
                    "sampler": {"magFilter": "nearest", "minFilter": "nearest"}
                }
            },
            "draw": {"alpha_mode": "mask", "alpha_cutoff": 0.5}
        }),
    );

    let recipe: Recipe = serde_json::from_value(json!({"shading": "flat", "msaa": false})).expect("recipe");
    let options: Options = serde_json::from_str(OPTIONS).expect("options");
    let masked = render(&fixture, &recipe, &options).expect("masked render");
    assert!(masked.id[3 * 8 + 1][0] >= 0, "opaque left half must be picked");
    assert_eq!(masked.id[3 * 8 + 6], [-1, -1], "masked-out right half must discard");
    assert!(masked.color[3 * 8 + 1][2] > 200, "left half must show blue albedo");
    assert_eq!(
        masked.color[3 * 8 + 6][..3],
        masked.color[0][..3],
        "right half color must match background"
    );

    // Blend mode with 0.5 linear opacity texture composites 50/50 over an opaque red quad behind.
    let mut back = quad(-0.2);
    back.material = Some("material/back".into());
    fixture.parts.insert("back".into(), back);
    fixture.materials.insert(
        "material/back".into(),
        json!({"open_pbr": {"base_color": [1.0, 0.0, 0.0]}, "draw": {"alpha_mode": "opaque"}}),
    );
    fixture.images.insert(
        "image/half".into(),
        TextureData::Rgba8 {
            size: [1, 1],
            pixels: vec![128, 128, 128, 255],
            color_space: ColorSpace::Linear,
        },
    );
    fixture.materials.insert(
        "material/cutout".into(),
        json!({
            "open_pbr": {
                "base_color": {"image": "image/base"},
                "geometry_opacity": {"image": "image/half", "component": "r"}
            },
            "draw": {"alpha_mode": "blend"}
        }),
    );
    let blended = render(&fixture, &recipe, &options).expect("blended render");
    let px = blended.linear[3 * 8 + 3];
    assert!(
        (px[0] - 0.5).abs() < 0.02 && (px[2] - 0.5).abs() < 0.02,
        "expected ~50/50 red+blue blend from opacity texture, got {px:?}"
    );
}

#[test]
fn clay_and_polygroup_honor_alpha_cutouts_identically_to_pick_and_mask() {
    let mut mesh = quad(0.0);
    mesh.uvs = Some(vec![[0.0, 1.0], [1.0, 1.0], [0.0, 0.0], [1.0, 0.0]].into());
    mesh.material = Some("material/mask".into());
    let mut fixture = scene(&[("quad", mesh)]);
    fixture.images.insert(
        "image/opacity".into(),
        TextureData::Rgba8 {
            size: [2, 1],
            pixels: vec![255, 255, 255, 255, 0, 0, 0, 255],
            color_space: ColorSpace::Linear,
        },
    );
    fixture.materials.insert(
        "material/mask".into(),
        json!({
            "open_pbr": {
                "base_color": [1.0, 0.0, 0.0],
                "geometry_opacity": {
                    "image": "image/opacity",
                    "sampler": {"magFilter": "nearest", "minFilter": "nearest"}
                }
            },
            "draw": {"alpha_mode": "mask", "alpha_cutoff": 0.5}
        }),
    );
    let options: Options = serde_json::from_str(OPTIONS).expect("options");
    for shader in ["clay", "polygroup"] {
        let recipe: Recipe = serde_json::from_value(json!({"shading": shader, "msaa": false})).expect("recipe");
        let out = render(&fixture, &recipe, &options).expect("render");
        let bg = out.color[0];
        for (idx, (id, color)) in out.id.iter().zip(&out.color).enumerate() {
            if id[0] < 0 {
                assert_eq!(
                    *color, bg,
                    "{shader} pixel {idx} is masked out in id/pick but drew {color:?} instead of bg {bg:?}"
                );
            } else {
                assert_ne!(
                    *color, bg,
                    "{shader} pixel {idx} is visible in id/pick but drew background"
                );
            }
        }
        assert!(out.id[3 * 8 + 1][0] >= 0 && out.id[3 * 8 + 6][0] < 0);
    }
}

#[test]
fn mipmapping_reduces_high_frequency_aliasing_and_honors_min_filter() {
    let mut mesh = Mesh {
        positions: vec![[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [-1.0, 1.0, 0.0], [1.0, 1.0, 0.0]].into(),
        indices: vec![[0, 1, 2], [2, 1, 3]].into(),
        uvs: Some(vec![[0.0, 1.0], [1.0, 1.0], [0.0, 0.0], [1.0, 0.0]].into()),
        material: Some("material/checker".into()),
        ..Mesh::default()
    };
    mesh.normals = Some(vec![[0.0, 0.0, 1.0]; 4].into());

    // 64x64 1-texel black/white checkerboard (true linear average = 0.5).
    let dim = 64usize;
    let mut pixels = Vec::with_capacity(dim * dim * 4);
    for y in 0..dim {
        for x in 0..dim {
            let v = if (x + y) % 2 == 0 { 255u8 } else { 0u8 };
            pixels.extend_from_slice(&[v, v, v, 255]);
        }
    }
    let mut fixture = scene(&[("quad", mesh)]);
    fixture.images.insert(
        "image/checker".into(),
        TextureData::Rgba8 {
            size: [64, 64],
            pixels,
            color_space: ColorSpace::Srgb,
        },
    );

    let recipe: Recipe = serde_json::from_value(json!({"shading": "flat", "msaa": false})).expect("recipe");
    let options: Options = serde_json::from_str(OPTIONS).expect("options");
    let cam = json!({"position": [0, 0, 3], "look_at": [0, 0, 0], "height": 2});

    // Default trilinear mipmapping at 8x8 (8:1 minification) converges cleanly to linear 0.5.
    fixture.materials.insert(
        "material/checker".into(),
        json!({"open_pbr": {"base_color": {"image": "image/checker"}}}),
    );
    let mipped = fixture.draw(&cam, &recipe, &options, &Frames::new()).expect("mipped");
    let mipped_luma: Vec<f32> = mipped.linear.iter().map(|p| p[0]).collect();
    let mipped_mean = mipped_luma.iter().sum::<f32>() / f32::from(u16::try_from(mipped_luma.len()).expect("len"));
    let mipped_max_dev = mipped_luma.iter().map(|v| (v - 0.5).abs()).fold(0.0f32, f32::max);
    assert!(
        (mipped_mean - 0.5).abs() < 0.05 && mipped_max_dev < 0.06,
        "mipmapped 8:1 checkerboard must converge near linear 0.5; mean={mipped_mean:.4}, max_dev={mipped_max_dev:.4}"
    );

    // Explicit minFilter: nearest disables mipmapping and produces severe 0/1 aliasing spikes.
    fixture.materials.insert(
        "material/checker".into(),
        json!({
            "open_pbr": {
                "base_color": {
                    "image": "image/checker",
                    "sampler": {"minFilter": "nearest", "magFilter": "nearest"}
                }
            }
        }),
    );
    let aliased = fixture.draw(&cam, &recipe, &options, &Frames::new()).expect("aliased");
    let extreme_count = aliased.linear.iter().filter(|p| p[0] < 0.05 || p[0] > 0.95).count();
    assert_eq!(
        extreme_count,
        aliased.linear.len(),
        "nearest non-mipmapped sampler must sample raw 0/1 texels without mip filtering"
    );
}

#[test]
fn directional_threshold_resolves_endpoint_extremes_strictly() {
    let (mut ep_mesh, _) = directional_threshold_fixture();
    let mut endpoint_px = Vec::with_capacity(64 * 4 * 4);
    for _y in 0..4 {
        for x in 0..64 {
            let v = if x < 32 { 0u8 } else { 255u8 };
            endpoint_px.extend_from_slice(&[v, v, v, 255]);
        }
    }
    ep_mesh.material = Some("material/ep".into());
    let mut ep_fixture = Fixture {
        images: std::collections::BTreeMap::from([(
            "image/ep".into(),
            TextureData::Rgba8 {
                size: [64, 4],
                pixels: endpoint_px,
                color_space: ColorSpace::Linear,
            },
        )]),
        materials: std::collections::BTreeMap::from([(
            "material/ep".into(),
            json!({
                "open_pbr": {"base_color": [1.0, 0.0, 0.0], "specular_weight": 0.0},
                "kata_toon": {
                    "shade_color": [0.0, 0.0, 1.0],
                    "gi_equalization": 0.0,
                    "shadow_threshold": {
                        "image": "image/ep",
                        "sampler": {"magFilter": "nearest", "minFilter": "nearest"}
                    }
                }
            }),
        )]),
        ..Fixture::default()
    };
    ep_fixture.parts.insert("quad".into(), ep_mesh);

    let cam = json!({"position": [0, 0, 3], "look_at": [0, 0, 0], "height": 2});
    let mut options: Options = serde_json::from_str(OPTIONS).expect("options");
    options.size = [32, 32];

    for shading in ["hybrid", "cel"] {
        let render_dir = |dir: [f32; 3]| {
            let recipe: Recipe = serde_json::from_value(json!({
                "shading": shading,
                "msaa": false,
                "lighting": {
                    "lights": [{"frame": "camera", "direction": dir, "color": [1, 1, 1], "intensity": 1.0}],
                    "ambient": {"color": [0, 0, 0], "intensity": 0.0},
                    "time": 0,
                    "seed": 0
                }
            }))
            .expect("recipe");
            ep_fixture
                .draw(&cam, &recipe, &options, &Frames::new())
                .expect("render")
        };
        let front_out = render_dir([0.0, 0.0, 1.0]);
        let left_front = front_out.linear[16 * 32 + 6];
        assert!(
            left_front[2] > 0.95 && left_front[0] < 0.05,
            "{shading} front light threshold=0 must be strictly shadowed, got {left_front:?}"
        );
        let back_out = render_dir([0.0, 0.0, -1.0]);
        let right_back = back_out.linear[16 * 32 + 26];
        assert!(
            right_back[0] > 0.95 && right_back[2] < 0.05,
            "{shading} back light threshold=1 must be strictly lit, got {right_back:?}"
        );
    }
}

#[test]
fn directional_threshold_applies_scalar_shading_shift_in_cel_mode() {
    let (lin_mesh, images) = directional_threshold_fixture();
    let cam = json!({"position": [0, 0, 3], "look_at": [0, 0, 0], "height": 2});
    let mut options: Options = serde_json::from_str(OPTIONS).expect("options");
    options.size = [32, 32];
    let lit_count = |shift: f32| {
        let mut mesh = lin_mesh.clone();
        mesh.material = Some("material/shift".into());
        let mut fixture = Fixture {
            images: images.clone(),
            materials: std::collections::BTreeMap::from([(
                "material/shift".into(),
                json!({
                    "open_pbr": {"base_color": [1.0, 0.0, 0.0], "specular_weight": 0.0},
                    "kata_toon": {
                        "shade_color": [0.0, 0.0, 1.0],
                        "gi_equalization": 0.0,
                        "shading_shift": shift,
                        "shadow_threshold": {"image": "image/sdf"}
                    }
                }),
            )]),
            ..Fixture::default()
        };
        fixture.parts.insert("quad".into(), mesh);
        let recipe: Recipe = serde_json::from_value(json!({
            "shading": "cel",
            "msaa": false,
            "lighting": {
                "lights": [{"frame": "camera", "direction": [1.0, 0.0, 0.0], "color": [1, 1, 1], "intensity": 1.0}],
                "ambient": {"color": [0, 0, 0], "intensity": 0.0},
                "time": 0,
                "seed": 0
            }
        }))
        .expect("recipe");
        let out = fixture.draw(&cam, &recipe, &options, &Frames::new()).expect("render");
        (0..32).filter(|&x| out.linear[16 * 32 + x][0] > 0.5).count()
    };
    let (neg, zero, pos) = (lit_count(-0.25), lit_count(0.0), lit_count(0.25));
    assert!(
        neg < zero && zero < pos,
        "scalar shading_shift must move cel directional_threshold boundary: neg={neg}, zero={zero}, pos={pos}"
    );
}

fn closed_box(half_xy: f32, z0: f32, z1: f32) -> Mesh {
    Mesh {
        positions: vec![
            [-half_xy, -half_xy, z0],
            [half_xy, -half_xy, z0],
            [half_xy, half_xy, z0],
            [-half_xy, half_xy, z0],
            [-half_xy, -half_xy, z1],
            [half_xy, -half_xy, z1],
            [half_xy, half_xy, z1],
            [-half_xy, half_xy, z1],
        ]
        .into(),
        indices: vec![
            [4, 5, 6],
            [4, 6, 7],
            [1, 0, 3],
            [1, 3, 2],
            [0, 4, 7],
            [0, 7, 3],
            [5, 1, 2],
            [5, 2, 6],
            [3, 7, 6],
            [3, 6, 2],
            [0, 1, 5],
            [0, 5, 4],
        ]
        .into(),
        ..Mesh::default()
    }
}

#[test]
fn blend_surface_hull_outline_alpha_blends_without_opaque_halo_or_depth_write() {
    let backdrop = Mesh {
        positions: vec![[-1.5, -1.5, 0.0], [1.5, -1.5, 0.0], [-1.5, 1.5, 0.0], [1.5, 1.5, 0.0]].into(),
        indices: vec![[0, 1, 2], [2, 1, 3]].into(),
        ..Mesh::default()
    };
    let cube = closed_box(0.4, 0.1, 0.5);
    let bg_slots = ["material/bg".to_owned()];
    let cube_slots = ["material/blend_cube".to_owned()];
    let cube_assign = [0usize; 12];
    let materials = std::collections::BTreeMap::from([
        (
            "material/bg".into(),
            json!({
                "open_pbr": {"base_color": [0.0, 1.0, 0.0], "specular_weight": 0.0},
                "draw": {"alpha_mode": "opaque"}
            }),
        ),
        (
            "material/blend_cube".into(),
            json!({
                "open_pbr": {"base_color": [1.0, 0.0, 0.0], "geometry_opacity": 0.4, "specular_weight": 0.0},
                "kata_toon": {
                    "outline": {
                        "mode": "hull",
                        "width": 0.12,
                        "unit": "screen_ratio",
                        "color": [0.0, 0.0, 0.0],
                        "lighting_mix": 0.0
                    }
                },
                "draw": {"alpha_mode": "blend"}
            }),
        ),
    ]);
    let images = std::collections::BTreeMap::new();
    let input = kata_view::SceneInput {
        parts: vec![
            kata_view::PartInput {
                name: "bg",
                mesh: &backdrop,
                positions: &backdrop.positions,
                normals: None,
                slots: &bg_slots,
                assignments: &[0, 0],
                edges: &[],
                triangle_colors: &[],
                edge_colors: &[],
            },
            kata_view::PartInput {
                name: "cube",
                mesh: &cube,
                positions: &cube.positions,
                normals: None,
                slots: &cube_slots,
                assignments: &cube_assign,
                edges: &[],
                triangle_colors: &[],
                edge_colors: &[],
            },
        ],
        materials: &materials,
        images: &images,
    };

    let cam = json!({"position": [0, 0, 3], "look_at": [0, 0, 0], "height": 2});
    let mut options: Options = serde_json::from_str(OPTIONS).expect("options");
    options.size = [64, 64];
    let recipe: Recipe = serde_json::from_value(json!({
        "shading": "hybrid",
        "msaa": false,
        "lighting": {
            "lights": [{"frame": "camera", "direction": [0.0, 0.0, 1.0], "color": [1, 1, 1], "intensity": 1.0}],
            "ambient": {"color": [0, 0, 0], "intensity": 0.0},
            "time": 0,
            "seed": 0
        }
    }))
    .expect("recipe");
    let out = kata_view::render_values(&input, &cam, &recipe, &options, &Frames::new()).expect("render");
    let bg_green = out.linear[2 * 64 + 2][1];
    assert!(bg_green > 0.8, "backdrop must be bright green, got {bg_green}");

    let rim_greens: Vec<f32> = (8..20)
        .map(|x| out.linear[32 * 64 + x])
        .filter(|px| px[0] < 0.05 && px[1] < bg_green - 0.1)
        .map(|px| px[1])
        .collect();
    assert!(
        !rim_greens.is_empty(),
        "expected visible outline rim pixels outside the cube"
    );
    for g in &rim_greens {
        let ratio = g / bg_green;
        assert!(
            ratio > 0.4 && ratio < 0.75,
            "blend hull outline must alpha-blend (~0.6 * bg) instead of drawing an opaque black halo; ratio={ratio:.3}"
        );
    }
}

fn assert_zero_silhouette_diff(out: &Output, label: &str) {
    let bg = out.color[0];
    let fg_count = out.id.iter().filter(|id| id[0] >= 0).count();
    let diff_count = out
        .id
        .iter()
        .zip(&out.color)
        .filter(|(id, color)| (id[0] >= 0) != (**color != bg))
        .count();
    assert!(
        fg_count > 0 && fg_count < out.id.len(),
        "{label}: expected partial cutout foreground, got {fg_count}/{}",
        out.id.len()
    );
    assert_eq!(diff_count, 0, "{label}: color silhouette must match mask/id");
}

#[test]
fn uv1_geometry_opacity_matches_mask_under_uv_animation_and_parallax() {
    let mut mesh = quad(0.0);
    mesh.uvs = Some(vec![[0.0, 1.0], [1.0, 1.0], [0.0, 0.0], [1.0, 0.0]].into());
    // Swapped U/V on uv1 makes uv1.x run vertically while uv0.x runs horizontally.
    mesh.attributes.insert(
        "uv1".into(),
        kata_model::Attribute::floats(2, vec![1.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0, 1.0]),
    );
    mesh.material = Some("material/cutout".into());
    let mut fixture = scene(&[("quad", mesh)]);
    fixture.images.insert(
        "image/base".into(),
        TextureData::Rgba8 {
            size: [2, 1],
            pixels: vec![0, 0, 255, 255, 0, 255, 0, 255],
            color_space: ColorSpace::Srgb,
        },
    );
    fixture.images.insert(
        "image/opacity".into(),
        TextureData::Rgba8 {
            size: [2, 1],
            pixels: vec![255, 255, 255, 255, 0, 0, 0, 255],
            color_space: ColorSpace::Linear,
        },
    );
    let make_mat = |toon: Value| {
        json!({
            "open_pbr": {
                "base_color": {"image": "image/base", "sampler": {"magFilter": "nearest", "minFilter": "nearest"}},
                "geometry_opacity": {
                    "image": "image/opacity",
                    "texcoord": 1,
                    "sampler": {"magFilter": "nearest", "minFilter": "nearest"}
                }
            },
            "kata_toon": toon,
            "draw": {"alpha_mode": "mask", "alpha_cutoff": 0.5}
        })
    };
    let make_recipe = |time: f32| -> Recipe {
        serde_json::from_value(json!({
            "shading": "hybrid",
            "msaa": false,
            "lighting": {
                "lights": [{"frame": "camera", "direction": [0, 0, 1], "color": [1, 1, 1], "intensity": 1.0}],
                "ambient": {"color": [1, 1, 1], "intensity": 0.5},
                "time": time,
                "seed": 0
            }
        }))
        .expect("recipe")
    };
    let mut options: Options = serde_json::from_str(OPTIONS).expect("options");
    options.size = [32, 32];

    // Case 1: uv_animation scrolling uv0 with time != 0 while geometry_opacity uses texcoord 1.
    fixture.materials.insert(
        "material/cutout".into(),
        make_mat(json!({"uv_animation": {"scroll_x": 0.25}})),
    );
    let out_t0 = render(&fixture, &make_recipe(0.0), &options).expect("render t0");
    let out_t1 = render(&fixture, &make_recipe(1.0), &options).expect("render t1");
    assert_zero_silhouette_diff(&out_t0, "uv_animation t=0");
    assert_zero_silhouette_diff(&out_t1, "uv_animation t=1");
    assert_ne!(out_t0.color, out_t1.color, "uv_animation must displace base_color RGB");

    // Case 2: parallax displacing base_uv from an angled viewpoint while geometry_opacity uses texcoord 1.
    fixture
        .materials
        .insert("material/cutout".into(), make_mat(json!({"parallax": {"depth": 0.25}})));
    let angled = json!({"position": [2.2, 0.9, 2.5], "look_at": [1.0, 0.5, 0.0], "height": 2.2});
    let out_parallax = fixture
        .draw(&angled, &make_recipe(0.0), &options, &Frames::new())
        .expect("render parallax");
    assert_zero_silhouette_diff(&out_parallax, "parallax depth=0.25");
}

#[test]
fn multi_row_ramp_id_tint_multiply_and_mid_color_drive_distinct_regions() {
    let mut mesh = Mesh {
        positions: vec![[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [-1.0, 1.0, 0.0], [1.0, 1.0, 0.0]].into(),
        indices: vec![[0, 1, 2], [2, 1, 3]].into(),
        uvs: Some(vec![[0.0, 1.0], [1.0, 1.0], [0.0, 0.0], [1.0, 0.0]].into()),
        normals: Some(vec![[0.0, 0.0, 1.0]; 4].into()),
        material: Some("material/multi".into()),
        ..Mesh::default()
    };
    mesh.attributes.insert(
        "shading_normal".into(),
        kata_model::Attribute::floats(3, vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0]),
    );

    let mut fixture = scene(&[("quad", mesh)]);
    // Left half = row 0, right half = row 1 (raw byte IDs 0 and 1).
    fixture.images.insert(
        "image/ramp_id".into(),
        TextureData::Rgba8 {
            size: [2, 1],
            pixels: vec![0, 0, 0, 255, 1, 0, 0, 255],
            color_space: ColorSpace::Linear,
        },
    );
    fixture.materials.insert(
        "material/multi".into(),
        json!({
            "open_pbr": {"base_color": [1.0, 0.5, 0.25], "specular_weight": 0.0},
            "kata_toon": {
                "gi_equalization": 0.0,
                "mid_color": [0.2, 0.9, 0.3],
                "ramp_id": {"image": "image/ramp_id"},
                "ramp": {
                    "stops": [
                        {"at": -0.5, "color": {"multiply": [0.5, 0.0, 1.0]}},
                        {"at": 0.0, "color": "mid"},
                        {"at": 0.5, "color": "base"}
                    ],
                    "interpolation": "linear",
                    "rows": {
                        "1": {
                            "stops": [
                                {"at": -0.5, "color": [0.0, 0.2, 0.9]},
                                {"at": 0.5, "color": [0.9, 0.1, 0.8]}
                            ],
                            "interpolation": "linear"
                        }
                    }
                }
            }
        }),
    );

    let cam = json!({"position": [0, 0, 3], "look_at": [0, 0, 0], "height": 2});
    let mut options: Options = serde_json::from_str(OPTIONS).expect("options");
    options.size = [32, 32];

    let render_dir = |dir: [f32; 3]| {
        let recipe: Recipe = serde_json::from_value(json!({
            "shading": "hybrid",
            "msaa": false,
            "lighting": {
                "lights": [{"frame": "camera", "direction": dir, "color": [1, 1, 1], "intensity": 1.0}],
                "ambient": {"color": [0, 0, 0], "intensity": 0.0},
                "time": 0,
                "seed": 0
            }
        }))
        .expect("recipe");
        fixture.draw(&cam, &recipe, &options, &Frames::new()).expect("render")
    };

    // Back light (N.L = -1.0 <= -0.5): left row 0 uses multiply stop (base * [0.5, 0, 1] = [0.5, 0, 0.25]);
    // right row 1 uses constant [0.0, 0.2, 0.9].
    let shadow = render_dir([0.0, 0.0, -1.0]);
    assert!(shadow.losses.is_empty(), "unexpected losses: {:?}", shadow.losses);
    let left_s = shadow.linear[16 * 32 + 6];
    let right_s = shadow.linear[16 * 32 + 26];
    assert!(
        (left_s[0] - 0.5).abs() < 0.03 && left_s[1] < 0.03 && (left_s[2] - 0.25).abs() < 0.03,
        "row 0 multiply stop expected ~[0.5, 0.0, 0.25], got {left_s:?}"
    );
    assert!(
        left_s[2] < right_s[2]
            && right_s[0] < 0.03
            && (right_s[1] - 0.2).abs() < 0.03
            && (right_s[2] - 0.9).abs() < 0.03,
        "row 1 shadow stop expected ~[0.0, 0.2, 0.9], got {right_s:?}"
    );

    // Grazing light (N.L = 0.0): left row 0 hits configured mid_color [0.2, 0.9, 0.3], not base * 0.72.
    let mid = render_dir([1.0, 0.0, 0.0]);
    let left_m = mid.linear[16 * 32 + 6];
    assert!(
        (left_m[0] - 0.2).abs() < 0.03 && (left_m[1] - 0.9).abs() < 0.03 && (left_m[2] - 0.3).abs() < 0.03,
        "row 0 mid stop expected configured mid_color ~[0.2, 0.9, 0.3], got {left_m:?}"
    );
}

#[test]
fn ramp_texture_2d_lut_selects_rows_by_ramp_id_without_row_bleeding() {
    let mesh = Mesh {
        positions: vec![[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [-1.0, 1.0, 0.0], [1.0, 1.0, 0.0]].into(),
        indices: vec![[0, 1, 2], [2, 1, 3]].into(),
        uvs: Some(vec![[0.0, 1.0], [1.0, 1.0], [0.0, 0.0], [1.0, 0.0]].into()),
        normals: Some(vec![[0.0, 0.0, 1.0]; 4].into()),
        material: Some("material/lut".into()),
        ..Mesh::default()
    };
    let mut fixture = scene(&[("quad", mesh)]);
    fixture.images.insert(
        "image/ramp_id".into(),
        TextureData::Rgba8 {
            size: [2, 1],
            pixels: vec![0, 0, 0, 255, 1, 0, 0, 255],
            color_space: ColorSpace::Linear,
        },
    );
    // 2x2 2D ramp LUT: row 0 = blue -> green, row 1 = red -> yellow.
    fixture.images.insert(
        "image/lut".into(),
        TextureData::Rgba8 {
            size: [2, 2],
            pixels: vec![
                0, 0, 255, 255, 0, 255, 0, 255, // row 0
                255, 0, 0, 255, 255, 255, 0, 255, // row 1
            ],
            color_space: ColorSpace::Srgb,
        },
    );
    fixture.materials.insert(
        "material/lut".into(),
        json!({
            "open_pbr": {"base_color": [1.0, 1.0, 1.0], "specular_weight": 0.0},
            "kata_toon": {
                "gi_equalization": 0.0,
                "ramp_id": {"image": "image/ramp_id"},
                "ramp_row_count": 2,
                "ramp_texture": {"image": "image/lut", "sampler": {"magFilter": "nearest", "minFilter": "nearest"}}
            }
        }),
    );

    let cam = json!({"position": [0, 0, 3], "look_at": [0, 0, 0], "height": 2});
    let mut options: Options = serde_json::from_str(OPTIONS).expect("options");
    options.size = [32, 32];

    let render_dir = |dir: [f32; 3]| {
        let recipe: Recipe = serde_json::from_value(json!({
            "shading": "hybrid",
            "msaa": false,
            "lighting": {
                "lights": [{"frame": "camera", "direction": dir, "color": [1, 1, 1], "intensity": 1.0}],
                "ambient": {"color": [0, 0, 0], "intensity": 0.0},
                "time": 0,
                "seed": 0
            }
        }))
        .expect("recipe");
        fixture.draw(&cam, &recipe, &options, &Frames::new()).expect("render")
    };

    let dark = render_dir([0.0, 0.0, -1.0]);
    let seam_left = dark.linear[16 * 32 + 15];
    let seam_right = dark.linear[16 * 32 + 16];
    assert!(
        seam_left[2] > 0.95 && seam_left[0] < 0.05,
        "row 0 shadow at seam expected pure blue without bleeding, got {seam_left:?}"
    );
    assert!(
        seam_right[0] > 0.95 && seam_right[2] < 0.05,
        "row 1 shadow at seam expected pure red without bleeding, got {seam_right:?}"
    );

    let lit = render_dir([0.0, 0.0, 1.0]);
    let lit_left = lit.linear[16 * 32 + 6];
    let lit_right = lit.linear[16 * 32 + 26];
    assert!(
        lit_left[1] > 0.95 && lit_left[0] < 0.05 && lit_left[2] < 0.05,
        "row 0 lit expected pure green, got {lit_left:?}"
    );
    assert!(
        lit_right[0] > 0.95 && lit_right[1] > 0.95 && lit_right[2] < 0.05,
        "row 1 lit expected pure yellow, got {lit_right:?}"
    );
}

fn unit_quad(material: &str) -> Mesh {
    Mesh {
        positions: vec![[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [-1.0, 1.0, 0.0], [1.0, 1.0, 0.0]].into(),
        indices: vec![[0, 1, 2], [2, 1, 3]].into(),
        uvs: Some(vec![[0.0, 1.0], [1.0, 1.0], [0.0, 0.0], [1.0, 0.0]].into()),
        normals: Some(vec![[0.0, 0.0, 1.0]; 4].into()),
        material: Some(material.into()),
        ..Mesh::default()
    }
}

fn dir_recipe(shader: &str, dir: [f32; 3]) -> Recipe {
    serde_json::from_value(json!({
        "shading": shader,
        "msaa": false,
        "lighting": {
            "lights": [{"frame": "camera", "direction": dir, "color": [1, 1, 1], "intensity": 1.0}],
            "ambient": {"color": [0, 0, 0], "intensity": 0.0},
            "time": 0,
            "seed": 0
        }
    }))
    .expect("recipe")
}

#[test]
fn baked_ao_texture_biases_shadows_and_renders_debug_ao() {
    let cam = json!({"position": [0, 0, 3], "look_at": [0, 0, 0], "height": 2});
    let mut options: Options = serde_json::from_str(OPTIONS).expect("options");
    options.size = [32, 32];
    let dir = [0.968_245_86_f32, 0.0, 0.25];

    let mut fixture = scene(&[("quad", unit_quad("material/ao"))]);
    fixture.images.insert(
        "image/ao".into(),
        TextureData::Rgba8 {
            size: [2, 1],
            pixels: vec![0, 0, 0, 255, 255, 255, 255, 255],
            color_space: ColorSpace::Linear,
        },
    );
    fixture.materials.insert(
        "material/ao".into(),
        json!({
            "open_pbr": {"base_color": [1.0, 0.0, 0.0], "specular_weight": 0.0},
            "kata_toon": {
                "shade_color": [0.0, 0.0, 1.0],
                "gi_equalization": 0.0,
                "occlusion": {"image": "image/ao", "sampler": {"magFilter": "nearest", "minFilter": "nearest"}},
                "occlusion_shadow_bias": 0.6
            }
        }),
    );
    let hybrid = fixture
        .draw(&cam, &dir_recipe("hybrid", dir), &options, &Frames::new())
        .expect("tex hybrid");
    assert!(hybrid.losses.is_empty(), "unexpected losses: {:?}", hybrid.losses);
    let left = hybrid.linear[16 * 32 + 6];
    let right = hybrid.linear[16 * 32 + 26];
    assert!(
        left[2] > 0.95 && left[0] < 0.05,
        "crevice AO=0 with bias must lock into shade_color blue, got {left:?}"
    );
    assert!(
        right[0] > 0.95 && right[2] < 0.05,
        "flat lit AO=1 must stay un-darkened base red, got {right:?}"
    );
    let dbg = fixture
        .draw(&cam, &dir_recipe("debug.ao", dir), &options, &Frames::new())
        .expect("debug.ao");
    assert!(
        dbg.linear[16 * 32 + 6][0] < 0.02 && dbg.linear[16 * 32 + 26][0] > 0.98,
        "debug.ao must display occlusion texture directly"
    );
}

#[test]
fn vertex_ao_fallback_biases_shadows_and_renders_debug_ao() {
    let cam = json!({"position": [0, 0, 3], "look_at": [0, 0, 0], "height": 2});
    let mut options: Options = serde_json::from_str(OPTIONS).expect("options");
    options.size = [32, 32];
    let dir = [0.968_245_86_f32, 0.0, 0.25];

    let mut mesh = unit_quad("material/ao");
    mesh.attributes
        .insert("ao".into(), kata_model::Attribute::floats(1, vec![0.0, 1.0, 0.0, 1.0]));
    let mut fixture = scene(&[("quad", mesh)]);
    fixture.materials.insert(
        "material/ao".into(),
        json!({
            "open_pbr": {"base_color": [1.0, 0.0, 0.0], "specular_weight": 0.0},
            "kata_toon": {
                "shade_color": [0.0, 0.0, 1.0],
                "gi_equalization": 0.0,
                "occlusion_shadow_bias": 0.6
            }
        }),
    );
    let hybrid = fixture
        .draw(&cam, &dir_recipe("hybrid", dir), &options, &Frames::new())
        .expect("vert hybrid");
    let left = hybrid.linear[16 * 32 + 2];
    let right = hybrid.linear[16 * 32 + 29];
    assert!(
        left[2] > 0.95 && left[0] < 0.05,
        "vertex point['ao']=0 fallback must push crevice into shade_color, got {left:?}"
    );
    assert!(
        right[0] > 0.95 && right[2] < 0.05,
        "vertex point['ao']=1 fallback must stay fully lit, got {right:?}"
    );
    let dbg = fixture
        .draw(&cam, &dir_recipe("debug.ao", dir), &options, &Frames::new())
        .expect("vert debug.ao");
    assert!(
        dbg.linear[16 * 32 + 1][0] < 0.1 && dbg.linear[16 * 32 + 30][0] > 0.9,
        "debug.ao must display vertex point['ao'] fallback"
    );
}

#[test]
fn screen_space_depth_rim_highlights_lit_silhouette_without_interior_bloat() {
    let mesh = Mesh {
        positions: vec![[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [-0.5, 0.5, 0.0], [0.5, 0.5, 0.0]].into(),
        indices: vec![[0, 1, 2], [2, 1, 3]].into(),
        uvs: Some(vec![[0.0, 1.0], [1.0, 1.0], [0.0, 0.0], [1.0, 0.0]].into()),
        normals: Some(vec![[0.0, 0.0, 1.0]; 4].into()),
        material: Some("material/rim".into()),
        ..Mesh::default()
    };
    let mut fixture = scene(&[("quad", mesh)]);
    fixture.materials.insert(
        "material/rim".into(),
        json!({
            "open_pbr": {"base_color": [0.2, 0.2, 0.2], "specular_weight": 0.0},
            "kata_toon": {
                "rim": {
                    "color": [0.0, 1.0, 0.0],
                    "lighting_mix": 0.0,
                    "fresnel_power": 5.0,
                    "lift": 0.0,
                    "depth_width_px": 2.0,
                    "depth_threshold": 0.01
                }
            }
        }),
    );

    let cam = json!({"position": [0, 0, 3], "look_at": [0, 0, 0], "height": 2});
    let mut options: Options = serde_json::from_str(OPTIONS).expect("options");
    options.size = [64, 64];
    let recipe: Recipe = serde_json::from_value(json!({
        "shading": "debug.rim",
        "msaa": false,
        "lighting": {
            "lights": [{"frame": "camera", "direction": [1.0, 0.0, 0.0], "color": [1, 1, 1], "intensity": 1.0}],
            "ambient": {"color": [0, 0, 0], "intensity": 0.0},
            "time": 0,
            "seed": 0
        }
    }))
    .expect("recipe");

    let out = fixture.draw(&cam, &recipe, &options, &Frames::new()).expect("render");
    let row = 32usize;
    let fg_xs: Vec<usize> = (0..64).filter(|&x| out.id[row * 64 + x][0] >= 0).collect();
    assert!(
        fg_xs.len() > 20,
        "expected centered quad occupying >20 px, got {}",
        fg_xs.len()
    );
    let left_edge = fg_xs[0];
    let right_edge = *fg_xs.last().expect("right");
    let center = fg_xs[fg_xs.len() / 2];

    assert!(
        out.linear[row * 64 + right_edge][1] > 0.9,
        "lit right silhouette pixel must have crisp depth rim, got {:?}",
        out.linear[row * 64 + right_edge]
    );
    assert!(
        out.linear[row * 64 + center][1] < 0.02,
        "flat interior must have zero depth rim bloat, got {:?}",
        out.linear[row * 64 + center]
    );
    assert!(
        out.linear[row * 64 + left_edge][1] < 0.02,
        "opposite shadowed silhouette edge must have zero directional depth rim, got {:?}",
        out.linear[row * 64 + left_edge]
    );
}

#[test]
fn matcap_mask_and_blend_modes_match_linear_math() {
    let mut fixture = scene(&[("quad", unit_quad("material/mc"))]);
    fixture.images.insert(
        "image/mc".into(),
        TextureData::Rgba8 {
            size: [1, 1],
            pixels: vec![166, 229, 124, 255],
            color_space: ColorSpace::Srgb,
        },
    );
    fixture.images.insert(
        "image/mask".into(),
        TextureData::Rgba8 {
            size: [2, 1],
            pixels: vec![0, 0, 0, 255, 255, 255, 255, 255],
            color_space: ColorSpace::Linear,
        },
    );
    let cam = json!({"position": [0, 0, 3], "look_at": [0, 0, 0], "height": 2});
    let mut options: Options = serde_json::from_str(OPTIONS).expect("options");
    options.size = [32, 32];
    let recipe = dir_recipe("hybrid", [0.0, 0.0, 1.0]);

    let mut run_blend = |mode: &str| {
        fixture.materials.insert(
            "material/mc".into(),
            json!({
                "open_pbr": {"base_color": [0.5, 0.5, 0.5], "specular_weight": 0.0},
                "kata_toon": {
                    "gi_equalization": 0.0,
                    "matcap": {"image": "image/mc"},
                    "matcap_mask": {"image": "image/mask", "sampler": {"magFilter": "nearest", "minFilter": "nearest"}},
                    "matcap_blend": mode
                }
            }),
        );
        fixture.draw(&cam, &recipe, &options, &Frames::new()).expect("render")
    };

    let out_add = run_blend("add");
    let out_mul = run_blend("multiply");
    let out_scr = run_blend("screen");
    for (label, out) in [("add", &out_add), ("multiply", &out_mul), ("screen", &out_scr)] {
        assert!(out.losses.is_empty(), "{label} unexpected losses: {:?}", out.losses);
        let masked_off = out.linear[16 * 32 + 6];
        assert!(
            (masked_off[0] - 0.5).abs() < 0.02 && (masked_off[1] - 0.5).abs() < 0.02,
            "{label} matcap_mask=0 must leave base untouched, got {masked_off:?}"
        );
    }
    let add_r = out_add.linear[16 * 32 + 26];
    let mul_r = out_mul.linear[16 * 32 + 26];
    let scr_r = out_scr.linear[16 * 32 + 26];
    assert!(
        add_r[1] > 1.2 && scr_r[1] > 0.82 && scr_r[1] < 0.96 && mul_r[1] < 0.45 && mul_r[1] > 0.30,
        "matcap blend ordering mismatch: add={add_r:?}, screen={scr_r:?}, multiply={mul_r:?}"
    );
}

#[test]
fn matcap_view_ray_basis_eliminates_off_center_perspective_distortion() {
    let cx = 1.6_f32;
    let to_eye = glam::Vec3::new(-cx, 0.0, 3.0).normalize();
    let up = glam::Vec3::Y;
    let right = up.cross(to_eye).normalize();
    let s = 0.25_f32;
    let center = glam::Vec3::new(cx, 0.0, 0.0);
    let pts = [
        (center - right * s - up * s).to_array(),
        (center + right * s - up * s).to_array(),
        (center - right * s + up * s).to_array(),
        (center + right * s + up * s).to_array(),
    ];
    let off_mesh = Mesh {
        positions: pts.to_vec().into(),
        indices: vec![[0, 1, 2], [2, 1, 3]].into(),
        uvs: Some(vec![[0.0, 1.0], [1.0, 1.0], [0.0, 0.0], [1.0, 0.0]].into()),
        normals: Some(vec![to_eye.to_array(); 4].into()),
        material: Some("material/spot".into()),
        ..Mesh::default()
    };
    let dim = 32u16;
    let mut spot_px = vec![0u8; usize::from(dim) * usize::from(dim) * 4];
    for y in 0..dim {
        for x in 0..dim {
            let dx = f32::from(x) + 0.5 - 16.0;
            let dy = f32::from(y) + 0.5 - 16.0;
            let v = if dy.mul_add(dy, dx * dx) <= 9.0 { 255u8 } else { 0u8 };
            let i = (usize::from(y) * usize::from(dim) + usize::from(x)) * 4;
            spot_px[i..i + 4].copy_from_slice(&[v, v, v, 255]);
        }
    }
    let mut fixture = scene(&[("quad", off_mesh)]);
    fixture.images.insert(
        "image/spot".into(),
        TextureData::Rgba8 {
            size: [32, 32],
            pixels: spot_px,
            color_space: ColorSpace::Srgb,
        },
    );
    fixture.materials.insert(
        "material/spot".into(),
        json!({
            "open_pbr": {"base_color": [0.0, 0.0, 0.0], "specular_weight": 0.0},
            "kata_toon": {"matcap": {"image": "image/spot"}}
        }),
    );
    let persp_cam = json!({"position": [0, 0, 3], "look_at": [0, 0, 0], "fov": 75.0});
    let mut options: Options = serde_json::from_str(OPTIONS).expect("options");
    options.size = [64, 64];
    let out = fixture
        .draw(
            &persp_cam,
            &dir_recipe("debug.matcap", [0.0, 0.0, 1.0]),
            &options,
            &Frames::new(),
        )
        .expect("persp matcap");
    let max_hit = out
        .id
        .iter()
        .zip(&out.linear)
        .filter(|(id, _)| id[0] >= 0)
        .map(|(_, px)| px[0])
        .fold(0.0_f32, f32::max);
    assert!(
        max_hit > 0.85,
        "view-ray perspective MatCap basis must hit center highlight on off-axis eye-facing quad; max={max_hit:.3}"
    );
}

fn curved_strip_mesh(rows: u16) -> Mesh {
    let mut positions = Vec::new();
    let mut normals = Vec::new();
    let mut uvs = Vec::new();
    let mut tangents = Vec::new();
    let mut indices = Vec::new();
    for r in 0..=rows {
        let t = f32::from(r) / f32::from(rows);
        let angle = (t - 0.5) * 1.4;
        let n = [0.0, angle.sin(), angle.cos()];
        let tan = [0.0, angle.cos(), -angle.sin(), 1.0];
        for (c, x) in [(0.0_f32, -0.5_f32), (1.0_f32, 0.5_f32)] {
            positions.push([x, angle.sin(), angle.cos() - 1.0]);
            normals.push(n);
            uvs.push([c, 1.0 - t]);
            tangents.push(tan);
        }
        if r < rows {
            let i0 = u32::from(r) * 2;
            indices.push([i0, i0 + 1, i0 + 2]);
            indices.push([i0 + 2, i0 + 1, i0 + 3]);
        }
    }
    let mut mesh = Mesh {
        positions: positions.into(),
        indices: indices.into(),
        uvs: Some(uvs.into()),
        normals: Some(normals.into()),
        material: Some("material/dual".into()),
        ..Mesh::default()
    };
    mesh.attributes.insert(
        "tangent".into(),
        kata_model::Attribute::floats(4, tangents.into_iter().flatten().collect::<Vec<_>>()),
    );
    mesh
}

#[test]
fn dual_lobe_specular_band_adds_shifted_secondary_highlight() {
    let mesh = curved_strip_mesh(16);
    let slots = ["material/dual".to_owned()];
    let assignments = vec![0usize; mesh.indices.len()];
    let materials = std::collections::BTreeMap::from([(
        "material/dual".into(),
        json!({
            "open_pbr": {"base_color": [0.5, 0.5, 0.5], "specular_weight": 0.0},
            "kata_toon": {
                "specular_band": {
                    "strength": 1.0,
                    "width": 0.08,
                    "shift": -0.45,
                    "color": [1.0, 0.0, 0.0],
                    "sharpness": 0.9,
                    "secondary_strength": 1.0,
                    "secondary_width": 0.08,
                    "secondary_shift": 0.45,
                    "secondary_color": [0.0, 0.0, 1.0],
                    "secondary_sharpness": 0.9
                }
            }
        }),
    )]);
    let images = std::collections::BTreeMap::new();
    let input = kata_view::SceneInput {
        parts: vec![kata_view::PartInput {
            name: "strip",
            mesh: &mesh,
            positions: &mesh.positions,
            normals: None,
            slots: &slots,
            assignments: &assignments,
            edges: &[],
            triangle_colors: &[],
            edge_colors: &[],
        }],
        materials: &materials,
        images: &images,
    };

    let cam = json!({"position": [0, 0, 3], "look_at": [0, 0, 0], "height": 2});
    let mut options: Options = serde_json::from_str(OPTIONS).expect("options");
    options.size = [32, 64];
    let out = kata_view::render_values(
        &input,
        &cam,
        &dir_recipe("debug.anisotropy", [0.0, 0.0, 1.0]),
        &options,
        &Frames::new(),
    )
    .expect("render");
    assert!(out.losses.is_empty(), "unexpected losses: {:?}", out.losses);
    let col: Vec<[f32; 4]> = (0..64).map(|y| out.linear[y * 32 + 16]).collect();
    let red_rows: Vec<usize> = col
        .iter()
        .enumerate()
        .filter(|(_, px)| px[0] > 0.5 && px[2] < 0.1)
        .map(|(y, _)| y)
        .collect();
    let blue_rows: Vec<usize> = col
        .iter()
        .enumerate()
        .filter(|(_, px)| px[2] > 0.5 && px[0] < 0.1)
        .map(|(y, _)| y)
        .collect();
    assert!(
        !red_rows.is_empty() && !blue_rows.is_empty(),
        "expected distinct primary (red) and secondary (blue) lobes; red={red_rows:?}, blue={blue_rows:?}"
    );
    assert!(
        red_rows[0] != blue_rows[0],
        "shifted primary and secondary specular lobes must peak at distinct screen rows"
    );
}

#[test]
fn backface_shader_distinguishes_front_back_and_inverted_shading_normals() {
    let make_panel = |x0: f32, x1: f32, flipped: bool, inv_shading: bool| -> Mesh {
        let mut mesh = Mesh {
            positions: vec![[x0, -0.5, 0.0], [x1, -0.5, 0.0], [x0, 0.5, 0.0], [x1, 0.5, 0.0]].into(),
            indices: if flipped {
                vec![[0, 2, 1], [2, 3, 1]].into()
            } else {
                vec![[0, 1, 2], [2, 1, 3]].into()
            },
            normals: Some(vec![[0.0, 0.0, if flipped { -1.0 } else { 1.0 }]; 4].into()),
            material: Some("material/single_sided".into()),
            ..Mesh::default()
        };
        if inv_shading {
            mesh.attributes.insert(
                "shading_normal".into(),
                kata_model::Attribute::floats(3, vec![0.0, 0.0, -1.0, 0.0, 0.0, -1.0, 0.0, 0.0, -1.0, 0.0, 0.0, -1.0]),
            );
        }
        mesh
    };

    let mut fixture = scene(&[
        ("front", make_panel(-1.5, -0.6, false, false)),
        ("back", make_panel(-0.45, 0.45, true, false)),
        ("inverted", make_panel(0.6, 1.5, false, true)),
    ]);
    // Single-sided material: backface shader must still draw back-facing triangles in crimson.
    fixture.materials.insert(
        "material/single_sided".into(),
        json!({
            "open_pbr": {"base_color": [0.8, 0.8, 0.8]},
            "draw": {"double_sided": false}
        }),
    );

    let cam = json!({"position": [0, 0, 4], "look_at": [0, 0, 0], "height": 1.2});
    let mut options: Options = serde_json::from_str(OPTIONS).expect("options");
    options.size = [96, 32];
    let recipe: Recipe = serde_json::from_value(json!({"shading": "backface", "msaa": false})).expect("recipe");
    let out = fixture.draw(&cam, &recipe, &options, &Frames::new()).expect("render");

    let px_front = out.linear[16 * 96 + 16];
    let px_back = out.linear[16 * 96 + 48];
    let px_inv = out.linear[16 * 96 + 80];

    assert!(
        px_front[2] > px_front[0] * 1.5 && px_front[2] > px_front[1],
        "front-facing panel must be cool blue, got {px_front:?}"
    );
    assert!(
        px_back[0] > 0.5 && px_back[0] > px_back[1] * 3.0 && px_back[0] > px_back[2] * 3.0,
        "back-facing panel must render crimson even on single-sided material, got {px_back:?}"
    );
    assert!(
        px_inv[0] > 0.5 && px_inv[1] > 0.35 && px_inv[2] < 0.15,
        "front-facing panel with inverted shading_normal must render amber, got {px_inv:?}"
    );
}

#[test]
fn ramp_texture_64px_default_sampler_has_zero_horizontal_wrap_bleed() {
    let mut lut = vec![0u8; 4 * 64 * 4];
    for row in 0..4usize {
        for x in 0..64usize {
            let idx = (row * 64 + x) * 4;
            let rgb = match (row, x < 32) {
                (0, true) => [0u8, 0, 255],
                (0, false) => [0u8, 255, 0],
                (3, true) => [40u8, 20, 10],
                (3, false) => [255u8, 255, 255],
                (_, true) => [20u8, 40, 60],
                (_, false) => [220u8, 200, 180],
            };
            lut[idx] = rgb[0];
            lut[idx + 1] = rgb[1];
            lut[idx + 2] = rgb[2];
            lut[idx + 3] = 255;
        }
    }
    let mut fixture = scene(&[("quad", unit_quad("material/lut"))]);
    // Left half selects row 0, right half selects row 3.
    fixture.images.insert(
        "image/rid".into(),
        TextureData::Rgba8 {
            size: [2, 1],
            pixels: vec![0, 0, 0, 255, 3, 0, 0, 255],
            color_space: ColorSpace::Linear,
        },
    );
    fixture.images.insert(
        "image/lut".into(),
        TextureData::Rgba8 {
            size: [64, 4],
            pixels: lut,
            color_space: ColorSpace::Srgb,
        },
    );
    // Default sampler (no explicit wrapS/wrapT or magFilter/minFilter).
    fixture.materials.insert(
        "material/lut".into(),
        json!({
            "open_pbr": {"base_color": [1.0, 1.0, 1.0], "specular_weight": 0.0},
            "kata_toon": {
                "gi_equalization": 0.0,
                "ramp_id": {"image": "image/rid"},
                "ramp_row_count": 4,
                "ramp_texture": {"image": "image/lut"}
            }
        }),
    );

    let cam = json!({"position": [0, 0, 3], "look_at": [0, 0, 0], "height": 2});
    let mut options: Options = serde_json::from_str(OPTIONS).expect("options");
    options.size = [32, 32];

    let shadow = fixture
        .draw(&cam, &dir_recipe("hybrid", [0.0, 0.0, -1.0]), &options, &Frames::new())
        .expect("shadow");
    assert!(shadow.losses.is_empty(), "unexpected losses: {:?}", shadow.losses);
    let r0_s = shadow.color[16 * 32 + 6];
    let r3_s = shadow.color[16 * 32 + 26];
    assert_eq!(
        [r0_s[0], r0_s[1], r0_s[2]],
        [0, 0, 255],
        "row 0 shadow must stay exact [0, 0, 255] without U-wrap bleed, got {r0_s:?}"
    );
    assert!(
        (i16::from(r3_s[0]) - 40).abs() <= 1
            && (i16::from(r3_s[1]) - 20).abs() <= 1
            && (i16::from(r3_s[2]) - 10).abs() <= 1,
        "row 3 shadow must stay exact [40, 20, 10] without U-wrap bleed, got {r3_s:?}"
    );

    let lit = fixture
        .draw(&cam, &dir_recipe("hybrid", [0.0, 0.0, 1.0]), &options, &Frames::new())
        .expect("lit");
    let r0_l = lit.color[16 * 32 + 6];
    let r3_l = lit.color[16 * 32 + 26];
    assert_eq!(
        [r0_l[0], r0_l[1], r0_l[2]],
        [0, 255, 0],
        "row 0 lit must stay exact [0, 255, 0] without U-wrap bleed, got {r0_l:?}"
    );
    assert_eq!(
        [r3_l[0], r3_l[1], r3_l[2]],
        [255, 255, 255],
        "row 3 lit must stay exact [255, 255, 255] without U-wrap bleed, got {r3_l:?}"
    );
}

#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn uv_sphere_mesh(radius: f32, segs: usize, rings: usize, material: &str) -> Mesh {
    let mut positions = Vec::with_capacity((rings + 1) * (segs + 1));
    let mut normals = Vec::with_capacity((rings + 1) * (segs + 1));
    let mut indices = Vec::with_capacity(rings * segs * 2);
    for r in 0..=rings {
        let phi = std::f32::consts::PI * (r as f32) / (rings as f32);
        let (sp, cp) = phi.sin_cos();
        for s in 0..=segs {
            let theta = std::f32::consts::TAU * (s as f32) / (segs as f32);
            let (st, ct) = theta.sin_cos();
            let n = [sp * ct, cp, sp * st];
            normals.push(n);
            positions.push([n[0] * radius, n[1] * radius, n[2] * radius]);
        }
    }
    let stride = (segs + 1) as u32;
    for r in 0..rings as u32 {
        for s in 0..segs as u32 {
            let a = r * stride + s;
            let b = a + stride;
            indices.push([a, a + 1, b]);
            indices.push([a + 1, b + 1, b]);
        }
    }
    Mesh {
        positions: positions.into(),
        indices: indices.into(),
        normals: Some(normals.into()),
        material: Some(material.into()),
        ..Mesh::default()
    }
}

#[test]
fn screen_space_depth_rim_on_curved_sphere_is_crisp_in_perspective_and_ortho() {
    let sphere = uv_sphere_mesh(0.45, 32, 16, "material/rim");
    let wall = Mesh {
        positions: vec![
            [-3.0, -3.0, -1.0],
            [3.0, -3.0, -1.0],
            [-3.0, 3.0, -1.0],
            [3.0, 3.0, -1.0],
        ]
        .into(),
        indices: vec![[0, 1, 2], [2, 1, 3]].into(),
        normals: Some(vec![[0.0, 0.0, 1.0]; 4].into()),
        material: Some("material/wall".into()),
        ..Mesh::default()
    };
    let mut fixture = scene(&[("sphere", sphere), ("wall", wall)]);
    fixture.materials.insert(
        "material/wall".into(),
        json!({"open_pbr": {"base_color": [0.1, 0.1, 0.1], "specular_weight": 0.0}}),
    );

    let mut options: Options = serde_json::from_str(OPTIONS).expect("options");
    options.size = [160, 160];
    let recipe = dir_recipe("debug.rim", [1.0, 0.0, 0.0]);
    let cameras = [
        (
            "perspective",
            json!({"position": [0, 0, 3], "look_at": [0, 0, 0], "fov": 45}),
        ),
        (
            "ortho",
            json!({"position": [0, 0, 3], "look_at": [0, 0, 0], "height": 2.4}),
        ),
    ];

    for (cam_name, cam) in cameras {
        for threshold in [0.01_f32, 0.001_f32] {
            fixture.materials.insert(
                "material/rim".into(),
                json!({
                    "open_pbr": {"base_color": [0.2, 0.2, 0.2], "specular_weight": 0.0},
                    "kata_toon": {
                        "rim": {
                            "color": [0.0, 1.0, 0.0],
                            "lighting_mix": 0.0,
                            "fresnel_power": 50.0,
                            "lift": 0.0,
                            "depth_width_px": 2.0,
                            "depth_threshold": threshold
                        }
                    }
                }),
            );
            let out = fixture.draw(&cam, &recipe, &options, &Frames::new()).expect("render");
            let row = 80usize;
            let sphere_xs: Vec<usize> = (0..160).filter(|&x| out.id[row * 160 + x][0] == 0).collect();
            assert!(
                sphere_xs.len() > 40,
                "{cam_name} thresh={threshold}: expected sphere >40 px wide, got {}",
                sphere_xs.len()
            );
            let right_edge = *sphere_xs.last().expect("right");
            let center_x = sphere_xs[sphere_xs.len() / 2];
            let bright_xs: Vec<usize> = sphere_xs
                .iter()
                .copied()
                .filter(|&x| out.color[row * 160 + x][1] > 128)
                .collect();
            assert!(
                !bright_xs.is_empty() && bright_xs.len() <= 4,
                "{cam_name} thresh={threshold}: expected crisp silhouette rim width in 1..=4 px, got {} px ({bright_xs:?})",
                bright_xs.len()
            );
            assert!(
                out.color[row * 160 + right_edge][1] > 128,
                "{cam_name} thresh={threshold}: rightmost silhouette pixel must be lit, got {:?}",
                out.color[row * 160 + right_edge]
            );
            assert!(
                out.color[row * 160 + center_x][1] < 8,
                "{cam_name} thresh={threshold}: sphere center hemisphere must not flood, got {:?}",
                out.color[row * 160 + center_x]
            );
        }
    }
}

#[allow(clippy::cast_precision_loss)]
fn assert_depth_rim_zero_interior_bleed(
    fixture: &mut Fixture,
    cam: &Value,
    options: &Options,
    recipe: &Recipe,
    label: &str,
) {
    let set_rim = |fixture: &mut Fixture, width: f32, threshold: f32| {
        fixture.materials.insert(
            "material/rim".into(),
            json!({
                "open_pbr": {"base_color": [0.2, 0.2, 0.2], "specular_weight": 0.0},
                "kata_toon": {
                    "rim": {
                        "color": [0.0, 1.0, 0.0],
                        "lighting_mix": 0.0,
                        "fresnel_power": 50.0,
                        "lift": 0.0,
                        "depth_width_px": width,
                        "depth_threshold": threshold
                    }
                }
            }),
        );
    };
    set_rim(fixture, 0.0, 0.01);
    let baseline = fixture.draw(cam, recipe, options, &Frames::new()).expect("baseline");
    let sphere_coords: Vec<(f32, f32)> = baseline
        .id
        .iter()
        .enumerate()
        .filter(|(_, id)| id[0] == 0)
        .map(|(i, _)| ((i % 160) as f32, (i / 160) as f32))
        .collect();
    assert!(sphere_coords.len() > 1000);
    let count = sphere_coords.len() as f32;
    let cx = sphere_coords.iter().map(|&(x, _)| x).sum::<f32>() / count;
    let cy = sphere_coords.iter().map(|&(_, y)| y).sum::<f32>() / count;
    let r_max = sphere_coords
        .iter()
        .map(|&(x, y)| (x - cx).hypot(y - cy))
        .fold(0.0_f32, f32::max);

    for width in [2.0_f32, 3.0_f32] {
        for threshold in [0.01_f32, 0.001_f32] {
            set_rim(fixture, width, threshold);
            let out = fixture.draw(cam, recipe, options, &Frames::new()).expect("rim");
            let interior_r = r_max - (width + 2.0);
            let mut interior_bleed = 0usize;
            let mut rim_lit = 0usize;
            for (i, id) in baseline.id.iter().enumerate() {
                if id[0] != 0 {
                    continue;
                }
                let r = ((i % 160) as f32 - cx).hypot((i / 160) as f32 - cy);
                let diff = out.color[i][..3]
                    .iter()
                    .zip(&baseline.color[i][..3])
                    .map(|(&a, &b)| a.abs_diff(b))
                    .max()
                    .unwrap_or(0);
                if r < interior_r {
                    if diff > 0 {
                        interior_bleed += 1;
                    }
                } else if diff > 80 {
                    rim_lit += 1;
                }
            }
            assert_eq!(
                interior_bleed, 0,
                "{label} w={width} th={threshold}: expected 0 interior rim pixels"
            );
            assert!(
                rim_lit >= 20,
                "{label} w={width} th={threshold}: expected crisp silhouette rim (>=20 px), got {rim_lit}"
            );
        }
    }
}

#[test]
fn screen_space_depth_rim_oblique_and_default_lighting_has_zero_interior_bleed() {
    let sphere = uv_sphere_mesh(0.45, 32, 16, "material/rim");
    let wall = Mesh {
        positions: vec![
            [-3.0, -3.0, -1.0],
            [3.0, -3.0, -1.0],
            [-3.0, 3.0, -1.0],
            [3.0, 3.0, -1.0],
        ]
        .into(),
        indices: vec![[0, 1, 2], [2, 1, 3]].into(),
        normals: Some(vec![[0.0, 0.0, 1.0]; 4].into()),
        material: Some("material/wall".into()),
        ..Mesh::default()
    };
    let mut fixture = scene(&[("sphere", sphere), ("wall", wall)]);
    fixture.materials.insert(
        "material/wall".into(),
        json!({"open_pbr": {"base_color": [0.1, 0.1, 0.1], "specular_weight": 0.0}}),
    );

    let mut options = Options::bundled().expect("bundled options");
    options.size = [160, 160];
    let cameras = [
        (
            "perspective",
            json!({"position": [0, 0, 3], "look_at": [0, 0, 0], "fov": 45}),
        ),
        (
            "ortho",
            json!({"position": [0, 0, 3], "look_at": [0, 0, 0], "height": 2.4}),
        ),
    ];
    let lights: [(&str, Option<[f32; 3]>); 3] = [
        ("default", None),
        ("oblique_1_03_02", Some([1.0, 0.3, 0.2])),
        ("oblique_06_08_03", Some([0.6, 0.8, 0.3])),
    ];
    let modes = [("hybrid", true), ("hybrid", false), ("debug.rim", false)];

    for (shader, msaa) in modes {
        for (cam_name, cam) in &cameras {
            for (light_name, dir) in lights {
                let recipe_val = dir.map_or_else(
                    || json!({"shading": shader, "msaa": msaa}),
                    |d| {
                        json!({
                            "shading": shader,
                            "msaa": msaa,
                            "lighting": {
                                "lights": [{"frame": "camera", "direction": d, "color": [1, 1, 1], "intensity": 1.0}],
                                "ambient": {"color": [1, 1, 1], "intensity": 0.2},
                                "time": 0,
                                "seed": 0
                            }
                        })
                    },
                );
                let recipe: Recipe = serde_json::from_value(recipe_val).expect("recipe");
                let label = format!("{shader} msaa={msaa} {cam_name} {light_name}");
                assert_depth_rim_zero_interior_bleed(&mut fixture, cam, &options, &recipe, &label);
            }
        }
    }
}

#[test]
fn occlusion_combines_texture_and_vertex_ao_and_sanitizes_nan() {
    let cam = json!({"position": [0, 0, 3], "look_at": [0, 0, 0], "height": 2});
    let mut options: Options = serde_json::from_str(OPTIONS).expect("options");
    options.size = [32, 32];
    let dir = [0.968_245_86_f32, 0.0, 0.25];

    // Quad: left verts have vertex ao=1.0, right verts have vertex ao=0.1.
    // Occlusion texture: top row=1.0 (255), bottom row=0.1 (26).
    let mut mesh = unit_quad("material/ao");
    mesh.attributes
        .insert("ao".into(), kata_model::Attribute::floats(1, vec![1.0, 0.1, 1.0, 0.1]));
    let mut fixture = scene(&[("quad", mesh)]);
    fixture.images.insert(
        "image/ao".into(),
        TextureData::Rgba8 {
            size: [1, 2],
            pixels: vec![255, 255, 255, 255, 26, 26, 26, 255],
            color_space: ColorSpace::Linear,
        },
    );
    fixture.materials.insert(
        "material/ao".into(),
        json!({
            "open_pbr": {"base_color": [1.0, 0.0, 0.0], "specular_weight": 0.0},
            "kata_toon": {
                "shade_color": [0.0, 0.0, 1.0],
                "gi_equalization": 0.0,
                "occlusion": {"image": "image/ao", "sampler": {"magFilter": "nearest", "minFilter": "nearest"}},
                "occlusion_shadow_bias": 0.6
            }
        }),
    );

    let dbg = fixture
        .draw(&cam, &dir_recipe("debug.ao", dir), &options, &Frames::new())
        .expect("debug.ao");
    let tl = dbg.linear[4 * 32 + 2][0];
    let tr = dbg.linear[4 * 32 + 29][0];
    let bl = dbg.linear[27 * 32 + 2][0];
    let br = dbg.linear[27 * 32 + 29][0];
    assert!(
        tl > 0.9 && tr < 0.2 && bl < 0.2 && br < 0.05,
        "expected multiplicative texture * vertex AO (tl~1, tr~0.1, bl~0.1, br~0.01), got tl={tl}, tr={tr}, bl={bl}, br={br}"
    );
    let hybrid = fixture
        .draw(&cam, &dir_recipe("hybrid", dir), &options, &Frames::new())
        .expect("hybrid");
    assert!(
        hybrid.linear[4 * 32 + 2][0] > 0.9 && hybrid.linear[4 * 32 + 29][2] > 0.9,
        "top-right vertex crevice must shade into blue even when occlusion texture is 1.0, got tr={:?}",
        hybrid.linear[4 * 32 + 29]
    );

    // Explicit scalar occlusion: 1.0 must preserve vertex AO rather than wiping it out.
    fixture.materials.insert(
        "material/ao".into(),
        json!({
            "open_pbr": {"base_color": [1.0, 0.0, 0.0], "specular_weight": 0.0},
            "kata_toon": {
                "shade_color": [0.0, 0.0, 1.0],
                "gi_equalization": 0.0,
                "occlusion": 1.0,
                "occlusion_shadow_bias": 0.6
            }
        }),
    );
    let scalar_dbg = fixture
        .draw(&cam, &dir_recipe("debug.ao", dir), &options, &Frames::new())
        .expect("scalar debug.ao");
    assert!(
        scalar_dbg.linear[16 * 32 + 29][0] < 0.2,
        "explicit occlusion=1.0 must keep vertex AO=0.1, got {:?}",
        scalar_dbg.linear[16 * 32 + 29]
    );

    // Non-finite vertex AO (NaN) sanitizes to 1.0 on CPU so debug.ao and hybrid always agree.
    let mut nan_mesh = unit_quad("material/ao");
    nan_mesh
        .attributes
        .insert("ao".into(), kata_model::Attribute::floats(1, vec![f32::NAN; 4]));
    let mut nan_fixture = scene(&[("quad", nan_mesh)]);
    nan_fixture.materials.insert(
        "material/ao".into(),
        json!({
            "open_pbr": {"base_color": [1.0, 0.0, 0.0], "specular_weight": 0.0},
            "kata_toon": {
                "shade_color": [0.0, 0.0, 1.0],
                "gi_equalization": 0.0,
                "occlusion_shadow_bias": 0.6
            }
        }),
    );
    let nan_dbg = nan_fixture
        .draw(&cam, &dir_recipe("debug.ao", dir), &options, &Frames::new())
        .expect("nan debug.ao");
    let nan_hyb = nan_fixture
        .draw(&cam, &dir_recipe("hybrid", dir), &options, &Frames::new())
        .expect("nan hybrid");
    assert!(
        nan_dbg.linear[16 * 32 + 16][0] > 0.98,
        "NaN vertex AO must sanitize to 1.0 in debug.ao, got {:?}",
        nan_dbg.linear[16 * 32 + 16]
    );
    assert!(
        nan_hyb.linear[16 * 32 + 16][0] > 0.95 && nan_hyb.linear[16 * 32 + 16][2] < 0.05,
        "NaN vertex AO must sanitize to 1.0 (unshaded red) in hybrid, got {:?}",
        nan_hyb.linear[16 * 32 + 16]
    );
}

#[test]
fn direct_rust_material_parser_rejects_invalid_npr_fields() {
    let cam = json!({"position": [0, 0, 3], "look_at": [0, 0, 0], "height": 2});
    let mut options: Options = serde_json::from_str(OPTIONS).expect("options");
    options.size = [16, 16];
    let recipe = dir_recipe("hybrid", [0.0, 0.0, 1.0]);

    let invalid_cases = [
        ("ramp_row_count zero", json!({"ramp_row_count": 0})),
        ("ramp_row_count negative", json!({"ramp_row_count": -1})),
        ("ramp_id negative", json!({"ramp_id": -5})),
        ("occlusion_shadow_bias negative", json!({"occlusion_shadow_bias": -1.0})),
        ("ramp_texture bare rgb", json!({"ramp_texture": [0.5, 0.5, 0.5]})),
        (
            "multiply bool channel",
            json!({"ramp": {"stops": [{"at": -0.1, "color": {"multiply": [true, 0, 0]}}, {"at": 0.1, "color": "base"}]}}),
        ),
        (
            "multiply negative channel",
            json!({"ramp": {"stops": [{"at": -0.1, "color": {"multiply": [-1, 0, 0]}}, {"at": 0.1, "color": "base"}]}}),
        ),
        (
            "ramp rows non-ascii key",
            json!({"ramp": {"rows": {"²": {"stops": [{"at": -0.1, "color": "shade"}, {"at": 0.1, "color": "base"}]}}}}),
        ),
        (
            "ramp rows u32 overflow",
            json!({"ramp": {"rows": {"99999999999999999999": {"stops": [{"at": -0.1, "color": "shade"}, {"at": 0.1, "color": "base"}]}}}}),
        ),
        (
            "outline min_width_px > max_width_px",
            json!({"outline": {"mode": "hull", "min_width_px": 5.0, "max_width_px": 2.0}}),
        ),
        (
            "specular_band tangent_axis invalid",
            json!({"specular_band": {"tangent_axis": "z"}}),
        ),
        (
            "specular_band shadow_gain negative",
            json!({"specular_band": {"shadow_gain": -0.1}}),
        ),
        (
            "specular_band view_pitch_clamp out of range",
            json!({"specular_band": {"view_pitch_clamp": 1.5}}),
        ),
    ];

    for (label, toon) in invalid_cases {
        let mut fixture = scene(&[("quad", unit_quad("material/bad"))]);
        fixture
            .materials
            .insert("material/bad".into(), json!({"kata_toon": toon}));
        let err = fixture.draw(&cam, &recipe, &options, &Frames::new());
        assert!(err.is_err(), "expected Rust parser to reject {label}: {toon}");
    }

    for (label, draw) in [
        (
            "stencil pass cull invalid",
            json!({"stencil": {"passes": {"overlay": {"cull": "both"}}}}),
        ),
        (
            "stencil pass depth_compare invalid",
            json!({"stencil": {"passes": {"overlay": {"depth_compare": "maybe"}}}}),
        ),
        (
            "stencil pass blend_mode invalid",
            json!({"stencil": {"passes": {"overlay": {"blend_mode": "screen"}}}}),
        ),
        (
            "receive_shadow mode invalid",
            json!({"receive_shadow": {"mode": "multiply"}}),
        ),
    ] {
        let mut fixture = scene(&[("quad", unit_quad("material/bad"))]);
        fixture.materials.insert("material/bad".into(), json!({"draw": draw}));
        let err = fixture.draw(&cam, &recipe, &options, &Frames::new());
        assert!(err.is_err(), "expected Rust parser to reject {label}: {draw}");
    }
}

#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
fn vertical_cylinder_mesh(radius: f32, height: f32, segs: usize, rings: usize, material: &str) -> Mesh {
    let mut positions = Vec::with_capacity((rings + 1) * (segs + 1));
    let mut normals = Vec::with_capacity((rings + 1) * (segs + 1));
    let mut uvs = Vec::with_capacity((rings + 1) * (segs + 1));
    let mut indices = Vec::with_capacity(rings * segs * 2);
    for r in 0..=rings {
        let v = (r as f32) / (rings as f32);
        let y = (0.5 - v) * height;
        for s in 0..=segs {
            let u = (s as f32) / (segs as f32);
            let theta = std::f32::consts::TAU * u;
            let (st, ct) = theta.sin_cos();
            let n = [st, 0.0, ct];
            normals.push(n);
            positions.push([radius * st, y, radius * ct]);
            uvs.push([u, v]);
        }
    }
    let stride = (segs + 1) as u32;
    for r in 0..rings as u32 {
        for s in 0..segs as u32 {
            let a = r * stride + s;
            let b = a + stride;
            indices.push([a, b, a + 1]);
            indices.push([a + 1, b, b + 1]);
        }
    }
    Mesh {
        positions: positions.into(),
        indices: indices.into(),
        normals: Some(normals.into()),
        uvs: Some(uvs.into()),
        material: Some(material.into()),
        ..Mesh::default()
    }
}

#[test]
fn specular_band_tangent_axis_v_and_fwidth_aa() {
    let mut options: Options = serde_json::from_str(OPTIONS).expect("options");
    options.size = [64, 64];

    // tangent_axis = "v" vs "u" rotates the highlight 90 degrees on a V-down curved strip (without custom tangent).
    let mut strip = curved_strip_mesh(24);
    strip.attributes.remove("tangent");
    let render_strip = |axis: &str, sharpness: f32| {
        let mut mesh = strip.clone();
        mesh.material = Some("material/band".into());
        let mut fixture = scene(&[("strip", mesh)]);
        fixture.materials.insert(
            "material/band".into(),
            json!({
                "open_pbr": {"base_color": [0.5, 0.5, 0.5], "specular_weight": 0.0},
                "kata_toon": {
                    "specular_band": {
                        "strength": 1.0,
                        "width": 0.06,
                        "shift": 0.0,
                        "color": [1.0, 1.0, 1.0],
                        "sharpness": sharpness,
                        "tangent_axis": axis
                    }
                }
            }),
        );
        let cam = json!({"position": [0, 0, 3], "look_at": [0, 0, 0], "height": 1.2});
        let out = fixture
            .draw(
                &cam,
                &dir_recipe("debug.anisotropy", [0.0, 0.0, 1.0]),
                &options,
                &Frames::new(),
            )
            .expect("render");
        assert!(out.losses.is_empty(), "unexpected losses: {:?}", out.losses);
        out
    };
    let strip_u = render_strip("u", 1.0);
    let strip_v = render_strip("v", 1.0);
    let fg_rows: Vec<usize> = (0..64).filter(|&y| strip_v.id[y * 64 + 32][0] == 0).collect();
    assert!(
        fg_rows.len() > 40,
        "expected tall strip in view, got {} rows",
        fg_rows.len()
    );
    let col_u: Vec<f32> = fg_rows.iter().map(|&y| strip_u.linear[y * 64 + 32][0]).collect();
    let col_v: Vec<f32> = fg_rows.iter().map(|&y| strip_v.linear[y * 64 + 32][0]).collect();
    let bright_u = col_u.iter().filter(|&&v| v > 0.5).count();
    let bright_v = col_v.iter().filter(|&&v| v > 0.5).count();
    assert!(
        bright_u > bright_v + 10 && bright_v >= 4 && col_v[2] < 0.05 && col_v[col_v.len() - 3] < 0.05,
        "tangent_axis='v' must rotate band 90 deg relative to 'u': bright_u={bright_u}, bright_v={bright_v}, top_v={}, bot_v={}",
        col_v[2],
        col_v[col_v.len() - 3]
    );

    // Crisp fwidth AA edge at sharpness = 1.0 vs soft transition at sharpness = 0.0.
    let strip_v_soft = render_strip("v", 0.0);
    let mid_sharp = fg_rows
        .iter()
        .filter(|&&y| {
            let v = strip_v.linear[y * 64 + 32][0];
            v > 0.05 && v < 0.85
        })
        .count();
    let mid_soft = fg_rows
        .iter()
        .filter(|&&y| {
            let v = strip_v_soft.linear[y * 64 + 32][0];
            v > 0.05 && v < 0.85
        })
        .count();
    assert!(
        mid_sharp < mid_soft && mid_sharp <= 6,
        "sharpness=1.0 must have a crisp AA edge narrower than sharpness=0.0: mid_sharp={mid_sharp}, mid_soft={mid_soft}"
    );
}

#[test]
fn specular_band_shadow_gain_and_view_pitch_clamp() {
    let cyl = vertical_cylinder_mesh(0.45, 1.2, 48, 24, "material/band");
    let mut strip = curved_strip_mesh(24);
    strip.attributes.remove("tangent");
    let mut options: Options = serde_json::from_str(OPTIONS).expect("options");
    options.size = [64, 64];
    let world_frames = Frames::from([("world".into(), [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])]);

    let render_mesh = |mesh: Mesh, band_cfg: Value, cam: Value, light_dir: [f32; 3]| {
        let mut fixture = scene(&[("m", mesh)]);
        fixture.materials.insert(
            "material/band".into(),
            json!({
                "open_pbr": {"base_color": [0.5, 0.5, 0.5], "specular_weight": 0.0},
                "kata_toon": {"specular_band": band_cfg}
            }),
        );
        let recipe: Recipe = serde_json::from_value(json!({
            "shading": "debug.anisotropy",
            "lighting": {
                "lights": [{"frame": "world", "direction": light_dir, "color": [1, 1, 1], "intensity": 1.0}],
                "ambient": {"color": [0, 0, 0], "intensity": 0.0},
                "time": 0,
                "seed": 0
            },
            "msaa": false
        }))
        .expect("recipe");
        fixture.draw(&cam, &recipe, &options, &world_frames).expect("render")
    };

    // shadow_gain > 0 preserves controlled sheen on the shaded side of the cylinder where ramp.w == 0.
    let cyl_cam = json!({"position": [0.0, 0.0, 3.0], "look_at": [0, 0, 0], "height": 1.6});
    let gain_zero = render_mesh(
        cyl.clone(),
        json!({"strength": 1.0, "width": 0.25, "sharpness": 0.9, "tangent_axis": "v", "shadow_gain": 0.0}),
        cyl_cam.clone(),
        [1.0, 0.0, 0.2],
    );
    let gain_pos = render_mesh(
        cyl,
        json!({"strength": 1.0, "width": 0.25, "sharpness": 0.9, "tangent_axis": "v", "shadow_gain": 0.35}),
        cyl_cam,
        [1.0, 0.0, 0.2],
    );
    let max_zero = (18..26)
        .map(|x| gain_zero.linear[32 * 64 + x][0])
        .fold(0.0_f32, f32::max);
    let max_pos = (18..26)
        .map(|x| gain_pos.linear[32 * 64 + x][0])
        .fold(0.0_f32, f32::max);
    assert!(
        max_zero < 1e-3 && max_pos > 0.05,
        "shadow_gain must preserve shaded-side sheen (zero={max_zero}, pos={max_pos})"
    );

    // view_pitch_clamp stabilizes band vertical position on a curved strip across +/-30 deg camera pitch.
    let render_pitch = |pitch_clamp: f32, pitch_deg: f32| {
        let mut mesh = strip.clone();
        mesh.material = Some("material/band".into());
        let rad = pitch_deg.to_radians();
        let cam = json!({
            "position": [0.0, 3.0 * rad.sin(), 3.0 * rad.cos()],
            "look_at": [0.0, 0.0, 0.0],
            "height": 2.0
        });
        let out = render_mesh(
            mesh,
            json!({"strength": 1.0, "width": 0.12, "sharpness": 0.9, "tangent_axis": "v", "view_pitch_clamp": pitch_clamp}),
            cam,
            [0.0, 0.0, 1.0],
        );
        let pos = out.position();
        let (mut sum_wy, mut sum_w) = (0.0_f32, 0.0_f32);
        for (i, px) in out.linear.iter().enumerate() {
            if out.id[i][0] == 0 && px[0] > 0.2 && pos[i][1].is_finite() {
                sum_wy = px[0].mul_add(pos[i][1], sum_wy);
                sum_w += px[0];
            }
        }
        assert!(sum_w > 0.1, "expected visible band at pitch {pitch_deg}");
        sum_wy / sum_w
    };
    let shift_unclamped = (render_pitch(0.0, 30.0) - render_pitch(0.0, -30.0)).abs();
    let shift_clamped = (render_pitch(0.85, 30.0) - render_pitch(0.85, -30.0)).abs();
    assert!(
        shift_unclamped > 0.15 && shift_clamped < shift_unclamped * 0.35,
        "view_pitch_clamp must strongly stabilize band height across +/-30 deg: unclamped={shift_unclamped}, clamped={shift_clamped}"
    );
}

#[test]
fn stencil_pass_depth_compare_greater_cull_back_and_blend_mode_override() {
    // Front occluder covers left half (x in [-1, 0]) at z = +0.5 and writes stencil = 1.
    // Inner panel spans x in [-0.8, 0.8] at z = 0.0 (front normal +Z), with occlusion-only overlay.
    // Rear shell covers everything at z = -0.5 and ALSO writes stencil = 1 to prove cull="back" blocks rear bleed.
    let mut front_occ = Mesh {
        positions: vec![[-1.0, -0.8, 0.5], [0.0, -0.8, 0.5], [-1.0, 0.8, 0.5], [0.0, 0.8, 0.5]].into(),
        indices: vec![[0, 1, 2], [2, 1, 3]].into(),
        normals: Some(vec![[0.0, 0.0, 1.0]; 4].into()),
        material: Some("material/occluder".into()),
        ..Mesh::default()
    };
    front_occ.uvs = Some(vec![[0.0, 1.0], [1.0, 1.0], [0.0, 0.0], [1.0, 0.0]].into());
    let inner = Mesh {
        positions: vec![[-0.8, -0.6, 0.0], [0.8, -0.6, 0.0], [-0.8, 0.6, 0.0], [0.8, 0.6, 0.0]].into(),
        indices: vec![[0, 1, 2], [2, 1, 3]].into(),
        normals: Some(vec![[0.0, 0.0, 1.0]; 4].into()),
        uvs: Some(vec![[0.0, 1.0], [1.0, 1.0], [0.0, 0.0], [1.0, 0.0]].into()),
        material: Some("material/inner".into()),
        ..Mesh::default()
    };
    let rear_shell = Mesh {
        positions: vec![
            [-1.0, -0.8, -0.5],
            [1.0, -0.8, -0.5],
            [-1.0, 0.8, -0.5],
            [1.0, 0.8, -0.5],
        ]
        .into(),
        indices: vec![[0, 2, 1], [2, 3, 1]].into(),
        normals: Some(vec![[0.0, 0.0, -1.0]; 4].into()),
        uvs: Some(vec![[0.0, 1.0], [1.0, 1.0], [0.0, 0.0], [1.0, 0.0]].into()),
        material: Some("material/occluder".into()),
        ..Mesh::default()
    };
    let mut fixture = scene(&[("front_occ", front_occ), ("inner", inner), ("rear_shell", rear_shell)]);
    fixture.materials.insert(
        "material/occluder".into(),
        json!({
            "open_pbr": {"base_color": [0.8, 0.2, 0.2], "specular_weight": 0.0},
            "draw": {
                "double_sided": true,
                "stencil": {"ref": 1, "compare": "always", "pass_op": "replace"}
            }
        }),
    );
    fixture.materials.insert(
        "material/inner".into(),
        json!({
            "open_pbr": {"base_color": [0.1, 0.9, 0.2], "specular_weight": 0.0},
            "draw": {
                "double_sided": true,
                "stencil": {
                    "passes": {
                        "overlay": {
                            "enabled": true,
                            "ref": 1,
                            "compare": "equal",
                            "depth_compare": "greater",
                            "cull": "back",
                            "opacity": 0.5
                        }
                    }
                }
            }
        }),
    );
    let mut options: Options = serde_json::from_str(OPTIONS).expect("options");
    options.size = [32, 32];
    let recipe = dir_recipe("hybrid", [0.0, 0.0, 1.0]);
    let front_cam = json!({"position": [0, 0, 3], "look_at": [0, 0, 0], "height": 2});
    let rear_cam = json!({"position": [0, 0, -3], "look_at": [0, 0, 0], "height": 2});

    let front_out = fixture
        .draw(&front_cam, &recipe, &options, &Frames::new())
        .expect("front");
    assert!(front_out.losses.is_empty(), "unexpected losses: {:?}", front_out.losses);
    // Left side (x = 10, behind front_occ): 50% green blended over red occluder -> both R and G substantial.
    let occluded = front_out.linear[16 * 32 + 10];
    assert!(
        (occluded[0] - 0.45).abs() < 0.05 && (occluded[1] - 0.55).abs() < 0.05,
        "occluded region must blend 50% inner over occluder, got {occluded:?}"
    );
    // Right side (x = 22, unoccluded): pure inner green, ZERO double-blending.
    let unoccluded = front_out.linear[16 * 32 + 22];
    assert!(
        (unoccluded[0] - 0.1).abs() < 0.02 && (unoccluded[1] - 0.9).abs() < 0.02,
        "unoccluded region must show pure surface color without double-blend, got {unoccluded:?}"
    );

    // Rear 180 deg view: rear_shell writes stencil=1 and is closer to rear_cam than inner (z=-0.5 vs z=0.0),
    // but inner is back-facing from rear_cam, so cull="back" blocks all green bleed-through!
    let rear_out = fixture
        .draw(&rear_cam, &recipe, &options, &Frames::new())
        .expect("rear");
    let rear_px = rear_out.linear[16 * 32 + 16];
    assert!(
        (rear_px[0] - 0.8).abs() < 0.02 && (rear_px[1] - 0.2).abs() < 0.02,
        "rear view must have ZERO bleed-through from back-facing overlay, got {rear_px:?}"
    );

    // Per-pass blend_mode="add" override adds inner * opacity instead of alpha-lerping.
    fixture.materials.get_mut("material/inner").expect("inner")["draw"]["stencil"]["passes"]["overlay"]["blend_mode"] =
        json!("add");
    let add_out = fixture
        .draw(&front_cam, &recipe, &options, &Frames::new())
        .expect("add");
    let added = add_out.linear[16 * 32 + 10];
    assert!(
        (added[0] - 0.85).abs() < 0.05 && (added[1] - 0.65).abs() < 0.05,
        "blend_mode='add' must add 0.5*inner onto occluder [0.8,0.2], got {added:?}"
    );
}

fn count_outline_pixels(out: &Output) -> usize {
    let bg = out.color[0];
    out.id
        .iter()
        .zip(&out.color)
        .filter(|(id, c)| id[0] < 0 && **c != bg)
        .count()
}

fn outline_sphere_fixture(outline_cfg: &Value, base: [f32; 3]) -> Fixture {
    let sphere = uv_sphere_mesh(0.4, 32, 16, "material/o");
    let mut fixture = scene(&[("sphere", sphere)]);
    fixture.materials.insert(
        "material/o".into(),
        json!({
            "open_pbr": {"base_color": base, "specular_weight": 0.0},
            "kata_toon": {"outline": outline_cfg}
        }),
    );
    fixture
}

#[test]
fn outline_pixel_clamp_and_albedo_mix() {
    let mut options: Options = serde_json::from_str(OPTIONS).expect("options");
    options.size = [128, 128];
    let recipe = dir_recipe("hybrid", [0.0, 0.0, 1.0]);
    let close_cam = json!({"position": [0, 0, 2.0], "look_at": [0, 0, 0], "height": 1.0});
    let far_cam = json!({"position": [0, 0, 20.0], "look_at": [0, 0, 0], "height": 20.0});

    // max_width_px clamps bloated close-up world_mm outlines; min_width_px preserves far outlines.
    let close_unclamped = count_outline_pixels(
        &outline_sphere_fixture(
            &json!({"mode": "hull", "unit": "world_mm", "width": 80.0, "color": [0, 0, 0], "lighting_mix": 0.0}),
            [0.9, 0.1, 0.1],
        )
        .draw(&close_cam, &recipe, &options, &Frames::new())
        .expect("cu"),
    );
    let close_clamped = count_outline_pixels(
        &outline_sphere_fixture(
            &json!({"mode": "hull", "unit": "world_mm", "width": 80.0, "min_width_px": 2.0, "max_width_px": 3.0, "color": [0, 0, 0], "lighting_mix": 0.0}),
            [0.9, 0.1, 0.1],
        )
        .draw(&close_cam, &recipe, &options, &Frames::new())
        .expect("cc"),
    );
    assert!(
        close_unclamped > close_clamped * 2 && close_clamped > 100,
        "max_width_px must clamp close-up bloat: unclamped={close_unclamped}, clamped={close_clamped}"
    );

    let far_unclamped = count_outline_pixels(
        &outline_sphere_fixture(
            &json!({"mode": "hull", "unit": "world_mm", "width": 1.0, "color": [0, 0, 0], "lighting_mix": 0.0}),
            [0.9, 0.1, 0.1],
        )
        .draw(&far_cam, &recipe, &options, &Frames::new())
        .expect("fu"),
    );
    let far_clamped = count_outline_pixels(
        &outline_sphere_fixture(
            &json!({"mode": "hull", "unit": "world_mm", "width": 1.0, "min_width_px": 2.5, "max_width_px": 5.0, "color": [0, 0, 0], "lighting_mix": 0.0}),
            [0.9, 0.1, 0.1],
        )
        .draw(&far_cam, &recipe, &options, &Frames::new())
        .expect("fc"),
    );
    assert!(
        far_clamped > far_unclamped + 10 && far_clamped >= 15,
        "min_width_px must keep far outlines visible: unclamped={far_unclamped}, clamped={far_clamped}"
    );

    // base_color_mix tints explicit outline.color by local surface albedo.
    let mix0 = outline_sphere_fixture(
        &json!({"mode": "hull", "unit": "screen_ratio", "width": 0.03, "color": [0.6, 0.6, 0.6], "base_color_mix": 0.0, "lighting_mix": 0.0}),
        [1.0, 0.0, 0.0],
    )
    .draw(&close_cam, &recipe, &options, &Frames::new())
    .expect("mix0");
    let mix1 = outline_sphere_fixture(
        &json!({"mode": "hull", "unit": "screen_ratio", "width": 0.03, "color": [0.6, 0.6, 0.6], "base_color_mix": 1.0, "lighting_mix": 0.0}),
        [1.0, 0.0, 0.0],
    )
    .draw(&close_cam, &recipe, &options, &Frames::new())
    .expect("mix1");
    let bg = mix0.color[0];
    let sample_idx = mix0
        .id
        .iter()
        .enumerate()
        .find(|(i, id)| id[0] < 0 && mix0.color[*i] != bg)
        .expect("outline pixel")
        .0;
    let (c0, c1) = (mix0.linear[sample_idx], mix1.linear[sample_idx]);
    assert!(
        (c0[0] - c0[1]).abs() < 0.02 && c1[0] > 0.5 && c1[1] < 0.05 && c1[2] < 0.05,
        "base_color_mix=1.0 must tint outline by red base color: c0={c0:?}, c1={c1:?}"
    );
}

#[test]
fn outline_acute_wedge_spike_damping() {
    let mut options: Options = serde_json::from_str(OPTIONS).expect("options");
    options.size = [128, 128];
    let recipe = dir_recipe("hybrid", [0.0, 0.0, 1.0]);
    let close_cam = json!({"position": [0, 0, 2.0], "look_at": [0, 0, 0], "height": 1.0});
    let mut wedge = Mesh {
        positions: vec![[-0.2, -0.2, 0.0], [0.2, -0.2, 0.0], [0.0, 0.2, 0.0]].into(),
        indices: vec![[0, 1, 2]].into(),
        normals: Some(vec![[0.0, 0.0, 1.0]; 3].into()),
        material: Some("material/wedge".into()),
        ..Mesh::default()
    };
    wedge.attributes.insert(
        "outline_normal".into(),
        kata_model::Attribute::floats(3, vec![0.01, 0.0, 0.99995, 0.01, 0.0, 0.99995, 0.01, 0.0, 0.99995]),
    );
    let mut wedge_fixture = scene(&[("wedge", wedge)]);
    wedge_fixture.materials.insert(
        "material/wedge".into(),
        json!({
            "open_pbr": {"base_color": [0.8, 0.8, 0.8], "specular_weight": 0.0},
            "kata_toon": {
                "outline": {"mode": "hull", "unit": "screen_ratio", "width": 0.2, "color": [0, 0, 0], "lighting_mix": 0.0}
            }
        }),
    );
    let wedge_out = wedge_fixture
        .draw(&close_cam, &recipe, &options, &Frames::new())
        .expect("wedge");
    assert_eq!(
        count_outline_pixels(&wedge_out),
        0,
        "near-camera-axis hull normal must damp extrusion spike to 0 px"
    );
}

#[test]
fn ramp_mode_cast_shadow_tints_via_ramp_lut() {
    let sphere = uv_sphere_mesh(0.45, 32, 16, "material/recv");
    let caster = Mesh {
        positions: vec![[-0.6, 0.1, 0.8], [0.6, 0.1, 0.8], [-0.6, 0.6, 0.8], [0.6, 0.6, 0.8]].into(),
        indices: vec![[0, 1, 2], [2, 1, 3]].into(),
        normals: Some(vec![[0.0, 0.0, 1.0]; 4].into()),
        material: Some("material/caster".into()),
        ..Mesh::default()
    };
    let mut lut_pixels = Vec::with_capacity(64 * 4);
    for x in 0..64u16 {
        let r = u8::try_from(230 + (x * 25 + 31) / 63).expect("u8");
        let g = u8::try_from(100 + (x * 155 + 31) / 63).expect("u8");
        let b = u8::try_from(60 + (x * 195 + 31) / 63).expect("u8");
        lut_pixels.extend_from_slice(&[r, g, b, 255]);
    }
    let run_mode = |mode: &str| {
        let mut fixture = scene(&[("sphere", sphere.clone()), ("caster", caster.clone())]);
        fixture.images.insert(
            "image/warm_lut".into(),
            TextureData::Rgba8 {
                size: [64, 1],
                pixels: lut_pixels.clone(),
                color_space: ColorSpace::Srgb,
            },
        );
        fixture.materials.insert(
            "material/caster".into(),
            json!({
                "open_pbr": {"base_color": [0.2, 0.2, 0.2], "specular_weight": 0.0},
                "draw": {"cast_shadow": [0]}
            }),
        );
        fixture.materials.insert(
            "material/recv".into(),
            json!({
                "open_pbr": {"base_color": [1.0, 1.0, 1.0], "specular_weight": 0.0},
                "kata_toon": {"gi_equalization": 0.0, "ramp_texture": {"image": "image/warm_lut"}},
                "draw": {
                    "cast_shadow": false,
                    "receive_shadow": {"layer": 0, "weight": 1.0, "radius": 1.0, "bias": 0.25, "mode": mode}
                }
            }),
        );
        let cam = json!({"position": [0.0, -0.1, 3.0], "look_at": [0.0, 0.0, 0.0], "height": 1.4});
        let frames = Frames::from([("world".into(), [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])]);
        let recipe: Recipe = serde_json::from_value(json!({
            "shading": "hybrid",
            "lighting": {
                "lights": [{"frame": "world", "direction": [0.0, 0.35, 0.9367], "color": [1, 1, 1], "intensity": 1.0}],
                "ambient": {"color": [0, 0, 0], "intensity": 0.0},
                "time": 0,
                "seed": 0
            },
            "msaa": false,
            "shadows": {"resolution": 512, "layers": [{"caster_mask": 1}]}
        }))
        .expect("recipe");
        let mut options: Options = serde_json::from_str(OPTIONS).expect("options");
        options.size = [64, 64];
        fixture.draw(&cam, &recipe, &options, &frames).expect("render")
    };
    let mix_out = run_mode("mix");
    let ramp_out = run_mode("ramp");
    assert!(ramp_out.losses.is_empty(), "unexpected losses: {:?}", ramp_out.losses);
    let sphere_part = i32::try_from(mix_out.parts.iter().position(|n| n == "sphere").expect("sphere")).expect("fits");
    let shadow_y = (16..52)
        .find(|&y| {
            let idx = y * 64 + 32;
            mix_out.id[idx][0] == sphere_part && mix_out.linear[idx][0] < 0.85
        })
        .expect("expected cast shadow on visible front of sphere");
    let (mix_px, ramp_px) = (mix_out.linear[shadow_y * 64 + 32], ramp_out.linear[shadow_y * 64 + 32]);
    assert!(
        mix_px[2] >= mix_px[0] && ramp_px[0] > ramp_px[1] * 2.0 && ramp_px[1] > ramp_px[2] * 1.5,
        "ramp mode must tint cast shadow with warm LUT color instead of cool default shade: mix={mix_px:?}, ramp={ramp_px:?}"
    );
}

fn render_ramp_shadow_case(
    shader: &str,
    msaa: bool,
    radius: f32,
    size: [u32; 2],
    toon_cfg: &Value,
    with_sdf: bool,
) -> Output {
    let mut recv_wide = rect(-1.0, 1.0, 0.0);
    recv_wide.material = Some("material/recv".into());
    let mut cast_top = rect(-0.25, 0.25, 0.5);
    cast_top.positions = vec![[-0.25, 0.6, 0.5], [0.25, 0.6, 0.5], [-0.25, 1.6, 0.5], [0.25, 1.6, 0.5]].into();
    cast_top.material = Some("material/caster".into());

    let mut fixture = scene(&[("recv", recv_wide), ("caster", cast_top)]);
    if with_sdf {
        fixture.images.insert(
            "image/sdf".into(),
            TextureData::Rgba8 {
                size: [2, 2],
                pixels: vec![255; 2 * 2 * 4],
                color_space: ColorSpace::Linear,
            },
        );
    }
    fixture.materials.insert(
        "material/caster".into(),
        json!({
            "open_pbr": {"base_color": [0.2, 0.2, 0.2], "specular_weight": 0.0},
            "draw": {"cast_shadow": [0]}
        }),
    );
    fixture.materials.insert(
        "material/recv".into(),
        json!({
            "open_pbr": {"base_color": [1.0, 1.0, 1.0], "specular_weight": 0.0},
            "kata_toon": toon_cfg,
            "draw": {
                "cast_shadow": false,
                "receive_shadow": {"layer": 0, "weight": 1.0, "radius": radius, "bias": 0.25, "mode": "ramp"}
            }
        }),
    );
    let cam = json!({"position": [0.0, 0.5, 3.0], "look_at": [0.0, 0.5, 0.0], "height": 1.2});
    let frames = Frames::from([("world".into(), [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])]);
    let mut options: Options = serde_json::from_str(OPTIONS).expect("options");
    options.size = size;
    let recipe: Recipe = serde_json::from_value(json!({
        "shading": shader,
        "lighting": {
            "lights": [{"frame": "world", "direction": [0.0, 0.6, 0.8], "color": [1, 1, 1], "intensity": 1.0}],
            "ambient": {"color": [0, 0, 0], "intensity": 0.0},
            "time": 0,
            "seed": 0
        },
        "msaa": msaa,
        "shadows": {"resolution": 512, "layers": [{"caster_mask": 1}]}
    }))
    .expect("recipe");
    fixture.draw(&cam, &recipe, &options, &frames).expect("render")
}

fn max_rebound_u8(values: impl Iterator<Item = u8>) -> u8 {
    let mut min_seen = u8::MAX;
    let mut rebound = 0u8;
    for v in values {
        if v < min_seen {
            min_seen = v;
        } else {
            rebound = rebound.max(v - min_seen);
        }
    }
    rebound
}

#[test]
fn ramp_mode_cast_shadow_reaches_full_shade_on_hard_cel_step_sdf_and_wide_rows() {
    let shade = [0.1_f32, 0.2_f32, 0.6_f32];
    // Confirm debug.cast hits 1.0 occlusion at the sampled pixel (x=16, y=18) on receiver.
    let cast_dbg = render_ramp_shadow_case(
        "debug.cast",
        false,
        1.0,
        [32, 32],
        &json!({"shade_color": shade}),
        false,
    );
    let recv_part = i32::try_from(cast_dbg.parts.iter().position(|n| n == "recv").expect("recv")).expect("fits");
    let probe = 18 * 32 + 16;
    assert_eq!(cast_dbg.id[probe][0], recv_part, "probe pixel must lie on receiver");
    assert!(
        cast_dbg.linear[probe][0] > 0.99,
        "probe pixel must be fully occluded: {:?}",
        cast_dbg.linear[probe]
    );

    let cases: [(&str, &str, bool, Value, bool); 6] = [
        (
            "hybrid_hard_cel_no_msaa",
            "hybrid",
            false,
            json!({"shade_color": shade, "shading_toony": 1.0, "gi_equalization": 0.0}),
            false,
        ),
        (
            "hybrid_hard_cel_msaa",
            "hybrid",
            true,
            json!({"shade_color": shade, "shading_toony": 1.0, "gi_equalization": 0.0}),
            false,
        ),
        (
            "cel_hard_cel",
            "cel",
            false,
            json!({"shade_color": shade, "shading_toony": 1.0, "gi_equalization": 0.0}),
            false,
        ),
        (
            "zero_span_step_ramp",
            "hybrid",
            false,
            json!({
                "shade_color": shade,
                "gi_equalization": 0.0,
                "ramp": {
                    "interpolation": "step",
                    "stops": [{"at": 0.0, "color": "shade"}, {"at": 0.0, "color": "base"}]
                }
            }),
            false,
        ),
        (
            "sdf_hard_cel",
            "hybrid",
            false,
            json!({
                "shade_color": shade,
                "shading_toony": 1.0,
                "gi_equalization": 0.0,
                "reference_frame": "world",
                "shadow_threshold": {"image": "image/sdf"},
                "shadow_transition": {"width": 0.08}
            }),
            true,
        ),
        (
            "wide_regional_row",
            "hybrid",
            false,
            json!({
                "shade_color": shade,
                "gi_equalization": 0.0,
                "ramp_id": 1,
                "ramp": {
                    "stops": [{"at": -0.05, "color": "shade"}, {"at": 0.05, "color": "base"}],
                    "rows": {
                        "1": {"stops": [{"at": -0.5, "color": "shade"}, {"at": 0.5, "color": "base"}]}
                    }
                }
            }),
            false,
        ),
    ];

    for (label, shader, msaa, toon_cfg, with_sdf) in cases {
        let out = render_ramp_shadow_case(shader, msaa, 1.0, [32, 32], &toon_cfg, with_sdf);
        assert!(out.losses.is_empty(), "{label} unexpected losses: {:?}", out.losses);
        let px = out.linear[probe];
        let lit = out.linear[18 * 32 + 4];
        assert!(
            px[0] < 0.15 && px[1] < 0.25 && (px[2] - 0.6).abs() < 0.05,
            "{label} cast shadow must reach full shade_color {shade:?}, got {px:?}"
        );
        assert!(
            lit[0] > 0.95 && lit[1] > 0.95 && lit[2] > 0.95,
            "{label} unshadowed pixel must stay lit white, got {lit:?}"
        );
    }
}

#[test]
fn ramp_mode_cast_shadow_penumbra_is_monotonic_without_halo_under_msaa() {
    let shade = [0.1_f32, 0.2_f32, 0.6_f32];
    let step_zero = json!({
        "shade_color": shade,
        "gi_equalization": 0.0,
        "ramp": {
            "interpolation": "step",
            "stops": [{"at": 0.0, "color": "shade"}, {"at": 0.0, "color": "base"}]
        }
    });
    let cases: [(&str, &str, f32, Value); 8] = [
        (
            "hybrid_toony1_r25",
            "hybrid",
            2.5,
            json!({"shade_color": shade, "shading_toony": 1.0, "gi_equalization": 0.0}),
        ),
        (
            "hybrid_toony1_r15",
            "hybrid",
            1.5,
            json!({"shade_color": shade, "shading_toony": 1.0, "gi_equalization": 0.0}),
        ),
        (
            "cel_toony09_r25",
            "cel",
            2.5,
            json!({"shade_color": shade, "shading_toony": 0.9, "gi_equalization": 0.0}),
        ),
        (
            "cel_toony09_r15",
            "cel",
            1.5,
            json!({"shade_color": shade, "shading_toony": 0.9, "gi_equalization": 0.0}),
        ),
        (
            "cel_toony1_r25",
            "cel",
            2.5,
            json!({"shade_color": shade, "shading_toony": 1.0, "gi_equalization": 0.0}),
        ),
        (
            "cel_toony1_r15",
            "cel",
            1.5,
            json!({"shade_color": shade, "shading_toony": 1.0, "gi_equalization": 0.0}),
        ),
        ("step_zero_r25", "hybrid", 2.5, step_zero.clone()),
        ("step_zero_r15", "hybrid", 1.5, step_zero),
    ];

    for (label, shader, radius, toon_cfg) in cases {
        let out = render_ramp_shadow_case(shader, true, radius, [128, 128], &toon_cfg, false);
        assert!(out.losses.is_empty(), "{label} unexpected losses: {:?}", out.losses);
        let left_reb = max_rebound_u8((20..64).map(|x| out.color[72 * 128 + x][0]));
        let right_reb = max_rebound_u8((65..=108).rev().map(|x| out.color[72 * 128 + x][0]));
        let bottom_reb = max_rebound_u8((73..=110).rev().map(|y| out.color[y * 128 + 64][0]));
        assert_eq!(
            (left_reb, right_reb, bottom_reb),
            (0, 0, 0),
            "{label} cast shadow penumbra must stay strictly monotonic without halo rebound"
        );
        let core = out.color[72 * 128 + 64];
        let lit = out.color[72 * 128 + 20];
        assert!(
            (i32::from(core[0]) - 89).abs() <= 2
                && (i32::from(core[1]) - 124).abs() <= 2
                && (i32::from(core[2]) - 203).abs() <= 2,
            "{label} shadow core must reach shade_color sRGB [89,124,203], got {core:?}"
        );
        assert!(
            lit[0] >= 253 && lit[1] >= 253 && lit[2] >= 253,
            "{label} unshadowed region must remain white, got {lit:?}"
        );
    }
}

#[test]
fn ramp_mode_self_shadowing_sphere_has_zero_lit_hemisphere_stipple_under_msaa() {
    let sphere = uv_sphere_mesh(0.45, 32, 16, "material/recv");
    let shade = [0.1_f32, 0.2_f32, 0.6_f32];
    let light_dir = [0.0_f32, 0.35_f32, 0.9367_f32];
    let cam = json!({"position": [0.0, -0.1, 3.0], "look_at": [0.0, 0.0, 0.0], "height": 1.4});
    let frames = Frames::from([("world".into(), [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]])]);
    let mut options: Options = serde_json::from_str(OPTIONS).expect("options");
    options.size = [128, 128];

    for (label, shader, toony) in [
        ("hybrid_toony1", "hybrid", 1.0_f32),
        ("cel_toony09", "cel", 0.9_f32),
        ("cel_toony1", "cel", 1.0_f32),
    ] {
        let mut fixture = scene(&[("sphere", sphere.clone())]);
        fixture.materials.insert(
            "material/recv".into(),
            json!({
                "open_pbr": {"base_color": [1.0, 1.0, 1.0], "specular_weight": 0.0},
                "kata_toon": {"shade_color": shade, "shading_toony": toony, "gi_equalization": 0.0},
                "draw": {
                    "cast_shadow": [0],
                    "receive_shadow": {"layer": 0, "weight": 1.0, "radius": 1.5, "bias": 0.25, "mode": "ramp"}
                }
            }),
        );
        let recipe: Recipe = serde_json::from_value(json!({
            "shading": shader,
            "lighting": {
                "lights": [{"frame": "world", "direction": light_dir, "color": [1, 1, 1], "intensity": 1.0}],
                "ambient": {"color": [0, 0, 0], "intensity": 0.0},
                "time": 0,
                "seed": 0
            },
            "msaa": true,
            "shadows": {"resolution": 512, "layers": [{"caster_mask": 1}]}
        }))
        .expect("recipe");
        let out = fixture.draw(&cam, &recipe, &options, &frames).expect("render");
        assert!(out.losses.is_empty(), "{label} unexpected losses: {:?}", out.losses);

        let mut lit_checked = 0usize;
        let mut stippled = 0usize;
        for y in 1..127 {
            for x in 1..127 {
                let idx = y * 128 + x;
                let interior = out.id[idx][0] == 0
                    && out.id[idx - 1][0] == 0
                    && out.id[idx + 1][0] == 0
                    && out.id[idx - 128][0] == 0
                    && out.id[idx + 128][0] == 0;
                if !interior {
                    continue;
                }
                let n = out.normal[idx];
                let ndl: f32 = n.iter().zip(light_dir).map(|(a, b)| a * b).sum();
                if ndl > 0.25 {
                    lit_checked += 1;
                    if out.color[idx][0] < 250 {
                        stippled += 1;
                    }
                }
            }
        }
        assert!(
            lit_checked > 3000,
            "{label} expected >3000 lit interior pixels, got {lit_checked}"
        );
        assert_eq!(
            stippled, 0,
            "{label} curved self-shadowing sphere must have 0 stippled front-lit pixels under msaa"
        );
    }
}

#[test]
fn slope_biased_shadow_has_zero_acne_on_smooth_sphere() {
    let sphere = uv_sphere_mesh(0.45, 32, 16, "material/recv");
    let mut self_fixture = scene(&[("sphere", sphere)]);
    self_fixture.materials.insert(
        "material/recv".into(),
        json!({
            "open_pbr": {"base_color": [1.0, 1.0, 1.0], "specular_weight": 0.0},
            "draw": {
                "cast_shadow": [0],
                "receive_shadow": {"layer": 0, "weight": 1.0, "radius": 1.0, "bias": 0.25, "mode": "ramp"}
            }
        }),
    );
    let cam = json!({"position": [0.0, 0.0, 3.0], "look_at": [0.0, 0.0, 0.0], "height": 1.4});
    let recipe: Recipe = serde_json::from_value(json!({
        "shading": "debug.cast",
        "lighting": {
            "lights": [{"frame": "camera", "direction": [0.2, 0.2, 0.959], "color": [1, 1, 1], "intensity": 1.0}],
            "ambient": {"color": [0, 0, 0], "intensity": 0.0},
            "time": 0,
            "seed": 0
        },
        "msaa": false,
        "shadows": {"resolution": 512, "layers": [{"caster_mask": 1}]}
    }))
    .expect("recipe");
    let mut options: Options = serde_json::from_str(OPTIONS).expect("options");
    options.size = [64, 64];
    let acne_check = self_fixture
        .draw(&cam, &recipe, &options, &Frames::new())
        .expect("acne");
    let mut acne_px = 0usize;
    for y in 24..40 {
        for x in 24..40 {
            if acne_check.id[y * 64 + x][0] == 0 && acne_check.linear[y * 64 + x][0] > 0.05 {
                acne_px += 1;
            }
        }
    }
    assert_eq!(
        acne_px, 0,
        "slope-scaled shadow bias must prevent self-shadow acne on smooth sphere"
    );
}

fn heavy_22_texture_material(shade_filter: &str) -> Value {
    json!({
        "open_pbr": {
            "base_color": {"image": "image/t00_base"},
            "specular_roughness": {"image": "image/t02_rough"},
            "base_metalness": {"image": "image/t03_metal"},
            "geometry_normal": {"image": "image/t04_normal"},
            "emission_color": {"image": "image/t05_emit"},
            "emission_luminance": 0.0
        },
        "kata_toon": {
            "shade_color": {"image": "image/t06_shade", "sampler": {"magFilter": shade_filter, "minFilter": shade_filter}},
            "mid_color": {"image": "image/t07_mid"},
            "ramp_id": {"image": "image/t08_ramp_id"},
            "ramp_texture": {"image": "image/t09_ramp_lut"},
            "occlusion": {"image": "image/t10_ao"},
            "occlusion_shadow_bias": {"image": "image/t11_ao_bias"},
            "shading_shift": {"image": "image/t12_shift"},
            "matcap": {"image": "image/t13_matcap"},
            "matcap_mask": {"image": "image/t14_matcap_mask"},
            "rim": {"color": {"image": "image/t15_rim"}},
            "outline": {
                "mode": "hull",
                "width": 1.0,
                "width_texture": {"image": "image/t16_out_w"},
                "color": {"image": "image/t17_out_c"}
            },
            "shadow_threshold": {"image": "image/t18_sdf"},
            "shadow_threshold_mask": {"image": "image/t19_sdf_mask"},
            "specular_band": {
                "strength": {"image": "image/t20_spec_str"},
                "width": {"image": "image/t01_spec_w"},
                "color": {"image": "image/t21_spec_col"}
            }
        }
    })
}

#[test]
fn shared_sampler_pool_supports_22_distinct_textures_simultaneously() {
    let mut m_left = rect(-1.0, 0.0, 0.0);
    m_left.material = Some("material/full_a".into());
    let mut m_right = rect(0.0, 1.0, 0.0);
    m_right.material = Some("material/full_b".into());
    let mut fixture = scene(&[("left", m_left), ("right", m_right)]);
    let tex_names = [
        "image/t00_base",
        "image/t01_spec_w",
        "image/t02_rough",
        "image/t03_metal",
        "image/t04_normal",
        "image/t05_emit",
        "image/t06_shade",
        "image/t07_mid",
        "image/t08_ramp_id",
        "image/t09_ramp_lut",
        "image/t10_ao",
        "image/t11_ao_bias",
        "image/t12_shift",
        "image/t13_matcap",
        "image/t14_matcap_mask",
        "image/t15_rim",
        "image/t16_out_w",
        "image/t17_out_c",
        "image/t18_sdf",
        "image/t19_sdf_mask",
        "image/t20_spec_str",
        "image/t21_spec_col",
    ];
    for (i, name) in tex_names.iter().enumerate() {
        let pixels = match *name {
            "image/t06_shade" => vec![255, 0, 0, 255, 0, 0, 255, 255],
            "image/t04_normal" => vec![128, 128, 255, 255, 128, 128, 255, 255],
            "image/t08_ramp_id" => vec![0, 0, 0, 255, 0, 0, 0, 255],
            _ => {
                let v = u8::try_from(180 + (i % 70)).expect("u8");
                vec![v, v, v, 255, v, v, v, 255]
            }
        };
        fixture.images.insert(
            (*name).into(),
            TextureData::Rgba8 {
                size: [2, 1],
                pixels,
                color_space: ColorSpace::Linear,
            },
        );
    }
    fixture
        .materials
        .insert("material/full_a".into(), heavy_22_texture_material("nearest"));
    fixture
        .materials
        .insert("material/full_b".into(), heavy_22_texture_material("linear"));

    let cam = json!({"position": [0, 0.5, 3], "look_at": [0, 0.5, 0], "height": 1.5});
    let mut options: Options = serde_json::from_str(OPTIONS).expect("options");
    options.size = [32, 16];
    let out = fixture
        .draw(&cam, &dir_recipe("hybrid", [0.0, 0.0, 1.0]), &options, &Frames::new())
        .expect("22-texture render");
    assert!(out.losses.is_empty(), "losses: {:?}", out.losses);
    assert!(out.missing.is_empty(), "missing: {:?}", out.missing);
    assert!(out.pixels[0] > 0 && out.pixels[1] > 0);

    // Verify per-material sampler switch on shade_color (nearest on left vs linear on right).
    let dbg = fixture
        .draw(
            &cam,
            &dir_recipe("debug.shade", [0.0, 0.0, 1.0]),
            &options,
            &Frames::new(),
        )
        .expect("debug.shade");
    let left_blended = (0..16)
        .filter(|&x| {
            let px = dbg.linear[8 * 32 + x];
            dbg.id[8 * 32 + x][0] == 0 && px[0] > 0.05 && px[2] > 0.05
        })
        .count();
    let right_blended = (16..32)
        .filter(|&x| {
            let px = dbg.linear[8 * 32 + x];
            dbg.id[8 * 32 + x][0] == 1 && px[0] > 0.05 && px[2] > 0.05
        })
        .count();
    assert_eq!(left_blended, 0, "nearest shade_color on left must not blend red/blue");
    assert!(right_blended > 0, "linear shade_color on right must blend red/blue");
}

#[test]
fn present_tone_map_curves_compress_hdr_monotonically_and_deterministically() {
    let mut left = rect(-1.0, 0.0, 0.0);
    left.material = Some("material/hdr2".into());
    let mut right = rect(0.0, 1.0, 0.0);
    right.material = Some("material/hdr6".into());
    let mut fixture = scene(&[("left", left), ("right", right)]);
    fixture.materials.insert(
        "material/hdr2".into(),
        json!({"open_pbr": {"base_color": [0.0, 0.0, 0.0], "emission_color": [1.0, 0.8, 0.6], "emission_luminance": 2.0}}),
    );
    fixture.materials.insert(
        "material/hdr6".into(),
        json!({"open_pbr": {"base_color": [0.0, 0.0, 0.0], "emission_color": [1.0, 0.8, 0.6], "emission_luminance": 6.0}}),
    );
    let cam = json!({"position": [0, 0.5, 3], "look_at": [0, 0.5, 0], "height": 1.5});
    let mut options: Options = serde_json::from_str(OPTIONS).expect("options");
    options.size = [32, 16];

    let draw_tm = |mode: &str| {
        let recipe: Recipe = serde_json::from_value(json!({
            "shading": "hybrid",
            "msaa": false,
            "present": {"tone_map": mode}
        }))
        .expect("recipe");
        fixture.draw(&cam, &recipe, &options, &Frames::new()).expect("render")
    };

    let none = draw_tm("none");
    let none_p = none.present();
    assert_eq!(none_p[8 * 32 + 8][0], 255);
    assert_eq!(none_p[8 * 32 + 24][0], 255);

    for mode in ["aces", "neutral", "reinhard"] {
        let first = draw_tm(mode);
        let second = draw_tm(mode);
        let p1 = first.present();
        let p2 = second.present();
        assert_eq!(p1.as_ref(), p2.as_ref(), "{mode} must be deterministic");
        let lo = p1[8 * 32 + 8][0];
        let hi = p1[8 * 32 + 24][0];
        assert!(
            lo > 180 && hi > lo,
            "{mode} must separate HDR 2.0 ({lo}) < HDR 6.0 ({hi})"
        );
    }
}
