//! Pins the single-pass renderer's camera, clay, toon, ID and crop output so later passes can be compared with it.

mod common;
use common::{OPTIONS, RECIPE, quad, render, scene};
use kata_view::{Options, Output, Recipe};
use serde_json::{Value, json};

/// The bundled clay colour, 0.62, fully lit and lit at 0.2 over ambient 0.2, in sRGB.
const CLAY: u8 = 206;
const DIM: u8 = 130;
const CENTER: usize = 3 * 8 + 3;

fn draw(material: Option<Value>, recipe: &str, options: &str) -> Output {
    let mut mesh = quad(0.);
    mesh.material = material.as_ref().map(|_| "material/m".into());
    let mut fixture = scene(&[("quad", mesh)]);
    fixture.materials.extend(material.map(|m| ("material/m".into(), m)));
    render(
        &fixture,
        &serde_json::from_str::<Recipe>(recipe).expect("recipe"),
        &serde_json::from_str::<Options>(options).expect("options"),
    )
    .expect("render")
}

fn toon(shade: [f32; 3]) -> Value {
    json!({"kata_toon":{"shade_color":shade}})
}

fn light(direction: &str) -> String {
    OPTIONS.replace(r#""direction": [0, 0, 1]"#, &format!(r#""direction": {direction}"#))
}

fn close(actual: [u8; 4], expected: [u8; 4]) {
    assert!(
        actual.iter().zip(expected).all(|(a, e)| a.abs_diff(e) <= 1),
        "{actual:?} != {expected:?}"
    );
}

#[test]
fn clay_is_the_clay_colour_lit_by_the_lights() {
    close(
        draw(None, r#"{"shading": "clay"}"#, OPTIONS).color[CENTER],
        [CLAY, CLAY, CLAY, 255],
    );
    let dim = OPTIONS.replace(r#""intensity": 1.0"#, r#""intensity": 0.2"#);
    close(
        draw(None, r#"{"shading": "clay"}"#, &dim).color[CENTER],
        [DIM, DIM, DIM, 255],
    );
}

#[test]
fn a_toon_material_blends_from_its_shade_colour_to_the_base_with_the_light() {
    let shade = [0.0, 0.0, 1.0];
    for (direction, expected) in [
        ("[0, 0, 1]", [187, 187, 187]),
        ("[0, 0, -1]", [0, 0, 255]),
        ("[1, 0, 0]", [137, 137, 225]),
    ] {
        close(
            draw(Some(toon(shade)), RECIPE, &light(direction)).color[CENTER],
            [expected[0], expected[1], expected[2], 255],
        );
    }
}

#[test]
fn ids_are_pinned() {
    let full = draw(None, RECIPE, OPTIONS);
    assert_eq!(full.pixels, [32]);
    assert_eq!(full.id[CENTER], [0, 1]);
    assert_eq!(full.id[0], [-1, -1]);
}
