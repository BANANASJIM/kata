use kata_face::paint::bake;
use kata_model::{Anchor, Mesh};
use serde_json::json;

#[test]
fn the_lid_follows_the_peak_but_the_chord_joins_the_corners() {
    let mesh = Mesh {
        positions: vec![[-1., 0., 0.], [1., 0., 0.], [0., 1., 0.]].into(),
        indices: vec![[0, 1, 2]].into(),
        landmarks: [0, 2, 1]
            .into_iter()
            .enumerate()
            .map(|(i, corner)| {
                let mut barycentric = [0.; 3];
                barycentric[corner] = 1.;
                (format!("lid.{i}"), Anchor { face: 0, barycentric })
            })
            .collect(),
        ..Mesh::default()
    };
    let stroke = |chord, color| json!({"name":"line", "curves":["lid"], "points":[[0,0,0.1],[1,0,0.1]], "color":color, "chord":chord});
    let red = [255, 0, 0, 255];
    let blue = [0, 0, 255, 255];
    let spec = json!({"size":[21,11], "base":[0,0,0,0], "strokes":[stroke(false,red),stroke(true,blue)]});
    let (uv, image) = bake(&mesh, &serde_json::from_value(spec).expect("valid paint")).expect("bake");
    assert!(uv[2][1] < uv[0][1]);
    let pixels = image::load_from_memory(&image.data).expect("PNG").into_rgba8();
    assert_eq!(pixels.get_pixel(10, 0).0, red);
    assert_eq!(pixels.get_pixel(10, 5).0, [0; 4]);
    assert_eq!(pixels.get_pixel(10, 10).0, blue);
}
