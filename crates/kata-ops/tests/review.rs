use kata_model::{Mesh, PartTree};
use kata_ops::View;
use kata_ops::review::{Request, review};
use serde_json::{Value, json};

const GRID: u16 = 60;
const HALF: f32 = 0.02;

/// A 40 mm square of face with a 3 mm bump, pushed toward the camera by `push` metres in a 6 mm bump at the centre.
fn face(push: f32) -> Mesh {
    let coordinate = |step: u16| f32::from(step).mul_add(2.0 / f32::from(GRID), -1.0) * HALF;
    let bump = |r2: f32, width: f32| (-r2 / (2.0 * width * width)).exp();
    let mut positions = Vec::new();
    for row in 0..=GRID {
        for column in 0..=GRID {
            let (x, y) = (coordinate(column), coordinate(row));
            let r2 = x.mul_add(x, y * y);
            positions.push([x, y, push.mul_add(bump(r2, 0.003), 0.003 * bump(r2, 0.008))]);
        }
    }
    let at = |row: u16, column: u16| u32::from(row) * (u32::from(GRID) + 1) + u32::from(column);
    let mut indices = Vec::new();
    for row in 0..GRID {
        for column in 0..GRID {
            indices.push([at(row, column), at(row, column + 1), at(row + 1, column)]);
            indices.push([at(row + 1, column), at(row, column + 1), at(row + 1, column + 1)]);
        }
    }
    Mesh {
        positions: positions.into(),
        indices: indices.into(),
        ..Mesh::default()
    }
}

/// A brow-shaped bar, 10 mm by 4 mm, `lift` metres up.
fn brow(lift: f32) -> Mesh {
    let (x0, x1, y0, y1) = (-0.015, -0.005, 0.008 + lift, 0.012 + lift);
    Mesh {
        positions: [[x0, y0, 0.01], [x1, y0, 0.01], [x0, y1, 0.01], [x1, y1, 0.01]].into(),
        indices: [[0, 1, 2], [2, 1, 3]].into(),
        ..Mesh::default()
    }
}

fn head(push: f32, lift: Option<f32>) -> PartTree {
    let mut tree = PartTree::default();
    tree.parts.insert("head.face".parse().expect("path"), face(push));
    if let Some(lift) = lift {
        tree.parts.insert("brow.L".parse().expect("path"), brow(lift));
    }
    tree
}

fn request<'a>(reference: &'a PartTree, views: &'a [View]) -> Request<'a> {
    Request {
        reference: Some(reference),
        views: Some(views),
        size: Some([1024, 1024]),
        ..Request::default()
    }
}

fn metric<'a>(data: &'a Value, feature: &str) -> &'a Value {
    &data["views"][0]["features"][feature]
}

#[test]
fn a_tenth_of_a_millimetre_is_found_with_its_sign_and_size() {
    let views = [View::default()];
    let reference = head(0.0, Some(0.0));
    let fit = head(0.0001, Some(0.0001));
    let (_, data) = review(&fit, &request(&reference, &views)).expect("review");
    let face = metric(&data, "face");
    let worst = face["worst"]["dz_mm"].as_f64().expect("a worst pixel");
    assert!(
        (0.095..=0.1005).contains(&worst),
        "the nose-bridge push reads {worst} mm"
    );
    assert!(face["dz_median_mm"].as_f64().expect("median").abs() < 0.01);
    assert!(face["iou"].as_f64().expect("iou") > 0.99);
    let shift = metric(&data, "brow.L")["centroid_shift_mm"]
        .as_array()
        .expect("shift")
        .clone();
    let (dx, dy) = (shift[0].as_f64().expect("x"), shift[1].as_f64().expect("y"));
    assert!(dx.abs() < 0.04, "{dx}");
    assert!((dy - 0.1).abs() < 0.04, "the brow lift reads {dy} mm");
    assert_eq!(face["worst"]["target"]["part"], "head.face");
    assert!(face["worst"]["point"].as_array().is_some_and(|point| point.len() == 3));
}

#[test]
fn identical_characters_differ_by_nothing_and_a_missing_reference_feature_is_unknown() {
    let views = [View::default()];
    let same = head(0.0, Some(0.0));
    let (_, data) = review(&same, &request(&same, &views)).expect("review");
    let face = metric(&data, "face");
    assert_eq!(face["dz_abs_p95_mm"], 0.0);
    assert_eq!(metric(&data, "brow.L")["centroid_shift_mm"], json!([0.0, 0.0]));
    assert_eq!(metric(&data, "brow.L")["iou"], 1.0);
    let bare = head(0.0, None);
    let (_, data) = review(&same, &request(&bare, &views)).expect("review");
    let brow = metric(&data, "brow.L");
    assert_eq!(brow["status"], "unknown");
    assert!(brow["reason"].as_str().is_some_and(|reason| reason.contains("brow.L")));
    assert_eq!(metric(&data, "iris.L")["status"], "unknown");
}

#[test]
fn a_review_is_one_sheet_of_relief_depth_on_a_fixed_scale_and_features() {
    let views = [View::default()];
    let reference = head(0.0, Some(0.0));
    let fit = head(0.0005, Some(0.0));
    let png = |bytes: &[u8]| image::load_from_memory(bytes).expect("png").to_rgba8();
    let (coarse, data) = review(&fit, &request(&reference, &views)).expect("review");
    let (fine, _) = review(
        &fit,
        &Request {
            scale: Some(0.2),
            ..request(&reference, &views)
        },
    )
    .expect("review");
    let depth = |bytes: &[u8]| *png(bytes).get_pixel(1024 + 512, 512);
    assert_ne!(
        depth(&coarse),
        depth(&fine),
        "a finer scale colours the same 0.5 mm further toward the end colour"
    );
    assert_eq!(png(&coarse).width(), 3 * 1024);
    assert_eq!(data["views"][0]["depth"]["scale_mm"], 1.0);
    let alone = review(
        &fit,
        &Request {
            reference: None,
            ..request(&reference, &views)
        },
    )
    .expect("a single model has a review too");
    assert_eq!(png(&alone.0).width(), 1024);
}
