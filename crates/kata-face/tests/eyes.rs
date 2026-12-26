use std::collections::BTreeMap;

use glam::{DVec2, DVec3};
use kata_face::eyes::{
    build::{self, Context, Selection},
    lids::Lids,
};
use kata_model::{Anchor, Mesh};
use serde_json::json;

const COLUMNS: u32 = 48;
const ROWS: u32 = 44;
// Half the columns and rows of cells an eye opening removes, and the row of its center.
const HALF: [u32; 2] = [4, 2];
const EYE_ROW: u32 = 24;

/// The front of an egg, mirrored about x = 0, with two elliptic eye openings.
fn mask() -> Mesh {
    let vertex = |i: u32, j: u32| j * (COLUMNS + 1) + i;
    let eyes = [("R", 15, ["outer", "inner"]), ("L", 33, ["inner", "outer"])];
    let mut positions = Vec::new();
    for j in 0..=ROWS {
        for i in 0..=COLUMNS {
            let mut at = DVec2::new(i.into(), j.into());
            for (_, column, _) in eyes {
                let (center, half) = (
                    DVec2::new(column.into(), EYE_ROW.into()),
                    glam::UVec2::from(HALF).as_dvec2(),
                );
                let out = (at - center) / half;
                if out.abs().max_element().to_bits() == 1f64.to_bits() {
                    at = center + half * out.normalize();
                }
            }
            let turn = (2. * at / DVec2::new(COLUMNS.into(), ROWS.into()) - 1.) * 85f64.to_radians();
            let (across, up) = (DVec2::from_angle(turn.x), DVec2::from_angle(turn.y));
            let p = DVec3::new(across.y * up.x, up.y, across.x * up.x) * DVec3::new(0.075, 0.07, 0.08);
            positions.push(p.as_vec3().to_array());
        }
    }
    let open = |i: u32, j: u32| {
        (EYE_ROW - HALF[1]..EYE_ROW + HALF[1]).contains(&j)
            && eyes
                .iter()
                .any(|&(_, column, _)| (column - HALF[0]..column + HALF[0]).contains(&i))
    };
    let mut indices = Vec::new();
    for (i, j) in (0..ROWS)
        .flat_map(|j| (0..COLUMNS).map(move |i| (i, j)))
        .filter(|&(i, j)| !open(i, j))
    {
        let [a, b, c, d] = [vertex(i, j), vertex(i + 1, j), vertex(i + 1, j + 1), vertex(i, j + 1)];
        indices.extend([[a, b, c], [a, c, d]]);
    }
    let mut landmarks = BTreeMap::new();
    for (side, column, names) in eyes {
        for (name, i) in names.into_iter().zip([column - HALF[0], column + HALF[0]]) {
            let corner = vertex(i, EYE_ROW);
            let face = indices
                .iter()
                .position(|tri| tri.contains(&corner))
                .expect("a rim face");
            landmarks.insert(
                format!("eye.{side}.{name}"),
                Anchor {
                    face: u32::try_from(face).expect("a small mesh"),
                    barycentric: indices[face].map(|v| f32::from(u8::from(v == corner))),
                },
            );
        }
    }
    Mesh {
        positions: positions.into(),
        polygon_sizes: Some(vec![4; indices.len() / 2].into()),
        indices: indices.into(),
        landmarks,
        ..Mesh::default()
    }
}

const fn empty_context(skeleton: Option<kata_model::Skeleton>) -> Context {
    Context {
        supports: BTreeMap::new(),
        skeleton,
        joints: BTreeMap::new(),
    }
}

fn morph<'a>(mesh: &'a Mesh, name: &str) -> &'a [[f32; 3]] {
    &mesh.morphs.iter().find(|(n, _)| n == name).expect(name).1.positions
}

#[test]
fn each_state_is_one_morph_per_eye_and_the_pair_an_expression() {
    let (rigged, _, found) =
        build::rig(mask(), empty_context(None), None, None, &Lids::new()).expect("a face is enough");
    assert!(
        rigged
            .morphs
            .iter()
            .all(|(name, _)| name.rsplit('.').next().is_some_and(|side| side == "L" || side == "R"))
    );
    let reached = |name: &str| -> Vec<f32> {
        morph(&rigged, name)
            .iter()
            .zip(rigged.positions.iter())
            .filter(|(d, _)| d.iter().any(|v| v.abs() > 0.))
            .map(|(_, p)| p[0])
            .collect()
    };
    for state in ["eye.blink", "eye.blink_arc", "eye.smile", "eye.wide"] {
        let [left, right] = ["L", "R"].map(|side| reached(&format!("{state}.{side}")));
        assert!(!left.is_empty() && left.iter().all(|&x| x >= -1e-4), "{state}.L");
        assert!(!right.is_empty() && right.iter().all(|&x| x <= 1e-4), "{state}.R");
        let both = ["L", "R"].map(|side| (format!("{state}.{side}"), 1.));
        assert_eq!(found.expressions[state], both);
    }
    let half = &found.expressions["eye.half"];
    assert_eq!(half.iter().map(|(_, w)| *w).collect::<Vec<_>>(), [0.5, 0.5, 1., 1.]);
}

#[test]
fn lids_meet_on_the_line_drawn_for_them() {
    let face = mask();
    let rim = kata_face::eyes::opening::openings(&face).expect("openings");
    let at = |v: usize| face.positions[v];
    let (inner, outer) = (at(rim[0].upper[0]), at(*rim[0].upper.last().expect("a corner")));
    // Off the corners and slanted, so a lid that kept its corners or closed at a share of the opening would miss it.
    let y = |x: f32| ((x - inner[0]) / (outer[0] - inner[0])).mul_add(0.002, inner[1] - 0.001);
    let line = [inner[0], outer[0]].map(|x| vec![f64::from(x), f64::from(y(x))]);
    let lids: Lids = serde_json::from_value(json!({"eye.blink": line, "eye.smile": null})).expect("lids");
    let (rigged, _, _) = build::rig(face.clone(), empty_context(None), None, None, &lids).expect("eye rig");
    assert!(rigged.morphs.iter().all(|(name, _)| !name.starts_with("eye.smile")));
    for (side, sign) in [(0, 1.), (1, -1.)] {
        let closed = |v: usize| {
            let d = morph(&rigged, if side == 0 { "eye.blink.L" } else { "eye.blink.R" })[v];
            [0, 1, 2].map(|k| rigged.positions[v][k] + d[k])
        };
        for lid in [&rim[side].upper, &rim[side].lower] {
            for &v in lid {
                let p = closed(v);
                assert!((p[1] - y(sign * p[0])).abs() < 1e-5, "vertex {v} closes at {p:?}");
            }
        }
        // At any place across, both lids are at one depth.
        let upper: Vec<_> = rim[side].upper.iter().map(|&v| closed(v)).collect();
        for p in rim[side].lower.iter().map(|&v| closed(v)) {
            let depth = upper
                .windows(2)
                .find(|pair| (pair[0][0] - p[0]) * (pair[1][0] - p[0]) <= 0.)
                .map(|pair| pair[0][2] + (pair[1][2] - pair[0][2]) * (p[0] - pair[0][0]) / (pair[1][0] - pair[0][0]))
                .expect("a stretch of the upper lid over it");
            // Straight stretches between points as far apart as here differ by this much on their own.
            assert!(
                (depth - p[2]).abs() < 2.5e-4,
                "the lids leave a slit of {} at {p:?}",
                depth - p[2]
            );
        }
    }
}

#[test]
fn a_line_far_from_the_eye_or_backwards_is_refused() {
    let refused = |lids: serde_json::Value| {
        let lids: Lids = serde_json::from_value(lids).expect("lids");
        build::rig(mask(), empty_context(None), None, None, &lids)
            .err()
            .expect("refused")
            .to_string()
    };
    assert!(refused(json!({"eye.blink": [[20., 76.], [50., 76.]]})).contains("metres"));
    let far = refused(json!({"eye.blink": {"upper": [[0.05, 0.01], [0.03, 0.01]]}}));
    assert!(far.contains("inner corner to the outer"), "{far}");
}

/// Where a rim vertex of the left eye is in some mix of morphs.
fn posed(mesh: &Mesh, mix: &[(&str, f32)], v: usize) -> DVec3 {
    let rest = DVec3::from(mesh.positions[v].map(f64::from));
    mix.iter().fold(rest, |p, (name, weight)| {
        p + DVec3::from(morph(mesh, name)[v].map(|d| f64::from(weight * d)))
    })
}

fn rigged(face: Mesh, design: &serde_json::Value, lids: &serde_json::Value) -> (Mesh, build::Rigged) {
    let lids: Lids = serde_json::from_value(lids.clone()).expect("lids");
    let (mesh, _, found) = build::rig(face, empty_context(None), None, Some(design), &lids).expect("eye rig");
    (mesh, found)
}

#[test]
fn the_lids_turn_about_the_ball_and_stay_out_of_it_on_the_way() {
    // Both states meet on one line high up, so the lower lid goes far.
    let line = json!([[0.0235, 0.010], [0.037, 0.016], [0.0525, 0.010]]);
    // Nothing of the eye comes near the lids, so only the ball decides how far forward they are.
    let deep = json!({"iris_depth": 0.3, "sclera_depth": 0.35});
    let (mesh, found) = rigged(mask(), &deep, &json!({"eye.blink": line, "eye.smile": line}));
    let radius = found.report["design"]["anatomy"]["lid_radius"]
        .as_f64()
        .expect("a radius");
    let hinge = mesh
        .vertex_column("hinge")
        .and_then(kata_model::Attribute::as_floats)
        .expect("hinges");
    for eye in kata_face::eyes::opening::openings(&mesh).expect("openings") {
        let center = |v: usize| {
            let arm: [f32; 3] = hinge[3 * v..3 * v + 3].try_into().expect("three numbers");
            posed(&mesh, &[], v) + DVec3::from(arm.map(f64::from))
        };
        let middle = center(eye.upper[0]);
        let side = eye.side;
        let [smile, blink, arc] = ["smile", "blink", "blink_arc"].map(|name| format!("eye.{name}.{side}"));
        let far = |p: DVec3| (p - middle).length() / eye.width;
        for v in eye.ring() {
            assert!(center(v).distance(middle) < 1e-6, "one ball for the whole rim");
            assert!(center(v).z < posed(&mesh, &[], v).z, "and behind it");
            for way in [
                posed(&mesh, &[(&smile, 0.5)], v),
                posed(&mesh, &[(&blink, 0.5), (&arc, 1.)], v),
                posed(&mesh, &[(&blink, 1.)], v),
            ] {
                assert!(far(way) > radius - 2e-3, "{side} goes through the ball at {way:?}");
            }
        }
        // The smile has to end further forward to pass outside the ball. The blink goes there by its arc.
        let middle = eye.upper[eye.upper.len() / 2];
        let [smiled, blinked] = [&smile, &blink].map(|name| posed(&mesh, &[(name, 1.)], middle));
        assert!(smiled.z > blinked.z + 5e-4, "{smiled:?} {blinked:?}");
    }
}

#[test]
fn lines_for_one_eye_with_depth_and_halfway_are_each_followed() {
    let face = mask();
    let rim = kata_face::eyes::opening::openings(&face).expect("openings");
    let [left, right] = [0, 1].map(|i| {
        let ends = [rim[i].upper[0], *rim[i].upper.last().expect("a corner")];
        ends.map(|v| face.positions[v].map(f64::from))
    });
    let line = |ends: [[f64; 3]; 2], up: f64| ends.map(|p| vec![p[0], p[1] + up]).to_vec();
    let deep = left.map(|p| vec![p[0], p[1], p[2] + 0.004]).to_vec();
    let lids = json!({
        "eye.blink": line(left, -0.001), "eye.blink.R": line(right, 0.001), "eye.half": line(left, 0.0005), "deep": deep,
    });
    let (mesh, found) = rigged(face, &json!({}), &lids);
    let v = rim[0].upper[rim[0].upper.len() / 2];
    let w = rim[1].upper[rim[1].upper.len() / 2];
    let share = (posed(&mesh, &[], v).x - left[0][0]) / (left[1][0] - left[0][0]);
    let on = |k: usize| share.mul_add(left[1][k] - left[0][k], left[0][k]);
    assert!((posed(&mesh, &[("eye.blink.L", 1.)], v).y - (on(1) - 0.001)).abs() < 1e-5);
    assert!((posed(&mesh, &[("eye.blink.R", 1.)], w).y - (on(1) + 0.001)).abs() < 1e-5);
    let way = posed(&mesh, &[("eye.blink.L", 0.5), ("eye.blink_arc.L", 1.)], v);
    assert!((way.y - (on(1) + 0.0005)).abs() < 1e-5, "{way:?}");
    let end = posed(&mesh, &[("deep.L", 1.)], v);
    assert!((end.z - (on(2) + 0.004)).abs() < 1e-5, "{end:?}");
    // The report has each the way it was given, and the state is an expression whatever its name.
    assert!(found.report["lids"]["deep"][0].as_array().is_some_and(|p| p.len() == 3));
    assert!(
        found.report["lids"]["eye.blink.R"][0][0]
            .as_f64()
            .is_some_and(|x| x < 0.)
    );
    assert_eq!(found.expressions["deep"].len(), 2);
}

#[test]
fn a_default_state_leaves_the_corners_gently() {
    let (mesh, _) = rigged(mask(), &json!({}), &json!({}));
    let eye = &kata_face::eyes::opening::openings(&mesh).expect("openings")[0];
    let rise = |i: usize| f64::from(morph(&mesh, "eye.wide.L")[eye.upper[i]][1]);
    let open = |i: usize| f64::from(mesh.positions[eye.upper[i]][1] - mesh.positions[eye.lower[i]][1]);
    let middle = eye.upper.len() / 2;
    assert!(rise(0).abs() < 1e-7);
    assert!(rise(1) / open(1) < 0.8 * rise(middle) / open(middle));
}

#[test]
fn the_lids_follow_as_far_as_the_eye_turns() {
    let up = |degrees: f64, anatomy: &serde_json::Value| {
        let mut design = json!({"turn_deg": degrees});
        if anatomy.is_null() {
            design["anatomy"] = json!(null);
        }
        let (mesh, _) = rigged(mask(), &design, &json!({}));
        let eye = &kata_face::eyes::opening::openings(&mesh).expect("openings")[0];
        f64::from(morph(&mesh, "eye.look_up.L")[eye.upper[eye.upper.len() / 2]][1])
    };
    // Over a white that stays, and with one that turns.
    for anatomy in [json!({}), json!(null)] {
        let share = up(5., &anatomy) / up(15., &anatomy);
        let turned = 5f64.to_radians().sin() / 15f64.to_radians().sin();
        assert!((share - turned).abs() < 0.02, "{share}");
    }
}

#[test]
fn lids_that_meet_over_a_forward_iris_make_room_for_it() {
    let far = json!({"iris_depth": 0.0, "turn_deg": 25, "anatomy": {"iris_flatten": 0.0, "yaw_track": 0.0}});
    let (_, found) = rigged(mask(), &far, &json!({}));
    let effects = found.report["readings"]["effects"].as_array().expect("effects");
    assert!(
        effects
            .iter()
            .any(|e| e["name"] == "eye.smile.L lid clearance adjustment"),
        "{effects:?}"
    );
    // What is left shows, for the blink as for the other states.
    let warnings = found.report["warnings"].to_string();
    assert!(warnings.contains("through the skin at eye.blink"), "{warnings}");

    // Even a round iris needs clearance once its tilt changes independently of the ball.
    let tracked = json!({"iris_depth": 0.0, "turn_deg": 25, "anatomy": {"iris_flatten": 0.0}});
    let (_, found) = rigged(mask(), &tracked, &json!({}));
    let warnings = found.report["warnings"].to_string();
    assert!(warnings.contains("moved back"), "{warnings}");
    assert!(!warnings.contains("protrude"), "{warnings}");
}

#[test]
fn what_the_rig_made_is_made_again_and_what_the_face_brought_stays() {
    let lids: Lids =
        serde_json::from_value(json!({"eye.sad": null, "eye.blink": [[0.024, 0.006], [0.053, 0.008]]})).expect("lids");
    let mut face = mask();
    let count = face.positions.len();
    face.morphs.push((
        "eye.wide.L".into(),
        kata_model::Morph {
            positions: vec![[0., 0.001, 0.]; count].into(),
            normals: None,
        },
    ));
    let (once, skeleton, found) = build::rig(face, empty_context(None), None, None, &lids).expect("eye rig");
    assert!(
        morph(&once, "eye.wide.L")
            .iter()
            .all(|d| d[1].to_bits() == 0.001f32.to_bits())
    );
    assert!(found.report["warnings"].to_string().contains("eye.wide.L"));
    let rest: Lids =
        serde_json::from_value(json!({"rest": {"upper": [[0.0235, 0.0085], [0.037, 0.021], [0.053, 0.0085]]}}))
            .expect("lids");
    let (twice, _, _) = build::rig(once, empty_context(Some(skeleton)), Some(found.known), None, &rest).expect("again");
    assert!(
        twice.morphs.iter().all(|(name, _)| !name.starts_with("eye.sad")),
        "left out for good"
    );
    let eye = &kata_face::eyes::opening::openings(&twice).expect("openings")[0];
    // Made for the lids as they were, the blink would miss its line by what they moved.
    for v in eye.ring() {
        let p = posed(&twice, &[("eye.blink.L", 1.)], v);
        let y = ((p.x - 0.024) / (0.053 - 0.024)).mul_add(0.002, 0.006);
        assert!((p.y - y).abs() < 1e-5, "{p:?}");
    }
}

#[test]
fn eye_layers_tessellation_presets_and_overrides_control_triangle_budget() {
    let face = mask();
    let design = json!({"anatomy": None::<()>});
    let (rigged, skeleton, found) =
        build::rig(face, empty_context(None), None, Some(&design), &Lids::new()).expect("eye rig");

    let build_with = |tessellation: serde_json::Value| {
        let selection: Selection = serde_json::from_value(json!({"tessellation": tessellation})).expect("selection");
        build::layers(
            &rigged,
            empty_context(Some(skeleton.clone())),
            &found.known,
            None,
            selection,
        )
    };

    let (_default_parts, default_report) = build_with(json!(null)).expect("default");
    let (coarse_parts, _) = build_with(json!("coarse")).expect("coarse");
    let (standard_parts, standard_report) = build_with(json!("standard")).expect("standard");
    let (fine_parts, _) = build_with(json!("fine")).expect("fine");

    assert_eq!(default_report["tessellation"], standard_report["tessellation"]);

    let count_tris = |parts: &BTreeMap<String, Mesh>, skip_lid: bool| -> usize {
        parts
            .iter()
            .filter(|(role, _)| !skip_lid || role.as_str() != "lid")
            .map(|(_, mesh)| mesh.indices.len())
            .sum()
    };

    let coarse_non_lid = count_tris(&coarse_parts, true);
    let coarse_optics_sclera = ["iris", "cornea", "pupil", "highlight", "sclera"]
        .into_iter()
        .map(|r| coarse_parts[r].indices.len())
        .sum::<usize>();
    let standard_total = count_tris(&standard_parts, false);
    let fine_total = count_tris(&fine_parts, false);

    assert!(
        (300..=600).contains(&coarse_non_lid),
        "coarse preset non-lid eye roles should stay light, got {coarse_non_lid}"
    );
    assert!(
        coarse_optics_sclera <= 500,
        "coarse preset optics+sclera should stay lightweight, got {coarse_optics_sclera}"
    );
    assert!(coarse_non_lid < standard_total && standard_total < fine_total);
    assert!(
        fine_total > 15_000,
        "fine preset should preserve high-res detail, got {fine_total}"
    );

    // Custom override on top of a preset.
    let (custom_parts, custom_report) =
        build_with(json!({"preset": "coarse", "iris": [24, 3]})).expect("custom override");
    assert_eq!(custom_report["tessellation"]["iris"], json!([24, 3]));
    assert_eq!(custom_parts["iris"].indices.len(), 2 * 24 * (2 * 3 - 1));
    assert_eq!(custom_parts["pupil"].indices.len(), coarse_parts["pupil"].indices.len());

    // Invalid presets, out-of-range counts, and excessive upper-bound counts fail cleanly.
    assert!(build_with(json!("ultra_bogus")).is_err());
    assert!(build_with(json!({"iris": [2, 1]})).is_err());
    assert!(build_with(json!({"iris": [1000, 12]})).is_err());
    assert!(build_with(json!({"iris": [16, 100]})).is_err());
    assert!(build_with(json!({"socket_rows": 500})).is_err());
    assert!(build_with(json!({"unknown_key": 8})).is_err());
}

#[test]
fn eye_layers_clearance_and_iris_center_are_invariant_across_tessellation_presets() {
    let face = mask();
    let design = json!({
        "anatomy": {"lid_radius": 1.0, "iris_slope": [0.0, 0.0], "iris_flatten": 1.0},
        "sclera_depth": 0.09,
        "iris_depth": 0.07,
        "lid_depth": 0.012
    });
    let (rigged, skeleton, found) =
        build::rig(face, empty_context(None), None, Some(&design), &Lids::new()).expect("anatomy eye rig");

    let build_iris = |preset: &str| {
        let selection: Selection =
            serde_json::from_value(json!({"roles": ["iris", "sclera"], "tessellation": preset})).expect("selection");
        build::layers(
            &rigged,
            empty_context(Some(skeleton.clone())),
            &found.known,
            None,
            selection,
        )
        .expect("layers")
    };

    let (coarse, _) = build_iris("coarse");
    let (standard, _) = build_iris("standard");
    let (fine, _) = build_iris("fine");

    // Disk center is vertex 0 for the left eye and vertex n/2 for the right eye.
    for (label, parts) in [("coarse", &coarse), ("fine", &fine)] {
        let std_iris = &standard["iris"].positions;
        let cur_iris = &parts["iris"].positions;
        for (a, b) in [
            (std_iris[0], cur_iris[0]),
            (std_iris[std_iris.len() / 2], cur_iris[cur_iris.len() / 2]),
        ] {
            for axis in 0..3 {
                assert!(
                    (a[axis] - b[axis]).abs() < 1e-6,
                    "{label} iris center drifted on axis {axis}: std={a:?} vs {label}={b:?}"
                );
            }
        }
    }
}

fn eye_parts(design: &serde_json::Value) -> (BTreeMap<String, Mesh>, build::Rigged) {
    let (rig, skeleton, found) =
        build::rig(mask(), empty_context(None), None, Some(design), &Lids::new()).expect("rig");
    let selection = serde_json::from_value(json!({})).expect("all layers");
    let (parts, report) =
        build::layers(&rig, empty_context(Some(skeleton)), &found.known, None, selection).expect("layers");
    assert!(report.get("warnings").is_none(), "{report}");
    (parts, found)
}

#[test]
fn the_temple_wrap_keeps_the_center_and_nose_side_flat_on_both_eyes() {
    let (wrapped, found) = eye_parts(&json!({}));
    let (flat, _) = eye_parts(&json!({"anatomy": {"iris_side_wrap": [0., 0.]}}));
    let warnings = found.report["warnings"].to_string();
    for problem in ["behind the", "protrude", "single ring"] {
        assert!(!warnings.contains(problem), "{warnings}");
    }
    let iris = &wrapped["iris"];
    let half = iris.positions.len() / 2;
    let point = |m: &Mesh, i: usize| DVec3::from(m.positions[i].map(f64::from));
    for (start, side, sign) in [(0, "L", 1.), (half, "R", -1.)] {
        let sine = morph(iris, &format!("eye.yaw_sin.{side}"));
        let span = start..start + half;
        let pole = point(iris, start);
        let middle = point(&flat["iris"], start);
        let radius = span
            .clone()
            .map(|i| (point(iris, i).x - pole.x).abs())
            .fold(0., f64::max);
        let mut recess = 0_f64;
        for i in span {
            let p = point(iris, i) - pole;
            let q = point(&flat["iris"], i) - middle;
            let x = sign * p.x / radius;
            if x <= 0.4 + 1e-5 {
                assert!(p.distance(q) < 1e-6, "{side} vertex {i} moved inside the flat zone");
            } else {
                assert!(p.z <= q.z + 1e-6);
                recess = recess.max(q.z - p.z);
            }
            if x > 1. - 1e-5 {
                assert!(
                    DVec3::from(sine[i].map(f64::from)).length() < 1e-7,
                    "wrapped rim tilted"
                );
            } else if x < -1. + 1e-5 {
                assert!(
                    p.x.mul_add(0.45, f64::from(sine[i][2])).abs() < 1e-7,
                    "nasal rim lost tilt"
                );
            }
        }
        assert!(recess > 1e-3, "{side} rim only recessed {recess} m");
    }
}

#[test]
fn yaw_track_binds_only_the_moving_layers_and_only_on_their_own_side() {
    let (parts, found) = eye_parts(&json!({}));
    for kind in ["eye.yaw_sin", "eye.yaw_arc"] {
        assert!(!found.expressions.contains_key(kind));
        for side in ["L", "R"] {
            let key = format!("{kind}.{side}");
            assert_eq!(found.expressions[&key], vec![(key.clone(), 1.)]);
            for role in ["iris", "pupil", "cornea", "highlight"] {
                let part = &parts[role];
                let delta = morph(part, &key);
                let (left, right) = delta.split_at(delta.len() / 2);
                let (own, other) = if side == "L" { (left, right) } else { (right, left) };
                assert!(own.iter().flatten().any(|v| v.abs() > 1e-6), "{role} missing {key}");
                assert!(other.iter().flatten().all(|v| v.abs() < 1e-7));
                if role == "iris" {
                    assert!(DVec3::from(own[0].map(f64::from)).length() < 1e-7);
                }
                assert!(!part.morphs.iter().any(|(n, _)| n.starts_with("retract.")));
            }
            assert!(!parts["sclera"].morphs.iter().any(|(n, _)| *n == key));
        }
    }
    let (rigid, found) = eye_parts(&json!({"anatomy": {"yaw_track": 0.}}));
    assert!(!found.expressions.keys().any(|key| key.starts_with("eye.yaw_")));
    assert_eq!(rigid["iris"].morphs.len(), 0);
}

#[test]
fn yaw_track_is_a_fraction_shared_by_the_rig_and_layers() {
    for bad in [json!(-0.1), json!(1.1), json!(null)] {
        let design = json!({"anatomy": {"yaw_track": bad}});
        let error = build::rig(mask(), empty_context(None), None, Some(&design), &Lids::new())
            .err()
            .expect("invalid gain");
        assert!(error.to_string().contains("yaw_track"), "{error}");
    }
    let (rig, skeleton, found) = build::rig(mask(), empty_context(None), None, None, &Lids::new()).expect("rig");
    let error = build::layers(
        &rig,
        empty_context(Some(skeleton)),
        &found.known,
        Some(&json!({"anatomy": {"yaw_track": 0.2}})),
        serde_json::from_value(json!({})).expect("selection"),
    )
    .expect_err("shared gain");
    assert!(error.to_string().contains("yaw_track"), "{error}");
}

#[test]
fn the_white_makes_room_for_counter_tilt_and_warns_if_moved_forward_again() {
    let extreme = json!({"sclera_depth": 0.088, "anatomy": {"yaw_track": 1.0, "iris_side_wrap": [0.0, 0.0]}});
    let (rig_ext, skel_ext, found_ext) =
        build::rig(mask(), empty_context(None), None, Some(&extreme), &Lids::new()).expect("extreme yaw_track rig");
    assert!(
        found_ext.report["design"]["sclera_depth"]
            .as_f64()
            .expect("sclera_depth")
            > 0.088
    );
    let (_, bad_rep) = build::layers(
        &rig_ext,
        empty_context(Some(skel_ext)),
        &found_ext.known,
        Some(&json!({"sclera_depth": 0.088})),
        serde_json::from_value(json!({"roles": ["iris", "sclera"]})).expect("sel"),
    )
    .expect("layers shallow override");
    let warnings = bad_rep["warnings"].to_string();
    assert!(warnings.contains("anatomy.yaw_track"), "{warnings}");
}
