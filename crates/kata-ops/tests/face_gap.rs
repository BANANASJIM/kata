//! Face gap on an analytic shell: a lifted face sheet with eye, nostril and mouth openings.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::suboptimal_flops
)]
use kata_model::{Mesh, Morph, MorphBind, PartTree};
use kata_ops::{Arg, Args};
use serde_json::{Value, json};

const SCALE: f64 = 0.08;
const ORIGIN: [f64; 3] = [0.0, 1.4, 0.02];
const ROWS: usize = 141;
const COLUMNS: usize = 83;
const EYE: [f64; 4] = [0.2, 0.7, 0.92, 1.08];
const MOUTH: [f64; 4] = [-0.25, 0.25, 0.33, 0.35];
const NOSTRIL: [f64; 4] = [0.05, 0.1, 0.6, 0.62];
const EPS: f64 = 1e-9;

const fn width(t: f64) -> f64 {
    0.2f64.mul_add(t, 0.6)
}

fn lift(t: f64) -> f64 {
    0.3 - 0.2 * (t.min(0.9) - 0.6).powi(2)
}

fn mirrored(b: [f64; 4]) -> [f64; 4] {
    [-b[1], -b[0], b[2], b[3]]
}

fn inside(b: [f64; 4], u: f64, t: f64) -> bool {
    u >= b[0] - EPS && u <= b[1] + EPS && t >= b[2] - EPS && t <= b[3] + EPS
}

fn rim(b: [f64; 4], u: f64, t: f64) -> bool {
    inside(b, u, t)
        && ((u - b[0]).abs() < EPS || (u - b[1]).abs() < EPS || (t - b[2]).abs() < EPS || (t - b[3]).abs() < EPS)
}

struct Vertex {
    u: f64,
    t: f64,
    point: [f64; 3],
}

fn vertices() -> Vec<Vertex> {
    let mut out = Vec::new();
    for row in 0..ROWS {
        for column in 0..COLUMNS {
            let t = row as f64 / 100.0;
            let u = (column as f64 - 41.0) / 40.0;
            let x = u.clamp(-1.0, 1.0) * width(t);
            let ridge = (1.0 - (t - 0.7).abs() / 0.1).max(0.0) * (1.0 - x.abs() / 0.1).max(0.0);
            let mut z = 0.12f64.mul_add(ridge, lift(t) - 0.3 * x * x);
            if u.abs() > 1.0 {
                z -= 0.75;
            }
            out.push(Vertex { u, t, point: [x, t, z] });
        }
    }
    out
}

fn world(p: [f64; 3]) -> [f32; 3] {
    std::array::from_fn(|i| SCALE.mul_add(p[i], ORIGIN[i]) as f32)
}

/// The face sheet, with `lift` percent of E of Gaussian-free cone bump at (0.34, 0.58), and the morphs anatomy reads.
fn head(bump: f64) -> PartTree {
    let vertices = vertices();
    let holes = [EYE, mirrored(EYE), NOSTRIL, mirrored(NOSTRIL), MOUTH];
    let at = |row: usize, column: usize| u32::try_from(row * COLUMNS + column).expect("index");
    let mut indices = Vec::new();
    for row in 0..ROWS - 1 {
        for column in 0..COLUMNS - 1 {
            let (a, c) = (
                &vertices[row * COLUMNS + column],
                &vertices[(row + 1) * COLUMNS + column + 1],
            );
            let centre = (f64::midpoint(a.u, c.u), f64::midpoint(a.t, c.t));
            if holes.iter().any(|&h| inside(h, centre.0, centre.1)) {
                continue;
            }
            indices.push([at(row, column), at(row, column + 1), at(row + 1, column + 1)]);
            indices.push([at(row, column), at(row + 1, column + 1), at(row + 1, column)]);
        }
    }
    let positions: Vec<[f32; 3]> = vertices
        .iter()
        .map(|v| {
            let (x, t) = (v.point[0], v.point[1]);
            let cone = (2.0 - (x - 0.34).hypot(t - 0.58) / 0.065).clamp(0.0, 1.0);
            world([x, t, bump.mul_add(cone, v.point[2])])
        })
        .collect();
    let delta = |f: &dyn Fn(&Vertex) -> f64| -> Vec<[f32; 3]> {
        vertices.iter().map(|v| [0.0, (f(v) * SCALE) as f32, 0.0]).collect()
    };
    let blink = delta(&|v| {
        [EYE, mirrored(EYE)]
            .iter()
            .find(|&&b| rim(b, v.u, v.t))
            .map_or(0.0, |b| b[2] - v.t)
    });
    let open = delta(&|v| {
        if rim(MOUTH, v.u, v.t) && (v.t - MOUTH[2]).abs() < EPS {
            -0.03
        } else {
            0.0
        }
    });
    let path: kata_model::SemanticPath = "head.face".parse().expect("path");
    let mut tree = PartTree::default();
    for name in ["eye.blink", "mouth.aa"] {
        tree.mapping.expressions.insert(
            name.to_owned(),
            vec![MorphBind {
                part: path.clone(),
                morph: name.to_owned(),
                weight: 1.0,
            }],
        );
    }
    tree.parts.insert(
        path,
        Mesh {
            positions: positions.into(),
            indices: indices.into(),
            morphs: vec![
                (
                    "eye.blink".into(),
                    Morph {
                        positions: blink.into(),
                        normals: None,
                    },
                ),
                (
                    "mouth.aa".into(),
                    Morph {
                        positions: open.into(),
                        normals: None,
                    },
                ),
            ],
            ..Mesh::default()
        },
    );
    tree
}

fn try_gap(
    candidate: &PartTree,
    reference: &PartTree,
    baseline: Option<&PartTree>,
    probes: &Value,
) -> Result<Value, kata_ops::Error> {
    let mut args = Args::default();
    args.push("character", Arg::Character(candidate));
    args.push("reference", Arg::Character(reference));
    if let Some(baseline) = baseline {
        args.push("baseline", Arg::Character(baseline));
    }
    args.push("probes", Arg::Json(probes.to_string()));
    let kata_ops::Out::Picture(png, text) = kata_ops::lookup("face_gap").expect("op").call(&args)? else {
        panic!("face_gap returns a sheet and its report")
    };
    assert!(png.starts_with(b"\x89PNG"));
    Ok(serde_json::from_str(&text).expect("json"))
}

fn gap(candidate: &PartTree, reference: &PartTree, baseline: Option<&PartTree>, probes: &Value) -> Value {
    try_gap(candidate, reference, baseline, probes).expect("face_gap")
}

fn face_mesh(tree: &mut PartTree) -> &mut Mesh {
    tree.parts.values_mut().next().expect("one part")
}

fn number(value: &Value) -> f64 {
    value.as_f64().unwrap_or_else(|| panic!("{value} is not a number"))
}

fn close(value: &Value, expected: f64, tolerance: f64) {
    assert!((number(value) - expected).abs() <= tolerance, "{value} vs {expected}");
}

const KEYS: [&str; 4] = ["z", "normal", "ripple", "turn"];

#[test]
fn identical_heads_and_unobserved_rays() {
    let reference = head(0.0);
    let report = gap(&reference, &reference, None, &json!([[0.3, 1.0]]));
    for key in KEYS {
        assert_eq!(report["regions"]["face"][key]["mae"], 0.0);
        assert_eq!(report["hotspots"][key], json!([]));
    }
    let open_eye = &report["probes"][0];
    assert!(open_eye["delta"]["z"].is_null());
    assert!(open_eye["candidate"]["anchor"].is_null());
    let profile = &report["curves"]["profile"];
    let at = |t: f64| {
        profile["t"]
            .as_array()
            .expect("stations")
            .iter()
            .position(|s| (number(s) - t).abs() < 1e-9)
            .expect("station")
    };
    assert!(profile["delta"][at(0.34)].is_null(), "open mouth");
    assert!(profile["slope_deg"]["candidate"][at(0.34) - 2].is_null());
    assert_eq!(profile["delta"][at(0.7)], 0.0);
    close(&report["openings"]["mouth"]["candidate"]["centre_y"], 34.0, 1e-3);
    let error = try_gap(&reference, &reference, None, &json!([[0.3, 2.0]])).expect_err("above the grid");
    assert!(error.to_string().contains("outside"), "{error}");
}

#[test]
fn scale_and_translation_drop_out() {
    let reference = head(0.0);
    let mut moved = head(0.0);
    let mesh = face_mesh(&mut moved);
    mesh.positions = mesh
        .positions
        .iter()
        .map(|p| [p[0] * 2.0, p[1].mul_add(2.0, -2.0), p[2] * 2.0])
        .collect::<Vec<_>>()
        .into();
    for (_, morph) in &mut mesh.morphs {
        morph.positions = morph
            .positions
            .iter()
            .map(|p| p.map(|c| c * 2.0))
            .collect::<Vec<_>>()
            .into();
    }
    let report = gap(&moved, &reference, None, &json!([]));
    close(&report["registration"]["candidate"]["e"], 2.0 * SCALE, 1e-6);
    for key in KEYS {
        assert!(number(&report["regions"]["face"][key]["mae"]) < 1e-5, "{key}");
    }
    for delta in report["landmarks"]["nose.tip"]["delta"].as_array().expect("delta") {
        close(delta, 0.0, 1e-5);
    }
}

#[test]
fn a_lost_patch_is_never_scored_flat() {
    let reference = head(0.0);
    let mut cut = head(0.0);
    let mesh = face_mesh(&mut cut);
    let keep: Vec<[u32; 3]> = mesh
        .indices
        .iter()
        .filter(|tri| {
            let centre: Vec<f64> = (0..3)
                .map(|i| {
                    tri.iter()
                        .map(|&v| f64::from(mesh.positions[v as usize][i]))
                        .sum::<f64>()
                        / 3.0
                })
                .collect();
            let (x, t) = ((centre[0] - ORIGIN[0]) / SCALE, (centre[1] - ORIGIN[1]) / SCALE);
            (x - 0.34).hypot(t - 0.58) > 0.045
        })
        .copied()
        .collect();
    mesh.indices = keep.into();
    let report = gap(&cut, &reference, Some(&reference), &json!([[0.34, 0.58]]));
    let cheek = &report["regions"]["cheek.L"];
    assert!(number(&cheek["lost_rays"]) > 100.0);
    assert_eq!(cheek["gained_rays"], 0);
    assert_eq!(cheek["z"]["samples"], cheek["valid_pixels"]["candidate"]);
    assert!(report["probes"][0]["baseline"]["z"].is_null());
    assert!(report["probes"][0]["candidate"]["anchor"].is_null());
}

/// Values from the Python `face_gap` on the same shells, with ties at the sheet edge
/// the only source of difference; `tolerance` is in degrees and percent of E.
const TOLERANCE: f64 = 0.02;

#[test]
fn matches_the_python_measurements_and_addresses_the_source() {
    let (reference, candidate, baseline) = (head(0.0), head(0.02), head(-0.04));
    let report = gap(&candidate, &reference, Some(&baseline), &json!([[0.34, 0.58]]));
    let cheek = &report["regions"]["cheek.L"];
    let python = [
        (
            "z",
            0.493_844_816_820_400_5,
            1.941_864_490_509_033,
            -0.493_844_313_423_038_6,
        ),
        (
            "normal",
            3.843_477_511_954_7,
            8.832_093_441_749_11,
            -3.669_518_129_838_256,
        ),
        (
            "ripple",
            2.301_427_089_988_98,
            5.859_699_723_795_97,
            -2.189_257_500_573_427,
        ),
        (
            "turn",
            3.637_722_843_350_731,
            9.850_665_308_491_603,
            -3.937_113_917_945_44,
        ),
    ];
    for (key, mae, p90, change) in python {
        close(&cheek[key]["mae"], mae, TOLERANCE);
        close(&cheek[key]["p90_abs"], p90, TOLERANCE);
        close(&cheek[key]["change_mae"], change, TOLERANCE);
    }
    assert_eq!(report["regions"]["cheek.R"]["z"]["mae"], 0.0);
    // Sample counts differ only by pixel centres lying exactly on the sheet's slanted edge.
    close(&cheek["z"]["samples"], 4973.0, 10.0);

    let probe = &report["probes"][0];
    close(&probe["delta"]["z"], 2.0, 1e-3);
    close(&probe["reference"]["z"], 3.673_183_917_999_267_6, 1e-3);
    close(&probe["baseline"]["z"], -0.326_812_267_303_466_8, 1e-3);
    close(&probe["delta"]["turn"], 14.656_012_826_334_871, TOLERANCE);

    let spots = &report["hotspots"];
    for (key, pixel, patch) in [
        ("normal", [272, 205], 8.8871),
        ("ripple", [281, 196], 5.3773),
        ("turn", [287, 213], 13.8211),
    ] {
        assert_eq!(spots[key][0]["pixel"], json!(pixel));
        close(&spots[key][0]["patch_delta"], patch, 1e-3);
    }
    close(&spots["z"][0]["patch_delta"], 2.0, 1e-3);

    let mouth = &report["openings"]["mouth"];
    close(&mouth["reference"]["width"], 33.499_981_001_029_67, 1e-3);
    close(&mouth["reference"]["centre_z"], 5.845_997_140_468_701, 1e-3);
    assert_eq!(mouth["delta"]["centre_y"], 0.0);

    let anchor = &probe["candidate"]["anchor"];
    assert_eq!(anchor["path"], "head.face");
    assert_eq!(anchor["anchor"]["face"], 9553);
    let mesh = &candidate.parts.values().next().expect("part");
    let weights: Vec<f64> = anchor["anchor"]["barycentric"]
        .as_array()
        .expect("weights")
        .iter()
        .map(number)
        .collect();
    let corners = mesh.indices[9553];
    for axis in 0..3 {
        let at: f64 = (0..3)
            .map(|k| weights[k] * f64::from(mesh.positions[corners[k] as usize][axis]))
            .sum();
        close(&anchor["position"][axis], at, 1e-6);
    }
    assert!(anchor["face_id"].is_u64() && anchor["point_ids"].is_array());
}

fn call(
    candidate: &PartTree,
    reference: &PartTree,
    baseline: Option<&PartTree>,
    extra: Vec<(&'static str, Arg<'_>)>,
) -> (Vec<u8>, Value) {
    let mut args = Args::default();
    args.push("character", Arg::Character(candidate));
    args.push("reference", Arg::Character(reference));
    if let Some(baseline) = baseline {
        args.push("baseline", Arg::Character(baseline));
    }
    for (name, value) in extra {
        args.push(name, value);
    }
    let kata_ops::Out::Picture(png, text) = kata_ops::lookup("face_gap").expect("op").call(&args).expect("face_gap")
    else {
        panic!("face_gap returns a sheet and its report")
    };
    (png, serde_json::from_str(&text).expect("json"))
}

fn size(png: &[u8]) -> (u32, u32) {
    let at = |i: usize| u32::from_be_bytes(png[i..i + 4].try_into().expect("four bytes"));
    (at(16), at(20))
}

#[test]
fn every_sheet_is_a_png_and_change_needs_a_baseline() {
    let (reference, candidate, baseline) = (head(0.0), head(0.02), head(-0.04));
    let mut widths = Vec::new();
    for panel in ["overview", "locate", "lines", "clay", "change"] {
        let (png, _) = call(
            &candidate,
            &reference,
            Some(&baseline),
            vec![("panel", Arg::Json(json!(panel).to_string()))],
        );
        let (width, height) = size(&png);
        assert!(png.starts_with(b"\x89PNG") && height > 600, "{panel}");
        widths.push(width);
    }
    assert!(widths.iter().all(|&w| w == widths[0]));
    let mut args = Args::default();
    args.push("character", Arg::Character(&candidate));
    args.push("reference", Arg::Character(&reference));
    args.push("panel", Arg::Json(json!("change").to_string()));
    let error = kata_ops::lookup("face_gap")
        .expect("op")
        .call(&args)
        .err()
        .expect("an error");
    assert!(error.to_string().contains("baseline"), "{error}");
}

#[test]
fn the_largest_island_keeps_original_face_indices() {
    let skin: kata_model::SemanticPath = "skin".parse().expect("path");
    let source = face_mesh(&mut head(0.0)).clone();
    let mut reference = PartTree::default();
    reference.parts.insert(
        skin.clone(),
        Mesh {
            morphs: Vec::new(),
            ..source.clone()
        },
    );
    let mut imported = PartTree::default();
    let extra: Vec<[f32; 3]> = vec![[-1.0, -1.0, -1.0], [0.0, -1.0, -1.0], [0.0, 0.0, -1.0]];
    let first = u32::try_from(source.positions.len()).expect("vertices");
    let mut positions = source.positions.to_vec();
    positions.extend(extra);
    let mut indices = vec![[first, first + 1, first + 2]];
    indices.extend(source.indices.iter().copied());
    imported.parts.insert(
        skin,
        Mesh {
            positions: positions.into(),
            indices: indices.into(),
            ..Mesh::default()
        },
    );
    let parts = Arg::Json(json!(["skin"]).to_string());
    let (_, report) = call(
        &imported,
        &reference,
        None,
        vec![
            ("parts", parts),
            ("largest", Arg::Json("true".into())),
            ("probes", Arg::Json("[[0.35, 0.6]]".into())),
        ],
    );
    assert_eq!(
        report["registration"]["candidate"]["parts"]["skin"],
        source.indices.len()
    );
    let probe = &report["probes"][0];
    let face = |role: &str| probe[role]["anchor"]["anchor"]["face"].as_u64().expect("a hit");
    assert_eq!(face("candidate"), face("reference") + 1);
    assert_eq!(probe["candidate"]["anchor"]["path"], "skin");
}
