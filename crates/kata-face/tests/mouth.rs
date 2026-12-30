use std::collections::BTreeMap;

use glam::{DVec2, DVec3};
use kata_face::mouth::{
    build::{self, Context, Selection},
    data::{Lips, OpeningSelector},
    opening,
};
use kata_model::{Anchor, Attribute, Carry, Level, Mesh, Morph, Values};
use serde_json::json;

const COLUMNS: u32 = 48;
const ROWS: u32 = 44;
const MOUTH_COL: (u32, u32) = (20, 28);
const MOUTH_ROW: (u32, u32) = (14, 16);

/// An all-quad egg face mask mirrored about X=0 with an open mouth and `mouth.R`/`mouth.L` landmarks.
fn mouth_mask() -> Mesh {
    let vertex = |i: u32, j: u32| j * (COLUMNS + 1) + i;
    let mut positions = Vec::new();
    let center = DVec2::new(
        f64::from(MOUTH_COL.0 + MOUTH_COL.1) * 0.5,
        f64::from(MOUTH_ROW.0 + MOUTH_ROW.1) * 0.5,
    );
    let half = DVec2::new(
        f64::from(MOUTH_COL.1 - MOUTH_COL.0) * 0.5,
        f64::from(MOUTH_ROW.1 - MOUTH_ROW.0) * 0.5,
    );

    for j in 0..=ROWS {
        for i in 0..=COLUMNS {
            let mut at = DVec2::new(f64::from(i), f64::from(j));
            let on_rim = (MOUTH_COL.0..=MOUTH_COL.1).contains(&i)
                && (MOUTH_ROW.0..=MOUTH_ROW.1).contains(&j)
                && (i == MOUTH_COL.0 || i == MOUTH_COL.1 || j == MOUTH_ROW.0 || j == MOUTH_ROW.1);
            if on_rim {
                let out = (at - center) / half;
                at = center + half * out.normalize();
            }
            let u = 2.0 * at.x / f64::from(COLUMNS) - 1.0;
            let v = 2.0 * at.y / f64::from(ROWS) - 1.0;
            let lon = u * 85f64.to_radians();
            let lat = v * 85f64.to_radians();
            let du = u / 0.5;
            let dv = (v + 0.55) / 0.12;
            let chin = dv.mul_add(-dv, -du * du).exp();
            let p = DVec3::new(lon.sin() * lat.cos(), lat.sin(), lon.cos() * lat.cos()) * DVec3::new(0.075, 0.07, 0.08)
                + DVec3::new(0.0, -0.03 * chin, 0.018 * chin);
            positions.push(p.as_vec3().to_array());
        }
    }

    let open = |i: u32, j: u32| (MOUTH_COL.0..MOUTH_COL.1).contains(&i) && (MOUTH_ROW.0..MOUTH_ROW.1).contains(&j);
    let mut indices = Vec::new();
    for j in 0..ROWS {
        for i in 0..COLUMNS {
            if open(i, j) {
                continue;
            }
            let [a, b, c, d] = [vertex(i, j), vertex(i + 1, j), vertex(i + 1, j + 1), vertex(i, j + 1)];
            indices.extend([[a, b, c], [a, c, d]]);
        }
    }

    let mut landmarks = BTreeMap::new();
    let mid_row = u32::midpoint(MOUTH_ROW.0, MOUTH_ROW.1);
    for (name, col) in [("mouth.R", MOUTH_COL.0), ("mouth.L", MOUTH_COL.1)] {
        let corner = vertex(col, mid_row);
        let face = indices
            .iter()
            .position(|tri| tri.contains(&corner))
            .expect("corner face");
        landmarks.insert(
            name.to_owned(),
            Anchor {
                face: u32::try_from(face).expect("small mesh"),
                barycentric: indices[face].map(|v| f32::from(u8::from(v == corner))),
            },
        );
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
        skeleton,
        joints: BTreeMap::new(),
    }
}

fn morph<'a>(mesh: &'a Mesh, name: &str) -> &'a [[f32; 3]] {
    &mesh.morphs.iter().find(|(n, _)| n == name).expect(name).1.positions
}

#[test]
fn rest_lip_seal_and_vrm_visemes_have_zero_crossings_and_reversals() {
    let face = mouth_mask();
    let (rigged, skeleton, found) =
        build::rig(face, empty_context(None), None, None, &Lips::new(), None, true).expect("mouth rig");

    assert!(skeleton.names.iter().any(|n| n == "head"));
    assert!(skeleton.names.iter().any(|n| n == "jaw"));

    let m = &found.report["measurements"];
    assert_eq!(m["rest_lip_crossings"], 0);
    assert_eq!(m["rest_self_intersections"], 0);
    assert!(m["rest_seal_gap_m"].as_f64().expect("seal gap") < 2e-4);
    assert_eq!(m["is_symmetric"], true);
    assert!(m["symmetry_max_error_m"].as_f64().expect("sym") < 1e-4);

    // All 5 VRM 1.0 visemes + basic expressions authored with zero crossings and zero reversals.
    let expected = [
        "mouth.aa",
        "mouth.ih",
        "mouth.ou",
        "mouth.ee",
        "mouth.oh",
        "mouth.smile",
        "mouth.frown",
        "mouth.open",
        "mouth.surprised",
    ];
    for name in expected {
        assert!(found.expressions.contains_key(name), "missing expression {name}");
        let vm = &m["visemes"][name];
        assert_eq!(vm["lip_crossings"], 0, "{name} has lip crossings");
        assert_eq!(vm["self_intersections"], 0, "{name} has self intersections");
        assert_eq!(vm["reversed_triangles"], 0, "{name} has reversed triangles");
    }

    // Semantic differentiation: aa opens taller than ih; ih/ee wider than ou/oh; smile lifts corners above frown.
    let h = |name: &str| m["visemes"][name]["opening_height_m"].as_f64().expect("height");
    let w = |name: &str| m["visemes"][name]["opening_width_m"].as_f64().expect("width");
    assert!(h("mouth.aa") > h("mouth.ih") && h("mouth.aa") > 0.005);
    assert!(h("mouth.oh") > 0.004 && h("mouth.surprised") > 0.004 && h("mouth.ee") > 0.002);
    assert!(w("mouth.ih") > w("mouth.ou") && w("mouth.ee") > w("mouth.oh"));
    assert!(h("mouth.smile") < 5e-4 && h("mouth.frown") < 5e-4);

    // Curves and edge regions are tagged on the rigged face.
    assert!(rigged.landmarks.contains_key("mouth.upper.00"));
    assert!(rigged.landmarks.contains_key("mouth.lower.00"));
    assert!(rigged.column(Level::Edge, "region/mouth.upper").is_some());
    assert!(rigged.column(Level::Edge, "region/mouth.lower").is_some());
}

#[test]
fn bilateral_x_symmetry_is_preserved_across_rest_and_all_visemes() {
    let face = mouth_mask();
    let op_before = opening::detect(&face, None, 5e-4).expect("opening");
    assert!(op_before.is_symmetric);

    let (rigged, _, _) =
        build::rig(face, empty_context(None), None, None, &Lips::new(), None, true).expect("mouth rig");

    for &(l, r) in &op_before.symmetry_pairs {
        let pl = rigged.positions[l];
        let pr = rigged.positions[r];
        if l == r {
            assert!(pl[0].abs() < 1e-6, "midline vertex {l} drifted off X=0: {pl:?}");
        } else {
            assert!((pl[0] + pr[0]).abs() < 1e-5, "asymmetric rest X: {pl:?} vs {pr:?}");
            assert!((pl[1] - pr[1]).abs() < 1e-5, "asymmetric rest Y: {pl:?} vs {pr:?}");
            assert!((pl[2] - pr[2]).abs() < 1e-5, "asymmetric rest Z: {pl:?} vs {pr:?}");
        }
    }

    for (name, target) in &rigged.morphs {
        for &(l, r) in &op_before.symmetry_pairs {
            let dl = target.positions[l];
            let dr = target.positions[r];
            if l == r {
                assert!(dl[0].abs() < 1e-6, "{name} midline delta X != 0: {dl:?}");
            } else {
                assert!((dl[0] + dr[0]).abs() < 1e-5, "{name} asymmetric delta X");
                assert!((dl[1] - dr[1]).abs() < 1e-5, "{name} asymmetric delta Y");
                assert!((dl[2] - dr[2]).abs() < 1e-5, "{name} asymmetric delta Z");
            }
        }
    }
}

#[test]
fn edge_region_detection_works_without_landmarks() {
    let mut face = mouth_mask();
    let op = opening::detect(&face, None, 5e-4).expect("opening");
    face.landmarks.clear();

    let keys: Vec<u64> = face.point_keys().into_owned();
    for (region, chain) in [("region/mouth.upper", &op.upper), ("region/mouth.lower", &op.lower)] {
        let edges: Vec<[u64; 2]> = chain
            .windows(2)
            .map(|p| {
                let (a, b) = (keys[p[0]], keys[p[1]]);
                if a <= b { [a, b] } else { [b, a] }
            })
            .collect();
        let n = edges.len();
        face.attributes.insert(
            region.to_owned(),
            Attribute {
                level: Level::Edge,
                carry: Carry::EdgeSplit,
                width: 1,
                values: Values::I32(vec![1; n].into()),
                edges: Some(edges.into()),
            },
        );
    }

    let selector = OpeningSelector {
        upper: Some("mouth.upper".into()),
        lower: Some("mouth.lower".into()),
        ..OpeningSelector::default()
    };
    let (rigged, _, found) = build::rig(
        face,
        empty_context(None),
        None,
        None,
        &Lips::new(),
        Some(&selector),
        true,
    )
    .expect("edge region rig");
    assert_eq!(found.report["measurements"]["rest_lip_crossings"], 0);
    assert!(rigged.landmarks.contains_key("mouth.R"));
    assert!(rigged.landmarks.contains_key("mouth.L"));
}

#[test]
fn mouth_layers_are_pure_quads_with_clean_uvs_and_zero_poke_through() {
    let (rigged, skeleton, found) =
        build::rig(mouth_mask(), empty_context(None), None, None, &Lips::new(), None, true).expect("mouth rig");

    let sel: Selection = serde_json::from_value(json!({})).expect("default selection");
    let (parts, report) =
        build::layers(&rigged, empty_context(Some(skeleton)), &found.known, None, sel).expect("mouth layers");

    assert_eq!(parts.len(), 4);
    for (role, region) in [
        ("cavity", "mouth.cavity"),
        ("teeth_upper", "mouth.teeth_upper"),
        ("teeth_lower", "mouth.teeth_lower"),
        ("tongue", "mouth.tongue"),
    ] {
        let mesh = &parts[role];
        let sizes = mesh.polygon_sizes.as_ref().expect("quad polygon_sizes");
        assert!(!sizes.is_empty(), "{role} has no faces");
        assert!(sizes.iter().all(|&s| s == 4), "{role} must be all-quad topology");
        assert_eq!(mesh.indices.len(), sizes.len() * 2, "{role} quad triangle count");
        assert!(mesh.regions.contains_key(region), "{role} missing region {region}");
        let uvs = mesh.uvs.as_ref().expect("uvs");
        assert_eq!(uvs.len(), mesh.positions.len());
        assert!(
            uvs.iter().all(|uv| uv[0].is_finite()
                && uv[1].is_finite()
                && (0.0..=1.0).contains(&uv[0])
                && (0.0..=1.0).contains(&uv[1])),
            "{role} has out-of-range UVs"
        );
        assert!(
            mesh.joints.is_some() && mesh.weights.is_some(),
            "{role} missing skinning"
        );
    }

    // Lower teeth and tongue move with mouth.aa; upper teeth stay fixed.
    assert!(morph(&parts["teeth_lower"], "mouth.aa").iter().any(|d| d[1] < -1e-4));
    assert!(morph(&parts["tongue"], "mouth.aa").iter().any(|d| d[1] < -1e-4));
    assert_eq!(parts["teeth_upper"].morphs.len(), 0);

    // Zero poke-through and zero crossings across rest and authored visemes.
    let clr = &report["clearance"];
    assert_eq!(clr["total_crossings"], 0, "clearance report: {clr}");
    assert_eq!(
        clr["max_poke_through_m"].as_f64().expect("poke"),
        0.0,
        "clearance report: {clr}"
    );
    for pose in [
        "rest",
        "mouth.aa",
        "mouth.oh",
        "mouth.ee",
        "mouth.ih",
        "mouth.ou",
        "mouth.surprised",
    ] {
        assert!(clr["poses"].get(pose).is_some(), "missing clearance pose {pose}");
        assert_eq!(clr["poses"][pose]["cavity_skin_crossings"], 0, "{pose}");
        assert_eq!(clr["poses"][pose]["teeth_upper_skin_crossings"], 0, "{pose}");
        assert_eq!(clr["poses"][pose]["teeth_lower_skin_crossings"], 0, "{pose}");
        assert_eq!(clr["poses"][pose]["tongue_skin_crossings"], 0, "{pose}");
        assert_eq!(clr["poses"][pose]["teeth_teeth_crossings"], 0, "{pose}");
        assert_eq!(clr["poses"][pose]["tongue_teeth_crossings"], 0, "{pose}");
        assert_eq!(clr["poses"][pose]["cavity_teeth_crossings"], 0, "{pose}");
        assert_eq!(clr["poses"][pose]["cavity_tongue_crossings"], 0, "{pose}");
    }
}

#[test]
fn existing_hand_authored_face_morphs_are_preserved_until_overridden() {
    let mut face = mouth_mask();
    let count = face.positions.len();
    face.morphs.push((
        "mouth.smile".into(),
        Morph {
            positions: vec![[0.0, 0.002, 0.0]; count].into(),
            normals: None,
        },
    ));
    let (rigged, _, found) =
        build::rig(face.clone(), empty_context(None), None, None, &Lips::new(), None, true).expect("rig");
    assert!(
        morph(&rigged, "mouth.smile")
            .iter()
            .all(|d| (d[1] - 0.002).abs() < 1e-7)
    );
    assert_eq!(found.report["kept"], json!(["mouth.smile"]));
    assert!(found.report.get("warnings").is_none());

    let (fresh, _, fresh_found) =
        build::rig(face, empty_context(None), None, None, &Lips::new(), None, false).expect("fresh rig");
    assert_eq!(fresh_found.report["kept"], json!([]));
    assert!(!morph(&fresh, "mouth.smile").iter().all(|d| (d[1] - 0.002).abs() < 1e-7));
    assert_eq!(
        fresh_found.report["measurements"]["visemes"]["mouth.smile"]["lip_crossings"],
        0
    );
}

#[test]
fn tessellation_presets_and_validation_work_cleanly() {
    let (rigged, skeleton, found) =
        build::rig(mouth_mask(), empty_context(None), None, None, &Lips::new(), None, true).expect("mouth rig");

    let run = |tess: serde_json::Value| {
        let sel: Selection = serde_json::from_value(json!({"tessellation": tess})).expect("sel");
        build::layers(&rigged, empty_context(Some(skeleton.clone())), &found.known, None, sel)
    };
    let (coarse, _) = run(json!("coarse")).expect("coarse");
    let (standard, _) = run(json!("standard")).expect("standard");
    let (fine, _) = run(json!("fine")).expect("fine");
    let tris = |m: &BTreeMap<String, Mesh>| m.values().map(|p| p.indices.len()).sum::<usize>();
    assert!(tris(&coarse) < tris(&standard) && tris(&standard) < tris(&fine));

    assert!(run(json!("bogus")).is_err());
    assert!(run(json!({"cavity_cols": 5})).is_err()); // must be even
    assert!(run(json!({"cavity_cols": 999})).is_err());
}

/// Closed 360-degree head mesh (back of skull included) with an open mouth on +Z.
fn closed_head_mesh(
    grid: (u32, u32),
    radii: DVec3,
    y_offset: f64,
    mouth_col: (u32, u32),
    mouth_row: (u32, u32),
    chin_offset: (f64, f64),
) -> Mesh {
    let (cols, rows) = grid;
    let (chin_drop, chin_reach) = chin_offset;
    let mut positions = Vec::with_capacity(((rows + 1) * cols) as usize);
    for j in 0..=rows {
        let v = 2.0 * f64::from(j) / f64::from(rows) - 1.0;
        let lat = 82_f64.to_radians() * v;
        for i in 0..cols {
            let u = 2.0 * f64::from(i) / f64::from(cols) - 1.0;
            let lon = std::f64::consts::PI * u;
            let du = u / 0.25;
            let dv = (v + 0.45) / 0.14;
            let chin = dv.mul_add(-dv, -du * du).exp();
            let p = DVec3::new(
                lon.sin() * lat.cos() * radii.x,
                chin_drop.mul_add(-chin, lat.sin().mul_add(radii.y, y_offset)),
                chin_reach.mul_add(chin, lon.cos() * lat.cos() * radii.z),
            );
            positions.push(p.as_vec3().to_array());
        }
    }
    let vid = |i: u32, j: u32| j * cols + (i % cols);
    let mut indices = Vec::new();
    for j in 0..rows {
        for i in 0..cols {
            if (mouth_col.0..mouth_col.1).contains(&i) && (mouth_row.0..mouth_row.1).contains(&j) {
                continue;
            }
            let [a, b, c, d] = [vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1)];
            indices.extend([[a, b, c], [a, c, d]]);
        }
    }
    let mut landmarks = BTreeMap::new();
    let mid_row = u32::midpoint(mouth_row.0, mouth_row.1);
    for (name, col) in [("mouth.R", mouth_col.0), ("mouth.L", mouth_col.1)] {
        let corner = vid(col, mid_row);
        let face_idx = indices
            .iter()
            .position(|tri| tri.contains(&corner))
            .expect("corner face");
        landmarks.insert(
            name.to_owned(),
            Anchor {
                face: u32::try_from(face_idx).expect("small mesh"),
                barycentric: indices[face_idx].map(|v| f32::from(u8::from(v == corner))),
            },
        );
    }
    Mesh {
        positions: positions.into(),
        polygon_sizes: Some(vec![4; indices.len() / 2].into()),
        indices: indices.into(),
        landmarks,
        ..Mesh::default()
    }
}

#[test]
fn closed_head_setback_preserves_zero_crossings_and_anatomical_z_ordering() {
    let cases = [
        (
            "spherical_closed_head",
            closed_head_mesh(
                (48, 32),
                DVec3::new(0.075, 0.085, 0.075),
                0.0,
                (21, 27),
                (10, 12),
                (0.0, 0.0),
            ),
        ),
        (
            "realistic_closed_head_y1.5m",
            closed_head_mesh(
                (48, 36),
                DVec3::new(0.075, 0.095, 0.085),
                1.5,
                (21, 27),
                (12, 14),
                (0.015, 0.012),
            ),
        ),
    ];

    for (label, head) in cases {
        let (rigged, skeleton, found) =
            build::rig(head, empty_context(None), None, None, &Lips::new(), None, true).expect(label);
        let m = &found.report["measurements"];
        for (vname, vm) in m["visemes"].as_object().expect("visemes") {
            assert_eq!(vm["lip_crossings"], 0, "{label}:{vname}");
            assert_eq!(vm["self_intersections"], 0, "{label}:{vname}");
            assert_eq!(vm["reversed_triangles"], 0, "{label}:{vname}");
        }

        let sel: Selection = serde_json::from_value(json!({})).expect("sel");
        let (parts, report) =
            build::layers(&rigged, empty_context(Some(skeleton)), &found.known, None, sel).expect(label);

        let clr = &report["clearance"];
        assert_eq!(clr["total_crossings"], 0, "{label} clearance: {clr}");
        assert_eq!(clr["max_poke_through_m"].as_f64().expect("poke"), 0.0, "{label}");
        assert!(
            clr["setback_applied_m"].as_f64().expect("setback") < 0.005,
            "{label} excessive setback: {clr}"
        );

        let z_mc = found.known.meta.center[2];
        let max_z = |mesh: &Mesh, pose: Option<&str>| -> f64 {
            let delta = pose.and_then(|n| mesh.morphs.iter().find(|(k, _)| k == n).map(|(_, m)| &m.positions));
            mesh.positions
                .iter()
                .enumerate()
                .map(|(i, p)| f64::from(p[2] + delta.map_or(0.0, |d| d[i][2])))
                .fold(f64::NEG_INFINITY, f64::max)
        };
        let min_z = |mesh: &Mesh, pose: Option<&str>| -> f64 {
            let delta = pose.and_then(|n| mesh.morphs.iter().find(|(k, _)| k == n).map(|(_, m)| &m.positions));
            mesh.positions
                .iter()
                .enumerate()
                .map(|(i, p)| f64::from(p[2] + delta.map_or(0.0, |d| d[i][2])))
                .fold(f64::INFINITY, f64::min)
        };

        for pose in [
            None,
            Some("mouth.aa"),
            Some("mouth.ih"),
            Some("mouth.ou"),
            Some("mouth.ee"),
            Some("mouth.oh"),
            Some("mouth.open"),
            Some("mouth.surprised"),
        ] {
            let cav_min_z = min_z(&parts["cavity"], pose);
            let tongue_max_z = max_z(&parts["tongue"], pose);
            let lower_max_z = max_z(&parts["teeth_lower"], pose);
            let upper_max_z = max_z(&parts["teeth_upper"], pose);
            assert!(
                cav_min_z < tongue_max_z
                    && tongue_max_z < lower_max_z
                    && lower_max_z < upper_max_z
                    && upper_max_z < z_mc,
                "{label}:{pose:?} violated front-to-back Z order: cav_min={cav_min_z}, tongue={tongue_max_z}, lower={lower_max_z}, upper={upper_max_z}, mouth={z_mc}"
            );
        }
    }
}

#[test]
fn orphan_edge_region_vertices_return_clean_error_without_panic() {
    let positions = vec![
        [-0.02, 0.0, 0.0],
        [0.0, 0.005, 0.0],
        [0.02, 0.0, 0.0],
        [0.0, -0.005, 0.0],
        [-0.02, 0.0, 0.05],
        [0.02, 0.0, 0.05],
        [0.02, 0.02, 0.05],
        [-0.02, 0.02, 0.05],
    ];
    let mut mesh = Mesh {
        positions: positions.into(),
        indices: vec![[4, 5, 6], [4, 6, 7]].into(),
        polygon_sizes: Some(vec![4].into()),
        ..Mesh::default()
    };
    let keys: Vec<u64> = mesh.point_keys().into_owned();
    mesh.attributes.insert(
        "region/mouth.upper".into(),
        Attribute {
            level: Level::Edge,
            carry: Carry::EdgeSplit,
            width: 1,
            values: Values::I32(vec![1, 1].into()),
            edges: Some(vec![[keys[0], keys[1]], [keys[1], keys[2]]].into()),
        },
    );
    mesh.attributes.insert(
        "region/mouth.lower".into(),
        Attribute {
            level: Level::Edge,
            carry: Carry::EdgeSplit,
            width: 1,
            values: Values::I32(vec![1, 1].into()),
            edges: Some(vec![[keys[0], keys[3]], [keys[3], keys[2]]].into()),
        },
    );
    let err = build::rig(mesh, empty_context(None), None, None, &Lips::new(), None, true)
        .err()
        .expect("orphan vertices must fail cleanly");
    assert!(err.to_string().contains("face triangles"), "unexpected error: {err}");
}

#[test]
fn large_spread_preserves_full_mesh_x_symmetry_and_numeric_landmark_sort() {
    let face = mouth_mask();
    let design = json!({"spread_lower": 3.0});
    let (rigged, _, _) =
        build::rig(face, empty_context(None), None, Some(&design), &Lips::new(), None, true).expect("large spread rig");
    let aa = morph(&rigged, "mouth.aa");
    let pos = &rigged.positions;
    let mut max_err = 0.0_f64;
    for i in 0..pos.len() {
        let p = DVec3::from(pos[i].map(f64::from));
        let mirror = DVec3::new(-p.x, p.y, p.z);
        let j = (0..pos.len())
            .min_by(|&a, &b| {
                let da = DVec3::from(pos[a].map(f64::from)).distance_squared(mirror);
                let db = DVec3::from(pos[b].map(f64::from)).distance_squared(mirror);
                da.total_cmp(&db)
            })
            .expect("nonempty");
        let di = DVec3::from(aa[i].map(f64::from));
        let dj = DVec3::from(aa[j].map(f64::from));
        max_err = max_err.max(di.distance(DVec3::new(-dj.x, dj.y, dj.z)));
    }
    assert!(max_err <= 1e-5, "spread_lower=3.0 X-symmetry error {max_err} > 1e-5");

    // Verify numeric (not lexicographic) sorting for numbered landmarks (e.g., index 10 after index 2).
    let mut numbered = mouth_mask();
    let op = opening::detect(&numbered, None, 5e-4).expect("opening");
    numbered.landmarks.clear();
    let anchor_for = |v: usize| -> Anchor {
        let v32 = u32::try_from(v).expect("u32");
        let fidx = numbered
            .indices
            .iter()
            .position(|tri| tri.contains(&v32))
            .expect("face");
        Anchor {
            face: u32::try_from(fidx).expect("u32"),
            barycentric: numbered.indices[fidx].map(|u| f32::from(u8::from(u == v32))),
        }
    };
    for (stem, chain) in [("mouth.upper.", &op.upper), ("mouth.lower.", &op.lower)] {
        for (i, &v) in chain.iter().enumerate() {
            // Use indices 0, 2, 10, 11, ... so lexicographic order ("0", "10", ..., "2") differs from numeric order.
            let suffix = match i {
                0 => 0,
                1 => 2,
                n => n + 8,
            };
            numbered.landmarks.insert(format!("{stem}{suffix}"), anchor_for(v));
        }
    }
    let detected = opening::detect(&numbered, None, 5e-4).expect("numeric numbered landmarks");
    assert_eq!(detected.upper, op.upper);
    assert_eq!(detected.lower, op.lower);
}
