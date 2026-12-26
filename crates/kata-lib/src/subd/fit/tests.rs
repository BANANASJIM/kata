use super::*;
use crate::subd::{cage, crease::set_crease, curve::through, evaluate};

fn grid_mesh(n: usize, step: f32) -> Mesh {
    let mut pts = Vec::with_capacity(n * n);
    for y in 0..n {
        for x in 0..n {
            pts.push([x as f32 * step, y as f32 * step, 0.]);
        }
    }
    cage(&pts, n, false).expect("valid grid")
}

#[test]
fn settle_reduces_curve_start_shape_bias_without_folding() {
    let mesh = grid_mesh(7, 0.01);
    let row3: Vec<usize> = (0..7).map(|x| 3 * 7 + x).collect();
    let goal_pts: Vec<[f64; 3]> = (0..7)
        .map(|x| {
            let xf = f64::from(x) * 0.01;
            let z = 0.01 * (std::f64::consts::PI * xf / 0.06).sin();
            [xf, 0.03, z]
        })
        .collect();
    let base_settings = |settle: bool| {
        let mut curves = BTreeMap::new();
        curves.insert(
            "arch".into(),
            lines::Spec::on(row3.clone(), through(&goal_pts).expect("valid curve"), 0.0005),
        );
        Settings {
            curves,
            settle,
            ..Settings::default()
        }
    };
    let (_, plain) = fit(&mesh, None, &base_settings(false)).expect("plain fit");
    let (_, settled) = fit(&mesh, None, &base_settings(true)).expect("settled fit");
    let max_plain = plain["curves"]["arch"]["max_m"].as_f64().expect("numeric measure");
    let max_settled = settled["curves"]["arch"]["max_m"].as_f64().expect("numeric measure");
    assert!(max_plain > 2e-4, "expected start bias > 0.2mm, got {max_plain}");
    assert!(
        max_settled < 5e-5,
        "expected settled < 0.05mm, got {max_settled} (plain {max_plain})"
    );
    assert_eq!(settled["folded_face_ids"], json!([]));
}

#[test]
fn points_pins_limit_positions_directly() {
    let mesh = grid_mesh(5, 0.01);
    let targets = vec![(12, [0.02, 0.02, 0.006]), (7, [0.02, 0.01, 0.003])];
    let settings = Settings {
        points: targets.clone(),
        tolerance_m: Some(1e-4),
        settle: true,
        ..Settings::default()
    };
    let (fitted, report) = fit(&mesh, None, &settings).expect("points fit");
    let eval = evaluate(&fitted, 2).expect("evaluate fitted");
    for (v, goal) in targets {
        let p = double(eval.positions[v]);
        assert!(p.distance(DVec3::from(goal)) < 5e-5, "v={v} p={p:?} goal={goal:?}");
    }
    assert!(report["points"]["max_m"].as_f64().expect("numeric measure") < 5e-5);
}

#[test]
fn size_and_fixed_scale_free_part_while_holding_fixed_exact() {
    let mesh = grid_mesh(7, 0.01);
    let fixed: Vec<usize> = (0..7).collect();
    let top: Vec<usize> = (0..7).map(|x| 6 * 7 + x).collect();
    let curve = through(&[[0.006, 0.048, 0.], [0.03, 0.048, 0.], [0.054, 0.048, 0.]]).expect("curve");
    let mut curves = BTreeMap::new();
    curves.insert("top".into(), lines::Spec::on(top, curve, 5e-4));
    let settings = Settings {
        curves,
        fixed: fixed.clone(),
        size: Some(0.8),
        ..Settings::default()
    };
    let (fitted, report) = fit(&mesh, None, &settings).expect("size+fixed fit");
    for &v in &fixed {
        assert_eq!(fitted.positions[v], mesh.positions[v]);
    }
    assert!((report["whole"]["size"].as_f64().expect("numeric measure") - 0.8).abs() < 1e-6);
    assert_eq!(report["folded_face_ids"], json!([]));
}

#[test]
fn first_point_move_preserves_cage_and_limit_triangles() {
    let mesh = grid_mesh(7, 0.01);
    let cage = Cage::new(&mesh).expect("grid");
    let surface = cage.surface(2, Vec::new(), false).expect("samples");
    for settle in [false, true] {
        let settings = Settings {
            fixed: (0..49).filter(|&i| i != 24).collect(),
            points: vec![(24, [0.0405, 0.03, 0.])],
            tolerance_m: Some(1e-5),
            settle,
            ..Settings::default()
        };
        let (result, report) = fit(&mesh, None, &settings).expect("fit");
        let fitted = Cage::new(&result).expect("fitted grid");
        let positive = |faces: &[Vec<usize>], x: &[DVec3]| {
            for face in faces {
                for tri in face[1..].windows(2) {
                    assert!((x[tri[0]] - x[face[0]]).cross(x[tri[1]] - x[face[0]]).z > 0.);
                }
            }
        };
        positive(&cage.faces, &fitted.positions);
        positive(&surface.faces, &surface.positions(&fitted.positions));
        assert!(report["points"]["max_m"].as_f64().expect("residual") > 1e-5);
        assert!(report["warnings"].to_string().contains("turn over"));
    }
}

#[test]
fn audit_finds_reversed_triangles_inside_quads_by_stable_id() {
    let mesh = grid_mesh(7, 0.01);
    let cage = Cage::new(&mesh).expect("grid");
    let settings = Settings {
        points: vec![(24, [0.0405, 0.03, 0.])],
        ..Settings::default()
    };
    let goal = Goal::new(&cage, None, &settings).expect("point goal");
    let grid = goal.sample(2).expect("samples");
    let mut x = cage.positions.clone();
    x[24].x = 0.053_607;
    let look = Look::new(&goal, &grid, &[], &x).expect("look");
    let mut report = goal.audit(&look, None).expect("audit");
    goal.review(&look, &cage.positions, &[], &mut report).expect("review");
    assert_eq!(report["folded_face_ids"], json!([cage.face_ids[15], cage.face_ids[21]]));
}

#[test]
fn point_misses_use_the_current_crease_and_corner_weights() {
    let mut smooth = grid_mesh(5, 0.01);
    let mut positions = smooth.positions.to_vec();
    positions[12][2] = 0.01;
    smooth.positions = positions.into();
    let edge = set_crease(&smooth, &[[11, 12], [12, 13]], &[], 2.).expect("edge");
    let corner = set_crease(&smooth, &[], &[12], 2.).expect("corner");
    for current in [&edge, &corner] {
        let target = evaluate(current, 2).expect("evaluation").positions[12];
        let settings = Settings {
            points: vec![(12, target.map(f64::from))],
            ..Settings::default()
        };
        let report = measure(current, Some(&smooth), None, &settings, 2, None).expect("measurement");
        assert_eq!(report["points"]["at_m"], json!(target));
        assert!(report["points"]["max_m"].as_f64().expect("miss") < 1e-9);
    }
}

#[test]
fn a_coarse_stage_preserves_the_requested_output_grid() {
    let mesh = grid_mesh(2, 0.02);
    let settings = Settings {
        fixed: vec![0, 1, 2],
        points: vec![(3, [0.008, 0.008, 0.])],
        stages: Some(
            [2, 3]
                .map(|level| Stage {
                    level,
                    ..Stage::default()
                })
                .to_vec(),
        ),
        tolerance_m: Some(1e-5),
        settle: true,
        ..Settings::default()
    };
    let (fitted, report) = fit(&mesh, None, &settings).expect("fit");
    let result = evaluate(&fitted, 3).expect("final surface");
    for triangle in result.indices.iter() {
        let [a, b, c] = triangle.map(|v| double(result.positions[v as usize]));
        assert!((b - a).cross(c - a).z > 0.);
    }
    assert_eq!(report["folded_face_ids"], json!([]));
}

#[test]
fn audit_names_saved_triangles_that_collapsed() {
    let mesh = grid_mesh(5, 0.01);
    let cage = Cage::new(&mesh).expect("grid");
    let settings = Settings {
        points: vec![(12, [0.0305, 0.02, 0.])],
        ..Settings::default()
    };
    let goal = Goal::new(&cage, None, &settings).expect("point goal");
    let grid = goal.sample(2).expect("samples");
    let mut x = cage.positions.clone();
    x[12] = x[13];
    let look = Look::new(&goal, &grid, &[], &x).expect("look");
    let mut report = goal.audit(&look, None).expect("audit");
    goal.review(&look, &cage.positions, &[], &mut report).expect("review");
    assert_eq!(report["folded_face_ids"], json!([cage.face_ids[6], cage.face_ids[10]]));
}

#[test]
fn boundary_projection_recovers_a_proper_rotation_and_an_inclined_plane() {
    let mut mesh = grid_mesh(4, 0.01);
    for p in std::sync::Arc::make_mut(&mut mesh.positions) {
        p[2] = p[0] + p[1];
    }
    let cage = Cage::new(&mesh).expect("grid");
    let ring = [0, 1, 2, 3, 7, 11, 15, 14, 13, 12, 8, 4, 0];
    let rotation = DQuat::from_rotation_x(0.7);
    for mode in ["rigid", "planar", "fixed"] {
        let settings: Settings = serde_json::from_value(json!({
            "boundary_locks": {"rim":{"chain":ring,"mode":mode}},
            "points":[[5,[0.01,0.01,0.03]]]
        }))
        .expect("settings");
        let goal = Goal::new(&cage, None, &settings).expect("lock");
        let mut x: Vec<_> = cage.positions.iter().map(|&p| rotation * p + DVec3::Y).collect();
        let expected = x.clone();
        if mode == "rigid" {
            let center = ring[..12].iter().map(|&i| x[i]).sum::<DVec3>() / 12.;
            for p in &mut x {
                *p = center + (*p - center) * 1.4;
            }
        }
        goal.locks.project(&cage.positions, &mut x);
        for i in ring {
            match mode {
                "rigid" => assert!(x[i].distance(expected[i]) < 1e-10),
                "planar" => assert!((x[i].z - x[i].x - x[i].y).abs() < 1e-8),
                _ => assert_eq!(x[i], cage.positions[i]),
            }
        }
    }
}

#[test]
fn fair_and_hinge_respect_authored_fold_curves() {
    // 7x7 tent with a crisp fold ridge along row y = 3.
    let n = 7_usize;
    let mut pts = Vec::with_capacity(n * n);
    for y in 0..n {
        for x in 0..n {
            let z = (y as f32 - 3.0).abs().mul_add(-0.006, 0.02);
            pts.push([(x as f32 - 3.0) * 0.01, y as f32 * 0.01, z]);
        }
    }
    let mesh = cage(&pts, n, false).expect("tent");
    let ridge: Vec<usize> = (0..n).map(|x| 3 * n + x).collect();
    let ridge_pts: Vec<[f64; 3]> = ridge.iter().map(|&v| double(pts[v]).to_array()).collect();

    let run = |fold: bool| {
        let mut spec = lines::Spec::on(ridge.clone(), through(&ridge_pts).expect("ridge curve"), 0.002);
        spec.fold = fold;
        let mut curves = BTreeMap::new();
        curves.insert("ridge".into(), spec);
        let settings = Settings {
            curves,
            fixed: (0..n).chain((n - 1) * n..n * n).collect(),
            stages: Some(vec![Stage {
                level: 2,
                iterations: 12,
                fair: 2.0,
                hinge: 2.0,
                bend: 0.01,
                stretch: 0.002,
                ..Stage::default()
            }]),
            ..Settings::default()
        };
        let (out, _) = fit(&mesh, None, &settings).expect("fit");
        // Measure ridge sharpness: difference in z between ridge center (y=3) and adjacent rows (y=2, y=4).
        let z_mid = f64::from(out.positions[3 * n + 3][2]);
        let z_adj = f64::midpoint(
            f64::from(out.positions[2 * n + 3][2]),
            f64::from(out.positions[4 * n + 3][2]),
        );
        z_mid - z_adj
    };

    let preserved = run(true);
    let washed = run(false);
    assert!(
        preserved > 0.0055,
        "fold=true must preserve ridge height drop (~0.006), got {preserved}"
    );
    assert!(
        preserved > washed + 0.001,
        "fold=true ({preserved}) should stay noticeably crisper than fold=false ({washed})"
    );
}

#[test]
fn meets_seal_closes_separated_chains_with_mirror_and_zero_crossings() {
    // Symmetric two-lip strip: upper sheet (y in [0.003, 0.023]) and lower sheet (y in [-0.023, -0.003])
    // in one mesh, symmetric about x = 0.
    let nx = 7_usize;
    let ny = 3_usize;
    let mut pts = Vec::new();
    let mut faces = Vec::new();
    for &sign in &[1.0_f32, -1.0_f32] {
        let base = u32::try_from(pts.len()).expect("u32");
        let stride = u32::try_from(nx).expect("u32");
        for j in 0..ny {
            for i in 0..nx {
                let x = (i as f32 - 3.0) * 0.01;
                let y = sign * (j as f32).mul_add(0.01, 0.003);
                pts.push([x, y, 0.0]);
            }
        }
        for j in 0..ny - 1 {
            for i in 0..nx - 1 {
                let a = base + u32::try_from(j * nx + i).expect("u32");
                let b = a + 1;
                let c = a + stride + 1;
                let d = a + stride;
                if sign > 0.0 {
                    faces.push([a, b, c, d]);
                } else {
                    faces.push([a, d, c, b]);
                }
            }
        }
    }
    let mut indices = Vec::new();
    let mut sizes = Vec::new();
    for q in &faces {
        indices.push([q[0], q[1], q[2]]);
        indices.push([q[0], q[2], q[3]]);
        sizes.push(4_u32);
    }
    let mesh = Mesh {
        positions: pts.into(),
        indices: indices.into(),
        polygon_sizes: Some(sizes.into()),
        ..Mesh::default()
    };
    let upper_rim: Vec<usize> = (0..nx).collect();
    let lower_rim: Vec<usize> = (0..nx).map(|i| ny * nx + i).collect();
    let fixed: Vec<usize> = (0..nx)
        .map(|i| (ny - 1) * nx + i)
        .chain((0..nx).map(|i| ny * nx + (ny - 1) * nx + i))
        .collect();

    let settings: Settings = serde_json::from_value(json!({
        "meets": [{"a": upper_rim, "b": lower_rim, "gap_m": 0.0, "tolerance_m": 0.0002, "mode": "seal"}],
        "fixed": fixed,
        "mirror": true,
    }))
    .expect("meet settings");
    let (fitted, report) = fit(&mesh, None, &settings).expect("seal fit");
    assert_eq!(report["folded_face_ids"], json!([]));
    let meet = &report["meets"][0];
    assert_eq!(meet["mode"], "seal");
    assert_eq!(meet["crossings"], 0);
    assert!(
        meet["max_gap_m"].as_f64().expect("max_gap_m") < 5e-4,
        "expected sealed rims, got {meet}"
    );
    // Check mirror symmetry across x = 0.
    for i in 0..nx {
        let l = fitted.positions[i];
        let r = fitted.positions[nx - 1 - i];
        assert!((l[0] + r[0]).abs() < 1e-6);
        assert!((l[1] - r[1]).abs() < 1e-6);
        assert!((l[2] - r[2]).abs() < 1e-6);
    }
}

#[test]
fn meets_clear_maintains_minimum_gap_without_pulling_apart_far_chains() {
    let mut mesh = grid_mesh(5, 0.01);
    // Push row 2 very close to row 1 (0.001 m apart instead of 0.01 m).
    let positions = std::sync::Arc::make_mut(&mut mesh.positions);
    for x in 0..5 {
        positions[2 * 5 + x][1] = 0.011;
    }
    let row1: Vec<usize> = (0..5).map(|x| 5 + x).collect();
    let row2: Vec<usize> = (0..5).map(|x| 2 * 5 + x).collect();
    let settings: Settings = serde_json::from_value(json!({
        "meets": [{"a": row2, "b": row1, "gap_m": 0.005, "tolerance_m": 0.0002, "mode": "clear"}],
        "fixed": [0, 1, 2, 3, 4, 20, 21, 22, 23, 24],
    }))
    .expect("clear settings");
    let (_, report) = fit(&mesh, None, &settings).expect("clear fit");
    assert_eq!(report["folded_face_ids"], json!([]));
    let meet = &report["meets"][0];
    assert_eq!(meet["mode"], "clear");
    assert_eq!(meet["crossings"], 0);
    assert!(
        meet["min_signed_gap_m"].as_f64().expect("min_signed_gap_m") >= 0.0045,
        "expected clearance >= 4.5 mm, got {meet}"
    );
}

#[test]
fn stiffness_post_step_is_fold_guarded_and_constraints_check_boundary_locks() {
    let mut mesh = grid_mesh(5, 0.01);
    // Sharp stiffness jump: center vertex 12 has stiffness 0.0 while neighbor 13 has stiffness 0.9.
    let mut stiff = vec![0.0_f32; 25];
    stiff[13] = 0.9;
    mesh.attributes
        .insert("stiffness".into(), kata_model::Attribute::floats(1, stiff));

    let ring = [0, 1, 2, 3, 4, 9, 14, 19, 24, 23, 22, 21, 20, 15, 10, 5, 0];
    let settings: Settings = serde_json::from_value(json!({
        "boundary_locks": {"rim": {"chain": ring, "mode": "planar"}},
        "points": [[12, [0.029, 0.02, 0.0]], [13, [0.039, 0.02, 0.0]]],
        "tolerance_m": 1e-4,
    }))
    .expect("settings");
    let (fitted, report) = fit(&mesh, None, &settings).expect("fit");
    assert_eq!(report["folded_face_ids"], json!([]));

    // Verify Settings::constraints() includes boundary_locks and detects violations.
    let constraints = settings.constraints(&mesh).expect("constraints");
    assert!(!constraints.is_empty());
    let check_ok = constraints.check(&fitted);
    assert_eq!(check_ok["satisfied"], true);
    assert_eq!(check_ok["groups"]["boundary_locks.rim"]["mode"], "planar");
    assert_eq!(check_ok["groups"]["boundary_locks.rim"]["violated"], 0);

    let mut broken = fitted;
    std::sync::Arc::make_mut(&mut broken.positions)[0][2] += 0.01;
    let check_bad = constraints.check(&broken);
    assert_eq!(check_bad["satisfied"], false);
    assert!(
        check_bad["groups"]["boundary_locks.rim"]["violated"]
            .as_u64()
            .expect("violated")
            > 0
    );
}
