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

#[test]
fn mirrored_fold_and_compressed_support_edge_name_the_nearby_curve() {
    let mut cage = Cage::new(&grid_mesh(7, 0.01)).expect("grid");
    for p in &mut cage.positions {
        p.x -= 0.03;
    }
    let settings: Settings = serde_json::from_value(json!({
        "mirror": true,
        "curves": {
            "mid_back": {"chain": [3,10,17,24,31,38,45], "curve": through(&[[0.,0.,0.],[0.,0.06,0.]]).expect("middle")},
            "ear": {"chain": [5,12,19,26,33,40,47], "curve": through(&[[0.02,0.,0.],[0.02,0.06,0.]]).expect("side"), "fold":true}
        }
    })).expect("settings");
    let goal = Goal::new(&cage, None, &settings).expect("mirrored lines");
    let grid = goal.sample(1).expect("grid");
    let sites = goal.sites(&grid, &cage.positions).expect("sites");
    let mut x = cage.positions.clone();
    x[21].x = -0.021;
    x[27].x = 0.021;
    let look = Look::new(&goal, &grid, &sites, &x).expect("look");
    assert_eq!(goal.nearest(&look.tracks, (x[21] + x[22]) / 2.), Some("ear"));
    let mut report = goal.audit(&look, None).expect("report");
    goal.review(&look, &cage.positions, &[], &mut report).expect("review");
    let warnings = report["warnings"].to_string();
    assert_eq!(warnings.matches("point_ids").count(), 1, "{warnings}");
    assert!(
        warnings.contains(&format!("{:?}", [cage.point_ids[21], cage.point_ids[22]])),
        "{warnings}"
    );
    assert!(
        warnings.contains("0.10") && warnings.contains("ear") && warnings.contains("near ("),
        "{warnings}"
    );
}

#[test]
fn strip_fairing_uses_the_smallest_multiplier_touching_any_of_its_points() {
    let mut cage = Cage::new(&grid_mesh(7, 0.01)).expect("grid");
    cage.regions.insert("rim".into(), BTreeSet::from([0]));
    let settings: Settings = serde_json::from_value(json!({
        "points": [[24,[0.03,0.03,0.]]],
        "regions": {"rim": {"fair":0.25}, "unmarked": {"fair":2.0}}
    }))
    .expect("settings");
    let goal = Goal::new(&cage, None, &settings).expect("regional fairing");
    let stage = Stage {
        fair: 2.,
        ..Stage::default()
    };
    let rows = goal.prior(&stage);
    let strips = fair_strips(&cage, &[]);
    let mut seen = [false; 2];
    for ((row, weight, _), strip) in rows.iter().rev().zip(strips.iter().rev()) {
        assert_eq!(row, strip);
        let rim = row.iter().any(|(i, _)| cage.faces[0].contains(i));
        seen[usize::from(rim)] = true;
        assert_eq!(*weight, DMat3::IDENTITY * if rim { 0.5 } else { 4. });
    }
    assert_eq!(seen, [true, true]);
}

#[test]
fn sealed_rows_can_compress_but_must_not_cross_even_within_tolerance() {
    let cage = Cage::new(&grid_mesh(5, 0.01)).expect("grid");
    let settings: Settings = serde_json::from_value(json!({
        "meets": [{"a": [5,6,7,8,9], "b": [10,11,12,13,14]}],
        "tolerance_m": 0.02
    }))
    .expect("seal");
    let goal = Goal::new(&cage, None, &settings).expect("paired lines");
    let grid = goal.sample(1).expect("grid");
    let mut x = cage.positions.clone();
    for p in &mut x[10..15] {
        p.y = 0.011;
    }
    for crossed in [false, true] {
        if crossed {
            for p in &mut x {
                p.y = -p.y;
            }
        }
        let look = Look::new(&goal, &grid, &[], &x).expect("look");
        let mut report = goal.audit(&look, None).expect("report");
        goal.review(&look, &cage.positions, &[], &mut report).expect("review");
        let warnings = report["warnings"].to_string();
        assert!(!warnings.contains("support rows"), "{warnings}");
        assert_eq!(warnings.contains("meets[0]"), crossed, "{warnings}");
    }
}

#[test]
fn overlapping_region_fair_keeps_explicit_values_above_one_and_takes_their_minimum() {
    let mut cage = Cage::new(&grid_mesh(7, 0.01)).expect("grid");
    cage.regions.insert("outer".into(), (0..24).collect());
    cage.regions.insert("inner".into(), (0..18).collect());
    cage.regions.insert("tight".into(), BTreeSet::from([0]));
    let settings: Settings = serde_json::from_value(json!({
        "points": [[24, [0.03, 0.03, 0.]]],
        "regions": {
            "inner": {"fair": 3.0},
            "tight": {"fair": 1.5},
            "unmarked": {"fair": 2.5}
        }
    }))
    .expect("settings");
    let goal = Goal::new(&cage, None, &settings).expect("overlapping fairing");
    let fair = goal.region_fair();
    assert_eq!(fair[0], 1.5);
    assert_eq!(fair[11], 3.0);
    assert_eq!(fair[24], 1.0);
    assert_eq!(fair[45], 2.5);
    let stage = Stage {
        fair: 2.,
        ..Stage::default()
    };
    let rows = goal.prior(&stage);
    let strips = fair_strips(&cage, &[]);
    let mut seen = BTreeSet::new();
    for ((row, weight, _), strip) in rows.iter().rev().zip(strips.iter().rev()) {
        assert_eq!(row, strip);
        let scale = strip.iter().map(|&(i, _)| fair[i]).fold(f64::INFINITY, f64::min);
        assert_eq!(*weight, DMat3::IDENTITY * (stage.fair * scale));
        seen.insert((stage.fair * scale).to_bits());
    }
    assert_eq!(seen, [2.0_f64, 3.0, 5.0, 6.0].into_iter().map(f64::to_bits).collect());
}

#[test]
fn mirrored_negative_x_fold_names_the_mirrored_curve_in_folded_warning() {
    let mut cage = Cage::new(&grid_mesh(7, 0.01)).expect("grid");
    for p in &mut cage.positions {
        p.x -= 0.03;
    }
    let settings: Settings = serde_json::from_value(json!({
        "mirror": true,
        "curves": {
            "mid_back": {"chain": [3,10,17,24,31,38,45], "curve": through(&[[0.,0.,0.],[0.,0.06,0.]]).expect("middle")},
            "ear": {"chain": [5,12,19,26,33,40,47], "curve": through(&[[0.02,0.,0.],[0.02,0.06,0.]]).expect("side"), "fold": true}
        }
    }))
    .expect("settings");
    let goal = Goal::new(&cage, None, &settings).expect("mirrored lines");
    let grid = goal.sample(2).expect("grid");
    let sites = goal.sites(&grid, &cage.positions).expect("sites");
    let mut x = cage.positions.clone();
    // Fold only the -X outer column back above column 1 without self-intersection.
    for row in 0..7 {
        x[row * 7].x = -0.012;
        x[row * 7].z = 0.002;
    }
    let look = Look::new(&goal, &grid, &sites, &x).expect("look");
    let mut report = goal.audit(&look, None).expect("audit");
    goal.review(&look, &cage.positions, &[], &mut report).expect("review");
    let folded = report["folded_face_ids"].as_array().expect("folded_face_ids");
    assert!(!folded.is_empty(), "expected -X folded faces: {report}");
    for id in folded {
        let face_id = id.as_u64().expect("face id");
        let f = cage.face_ids.iter().position(|&fid| fid == face_id).expect("face");
        let center_x = cage.faces[f].iter().map(|&i| x[i].x).sum::<f64>() / cage.faces[f].len() as f64;
        assert!(center_x < 0., "expected only -X folded faces, got center_x={center_x}");
    }
    let warnings = report["warnings"].as_array().expect("warnings");
    let fold_warning = warnings
        .iter()
        .filter_map(Value::as_str)
        .find(|w| w.contains("folded_face_ids"))
        .unwrap_or_else(|| panic!("missing folded_face_ids warning: {warnings:?}"));
    assert!(fold_warning.contains("beside ear"), "{fold_warning}");
    assert!(!fold_warning.contains("mid_back"), "{fold_warning}");
}

#[test]
fn bunched_reports_compression_along_a_sealed_chain_at_a_shared_corner() {
    let cage = Cage::new(&grid_mesh(5, 0.01)).expect("grid");
    // Chains a and b share corner 6; (6, 7) lies strictly on a, while (7, 12) crosses between a and b.
    let settings: Settings = serde_json::from_value(json!({
        "meets": [{"a": [6, 7, 8], "b": [6, 11, 12, 13]}],
        "tolerance_m": 0.02
    }))
    .expect("seal");
    let goal = Goal::new(&cage, None, &settings).expect("shared corner seal");
    let grid = goal.sample(1).expect("grid");
    let mut x = cage.positions.clone();
    x[7].x = x[6].x + 0.001;
    let look = Look::new(&goal, &grid, &[], &x).expect("look");
    let mut report = goal.audit(&look, None).expect("audit");
    goal.review(&look, &cage.positions, &[], &mut report).expect("review");
    let warnings = report["warnings"].to_string();
    assert!(
        warnings.contains("support rows bunch together")
            && warnings.contains(&format!("{:?}", [cage.point_ids[6], cage.point_ids[7]])),
        "{warnings}"
    );
    // Compressing the cross-chain sealed edge (7, 12) between only-a and only-b stays excluded.
    let mut cross = cage.positions.clone();
    cross[12].y = cross[7].y + 0.001;
    let look = Look::new(&goal, &grid, &[], &cross).expect("look");
    let mut report = goal.audit(&look, None).expect("audit");
    goal.review(&look, &cage.positions, &[], &mut report).expect("review");
    assert!(!report["warnings"].to_string().contains("support rows"), "{report}");
}

#[test]
fn meet_warnings_use_local_edge_tolerances_when_tolerance_is_omitted() {
    let cage = Cage::new(&grid_mesh(5, 0.01)).expect("grid");
    let settings: Settings = serde_json::from_value(json!({
        "meets": [
            {"a": [5, 6, 7, 8, 9], "b": [10, 11, 12, 13, 14]},
            {"a": [5, 6, 7, 8, 9], "b": [10, 11, 12, 13, 14], "mode": "clear", "gap_m": 0.01}
        ]
    }))
    .expect("meets without explicit tolerance");
    let goal = Goal::new(&cage, None, &settings).expect("meets goal");
    let grid = goal.sample(1).expect("grid");
    let check = |scale_y: f64| {
        let x: Vec<_> = cage
            .positions
            .iter()
            .map(|p| DVec3::new(p.x, p.y * scale_y, p.z))
            .collect();
        let look = Look::new(&goal, &grid, &[], &x).expect("look");
        let mut report = goal.audit(&look, None).expect("audit");
        goal.review(&look, &cage.positions, &[], &mut report).expect("review");
        let warnings = report["warnings"].to_string();
        (warnings.contains("meets[0]"), warnings.contains("meets[1]"))
    };
    // Local edge is 10 mm -> local tolerance is 1 mm.
    assert_eq!(check(0.05), (false, true));
    assert_eq!(check(0.2), (true, true));
    assert_eq!(check(0.95), (true, false));
}

#[test]
fn read_accepts_reexported_tolerance_type() {
    let mesh = grid_mesh(4, 0.01);
    let named = BTreeMap::from([("row".to_owned(), vec![4, 5, 6, 7])]);
    let tolerance = crate::subd::Tolerance::PerRegion {
        default: Some(0.002),
        overrides: BTreeMap::from([("row".to_owned(), 0.0005)]),
    };
    let found = crate::subd::read(&mesh, None, Settings::default(), &named, Some(tolerance)).expect("read");
    assert_eq!(found["curves"]["row"]["tolerance_m"], json!(0.0005));
}

fn centered_grid_mesh(n: usize, step: f32) -> Mesh {
    let half = (n - 1) as f32 * 0.5;
    let mut pts = Vec::with_capacity(n * n);
    for y in 0..n {
        for x in 0..n {
            pts.push([(x as f32 - half) * step, y as f32 * step, 0.]);
        }
    }
    cage(&pts, n, false).expect("valid centered grid")
}

fn centered_grid_with_regions() -> Mesh {
    let mut mesh = centered_grid_mesh(7, 0.01);
    let col_tris = |col: usize| -> kata_model::Column<u32> {
        (0..6)
            .flat_map(|r| {
                let f = u32::try_from(r * 6 + col).expect("u32");
                [2 * f, 2 * f + 1]
            })
            .collect::<Vec<_>>()
            .into()
    };
    mesh.regions.insert("ear.L".into(), col_tris(5));
    mesh.regions.insert("ear.R".into(), col_tris(0));
    mesh.regions.insert("eye.L".into(), col_tris(4));
    mesh.regions.insert("eye.R".into(), col_tris(1));
    mesh.regions.insert("patch_only.L".into(), col_tris(3));
    mesh
}

#[test]
fn mirrored_region_fair_inherits_one_sided_rules_and_respects_explicit_opposite() {
    let mut mesh = centered_grid_with_regions();
    let all_tris: kata_model::Column<u32> = (0..72u32).collect::<Vec<_>>().into();
    mesh.regions.insert("head".into(), all_tris);

    let cage = Cage::new(&mesh).expect("centered cage");
    let twins = Twins::new(&cage).expect("twins");

    // 1. One-sided ear.L fair=0.25 under bilateral head fair=2.0 propagates identically to ear.R.
    let one_sided: Settings = serde_json::from_value(json!({
        "mirror": true,
        "points": [[24, [0., 0.03, 0.004]]],
        "stages": [{"level": 2, "iterations": 6, "fair": 2.0}],
        "regions": {"head": {"fair": 2.0}, "ear.L": {"fair": 0.25}}
    }))
    .expect("one-sided fair settings");
    let both_sided: Settings = serde_json::from_value(json!({
        "mirror": true,
        "points": [[24, [0., 0.03, 0.004]]],
        "stages": [{"level": 2, "iterations": 6, "fair": 2.0}],
        "regions": {"head": {"fair": 2.0}, "ear.L": {"fair": 0.25}, "ear.R": {"fair": 0.25}}
    }))
    .expect("both-sided fair settings");
    let f_one = Goal::new(&cage, None, &one_sided).expect("one-sided").region_fair();
    assert_eq!(f_one, Goal::new(&cage, None, &both_sided).expect("both").region_fair());
    for i in 0..f_one.len() {
        assert_eq!(f_one[i], f_one[twins.of(i)], "asymmetric fair at vertex {i}");
    }
    assert_eq!((f_one[6], f_one[0], f_one[24]), (0.25, 0.25, 2.0));
    let (fit_one, _) = fit(&mesh, None, &one_sided).expect("one-sided fit");
    let (fit_both, _) = fit(&mesh, None, &both_sided).expect("both-sided fit");
    assert_eq!(fit_one.positions, fit_both.positions);

    // 2. Fair > 1.0 mirrors to ear.R; unilateral patch_only.L (no .R tag) mirrors to -X; explicit ear.R wins.
    let no_head = centered_grid_with_regions();
    let cage_no_head = Cage::new(&no_head).expect("cage without head");
    let high_fair: Settings = serde_json::from_value(json!({
        "mirror": true,
        "points": [[24, [0., 0.03, 0.004]]],
        "regions": {"ear.L": {"fair": 3.0}, "unmarked": {"fair": 2.0}}
    }))
    .expect("high fair settings");
    let f_high = Goal::new(&cage_no_head, None, &high_fair)
        .expect("high goal")
        .region_fair();
    assert_eq!((f_high[6], f_high[0]), (3.0, 3.0));

    let no_twin: Settings = serde_json::from_value(json!({
        "mirror": true,
        "points": [[24, [0., 0.03, 0.004]]],
        "regions": {"patch_only.L": {"fair": 0.1}, "unmarked": {"fair": 2.0}}
    }))
    .expect("unilateral-only settings");
    let f_uni = Goal::new(&cage_no_head, None, &no_twin)
        .expect("unilateral")
        .region_fair();
    for i in 0..f_uni.len() {
        assert_eq!(f_uni[i], f_uni[twins.of(i)], "asymmetric unilateral fair at vertex {i}");
    }
    assert_eq!((f_uni[4], f_uni[2]), (0.1, 0.1));

    let explicit_both: Settings = serde_json::from_value(json!({
        "mirror": true,
        "points": [[24, [0., 0.03, 0.004]]],
        "regions": {"ear.L": {"fair": 0.25}, "ear.R": {"fair": 0.5}}
    }))
    .expect("explicit opposite settings");
    let f_exp = Goal::new(&cage_no_head, None, &explicit_both)
        .expect("explicit")
        .region_fair();
    assert_eq!((f_exp[6], f_exp[0]), (0.25, 0.5));
}

#[test]
fn mirrored_cover_inherits_feature_regions_tolerance_weight_and_target() {
    let mesh = centered_grid_with_regions();
    let mut target = mesh.clone();
    for p in std::sync::Arc::make_mut(&mut target.positions) {
        p[2] = 0.004;
    }
    let cage = Cage::new(&mesh).expect("cage");
    let twins = Twins::new(&cage).expect("twins");
    let face_twins = twins.face_twins(&cage);

    // 1. feature_regions with only eye.L mirrors tolerance and weight to eye.R.
    let feat_one: Settings =
        serde_json::from_value(json!({"backend": "cpu", "mirror": true, "feature_regions": ["eye.L"]})).expect("f1");
    let feat_both: Settings =
        serde_json::from_value(json!({"backend": "cpu", "mirror": true, "feature_regions": ["eye.L", "eye.R"]}))
            .expect("f2");
    let g_f1 = Goal::new(&cage, Some(&target), &feat_one).expect("feat one goal");
    let g_f2 = Goal::new(&cage, Some(&target), &feat_both).expect("feat both goal");
    for f in 0..cage.faces.len() {
        let p1 = &g_f1.patches[g_f1.owner[f]];
        let p2 = &g_f2.patches[g_f2.owner[f]];
        let pm = &g_f1.patches[g_f1.owner[face_twins[f].expect("mirror face")]];
        assert_eq!((p1.tolerance, p1.weight), (p2.tolerance, p2.weight));
        assert_eq!((p1.tolerance, p1.weight), (pm.tolerance, pm.weight));
    }

    // 2. Freed ear.L + custom tolerance/weight/target on eye.L + unilateral patch_only.L (no .R tag).
    let settings_one: Settings = serde_json::from_value(json!({
        "backend": "cpu",
        "mirror": true,
        "regions": {
            "ear.L": {"weight": 0.0},
            "eye.L": {"tolerance_m": 0.0001, "weight": 6.0, "target": "eye.L"},
            "patch_only.L": {"weight": 0.0}
        }
    }))
    .expect("settings one");
    let goal = Goal::new(&cage, Some(&target), &settings_one).expect("combined goal");
    assert_eq!(
        (goal.patches[goal.owner[5]].weight, goal.patches[goal.owner[0]].weight),
        (0.0, 0.0)
    );
    assert_eq!(
        (goal.patches[goal.owner[3]].weight, goal.patches[goal.owner[2]].weight),
        (0.0, 0.0)
    );
    let (p_eye_l, p_eye_r) = (&goal.patches[goal.owner[4]], &goal.patches[goal.owner[1]]);
    assert_eq!((p_eye_l.tolerance, p_eye_l.weight), (0.0001, 6.0));
    assert_eq!((p_eye_r.tolerance, p_eye_r.weight), (0.0001, 6.0));
    assert_ne!(p_eye_l.projector, 0);
    assert_ne!(p_eye_r.projector, 0);
    assert_ne!(p_eye_l.projector, p_eye_r.projector);

    // 3. End-to-end mirrored fit matches specifying both sides explicitly and stays bit-exact symmetric.
    let settings_lr_only: Settings = serde_json::from_value(json!({
        "backend": "cpu",
        "mirror": true,
        "regions": {"ear.L": {"weight": 0.0}, "eye.L": {"tolerance_m": 0.0001, "weight": 6.0, "target": "eye.L"}}
    }))
    .expect("lr only");
    let settings_both: Settings = serde_json::from_value(json!({
        "backend": "cpu",
        "mirror": true,
        "regions": {
            "ear.L": {"weight": 0.0},
            "ear.R": {"weight": 0.0},
            "eye.L": {"tolerance_m": 0.0001, "weight": 6.0, "target": "eye.L"},
            "eye.R": {"tolerance_m": 0.0001, "weight": 6.0, "target": "eye.R"}
        }
    }))
    .expect("both");
    let (fit_one, _) = fit(&mesh, Some(&target), &settings_lr_only).expect("fit one");
    let (fit_both, _) = fit(&mesh, Some(&target), &settings_both).expect("fit both");
    assert_eq!(fit_one.positions, fit_both.positions);
    for i in 0..fit_one.positions.len() {
        let a = fit_one.positions[i];
        assert_eq!([-a[0], a[1], a[2]], fit_one.positions[twins.of(i)]);
    }

    // 4. Explicit right-side tolerance takes precedence when both sides are given.
    let explicit_both: Settings = serde_json::from_value(json!({
        "backend": "cpu",
        "mirror": true,
        "regions": {"eye.L": {"tolerance_m": 0.0001}, "eye.R": {"tolerance_m": 0.0002}}
    }))
    .expect("explicit both");
    let g_exp = Goal::new(&cage, Some(&target), &explicit_both).expect("explicit goal");
    assert_eq!(
        (
            g_exp.patches[g_exp.owner[4]].tolerance,
            g_exp.patches[g_exp.owner[1]].tolerance
        ),
        (0.0001, 0.0002)
    );
}

#[test]
fn mirror_target_region_separates_adjacent_body_regions_and_keeps_narrow_midline() {
    // 1.7 m tall body span with closely spaced 3 mm eyelid regions and a narrow 0.8 mm midline bridge.
    let pts = vec![
        // Body extent anchor triangles (y in [0, 1.7])
        [-0.2_f32, 0.0, 0.0],
        [0.2, 0.0, 0.0],
        [0.0, 1.7, 0.0],
        // upper_lid.L: x in [0.02, 0.04], y in [1.553, 1.556]
        [0.02, 1.553, 0.05],
        [0.04, 1.553, 0.05],
        [0.03, 1.556, 0.05],
        // lower_lid.L: x in [0.02, 0.04], y in [1.549, 1.552] (only 4 mm below upper_lid!)
        [0.02, 1.549, 0.05],
        [0.04, 1.549, 0.05],
        [0.03, 1.552, 0.05],
        // upper_lid.R
        [-0.04, 1.553, 0.05],
        [-0.02, 1.553, 0.05],
        [-0.03, 1.556, 0.05],
        // lower_lid.R
        [-0.04, 1.549, 0.05],
        [-0.02, 1.549, 0.05],
        [-0.03, 1.552, 0.05],
        // narrow midline nose_bridge: x in [-0.0004, +0.0004] (< mid_eps = 1.7 mm)
        [-0.0004, 1.550, 0.06],
        [0.0004, 1.550, 0.06],
        [0.0, 1.560, 0.06],
    ];
    let indices = vec![[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11], [12, 13, 14], [15, 16, 17]];
    let mut target = Mesh {
        positions: pts.into(),
        indices: indices.into(),
        ..Mesh::default()
    };
    target.regions.insert("upper_lid.L".into(), vec![1u32].into());
    target.regions.insert("lower_lid.L".into(), vec![2u32].into());
    target.regions.insert("upper_lid.R".into(), vec![3u32].into());
    target.regions.insert("lower_lid.R".into(), vec![4u32].into());
    target.regions.insert("nose_bridge".into(), vec![5u32].into());

    assert_eq!(
        mirror_target_region(&target, "upper_lid.L").as_deref(),
        Some("upper_lid.R")
    );
    assert_eq!(
        mirror_target_region(&target, "lower_lid.L").as_deref(),
        Some("lower_lid.R")
    );
    assert_eq!(
        mirror_target_region(&target, "nose_bridge").as_deref(),
        Some("nose_bridge")
    );

    // Removing upper_lid.R must NOT fall back to nearby lower_lid.R 4 mm away.
    target.regions.remove("upper_lid.R");
    assert_eq!(mirror_target_region(&target, "upper_lid.L"), None);
}

#[test]
fn mirrored_cover_handles_feature_vs_coarse_tolerance_and_alias_feature_dominance() {
    let mut mesh = centered_grid_with_regions();
    // Add an alias region sharing eye.L's exact face set with alphabetical name before eye.L.
    let eye_l_tris = mesh.regions["eye.L"].clone();
    mesh.regions.insert("a_eye_alias.L".into(), eye_l_tris);
    let mut target = mesh.clone();
    for p in std::sync::Arc::make_mut(&mut target.positions) {
        p[2] = 0.004;
    }
    let cage = Cage::new(&mesh).expect("cage");

    // 1. eye.L has feature=true while eye.R has explicit tolerance_m >= coarse: neither fails validation.
    let mixed: Settings = serde_json::from_value(json!({
        "backend": "cpu",
        "mirror": true,
        "tolerance_m": 0.0005,
        "regions": {
            "eye.L": {"feature": true},
            "eye.R": {"tolerance_m": 0.001}
        }
    }))
    .expect("mixed feature/coarse settings");
    let g_mixed = Goal::new(&cage, Some(&target), &mixed).expect("mixed goal must not fail");
    assert!(g_mixed.patches[g_mixed.owner[4]].tolerance < 0.0005);
    assert_eq!(g_mixed.patches[g_mixed.owner[1]].tolerance, 0.001);

    // 2. When two alias regions share eye.L's faces with feature=false and feature=true, true dominates on eye.R.
    let alias_settings: Settings = serde_json::from_value(json!({
        "backend": "cpu",
        "mirror": true,
        "tolerance_m": 0.0005,
        "regions": {
            "a_eye_alias.L": {"feature": false},
            "eye.L": {"feature": true}
        }
    }))
    .expect("alias settings");
    let g_alias = Goal::new(&cage, Some(&target), &alias_settings).expect("alias goal");
    assert!(g_alias.patches[g_alias.owner[1]].tolerance < 0.0005);
    assert_eq!(g_alias.patches[g_alias.owner[1]].weight, 4.0);
}
