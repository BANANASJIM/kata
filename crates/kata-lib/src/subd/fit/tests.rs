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
