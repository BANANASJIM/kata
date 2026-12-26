use super::{Channel, Connections, Found, Places, Rows, slide::Reference};
use glam::{DVec3, Vec3};
use kata_model::Mesh;
use serde_json::json;

macro_rules! target {
    ($spec:tt) => {
        serde_json::from_value::<super::Target>(json!($spec)).expect("connection target")
    };
}

fn tile(width: f32, z: f32) -> Mesh {
    Mesh {
        positions: [[-width, 0., z], [width, 0., z], [0., 1., z]].into(),
        indices: [[0, 1, 2]].into(),
        point_ids: Some([10, 20, 30].into()),
        ..Mesh::default()
    }
}

fn rows(mesh: &Mesh) -> Rows {
    mesh.point_keys()
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, vec![i]))
        .collect()
}

#[test]
fn bind_decodes_per_point_amounts_and_rejects_invalid_nested_values() -> Result<(), String> {
    let mesh = tile(1., 0.);
    let target = target!({
        "id":"pin", "support":"base", "point_ids":[20,10],
        "weight":[0.25,1], "morphs":{"lift":[0,0.5]}
    });
    let saved = Connections::capture(&mesh, &rows(&mesh), vec![target], |_| Ok(&mesh))?;
    let pin = &saved.groups[0];
    assert_eq!(pin.morph_share("lift", 10), Some(0.5));
    assert_eq!(pin.morph_share("lift", 20), Some(0.));
    assert!((pin.rest_share(20) - 0.25).abs() < f32::EPSILON);
    for bad in [json!([true, 1]), json!([0, 2]), json!("all")] {
        let spec = json!({"id":"pin","support":"base","point_ids":[20,10],"morphs":{"lift":bad}});
        assert!(serde_json::from_value::<super::Target>(spec).is_err());
    }
    Ok(())
}

#[test]
fn captured_anchor_distinguishes_polygon_id_from_fan_row() -> Result<(), String> {
    let input = tile(0.5, 0.25);
    let support = Mesh {
        positions: [[0.; 3], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.], [2., 0., 0.]].into(),
        indices: [[1, 4, 2], [0, 1, 2], [0, 2, 3]].into(),
        polygon_sizes: Some([3, 4].into()),
        point_ids: Some([11, 12, 13, 14, 15].into()),
        face_ids: Some([7, u64::MAX].into()),
        ..Mesh::default()
    };
    let target =
        target!({"id":"a","support":"base","point_ids":[10],"support_ids":[[11,13,14]],"bary":[[0.2,0.2,0.6]]});
    let saved = Connections::capture(&input, &rows(&input), vec![target], |_| Ok(&support))?;
    let anchor = &saved.groups[0].points[0].1.anchor;
    assert_eq!((anchor.face_id, anchor.triangle_row), (u64::MAX, 2));
    Ok(())
}

#[test]
fn a_weight_passes_on_that_share_of_the_support_motion() -> Result<(), String> {
    let input = tile(0.5, 0.25);
    let rest = tile(1., 0.);
    let lifted = tile(1., 0.1);
    for (weight, rise) in [(0., 0.), (0.25, 0.025), (1., 0.1)] {
        let change = target!({"id":"edge","support":"base","point_ids":[10,20,30],"weight":weight});
        let saved = Connections::capture(&input, &rows(&input), vec![change], |_| Ok(&rest))?;
        let (moved, _) = saved.follow_in(&input, &rows(&input), &[], |_| Ok(&lifted), Channel::Rest)?;
        for (a, b) in moved.positions.iter().zip(input.positions.iter()) {
            assert!((a[2] - b[2] - rise).abs() < 1e-6, "{weight}: {a:?} from {b:?}");
        }
    }
    Ok(())
}

#[test]
fn an_inherited_morph_follows_the_support_morph_by_its_own_weight() -> Result<(), String> {
    let input = tile(0.5, 0.25);
    let mut rest = tile(1., 0.);
    rest.morphs.push((
        "blink".into(),
        kata_model::Morph {
            positions: vec![[0., 0., 0.2]; 3].into(),
            normals: None,
        },
    ));
    let change = target!({"id":"edge","support":"base","point_ids":[10,20,30],"morphs":{"blink":0.5}});
    let saved = Connections::capture(&input, &rows(&input), vec![change], |_| Ok(&rest))?;
    let lookup = rows(&input);
    let (mut out, _) = saved.follow_in(&input, &lookup, &[], |_| Ok(&rest), Channel::Rest)?;
    assert_eq!(
        saved.inherit_from(&input, &lookup, &[], |_| Ok(&rest), &mut out, None)?,
        ["blink"]
    );
    let [(name, morph)] = out.morphs.as_slice() else {
        return Err("expected one morph".into());
    };
    assert_eq!(name, "blink");
    for d in morph.positions.iter() {
        assert!((d[2] - 0.1).abs() < 1e-6, "{d:?}");
    }
    Ok(())
}

/// Three rows of `n` points, a at y=0, b at y=1 and a free row at y=2, joined by triangles.
fn ladder(n: u32) -> (Mesh, Vec<u64>, Vec<u64>) {
    let mut positions = Vec::new();
    for y in [0., 1., 2.] {
        for x in 0..n {
            positions.push([f32::from(u16::try_from(x).expect("small ladder")), y, 0.]);
        }
    }
    let mut indices = Vec::new();
    for y in 0..2 {
        for x in 0..n - 1 {
            let (p, q) = (y * n + x, (y + 1) * n + x);
            indices.push([p, p + 1, q + 1]);
            indices.push([p, q + 1, q]);
        }
    }
    let ids: Vec<u64> = (0..3 * u64::from(n)).map(|i| 100 + i).collect();
    let mesh = Mesh {
        positions: positions.into(),
        indices: indices.into(),
        point_ids: Some(ids.clone().into()),
        ..Mesh::default()
    };
    let a = ids[..n as usize].to_vec();
    let b = ids[n as usize..2 * n as usize].to_vec();
    (mesh, a, b)
}

fn meet(a: &[u64], b: &[u64], at: f32, gap_m: f32, fade_m: f32) -> crate::meet::Meet {
    serde_json::from_value(json!({"id":"zip","a":a,"b":b,"at":at,"gap_m":gap_m,"fade_m":fade_m})).expect("meet")
}

fn closed(mesh: &Mesh) -> Vec<Vec3> {
    mesh.positions.iter().copied().map(Vec3::from).collect()
}

#[test]
fn two_lines_meet_where_they_stand_now_and_keep_the_gap() -> Result<(), String> {
    let (mut mesh, a, b) = ladder(4);
    let relation = meet(&a, &b, 0.5, 0.1, 0.);
    for lift in [0., 0.3] {
        let mut p: Vec<[f32; 3]> = mesh.positions.to_vec();
        for row in &mut p[4..8] {
            row[1] = 1. + lift;
        }
        mesh.positions = p.into();
        let solved = relation
            .solve(&mesh, &rows(&mesh), &closed(&mesh))
            .map_err(|l| l.reason)?;
        for x in 0..4 {
            let lo = Vec3::from(mesh.positions[x]) + solved.shifts[x];
            let hi = Vec3::from(mesh.positions[4 + x]) + solved.shifts[4 + x];
            let middle = f32::midpoint(1., lift);
            assert!(
                (lo.y - (middle - 0.05)).abs() < 1e-5 && (hi.y - (middle + 0.05)).abs() < 1e-5,
                "{lo} {hi}"
            );
        }
        assert!(solved.notes["gap_error_m"].as_f64().unwrap_or(1.) < 1e-5);
        assert!(solved.shifts[8..].iter().all(|s| *s == Vec3::ZERO));
    }
    Ok(())
}

#[test]
fn lines_with_different_counts_pair_by_arc_length_and_fade_around() -> Result<(), String> {
    let (mesh, a, b) = ladder(5);
    let short = [b[0], b[2], b[4]];
    let solved = meet(&a, &short, 0., 0., 1.5)
        .solve(&mesh, &rows(&mesh), &closed(&mesh))
        .map_err(|l| l.reason)?;
    for x in [0, 2, 4] {
        assert!((Vec3::from(mesh.positions[5 + x]) + solved.shifts[5 + x]).y.abs() < 1e-5);
    }
    assert!(solved.shifts[..5].iter().all(|s| *s == Vec3::ZERO));
    let free = solved.shifts[12];
    assert!(free.y < 0. && free.y > -1., "{free}");
    Ok(())
}

#[test]
fn a_lost_or_collapsed_line_stops_instead_of_snapping() {
    let (mesh, a, b) = ladder(3);
    let missing = meet(&a, &[b[0], 999], 0.5, 0., 0.).solve(&mesh, &rows(&mesh), &closed(&mesh));
    assert!(matches!(missing, Err(l) if l.missing == [999]));
    let flat = vec![Vec3::ZERO; mesh.positions.len()];
    let collapsed = meet(&a, &b, 0.5, 0., 0.).solve(&mesh, &rows(&mesh), &flat);
    assert!(matches!(collapsed, Err(l) if l.reason.contains("collapsed")));
}

fn end(kind: crate::Kind, pairs: &[([f64; 3], [f64; 3])]) -> crate::End {
    crate::End {
        name: "end".into(),
        kind,
        support: "base".into(),
        ids: (0..pairs.len() as u64).collect(),
        pairs: pairs
            .iter()
            .map(|&(x, y)| (glam::DVec3::from(x), glam::DVec3::from(y)))
            .collect(),
    }
}

fn fixed(end: &crate::End, k: usize, _: glam::DVec3) -> glam::DVec3 {
    end.pairs[k].1
}

#[test]
fn a_rigid_fit_meets_pivots_exactly_and_turns_about_them() {
    use crate::Kind::{Pivot, Slide, Stick};
    let pivot = end(Pivot, &[([0., 0., 0.], [1., 0., 0.])]);
    let lone = crate::fit(&[&pivot], false, &mut fixed);
    assert!(lone.delta(glam::DVec3::new(5., 2., 1.)).distance(glam::DVec3::X) < 1e-12);
    let arm = end(Stick, &[([1., 0., 0.], [1., 1., 0.])]);
    let turned = crate::fit(&[&pivot, &arm], false, &mut fixed);
    assert!(turned.delta(glam::DVec3::ZERO).distance(glam::DVec3::X) < 1e-12);
    assert!((glam::DVec3::X + turned.delta(glam::DVec3::X)).distance(glam::DVec3::new(1., 1., 0.)) < 1e-9);
    // Sliding points start at their ends' targets, then land on the plane z = 0.2, keeping their
    // place along it.
    let along = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]].map(|x| (x, [x[0] + 5., x[1], x[2] + 0.1]));
    let slide = end(Slide, &along);
    let mut plane = |_: &crate::End, _: usize, now: glam::DVec3| glam::DVec3::new(now.x, now.y, 0.2);
    let slid = crate::fit(&[&slide], false, &mut plane);
    assert!(slid.settled);
    assert_eq!(slid.stop, crate::kinds::Stop::Settled);
    for (x, _) in along {
        assert!(slid.delta(x.into()).distance(glam::DVec3::new(5., 0., 0.2)) < 1e-9);
    }
}

#[test]
fn two_pivots_meet_both_and_the_rest_turns_about_their_line() {
    use crate::Kind::{Pivot, Stick};
    let turn = glam::DQuat::from_rotation_y(std::f64::consts::FRAC_PI_2);
    let moved = |p: [f64; 3]| (turn * glam::DVec3::from(p)).to_array();
    let a = end(Pivot, &[([1., 0., 0.], moved([1., 0., 0.]))]);
    let b = end(Pivot, &[([-1., 0., 0.], moved([-1., 0., 0.]))]);
    let both = crate::fit(&[&a, &b], false, &mut fixed);
    for p in [[1., 0., 0.], [-1., 0., 0.]] {
        assert!((glam::DVec3::from(p) + both.delta(p.into())).distance(moved(p).into()) < 1e-9);
    }
    let aim = end(Stick, &[([0., 0., 1.], moved([0., 0., 1.]))]);
    let aimed = crate::fit(&[&a, &b, &aim], false, &mut fixed);
    assert!((glam::DVec3::Z + aimed.delta(glam::DVec3::Z)).distance(moved([0., 0., 1.]).into()) < 1e-9);
}

/// A strip at z = 0 folded back under itself to z = -1, joined at x = 6.
fn hairpin(top: f32, shift: f32) -> Mesh {
    let mut positions = Vec::new();
    for z in [top, -1.] {
        for x in 0..7_u8 {
            for y in [0., 1.] {
                positions.push([f32::from(x) + shift, y, z]);
            }
        }
    }
    let mut indices = Vec::new();
    for layer in [0_u32, 14] {
        for x in 0..6 {
            let p = layer + 2 * x;
            indices.push([p, p + 2, p + 3]);
            indices.push([p, p + 3, p + 1]);
        }
    }
    indices.push([12, 26, 27]);
    indices.push([12, 27, 13]);
    let ids: Vec<u64> = (0..28).map(|i| 1000 + i).collect();
    Mesh {
        positions: positions.into(),
        indices: indices.into(),
        point_ids: Some(ids.into()),
        ..Mesh::default()
    }
}

fn under() -> Mesh {
    Mesh {
        positions: [[0.5, 0.2, -0.4], [1.5, 0.2, -0.4], [1.0, 0.8, -0.4]].into(),
        indices: [[0, 1, 2]].into(),
        point_ids: Some([10, 20, 30].into()),
        ..Mesh::default()
    }
}

#[test]
fn a_sliding_point_keeps_its_distance_moves_along_freely_and_stays_on_its_side_of_a_fold() -> Result<(), String> {
    let input = under();
    let rest = hairpin(0., 0.);
    let change = target!({"id":"s","support":"pin","point_ids":[10,20,30],"kind":"slide"});
    let saved = Connections::capture(&input, &rows(&input), vec![change], |_| Ok(&rest))?;
    let lookup = rows(&input);
    let along = hairpin(0., 0.5);
    let (stayed, notes) = saved.follow_in(&input, &lookup, &[], |_| Ok(&along), Channel::Rest)?;
    assert_eq!(notes["slid"], 3);
    for (a, b) in stayed.positions.iter().zip(input.positions.iter()) {
        assert!(Vec3::from(*a).distance(Vec3::from(*b)) < 1e-5, "{a:?} {b:?}");
    }
    let raised = hairpin(0.5, 0.);
    let (lifted, _) = saved.follow_in(&input, &lookup, &[], |_| Ok(&raised), Channel::Rest)?;
    for p in lifted.positions.iter() {
        assert!((p[2] - 0.1).abs() < 1e-5, "{p:?}");
    }
    Ok(())
}

#[test]
fn a_pivot_follows_its_place_but_not_the_support_turning() -> Result<(), String> {
    let input = tile(0.5, 0.25);
    let rest = tile(1., 0.);
    let tilted = Mesh {
        positions: [[-1., 0., 0.], [1., 0., 0.], [0., 0., 1.]].into(),
        ..tile(1., 0.)
    };
    let change = target!({"id":"p","support":"base","point_ids":[10,20,30],"kind":"pivot"});
    let saved = Connections::capture(&input, &rows(&input), vec![change], |_| Ok(&rest))?;
    let (moved, _) = saved.follow_in(&input, &rows(&input), &[], |_| Ok(&tilted), Channel::Rest)?;
    for (a, b) in moved
        .positions
        .iter()
        .zip([[-0.5, 0., 0.25], [0.5, 0., 0.25], [0., 0., 1.25]])
    {
        assert!(Vec3::from(*a).distance(Vec3::from(b)) < 1e-6, "{a:?} {b:?}");
    }
    Ok(())
}

#[test]
fn nearly_coplanar_pivots_stay_bounded_and_preserve_pin_motion() -> Result<(), String> {
    // Six pins sit within 0.07 mm of the diagonal plane x = y, while two free belly
    // vertices sit 14 mm off that plane yet strictly inside the pins' AABB.
    let input = Mesh {
        positions: [
            [0.0, 0.0, 0.0],
            [0.03, 0.03, 0.0],
            [0.06, 0.06, 0.0],
            [5e-5, -5e-5, 0.01],
            [0.03 + 5e-5, 0.03 - 5e-5, 0.01],
            [0.06 + 5e-5, 0.06 - 5e-5, 0.01],
            [0.04, 0.02, 0.005],
            [0.02, 0.04, 0.005],
        ]
        .into(),
        indices: [
            [0, 1, 4],
            [0, 4, 3],
            [1, 2, 5],
            [1, 5, 4],
            [0, 1, 6],
            [1, 2, 6],
            [2, 5, 6],
            [5, 4, 6],
            [4, 3, 6],
            [3, 0, 6],
            [1, 0, 7],
            [2, 1, 7],
            [5, 2, 7],
            [4, 5, 7],
            [3, 4, 7],
            [0, 3, 7],
        ]
        .into(),
        point_ids: Some([10, 11, 12, 13, 14, 15, 16, 17].into()),
        ..Mesh::default()
    };
    let support_a = Mesh {
        positions: [[-0.01, -0.01, -0.001], [0.07, 0.07, -0.001], [0.03, 0.03, 0.02]].into(),
        indices: [[0, 1, 2]].into(),
        ..Mesh::default()
    };
    let shift_mesh = |mesh: &Mesh, delta: [f32; 3]| Mesh {
        positions: mesh
            .positions
            .iter()
            .map(|&pos| [pos[0] + delta[0], pos[1] + delta[1], pos[2] + delta[2]])
            .collect(),
        ..mesh.clone()
    };
    let support_b = shift_mesh(&support_a, [5e-5, -5e-5, 0.0]);
    let delta_b = [1.4e-4, -1.4e-4, 0.0];
    let moved_b = shift_mesh(&support_b, delta_b);

    let rest_resolve = |name: &str| Ok(if name == "a" { &support_a } else { &support_b });
    let saved = Connections::capture(
        &input,
        &rows(&input),
        vec![
            target!({"id":"bone_a","support":"a","point_ids":[10,11,12],"kind":"pivot"}),
            target!({"id":"bone_b","support":"b","point_ids":[13,14,15],"kind":"pivot"}),
        ],
        rest_resolve,
    )?;

    let (moved, notes) = saved.follow_in(
        &input,
        &rows(&input),
        &[],
        |name| Ok(if name == "a" { &support_a } else { &moved_b }),
        Channel::Rest,
    )?;
    for (idx, (&after, &before)) in moved.positions[..3].iter().zip(&input.positions[..3]).enumerate() {
        assert!(
            Vec3::from(after).distance(Vec3::from(before)) < 1e-6,
            "pinned vertex {idx} drifted"
        );
    }
    let expected_b = Vec3::from(delta_b);
    for (idx, (&after, &before)) in moved.positions[3..6].iter().zip(&input.positions[3..6]).enumerate() {
        let actual = Vec3::from(after) - Vec3::from(before);
        assert!(
            actual.distance(expected_b) < 1e-6,
            "pinned vertex {} moved {actual:?}, expected {expected_b:?}",
            idx + 3
        );
    }
    let peak_move = moved
        .positions
        .iter()
        .zip(input.positions.iter())
        .map(|(&after, &before)| Vec3::from(after).distance(Vec3::from(before)))
        .fold(0.0_f32, f32::max);
    let pin_move = expected_b.length();
    assert!(
        peak_move < pin_move * 3.0,
        "free vertices amplified motion: peak {peak_move} m vs pin move {pin_move} m"
    );
    // Belly vertices stay on their original sides of the pin plane (no inversion).
    assert!(moved.positions[6][0] - moved.positions[6][1] > 0.015);
    assert!(moved.positions[7][0] - moved.positions[7][1] < -0.015);
    assert_eq!(notes["underconstrained_component_ids"], json!([10]));
    Ok(())
}

#[test]
fn multi_shell_reports_underconstrained_shell_separately() -> Result<(), String> {
    let input = Mesh {
        positions: [
            // Shell 1: well-constrained 3D tetrahedron (4 non-coplanar pins + 1 interior vertex).
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [0.0, 0.1, 0.0],
            [0.0, 0.0, 0.1],
            [0.03, 0.025, 0.025],
            // Shell 2: underconstrained thin strip (3 nearly-collinear pins + 2 off-plane vertices).
            [1.0, 0.0, 0.0],
            [1.06, 0.06, 0.0],
            [1.03 + 5e-5, 0.03 - 5e-5, 0.0],
            [1.04, 0.02, 0.01],
            [1.02, 0.04, 0.01],
        ]
        .into(),
        indices: [
            [0, 1, 2],
            [0, 1, 3],
            [0, 2, 3],
            [1, 2, 3],
            [0, 1, 4],
            [5, 6, 7],
            [5, 6, 8],
            [6, 7, 8],
            [5, 7, 9],
            [6, 5, 9],
        ]
        .into(),
        point_ids: Some([100, 101, 102, 103, 104, 200, 201, 202, 203, 204].into()),
        ..Mesh::default()
    };
    let make_plate = |offset: [f32; 3]| Mesh {
        positions: [
            [offset[0] - 0.1, offset[1] - 0.1, offset[2]],
            [offset[0] + 0.2, offset[1] - 0.1, offset[2]],
            [offset[0] + 0.05, offset[1] + 0.2, offset[2]],
        ]
        .into(),
        indices: [[0, 1, 2]].into(),
        ..Mesh::default()
    };
    let plate_a = make_plate([0.0, 0.0, 0.0]);
    let moved_a = make_plate([0.0, 0.0, 0.01]);
    let plate_b0 = make_plate([1.0, 0.0, 0.0]);
    let plate_b1 = make_plate([1.0 + 5e-5, -5e-5, 0.0]);
    let moved_b1 = make_plate([1.0 + 2.5e-4, -2.5e-4, 0.0]);

    let rest_resolve = |name: &str| match name {
        "a" => Ok(&plate_a),
        "b0" => Ok(&plate_b0),
        _ => Ok(&plate_b1),
    };
    let targets = vec![
        target!({"id":"shell_a","support":"a","point_ids":[100,101,102,103],"kind":"pivot"}),
        target!({"id":"shell_b0","support":"b0","point_ids":[200,201],"kind":"pivot"}),
        target!({"id":"shell_b1","support":"b1","point_ids":[202],"kind":"pivot"}),
    ];
    let saved = Connections::capture(&input, &rows(&input), targets, rest_resolve)?;

    let (moved, notes) = saved.follow_in(
        &input,
        &rows(&input),
        &[],
        |name| match name {
            "a" => Ok(&moved_a),
            "b0" => Ok(&plate_b0),
            _ => Ok(&moved_b1),
        },
        Channel::Rest,
    )?;
    assert_eq!(notes["components"], 2);
    assert_eq!(notes["unbound_component_ids"], json!([]));
    assert_eq!(notes["underconstrained_component_ids"], json!([200]));
    // Well-constrained shell moves cleanly with its support.
    assert!(
        Vec3::from(moved.positions[4]).abs_diff_eq(Vec3::from(input.positions[4]) + Vec3::new(0.0, 0.0, 0.01), 1e-5)
    );
    // Underconstrained shell stays bounded near its 0.28 mm pin motion.
    for (idx, (&after, &before)) in moved.positions[5..].iter().zip(&input.positions[5..]).enumerate() {
        let travel = Vec3::from(after).distance(Vec3::from(before));
        assert!(travel < 0.001, "shell 2 vertex {} moved {travel} m", idx + 5);
    }
    Ok(())
}

#[test]
fn elevated_flat_planar_shell_is_not_falsely_underconstrained() -> Result<(), String> {
    // Small tilted 3-pin planar quad away from origin (y ~ 1.6 m): f32 quantization
    // must not falsely flag coplanar free vertices as underconstrained.
    let center = Vec3::new(0.12, 1.62, -0.08);
    let u = Vec3::new(0.8, 0.4, 0.447_213_6).normalize();
    let v = Vec3::new(-0.5, 0.85, 0.165_831_24).normalize();
    let p0 = center;
    let p1 = center + u * 0.02;
    let p2 = center + v * 0.02;
    let p3 = center + u * 0.02 + v * 0.02;
    let support = Mesh {
        positions: [p0.into(), p1.into(), p2.into(), p3.into()].into(),
        indices: [[0, 1, 2], [1, 3, 2]].into(),
        ..Mesh::default()
    };
    let driven = Mesh {
        positions: [p0.into(), p1.into(), p2.into(), p3.into()].into(),
        indices: [[0, 1, 2], [1, 3, 2]].into(),
        point_ids: Some([10, 11, 12, 13].into()),
        ..Mesh::default()
    };
    let moved_support = Mesh {
        positions: [
            (p0 + Vec3::Y * 0.01).into(),
            (p1 + Vec3::Y * 0.01).into(),
            (p2 + Vec3::Y * 0.01).into(),
            (p3 + Vec3::Y * 0.01).into(),
        ]
        .into(),
        indices: [[0, 1, 2], [1, 3, 2]].into(),
        ..Mesh::default()
    };
    let saved = Connections::capture(
        &driven,
        &rows(&driven),
        vec![target!({"id":"flat","support":"s","point_ids":[10,11,12],"kind":"stick"})],
        |_| Ok(&support),
    )?;
    let (_, notes) = saved.follow_in(&driven, &rows(&driven), &[], |_| Ok(&moved_support), Channel::Rest)?;
    assert_eq!(notes["underconstrained_component_ids"], json!([]));
    Ok(())
}

#[test]
fn stabilized_prior_damps_collinear_twist_and_preserves_valid_axial_rotation() {
    use glam::{DMat3, DQuat, DVec3};

    let twist = DMat3::from_quat(DQuat::from_axis_angle(DVec3::X, 1.0));
    let mut collinear = Vec::new();
    for i in 0_u8..8 {
        let x = 0.05_f32.mul_add(f32::from(i), -0.2);
        let tiny_y = if i % 2 == 0 { 1e-5 } else { -1e-5 };
        let src = Vec3::new(x, tiny_y, 0.0);
        let dst = (twist * src.as_dvec3()).as_vec3();
        collinear.push((src, dst - src));
    }
    let damped = crate::follow::stabilized_prior(&collinear, twist);
    assert!(
        (damped * DVec3::Y).length() < 0.05,
        "nearly-collinear unobserved twist was not damped: {:?}",
        damped * DVec3::Y
    );

    // Legitimate 30:1 two-end bone attachment keeps full axial rotation.
    let valid: Vec<_> = [
        Vec3::new(-0.15, 0.005, 0.0),
        Vec3::new(-0.15, -0.005, 0.005),
        Vec3::new(0.15, 0.005, 0.0),
        Vec3::new(0.15, -0.005, 0.005),
    ]
    .into_iter()
    .map(|src| (src, (twist * src.as_dvec3()).as_vec3() - src))
    .collect();
    let kept = crate::follow::stabilized_prior(&valid, twist);
    let want = twist - DMat3::IDENTITY;
    assert!(
        ((kept - want) * DVec3::Y).length() < 1e-6,
        "valid 30:1 axial rotation was wrongly damped"
    );

    // Collapsed samples stay finite.
    let collapsed = [(Vec3::ZERO, Vec3::ZERO), (Vec3::ZERO, Vec3::ZERO)];
    let zero = crate::follow::stabilized_prior(&collapsed, DMat3::IDENTITY);
    assert_eq!(zero, DMat3::ZERO);
}

fn plane_plate(origin: Vec3, axis_u: Vec3, axis_v: Vec3) -> Mesh {
    Mesh {
        positions: [origin.into(), (origin + axis_u).into(), (origin + axis_v).into()].into(),
        indices: [[0, 1, 2]].into(),
        ..Mesh::default()
    }
}

fn transform_mesh(mesh: &Mesh, map: impl Fn(Vec3) -> Vec3) -> Mesh {
    Mesh {
        positions: mesh.positions.iter().map(|&pos| map(Vec3::from(pos)).into()).collect(),
        ..mesh.clone()
    }
}

fn curved_ribbon_mesh() -> Mesh {
    let spine: [[f32; 2]; 10] = [
        [0.000, 0.000],
        [0.000, 0.025],
        [0.020, 0.035],
        [0.042, 0.042],
        [0.055, 0.055],
        [0.050, 0.072],
        [0.034, 0.078],
        [0.018, 0.068],
        [0.012, 0.052],
        [0.012, 0.038],
    ];
    let mut positions = Vec::with_capacity(30);
    for [px, py] in spine {
        for row in [-1.0_f32, 0.0, 1.0] {
            positions.push([px, py, row * 0.015]);
        }
    }
    let mut indices = Vec::new();
    for col in 0_u32..9 {
        for row in 0_u32..2 {
            let v0 = col * 3 + row;
            let v1 = (col + 1) * 3 + row;
            indices.push([v0, v1, v1 + 1]);
            indices.push([v0, v1 + 1, v0 + 1]);
        }
    }
    let ids: Vec<u64> = (100..130).collect();
    Mesh {
        positions: positions.into(),
        indices: indices.into(),
        point_ids: Some(ids.into()),
        ..Mesh::default()
    }
}

#[test]
fn curved_two_bone_muscle_has_no_cliff_or_inversion() -> Result<(), String> {
    // Curved ribbon wrapping from a fixed 2D scapula sheet (cols 0..2) out and back
    // to a nearby moving humerus sheet (cols 8..10), so Euclidean 1/r^2 proximity
    // would otherwise pull the adjacent belly vertex (col 7) back into a cliff.
    let driven = curved_ribbon_mesh();
    let scapula = plane_plate(
        Vec3::new(0.0, -0.02, -0.04),
        Vec3::new(0.0, 0.10, 0.0),
        Vec3::new(0.0, 0.05, 0.10),
    );
    let humerus = plane_plate(
        Vec3::new(0.012, 0.01, -0.04),
        Vec3::new(0.0, 0.10, 0.0),
        Vec3::new(0.0, 0.05, 0.10),
    );
    let pivot = Vec3::new(0.012, 0.045, 0.0);
    let turn = glam::Quat::from_rotation_z(0.35);
    let shift = Vec3::new(0.015, 0.010, 0.0);
    let move_humerus = |pos: Vec3| pivot + shift + turn * (pos - pivot);
    let humerus_after = transform_mesh(&humerus, move_humerus);

    let rest_resolve = |name: &str| Ok(if name == "scapula" { &scapula } else { &humerus });
    let saved = Connections::capture(
        &driven,
        &rows(&driven),
        vec![
            target!({"id":"origin","support":"scapula","point_ids":[100,101,102,103,104,105]}),
            target!({"id":"insert","support":"humerus","point_ids":[124,125,126,127,128,129]}),
        ],
        rest_resolve,
    )?;

    let (moved, _) = saved.follow_in(
        &driven,
        &rows(&driven),
        &[],
        |name| Ok(if name == "scapula" { &scapula } else { &humerus_after }),
        Channel::Rest,
    )?;

    for idx in 0..6 {
        assert!(Vec3::from(moved.positions[idx]).distance(Vec3::from(driven.positions[idx])) < 1e-5);
    }
    for idx in 24..30 {
        let want = move_humerus(Vec3::from(driven.positions[idx]));
        assert!(Vec3::from(moved.positions[idx]).distance(want) < 1e-5);
    }
    let col_move = |col: usize| {
        let idx = col * 3 + 1;
        Vec3::from(moved.positions[idx]).distance(Vec3::from(driven.positions[idx]))
    };
    let end_move = col_move(8);
    assert!(
        col_move(7) > 0.65 * end_move,
        "nearby belly vertex suffered cliff pull-back: col7={} vs col8={end_move}",
        col_move(7)
    );
    for col in 1..8 {
        let step = (col_move(col + 1) - col_move(col)).abs();
        assert!(
            step < 0.35 * end_move,
            "cliff between col {col} and {}: step {step} vs end {end_move}",
            col + 1
        );
    }
    for face in driven.indices.iter() {
        let rest_tri = face.map(|idx| Vec3::from(driven.positions[idx as usize]));
        let def_tri = face.map(|idx| Vec3::from(moved.positions[idx as usize]));
        let rest_n = (rest_tri[1] - rest_tri[0]).cross(rest_tri[2] - rest_tri[0]);
        let def_n = (def_tri[1] - def_tri[0]).cross(def_tri[2] - def_tri[0]);
        assert!(
            rest_n.dot(def_n) > 0.0,
            "inverted triangle {face:?}: rest_n={rest_n:?}, def_n={def_n:?}"
        );
    }
    Ok(())
}

#[test]
fn long_muscle_local_rotation_avoids_lever_arm_fling() -> Result<(), String> {
    let corners = [[-0.01_f32, -0.01], [0.01, -0.01], [0.01, 0.01], [-0.01, 0.01]];
    let mut positions = Vec::with_capacity(21 * 4);
    for ring in 0_u8..21 {
        let px = 0.02 * f32::from(ring);
        for [py, pz] in corners {
            positions.push([px, py, pz]);
        }
    }
    let mut indices = Vec::new();
    for ring in 0_u32..20 {
        for side in 0_u32..4 {
            let next = (side + 1) % 4;
            let a0 = ring * 4 + side;
            let a1 = ring * 4 + next;
            let b0 = (ring + 1) * 4 + side;
            let b1 = (ring + 1) * 4 + next;
            indices.push([a0, b0, b1]);
            indices.push([a0, b1, a1]);
        }
    }
    let ids: Vec<u64> = (200..284).collect();
    let driven = Mesh {
        positions: positions.into(),
        indices: indices.into(),
        point_ids: Some(ids.into()),
        ..Mesh::default()
    };

    let proximal = plane_plate(
        Vec3::new(0.03, -0.02, -0.02),
        Vec3::new(0.04, 0.0, 0.0),
        Vec3::new(0.0, 0.04, 0.0),
    );
    let distal = plane_plate(
        Vec3::new(0.33, -0.02, -0.02),
        Vec3::new(0.04, 0.0, 0.0),
        Vec3::new(0.0, 0.04, 0.0),
    );
    let pivot = Vec3::new(0.35, 0.0, 0.0);
    let turn = glam::Quat::from_rotation_z(std::f32::consts::FRAC_PI_4);
    let rotate_distal = |pos: Vec3| pivot + turn * (pos - pivot);
    let moved_distal = transform_mesh(&distal, rotate_distal);

    let rest_resolve = |name: &str| Ok(if name == "prox" { &proximal } else { &distal });
    let prox_ids: Vec<u64> = (208..216).collect();
    let dist_ids: Vec<u64> = (268..276).collect();
    let saved = Connections::capture(
        &driven,
        &rows(&driven),
        vec![
            target!({"id":"prox","support":"prox","point_ids":prox_ids}),
            target!({"id":"dist","support":"dist","point_ids":dist_ids}),
        ],
        rest_resolve,
    )?;

    let (moved, _) = saved.follow_in(
        &driven,
        &rows(&driven),
        &[],
        |name| Ok(if name == "prox" { &proximal } else { &moved_distal }),
        Channel::Rest,
    )?;

    // Free proximal cantilever follows the fixed proximal bone frame.
    for idx in 0..4 {
        let drift = Vec3::from(moved.positions[idx]).distance(Vec3::from(driven.positions[idx]));
        assert!(drift < 1e-4, "proximal cantilever {idx} drifted {drift} m");
    }
    // Free distal cantilever rotates cleanly with the distal bone's 45-degree frame.
    for idx in 80..84 {
        let want = rotate_distal(Vec3::from(driven.positions[idx]));
        let err = Vec3::from(moved.positions[idx]).distance(want);
        assert!(err < 1e-4, "distal cantilever {idx} missed rotated frame by {err} m");
    }
    // Mid-belly stays calm rather than flinging with a global lever arm.
    for idx in 40..44 {
        let travel = Vec3::from(moved.positions[idx]).distance(Vec3::from(driven.positions[idx]));
        assert!(travel < 0.05, "mid-belly vertex {idx} flung {travel} m");
    }
    Ok(())
}

#[test]
fn two_bone_axial_twist_preserves_mid_section_radius() -> Result<(), String> {
    let radius = 0.02_f32;
    let rings = 9_u8;
    let sides = 12_u8;
    let mut positions = Vec::with_capacity(usize::from(rings) * usize::from(sides));
    for ring in 0..rings {
        let px = 0.025 * f32::from(ring);
        for side in 0..sides {
            let angle = std::f32::consts::TAU * f32::from(side) / f32::from(sides);
            let (sin_a, cos_a) = angle.sin_cos();
            positions.push([px, radius * cos_a, radius * sin_a]);
        }
    }
    let side_count = u32::from(sides);
    let mut indices = Vec::new();
    for ring in 0..u32::from(rings - 1) {
        for side in 0..side_count {
            let next = (side + 1) % side_count;
            let a0 = ring * side_count + side;
            let a1 = ring * side_count + next;
            let b0 = (ring + 1) * side_count + side;
            let b1 = (ring + 1) * side_count + next;
            indices.push([a0, b0, b1]);
            indices.push([a0, b1, a1]);
        }
    }
    let total = u64::from(rings) * u64::from(sides);
    let ids: Vec<u64> = (300..300 + total).collect();
    let driven = Mesh {
        positions: positions.into(),
        indices: indices.into(),
        point_ids: Some(ids.into()),
        ..Mesh::default()
    };

    let proximal = plane_plate(
        Vec3::new(0.0, -0.04, -0.04),
        Vec3::new(0.0, 0.08, 0.0),
        Vec3::new(0.0, 0.0, 0.08),
    );
    let distal = plane_plate(
        Vec3::new(0.20, -0.04, -0.04),
        Vec3::new(0.0, 0.08, 0.0),
        Vec3::new(0.0, 0.0, 0.08),
    );
    let twist = glam::Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
    let moved_distal = transform_mesh(&distal, |pos| twist * pos);

    let rest_resolve = |name: &str| Ok(if name == "a" { &proximal } else { &distal });
    let start_ring: Vec<u64> = (300..312).collect();
    let end_ring: Vec<u64> = (396..408).collect();
    let saved = Connections::capture(
        &driven,
        &rows(&driven),
        vec![
            target!({"id":"a","support":"a","point_ids":start_ring}),
            target!({"id":"b","support":"b","point_ids":end_ring}),
        ],
        rest_resolve,
    )?;

    let (moved, _) = saved.follow_in(
        &driven,
        &rows(&driven),
        &[],
        |name| Ok(if name == "a" { &proximal } else { &moved_distal }),
        Channel::Rest,
    )?;

    let half_twist = glam::Quat::from_rotation_x(std::f32::consts::FRAC_PI_4);
    for side in 0..usize::from(sides) {
        let idx = 4 * usize::from(sides) + side;
        let rest_pos = Vec3::from(driven.positions[idx]);
        let def_pos = Vec3::from(moved.positions[idx]);
        let actual_r = def_pos.y.hypot(def_pos.z);
        assert!(
            actual_r > 0.95 * radius && actual_r < 1.05 * radius,
            "mid-section ring collapsed at side {side}: radius {actual_r} vs rest {radius}"
        );
        let want_dir = (half_twist * Vec3::new(0.0, rest_pos.y, rest_pos.z)).normalize();
        let got_dir = Vec3::new(0.0, def_pos.y, def_pos.z).normalize();
        assert!(
            want_dir.dot(got_dir) > 0.995,
            "mid-section twist angle drifted at side {side}: dot={}",
            want_dir.dot(got_dir)
        );
    }
    Ok(())
}

fn check_non_manifold_and_obtuse(plate_a: &Mesh, plate_b: &Mesh) -> Result<(), String> {
    let driven = Mesh {
        positions: [
            [0.0, 0.0, 0.0],
            [0.05, 0.0, 0.0],
            [0.10, 0.0, 0.0],
            [0.15, 0.0, 0.0],
            [0.075, 0.002, 0.0],
            [0.075, -0.02, 0.01],
            [0.075, 0.01, -0.02],
            [-0.02, 0.0, 0.0],
        ]
        .into(),
        indices: [
            [0, 0, 1],
            [7, 7, 0],
            [0, 1, 4],
            [1, 2, 4],
            [1, 2, 5],
            [1, 2, 6],
            [2, 3, 4],
        ]
        .into(),
        point_ids: Some([400, 401, 402, 403, 404, 405, 406, 407].into()),
        ..Mesh::default()
    };
    let moved_b = transform_mesh(plate_b, |pos| pos + Vec3::new(0.0, 0.02, 0.0));
    let rest_resolve = |name: &str| Ok(if name == "a" { plate_a } else { plate_b });
    let saved = Connections::capture(
        &driven,
        &rows(&driven),
        vec![
            target!({"id":"a","support":"a","point_ids":[400]}),
            target!({"id":"b","support":"b","point_ids":[403]}),
        ],
        rest_resolve,
    )?;
    let (moved, _) = saved.follow_in(
        &driven,
        &rows(&driven),
        &[],
        |name| Ok(if name == "a" { plate_a } else { &moved_b }),
        Channel::Rest,
    )?;
    for (idx, (&after, &before)) in moved.positions.iter().zip(driven.positions.iter()).enumerate() {
        let delta = Vec3::from(after) - Vec3::from(before);
        assert!(delta.is_finite(), "non-finite displacement at vertex {idx}");
        assert!(
            (-1e-5..=0.02 + 1e-5).contains(&delta.y) && delta.x.abs() < 1e-5 && delta.z.abs() < 1e-5,
            "maximum principle violated at vertex {idx}: {delta:?}"
        );
    }
    assert!(Vec3::from(moved.positions[0]).distance(Vec3::from(driven.positions[0])) < 1e-6);
    assert!(
        Vec3::from(moved.positions[3]).distance(Vec3::from(driven.positions[3]) + Vec3::new(0.0, 0.02, 0.0)) < 1e-6
    );
    assert!(Vec3::from(moved.positions[7]).distance(Vec3::from(driven.positions[7])) < 1e-5);
    Ok(())
}

fn check_curve_mesh(plate_a: &Mesh, plate_b: &Mesh) -> Result<(), String> {
    let mut attributes = std::collections::BTreeMap::new();
    attributes.insert(
        "strand".into(),
        kata_model::Attribute {
            level: kata_model::Level::Edge,
            carry: kata_model::Carry::EdgeSplit,
            width: 1,
            values: kata_model::Values::F32(vec![1.0; 4].into()),
            edges: Some([[500, 501], [501, 502], [502, 503], [503, 504]].into()),
        },
    );
    let curve = Mesh {
        positions: [
            [0.0, 0.0, 0.0],
            [0.02, 0.0, 0.0],
            [0.06, 0.0, 0.0],
            [0.10, 0.0, 0.0],
            [0.15, 0.0, 0.0],
        ]
        .into(),
        indices: [].into(),
        point_ids: Some([500, 501, 502, 503, 504].into()),
        attributes,
        ..Mesh::default()
    };
    let moved_b = transform_mesh(plate_b, |pos| pos + Vec3::new(0.0, 0.03, 0.0));
    let rest_resolve = |name: &str| Ok(if name == "a" { plate_a } else { plate_b });
    let saved = Connections::capture(
        &curve,
        &rows(&curve),
        vec![
            target!({"id":"start","support":"a","point_ids":[500]}),
            target!({"id":"end","support":"b","point_ids":[504]}),
        ],
        rest_resolve,
    )?;
    let (moved, _) = saved.follow_in(
        &curve,
        &rows(&curve),
        &[],
        |name| Ok(if name == "a" { plate_a } else { &moved_b }),
        Channel::Rest,
    )?;
    for (idx, (&after, &before)) in moved.positions.iter().zip(curve.positions.iter()).enumerate() {
        let delta = Vec3::from(after) - Vec3::from(before);
        let want_y = (before[0] / 0.15) * 0.03;
        assert!(delta.is_finite(), "non-finite curve vertex {idx}");
        assert!(
            (delta.y - want_y).abs() < 1e-5 && delta.x.abs() < 1e-5 && delta.z.abs() < 1e-5,
            "curve vertex {idx} moved {delta:?}, expected y={want_y}"
        );
    }
    Ok(())
}

#[test]
fn non_manifold_obtuse_and_curve_meshes_stay_finite_and_bounded() -> Result<(), String> {
    let plate_a = plane_plate(
        Vec3::new(-0.02, -0.02, 0.0),
        Vec3::new(0.04, 0.0, 0.0),
        Vec3::new(0.0, 0.04, 0.0),
    );
    let plate_b = plane_plate(
        Vec3::new(0.13, -0.02, 0.0),
        Vec3::new(0.04, 0.0, 0.0),
        Vec3::new(0.0, 0.04, 0.0),
    );
    check_non_manifold_and_obtuse(&plate_a, &plate_b)?;
    check_curve_mesh(&plate_a, &plate_b)
}

#[test]
fn rotating_stick_with_passive_slide_preserves_rigid_rotation() -> Result<(), String> {
    let driven = Mesh {
        positions: [[-0.5, 0.2, 0.0], [0.5, 0.2, 0.0], [0.0, 1.0, 0.25]].into(),
        indices: [[0, 1, 2]].into(),
        point_ids: Some([10, 20, 30].into()),
        ..Mesh::default()
    };
    let support_rest = Mesh {
        positions: [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [0.0, 2.0, 0.0]].into(),
        indices: [[0, 1, 2]].into(),
        ..Mesh::default()
    };
    let turn = glam::Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
    let support_turned = transform_mesh(&support_rest, |pos| turn * pos);

    let saved = Connections::capture(
        &driven,
        &rows(&driven),
        vec![
            target!({"id":"stick","support":"base","point_ids":[10],"kind":"stick"}),
            target!({"id":"slide","support":"base","point_ids":[20],"kind":"slide"}),
        ],
        |_| Ok(&support_rest),
    )?;

    let (moved, notes) = saved.follow_in(&driven, &rows(&driven), &[], |_| Ok(&support_turned), Channel::Rest)?;
    assert_eq!(notes["slid"], 1);
    for (idx, (&actual, &before)) in moved.positions.iter().zip(driven.positions.iter()).enumerate() {
        let want = turn * Vec3::from(before);
        let err = Vec3::from(actual).distance(want);
        assert!(
            err < 1e-5,
            "vertex {idx} missed exact 90-degree rigid rotation by {err} m: got {actual:?}, want {want:?}"
        );
    }
    Ok(())
}

fn subdivided_triangle_mesh(c0: Vec3, c1: Vec3, c2: Vec3) -> Mesh {
    Mesh {
        positions: [
            c0.into(),
            c1.into(),
            c2.into(),
            ((c0 + c1) * 0.5).into(),
            ((c1 + c2) * 0.5).into(),
            ((c2 + c0) * 0.5).into(),
            [0.0, 0.0, 0.0],
        ]
        .into(),
        indices: [[0, 3, 5], [1, 4, 3], [2, 5, 4], [3, 4, 6], [4, 5, 6], [5, 3, 6]].into(),
        point_ids: Some([600, 601, 602, 603, 604, 605, 606].into()),
        ..Mesh::default()
    }
}

#[test]
fn three_class_scale_and_rotation_interpolation_stays_smooth_and_exact() -> Result<(), String> {
    let c0 = Vec3::new(0.0, 0.1, 0.0);
    let c1 = Vec3::new(-0.086_602_54, -0.05, 0.0);
    let c2 = Vec3::new(0.086_602_54, -0.05, 0.0);
    let driven = subdivided_triangle_mesh(c0, c1, c2);

    let make_local_plate = |center: Vec3| {
        plane_plate(
            center + Vec3::new(-0.02, -0.02, 0.0),
            Vec3::new(0.06, 0.0, 0.0),
            Vec3::new(0.0, 0.06, 0.0),
        )
    };
    let plate_zero = make_local_plate(c0);
    let plate_mid = make_local_plate(c1);
    let plate_hi = make_local_plate(c2);
    let map_mid = |pos: Vec3| (glam::Quat::from_rotation_z(std::f32::consts::FRAC_PI_6) * pos) * 1.5;
    let map_hi = |pos: Vec3| (glam::Quat::from_rotation_z(std::f32::consts::FRAC_PI_3) * pos) * 2.0;
    let after_mid = transform_mesh(&plate_mid, map_mid);
    let after_hi = transform_mesh(&plate_hi, map_hi);

    let rest_resolve = |name: &str| match name {
        "s0" => Ok(&plate_zero),
        "s1" => Ok(&plate_mid),
        _ => Ok(&plate_hi),
    };
    let targets = [("g0", "s0", 600_u64), ("g1", "s1", 601), ("g2", "s2", 602)]
        .into_iter()
        .map(|(id, sup, pid)| target!({"id":id,"support":sup,"point_ids":[pid]}))
        .collect();
    let saved = Connections::capture(&driven, &rows(&driven), targets, rest_resolve)?;

    let (moved, _) = saved.follow_in(
        &driven,
        &rows(&driven),
        &[],
        |name| match name {
            "s0" => Ok(&plate_zero),
            "s1" => Ok(&after_mid),
            _ => Ok(&after_hi),
        },
        Channel::Rest,
    )?;
    for (idx, &pos) in moved.positions.iter().enumerate() {
        assert!(Vec3::from(pos).is_finite(), "non-finite vertex {idx}");
    }
    assert!(Vec3::from(moved.positions[0]).distance(c0) < 1e-5);
    assert!(Vec3::from(moved.positions[1]).distance(map_mid(c1)) < 1e-5);
    assert!(Vec3::from(moved.positions[2]).distance(map_hi(c2)) < 1e-5);
    for face in driven.indices.iter() {
        let rest_tri = face.map(|idx| Vec3::from(driven.positions[idx as usize]));
        let def_tri = face.map(|idx| Vec3::from(moved.positions[idx as usize]));
        let rest_n = (rest_tri[1] - rest_tri[0]).cross(rest_tri[2] - rest_tri[0]);
        let def_n = (def_tri[1] - def_tri[0]).cross(def_tri[2] - def_tri[0]);
        assert!(rest_n.dot(def_n) > 0.0, "inverted triangle {face:?}");
    }
    let tri_area = |pts: &[[f32; 3]]| {
        (Vec3::from(pts[4]) - Vec3::from(pts[3]))
            .cross(Vec3::from(pts[5]) - Vec3::from(pts[3]))
            .length()
    };
    let area_ratio = tri_area(&moved.positions) / tri_area(&driven.positions);
    assert!(
        (1.5..=3.0).contains(&area_ratio),
        "3-class geometric-mean scale out of range: area_ratio={area_ratio}"
    );
    let rest_edge = Vec3::from(driven.positions[4]) - Vec3::from(driven.positions[3]);
    let def_edge = Vec3::from(moved.positions[4]) - Vec3::from(moved.positions[3]);
    assert!(
        rest_edge.cross(def_edge).z > 0.0,
        "3-class chordal SO(3) blend did not rotate counter-clockwise"
    );
    Ok(())
}

#[test]
fn overlapping_shells_report_underconstrained_per_shell() -> Result<(), String> {
    // Two disconnected shells with overlapping AABBs sharing the same single support face:
    // shell 1 is a well-constrained 3D tetrahedron, shell 2 is an underconstrained thin
    // triangle whose pins must not be masked by shell 1.
    let driven = Mesh {
        positions: [
            [0.0, 0.0, 0.0],
            [0.1, 0.0, 0.0],
            [0.0, 0.1, 0.0],
            [0.0, 0.0, 0.1],
            [0.03, 0.03, 0.03],
            [0.02, 0.02, 0.02],
            [0.024, 0.02, 0.02],
            [0.022, 0.09, 0.02],
        ]
        .into(),
        indices: [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3], [0, 1, 4], [5, 6, 7]].into(),
        point_ids: Some([100, 101, 102, 103, 104, 200, 201, 202].into()),
        ..Mesh::default()
    };
    let support = plane_plate(
        Vec3::new(-0.1, -0.1, 0.0),
        Vec3::new(0.4, 0.0, 0.0),
        Vec3::new(0.0, 0.4, 0.0),
    );
    let lifted = transform_mesh(&support, |pos| pos + Vec3::new(0.0, 0.0, 0.01));

    let saved = Connections::capture(
        &driven,
        &rows(&driven),
        vec![target!({"id":"both","support":"s","point_ids":[100,101,102,103,200,201]})],
        |_| Ok(&support),
    )?;
    let (moved, notes) = saved.follow_in(&driven, &rows(&driven), &[], |_| Ok(&lifted), Channel::Rest)?;
    assert_eq!(notes["components"], 2);
    assert_eq!(notes["underconstrained_component_ids"], json!([200]));
    for (idx, (&after, &before)) in moved.positions.iter().zip(driven.positions.iter()).enumerate() {
        let want = Vec3::from(before) + Vec3::new(0.0, 0.0, 0.01);
        assert!(
            Vec3::from(after).distance(want) < 1e-5,
            "vertex {idx} missed translation"
        );
    }
    Ok(())
}

#[test]
fn rigid_per_shell_preserves_each_shell_rigidity_on_bent_sheared_support() -> Result<(), String> {
    // Host strip spanning x in [0, 3], y in [0, 1].
    let support = Mesh {
        positions: [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [2.0, 1.0, 0.0],
            [3.0, 1.0, 0.0],
        ]
        .into(),
        indices: [[0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6]].into(),
        ..Mesh::default()
    };
    // Deform host with severe non-uniform shear + bend across x.
    let deformed = transform_mesh(&support, |p| {
        let angle = 0.45 * p.x;
        let sheared_x = 0.35_f32.mul_add(p.y, p.x);
        let bent_z = (0.12 * p.x).mul_add(p.x, 0.25 * angle.sin());
        Vec3::new(sheared_x * 1.15, p.y * 0.85, bent_z)
    });

    // Three separate rigid tetrahedron shells sitting at x = 0.5, 1.5, 2.5.
    let mut positions = Vec::new();
    let mut indices = Vec::new();
    let mut point_ids = Vec::new();
    let centers = [
        Vec3::new(0.5, 0.5, 0.02),
        Vec3::new(1.5, 0.5, 0.02),
        Vec3::new(2.5, 0.5, 0.02),
    ];
    let offsets = [
        Vec3::new(-0.08, -0.06, 0.0),
        Vec3::new(0.08, -0.06, 0.0),
        Vec3::new(0.0, 0.09, 0.0),
        Vec3::new(0.0, 0.0, 0.12),
    ];
    for (s, &c) in centers.iter().enumerate() {
        let base = u32::try_from(positions.len()).expect("u32");
        for (k, &o) in offsets.iter().enumerate() {
            positions.push((c + o).to_array());
            point_ids.push(u64::try_from((s + 1) * 100 + k).expect("u64"));
        }
        indices.extend([
            [base, base + 1, base + 2],
            [base, base + 1, base + 3],
            [base + 1, base + 2, base + 3],
            [base + 2, base, base + 3],
        ]);
    }
    let driven = Mesh {
        positions: positions.into(),
        indices: indices.into(),
        point_ids: Some(point_ids.clone().into()),
        ..Mesh::default()
    };

    let policy: crate::placement::Policy =
        serde_json::from_value(json!({"mode": "rigid_per_shell"})).map_err(|e| e.to_string())?;
    let targets = vec![target!({"id": "all", "support": "host", "point_ids": point_ids})];
    let attachments = policy.bind(&driven, &rows(&driven), targets, |_| Ok(&support), false)?;
    let (moved, report) = policy.follow(attachments, &driven, &rows(&driven), |_| Ok(&deformed), None)?;

    assert_eq!(report["shells"], 3);
    assert_eq!(report["fitted_shells"], 3);
    assert_eq!(report["unbound_component_ids"], json!([]));

    let mut shell_rotations = Vec::new();
    for s in 0..3 {
        let base = s * 4;
        // Verify all 6 pairwise edge lengths and signed tetrahedron volume (det(R) = +1) are preserved.
        for i in 0..4 {
            for j in (i + 1)..4 {
                let d0 = Vec3::from(driven.positions[base + i]).distance(Vec3::from(driven.positions[base + j]));
                let d1 = Vec3::from(moved.positions[base + i]).distance(Vec3::from(moved.positions[base + j]));
                assert!(
                    (d1 - d0).abs() < 1e-5,
                    "shell {s} edge ({i},{j}) distorted: {d0} -> {d1}"
                );
            }
        }
        let e_before = |k: usize| Vec3::from(driven.positions[base + k]) - Vec3::from(driven.positions[base]);
        let e_after = |k: usize| Vec3::from(moved.positions[base + k]) - Vec3::from(moved.positions[base]);
        let vol_before = e_before(1).cross(e_before(2)).dot(e_before(3));
        let vol_after = e_after(1).cross(e_after(2)).dot(e_after(3));
        assert!(
            (vol_after - vol_before).abs() < 1e-6 && vol_after * vol_before > 0.0,
            "shell {s} orientation/volume changed: {vol_before} -> {vol_after}"
        );
        // Extract exact linear map M = A_after * A_before^-1 and verify M^T M = I and det(M) = +1.
        let m_before = glam::Mat3::from_cols(e_before(1), e_before(2), e_before(3));
        let m_after = glam::Mat3::from_cols(e_after(1), e_after(2), e_after(3));
        let rot = m_after * m_before.inverse();
        assert!(
            (rot.transpose() * rot).abs_diff_eq(glam::Mat3::IDENTITY, 1e-4),
            "shell {s} transform is not orthonormal: {rot:?}"
        );
        assert!((rot.determinant() - 1.0).abs() < 1e-4, "shell {s} det != +1");
        shell_rotations.push(rot);
    }
    // Distinct host regions bent differently, so shell 0 and shell 2 must have distinct rotations.
    assert!(
        !shell_rotations[0].abs_diff_eq(shell_rotations[2], 1e-2),
        "shells should track independent local frames"
    );
    Ok(())
}

#[test]
fn rigid_per_shell_single_anchor_and_uniform_scale() -> Result<(), String> {
    let support = plane_plate(
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
    );
    let q = glam::Quat::from_rotation_y(std::f32::consts::FRAC_PI_4);
    let deformed = transform_mesh(&support, |p| (q * p) * 2.0 + Vec3::new(0.5, 0.0, 0.3));

    // Rigid triangle bound by only 1 anchor vertex (id 10).
    let driven = Mesh {
        positions: [[0.2, 0.2, 0.0], [0.3, 0.2, 0.0], [0.2, 0.3, 0.0]].into(),
        indices: [[0, 1, 2]].into(),
        point_ids: Some([10, 11, 12].into()),
        ..Mesh::default()
    };

    let policy: crate::placement::Policy =
        serde_json::from_value(json!({"mode": "rigid_per_shell", "scale_mode": "uniform"}))
            .map_err(|e| e.to_string())?;
    let attachments = policy.bind(
        &driven,
        &rows(&driven),
        vec![target!({"id": "pin", "support": "host", "point_ids": [10]})],
        |_| Ok(&support),
        false,
    )?;
    let (moved, _) = policy.follow(attachments, &driven, &rows(&driven), |_| Ok(&deformed), None)?;
    for k in 0..3 {
        let want = (q * Vec3::from(driven.positions[k])) * 2.0 + Vec3::new(0.5, 0.0, 0.3);
        assert!(
            Vec3::from(moved.positions[k]).distance(want) < 1e-4,
            "vertex {k} mismatch: got {:?}, want {want:?}",
            moved.positions[k]
        );
    }
    Ok(())
}

#[test]
fn rigid_per_shell_rotates_shading_outline_and_tangent_by_exact_so3() -> Result<(), String> {
    use kata_model::{Attribute, Carry, Level, Values};

    // Flat XY support rotated 90 deg in-plane around Z (area normal stays +Z!) + sheared.
    let support = plane_plate(
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
    );
    let q = glam::Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
    let deformed = transform_mesh(&support, |p| q * p + Vec3::new(0.2, -0.1, 0.0));

    let mut attributes = std::collections::BTreeMap::new();
    let tilt = Vec3::new(1.0, 0.0, 1.0).normalize().to_array();
    attributes.insert(
        "shading_normal".into(),
        Attribute {
            level: Level::Corner,
            carry: Carry::Linear,
            width: 3,
            values: Values::F32([tilt; 3].as_flattened().to_vec().into()),
            edges: None,
        },
    );
    attributes.insert(
        "outline_normal".into(),
        Attribute {
            level: Level::Point,
            carry: Carry::Linear,
            width: 3,
            values: Values::F32([[1.0, 0.0, 0.0]; 3].as_flattened().to_vec().into()),
            edges: None,
        },
    );
    attributes.insert(
        "tangent".into(),
        Attribute {
            level: Level::Corner,
            carry: Carry::Linear,
            width: 4,
            values: Values::F32([[1.0, 0.0, 0.0, -1.0]; 3].as_flattened().to_vec().into()),
            edges: None,
        },
    );
    let driven = Mesh {
        positions: [[0.2, 0.2, 0.0], [0.4, 0.2, 0.0], [0.2, 0.4, 0.0]].into(),
        indices: [[0, 1, 2]].into(),
        point_ids: Some([10, 11, 12].into()),
        normals: Some([[0.0, 0.0, 1.0]; 3].into()),
        attributes,
        ..Mesh::default()
    };

    let policy: crate::placement::Policy =
        serde_json::from_value(json!({"mode": "rigid_per_shell"})).map_err(|e| e.to_string())?;
    let attachments = policy.bind(
        &driven,
        &rows(&driven),
        vec![target!({"id": "all", "support": "host", "point_ids": [10, 11, 12]})],
        |_| Ok(&support),
        false,
    )?;
    let (moved, _) = policy.follow(attachments, &driven, &rows(&driven), |_| Ok(&deformed), None)?;

    // Exact 90 deg CCW around Z maps +X -> +Y, and tilt (1,0,1)/sqrt(2) -> (0,1,1)/sqrt(2).
    let expected_shade = (q * Vec3::from(tilt)).normalize();
    let Values::F32(shade) = &moved.attributes["shading_normal"].values else {
        panic!("expected f32 shading_normal");
    };
    let Values::F32(outline) = &moved.attributes["outline_normal"].values else {
        panic!("expected f32 outline_normal");
    };
    let Values::F32(tangent) = &moved.attributes["tangent"].values else {
        panic!("expected f32 tangent");
    };
    for v in 0..3 {
        assert!(Vec3::from_slice(&shade[v * 3..(v + 1) * 3]).abs_diff_eq(expected_shade, 1e-5));
        assert!(Vec3::from_slice(&outline[v * 3..(v + 1) * 3]).abs_diff_eq(Vec3::Y, 1e-5));
        assert!(Vec3::from_slice(&tangent[v * 4..v * 4 + 3]).abs_diff_eq(Vec3::Y, 1e-5));
        assert!((tangent[v * 4 + 3] - (-1.0)).abs() < 1e-6);
    }
    Ok(())
}

#[test]
fn rigid_uniform_scale_and_split_group_face_warning() -> Result<(), String> {
    use kata_model::{Attribute, Carry, Level, Values};

    let support = plane_plate(
        Vec3::new(0.0, 0.0, 0.0),
        Vec3::new(1.0, 0.0, 0.0),
        Vec3::new(0.0, 1.0, 0.0),
    );
    let scaled = transform_mesh(&support, |p| p * 1.5);

    // 1. mode="rigid" with scale_mode="uniform" scales uniformly by 1.5.
    let tri = Mesh {
        positions: [[0.1, 0.1, 0.0], [0.3, 0.1, 0.0], [0.1, 0.3, 0.0]].into(),
        indices: [[0, 1, 2]].into(),
        point_ids: Some([1, 2, 3].into()),
        ..Mesh::default()
    };
    let rigid_policy: crate::placement::Policy =
        serde_json::from_value(json!({"mode": "rigid", "scale_mode": "uniform"})).map_err(|e| e.to_string())?;
    let att = rigid_policy.bind(
        &tri,
        &rows(&tri),
        vec![target!({"id": "all", "support": "host", "point_ids": [1, 2, 3]})],
        |_| Ok(&support),
        false,
    )?;
    let (moved, rep) = rigid_policy.follow(att, &tri, &rows(&tri), |_| Ok(&scaled), None)?;
    assert_eq!(rep["fit"]["scale_mode"], "uniform");
    for k in 0..3 {
        assert!(Vec3::from(moved.positions[k]).distance(Vec3::from(tri.positions[k]) * 1.5) < 1e-5);
    }

    // 2. Single face spanning two point group_attr groups produces a warning.
    let mut attributes = std::collections::BTreeMap::new();
    attributes.insert(
        "shell_group".into(),
        Attribute {
            level: Level::Point,
            carry: Carry::Majority,
            width: 1,
            values: Values::I32(vec![0, 0, 1].into()),
            edges: None,
        },
    );
    let split = Mesh { attributes, ..tri };
    let group_policy: crate::placement::Policy =
        serde_json::from_value(json!({"mode": "rigid_per_shell", "group_attr": "shell_group"}))
            .map_err(|e| e.to_string())?;
    let g_att = group_policy.bind(
        &split,
        &rows(&split),
        vec![target!({"id": "all", "support": "host", "point_ids": [1, 2, 3]})],
        |_| Ok(&support),
        false,
    )?;
    let (_, g_rep) = group_policy.follow(g_att, &split, &rows(&split), |_| Ok(&scaled), None)?;
    let warnings = g_rep["warnings"].as_array().expect("split face warning");
    assert_eq!(warnings.len(), 1);
    assert!(warnings[0].as_str().expect("str").contains("1 face(s) span multiple"));
    Ok(())
}

#[test]
fn components_merges_faceless_curve_edges_through_twins() {
    use kata_model::{Attribute, Carry, Level, Values};

    // Faceless curve with a split seam vertex (rows 1 and 2 share point_id 20 and position [1,0,0]).
    let mut attributes = std::collections::BTreeMap::new();
    attributes.insert(
        "point".into(),
        Attribute {
            level: Level::Edge,
            carry: Carry::Topology,
            width: 1,
            values: Values::I32(vec![1, 1].into()),
            edges: Some(vec![[10, 20], [20, 30]].into()),
        },
    );
    let curve = Mesh {
        positions: [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [2.0, 0.0, 0.0]].into(),
        indices: vec![].into(),
        point_ids: Some([10, 20, 20, 30].into()),
        attributes,
        ..Mesh::default()
    };
    let twins = [0_u32, 1, 1, 3];
    let shells = crate::components(&curve, &twins);
    assert_eq!(shells.len(), 1);
    let mut members = shells[0].clone();
    members.sort_unstable();
    assert_eq!(members, vec![0, 1, 3]);
}

#[test]
fn rigid_per_shell_slide_looks_up_each_shells_own_slide_reference() -> Result<(), String> {
    // Host plate spanning x in [0, 3], y in [0, 1], lifted differentially in Z across x.
    let support = Mesh {
        positions: [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [3.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [2.0, 1.0, 0.0],
            [3.0, 1.0, 0.0],
        ]
        .into(),
        indices: [[0, 1, 5], [0, 5, 4], [1, 2, 6], [1, 6, 5], [2, 3, 7], [2, 7, 6]].into(),
        ..Mesh::default()
    };
    // Shift support upward by +0.10 in Z so every shell's sliding points must keep their own rest Z gap.
    let shifted = transform_mesh(&support, |p| p + Vec3::new(0.0, 0.0, 0.10));

    // Three separate triangle shells at distinct x and DISTINCT rest Z gaps (0.01, 0.06, 0.12).
    let gaps = [0.01_f32, 0.06, 0.12];
    let xs = [0.3_f32, 1.3, 2.3];
    let mut positions = Vec::new();
    let mut indices = Vec::new();
    let mut point_ids = Vec::new();
    for (s, (&x, &gap)) in xs.iter().zip(&gaps).enumerate() {
        let base = u32::try_from(positions.len()).expect("u32");
        positions.extend([[x, 0.3, gap], [x + 0.2, 0.3, gap], [x, 0.5, gap]]);
        indices.push([base, base + 1, base + 2]);
        for k in 0..3 {
            point_ids.push(u64::try_from((s + 1) * 100 + k).expect("u64"));
        }
    }
    let driven = Mesh {
        positions: positions.into(),
        indices: indices.into(),
        point_ids: Some(point_ids.clone().into()),
        ..Mesh::default()
    };

    // Single shared "slide" connection spanning all 3 shells.
    let policy: crate::placement::Policy =
        serde_json::from_value(json!({"mode": "rigid_per_shell"})).map_err(|e| e.to_string())?;
    let attachments = policy.bind(
        &driven,
        &rows(&driven),
        vec![target!({"id": "slides", "support": "host", "point_ids": point_ids, "kind": "slide"})],
        |_| Ok(&support),
        false,
    )?;
    let (moved, report) = policy.follow(attachments, &driven, &rows(&driven), |_| Ok(&shifted), None)?;
    assert_eq!(report["shells"], 3);
    assert_eq!(report["fitted_shells"], 3);

    // Every shell must keep its OWN rest Z gap + 0.10 (if slide_goal indexed group.points[k], shells 1 & 2 would get shell 0's 0.01 gap!).
    for (s, &gap) in gaps.iter().enumerate() {
        let want_z = gap + 0.10;
        for k in 0..3 {
            let p = moved.positions[s * 3 + k];
            assert!(
                (p[2] - want_z).abs() < 1e-4,
                "shell {s} vertex {k} z={} != expected {want_z}",
                p[2]
            );
        }
    }
    Ok(())
}

#[test]
fn a_captured_triangle_is_found_again_from_whatever_corner_its_face_begins() {
    let first = Mesh {
        positions: [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [1., 1., 1.]].into(),
        indices: [[0, 1, 2], [1, 3, 2]].into(),
        point_ids: Some([10, 20, 30, 40].into()),
        ..Mesh::default()
    };
    for (indices, face) in [
        ([[0, 1, 2], [1, 3, 2]], 0),
        ([[1, 3, 2], [1, 2, 0]], 1),
        ([[3, 2, 1], [2, 0, 1]], 1),
    ] {
        let now = Mesh {
            indices: indices.into(),
            ..first.clone()
        };
        let mut sliding = Reference {
            triangle_row: 0,
            bary: [0.2, 0.3, 0.5],
            foot: [0.; 3],
            normal: [0.; 3],
            offset: [0.; 3],
            base: [0.; 3],
        };
        sliding
            .stand(&now, &Places::new(&now).find([10, 20, 30]), [0, 1, 2])
            .expect("support retained");
        assert_eq!(sliding.triangle_row, face);
        let corners = now.indices[face as usize].map(|v| Vec3::from(now.positions[v as usize]).as_dvec3());
        let foot: DVec3 = corners.iter().zip(sliding.bary).map(|(&p, w)| p * w).sum();
        assert!(foot.abs_diff_eq(DVec3::new(0.3, 0.5, 0.), 1e-9), "{foot}");
    }
    let places = |indices: [[u32; 3]; 2]| {
        Places::new(&Mesh {
            indices: indices.into(),
            ..first.clone()
        })
    };
    assert!(matches!(
        places([[0, 2, 1], [1, 2, 3]]).find([10, 20, 30]),
        Found::Turned
    ));
    assert!(matches!(places([[0, 1, 3], [0, 3, 2]]).find([10, 20, 30]), Found::Cut));
}

#[test]
fn the_faces_around_all_three_points_say_whether_a_cut_triangle_still_looks_the_same_way() {
    // The larger face beside the first point is turned over, and those beside the other two are not.
    let now = Mesh {
        positions: [
            [0., 0., 0.],
            [1., 0., 0.],
            [0., 1., 0.],
            [1., 1., 0.],
            [0., -1.5, 0.],
            [-1., 0., 0.],
        ]
        .into(),
        indices: [[1, 3, 2], [0, 4, 5]].into(),
        point_ids: Some([10, 20, 30, 40, 50, 60].into()),
        ..Mesh::default()
    };
    let places = Places::new(&now);
    for (tri, rows) in [
        ([10, 20, 30], [0, 1, 2]),
        ([20, 30, 10], [1, 2, 0]),
        ([30, 10, 20], [2, 0, 1]),
    ] {
        assert!(places.agrees(&now, tri, rows) > 0.);
        assert!(places.agrees(&now, [tri[0], tri[2], tri[1]], [rows[0], rows[2], rows[1]]) < 0.);
    }
}
