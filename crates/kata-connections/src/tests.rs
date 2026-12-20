use super::{Connections, Mesh, Patch, Rows, Value, bind_patches, json};
use glam::Vec3;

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

fn edit<'a>(
    saved: &mut Connections,
    mesh: &Mesh,
    current: &Mesh,
    change: &Value,
    resolve: impl Fn(&str) -> Result<&'a Mesh, String>,
) -> Result<Mesh, String> {
    let rows = rows(mesh);
    if saved.prepare_rebind(change, mesh, &rows)? {
        saved.release(mesh, current, &rows, &resolve)?;
    }
    if saved.change(change, mesh, current, &rows, None, &resolve)? {
        saved.release(mesh, current, &rows, &resolve)?;
    }
    *saved = Connections::load(&json!(saved))?;
    saved.follow(mesh, &rows, resolve).map(|(mesh, _)| mesh)
}

#[test]
fn adding_and_removing_a_patch_preserves_the_other_triangle_before_strain() -> Result<(), String> {
    let input = tile(0.5, 0.25);
    let rest = tile(1., 0.);
    let stretched = tile(1.5, 0.);
    let mut saved = Connections::default();
    edit(
        &mut saved,
        &input,
        &input,
        &json!({"id":"edge","support":"base","point_ids":[10,20]}),
        |_| Ok(&rest),
    )?;
    let (before, _) = saved.follow(&input, &rows(&input), |_| Ok(&stretched))?;
    assert_ne!(before.positions, input.positions);
    let added = edit(
        &mut saved,
        &input,
        &before,
        &json!({"id":"tip","support":"other","point_ids":[30]}),
        |name| Ok(if name == "base" { &stretched } else { &rest }),
    )?;
    let released = edit(&mut saved, &input, &added, &json!({"id":"tip","detach":true}), |name| {
        if name == "base" {
            Ok(&stretched)
        } else {
            Err("detached patch was read".into())
        }
    })?;
    assert_eq!(released.positions, before.positions);
    let (returned, _) = saved.follow(&input, &rows(&input), |_| Ok(&rest))?;
    assert_eq!(returned.positions, input.positions);
    Ok(())
}

#[test]
fn a_new_support_carries_every_point_after_the_last_connection_is_removed() -> Result<(), String> {
    let input = tile(0.5, 0.25);
    let rest = tile(1., 0.);
    let moved = tile(1., 1.);
    let mut saved = Connections::default();
    edit(
        &mut saved,
        &input,
        &input,
        &json!({"id":"edge","support":"a","point_ids":[10,20]}),
        |_| Ok(&rest),
    )?;
    let (before, _) = saved.follow(&input, &rows(&input), |_| Ok(&moved))?;
    let free = edit(&mut saved, &input, &before, &json!({"detach":true}), |_| {
        Err("released surface was read".into())
    })?;
    assert_eq!(free.positions, before.positions);
    assert!(saved.sites.is_empty());
    edit(
        &mut saved,
        &input,
        &free,
        &json!({"id":"edge","support":"b","point_ids":[30]}),
        |_| Ok(&rest),
    )?;
    let (after, _) = saved.follow(&input, &rows(&input), |_| Ok(&moved))?;
    for (&actual, &start) in after.positions.iter().zip(free.positions.iter()) {
        assert!(Vec3::from(actual).abs_diff_eq(Vec3::from(start) + Vec3::Z, 1e-6));
    }
    Ok(())
}

#[test]
fn switching_the_last_support_preserves_the_turned_contour() -> Result<(), String> {
    let input = tile(0.5, 0.25);
    let rest = tile(1., 0.);
    let mut turned = tile(1., 0.);
    std::sync::Arc::make_mut(&mut turned.positions)[2] = [0., 0., 1.];
    for detach in [true, false] {
        let mut saved = Connections::default();
        edit(
            &mut saved,
            &input,
            &input,
            &json!({"id":"edge","support":"a","point_ids":[10,20]}),
            |_| Ok(&rest),
        )?;
        let (before, _) = saved.follow(&input, &rows(&input), |_| Ok(&turned))?;
        if detach {
            edit(&mut saved, &input, &before, &json!({"detach":true}), |_| {
                Err("released surface was read".into())
            })?;
        }
        let rebound = edit(
            &mut saved,
            &input,
            &before,
            &json!({"id":"edge","support":"b","point_ids":[30]}),
            |_| Ok(&rest),
        )?;
        let (after, _) = saved.follow(&input, &rows(&input), |_| Ok(&turned))?;
        for (&actual, &[x, y, z]) in after.positions.iter().zip(before.positions.iter()) {
            assert!(Vec3::from(actual).abs_diff_eq(Vec3::new(x, -z, y), 1e-6));
        }
        assert_eq!(rebound.positions, before.positions);
    }
    Ok(())
}

#[test]
fn switching_a_support_on_one_shell_is_independent_of_the_other() -> Result<(), String> {
    let input = Mesh {
        positions: tile(0.5, 0.25)
            .positions
            .iter()
            .chain(tile(0.5, 0.5).positions.iter())
            .copied()
            .collect(),
        indices: [[0, 1, 2], [3, 4, 5]].into(),
        point_ids: Some([10, 20, 30, 40, 50, 60].into()),
        ..Mesh::default()
    };
    let lookup = rows(&input);
    let rest = tile(1., 0.);
    let mut turned = tile(1., 0.);
    std::sync::Arc::make_mut(&mut turned.positions)[2] = [0., 0., 1.];
    let patches = [("a", vec![10, 20]), ("other", vec![40])].map(|(name, point_ids)| Patch {
        support: name.to_owned(),
        point_ids,
        support_ids: None,
        bary: None,
    });
    for (template, detach) in [(true, true), (true, false), (false, true), (false, false)] {
        let mut saved = if template {
            Connections::from_links(bind_patches(&patches, &input, &[&rest, &rest], &lookup)?)?
        } else {
            let mut saved = Connections::default();
            for (i, patch) in patches.iter().enumerate() {
                edit(
                    &mut saved,
                    &input,
                    &input,
                    &json!({"id":format!("patch{i}"),"point_ids":patch.point_ids,"support":patch.support}),
                    |_| Ok(&rest),
                )?;
            }
            saved
        };
        let (before, _) = saved.follow(&input, &lookup, |s| Ok(if s == "a" { &turned } else { &rest }))?;
        if detach {
            edit(
                &mut saved,
                &input,
                &before,
                &json!({"id":"patch0","detach":true}),
                |_| Ok(&rest),
            )?;
        }
        let rebound = edit(
            &mut saved,
            &input,
            &before,
            &json!({"id":"patch0","support":"b"}),
            |_| Ok(&rest),
        )?;
        assert_eq!(rebound.positions, before.positions);
        let (after, _) = saved.follow(&input, &lookup, |s| Ok(if s == "b" { &turned } else { &rest }))?;
        for (&actual, &[x, y, z]) in after.positions[..3].iter().zip(before.positions.iter()) {
            assert!(Vec3::from(actual).abs_diff_eq(Vec3::new(x, -z, y), 1e-6));
        }
        assert_eq!(after.positions[3..], input.positions[3..]);
    }
    Ok(())
}

#[test]
fn retargeting_one_split_point_at_a_time_rotates_the_whole_contour() -> Result<(), String> {
    let input = tile(0.5, 0.25);
    let rest = tile(1., 0.);
    let turn = |[x, y, z]: [f32; 3]| [0.8_f32.mul_add(-y, 0.6 * x), 0.6_f32.mul_add(y, 0.8 * x), z];
    let turned = Mesh {
        positions: rest.positions.iter().copied().map(turn).collect(),
        ..rest.clone()
    };
    for detach in [true, false] {
        let mut saved = Connections::default();
        edit(
            &mut saved,
            &input,
            &input,
            &json!({"id":"edge","support":"a","point_ids":[10,20]}),
            |_| Ok(&rest),
        )?;
        let (before, _) = saved.follow(&input, &rows(&input), |_| Ok(&turned))?;
        let resolve = |name: &str| Ok(if name == "a" { &turned } else { &rest });
        let split = edit(
            &mut saved,
            &input,
            &before,
            &json!({"id":"edge","split":"tip","point_ids":[10]}),
            resolve,
        )?;
        let first = edit(&mut saved, &input, &split, &json!({"id":"edge","support":"b"}), resolve)?;
        let change = if detach {
            json!({"id":"tip","detach":true})
        } else {
            json!({"id":"tip","support":"b"})
        };
        let rebound = edit(&mut saved, &input, &first, &change, resolve)?;
        let (after, _) = saved.follow(&input, &rows(&input), |_| Ok(&turned))?;
        for i in 0..input.positions.len() {
            assert!(Vec3::from(rebound.positions[i]).abs_diff_eq(before.positions[i].into(), 1e-6));
            assert!(Vec3::from(after.positions[i]).abs_diff_eq(turn(before.positions[i]).into(), 1e-6));
        }
    }
    Ok(())
}

#[test]
fn releasing_a_point_measures_the_contour_in_the_surviving_supports_current_frame() -> Result<(), String> {
    let input = tile(0.5, 0.25);
    let rest = tile(1., 0.);
    let mut turned = tile(1., 0.);
    std::sync::Arc::make_mut(&mut turned.positions)[2] = [0., 0., 1.];
    let mut saved = Connections::default();
    for change in [
        json!({"id":"edge","support":"a","point_ids":[10,20]}),
        json!({"id":"tip","support":"b","point_ids":[30]}),
    ] {
        edit(&mut saved, &input, &input, &change, |_| Ok(&rest))?;
    }
    let resolve = |name: &str| Ok(if name == "a" { &turned } else { &rest });
    let (before, _) = saved.follow(&input, &rows(&input), resolve)?;
    let released = edit(&mut saved, &input, &before, &json!({"id":"tip","detach":true}), resolve)?;
    for (&actual, &expected) in released.positions.iter().zip(before.positions.iter()) {
        assert!(Vec3::from(actual).abs_diff_eq(expected.into(), 1e-6));
    }
    let (returned, _) = saved.follow(&input, &rows(&input), |_| Ok(&rest))?;
    for (&actual, &[x, y, z]) in returned.positions.iter().zip(before.positions.iter()) {
        assert!(Vec3::from(actual).abs_diff_eq(Vec3::new(x, z, -y), 1e-6));
    }
    Ok(())
}

#[test]
fn a_weight_passes_on_that_share_of_the_support_motion() -> Result<(), String> {
    let input = tile(0.5, 0.25);
    let rest = tile(1., 0.);
    let lifted = tile(1., 0.1);
    for (weight, rise) in [(0., 0.), (0.25, 0.025), (1., 0.1)] {
        let mut saved = Connections::default();
        let change = json!({"id":"edge","support":"base","point_ids":[10,20,30],"weight":weight});
        edit(&mut saved, &input, &input, &change, |_| Ok(&rest))?;
        let (moved, _) = saved.follow(&input, &rows(&input), |_| Ok(&lifted))?;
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
    let mut saved = Connections::default();
    let change = json!({"id":"edge","support":"base","point_ids":[10,20,30],"morphs":{"blink":0.5}});
    edit(&mut saved, &input, &input, &change, |_| Ok(&rest))?;
    let lookup = rows(&input);
    let (mut out, _) = saved.follow(&input, &lookup, |_| Ok(&rest))?;
    assert_eq!(
        saved.inherit_morphs(&input, &lookup, |_| Ok(&rest), &mut out)?,
        ["blink"]
    );
    let [(name, morph)] = out.morphs.as_slice() else {
        return Err("expected one morph".into());
    };
    assert_eq!(name, "blink");
    for d in morph.positions.iter() {
        assert!((d[2] - 0.1).abs() < 1e-6, "{d:?}");
    }
    let tune = json!({"id":"edge","morphs":false});
    edit(&mut saved, &input, &input, &tune, |_| Ok(&rest))?;
    assert_eq!(saved.inherited(|_| Ok(&rest))?, []);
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
    assert_eq!(slid.stop, crate::Stop::Settled);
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
    let mut saved = Connections::default();
    let change = json!({"id":"s","support":"pin","point_ids":[10,20,30],"kind":"slide"});
    edit(&mut saved, &input, &input, &change, |_| Ok(&rest))?;
    let lookup = rows(&input);
    let along = hairpin(0., 0.5);
    let (stayed, notes) = saved.follow(&input, &lookup, |_| Ok(&along))?;
    assert_eq!(notes["slid"], 3);
    for (a, b) in stayed.positions.iter().zip(input.positions.iter()) {
        assert!(Vec3::from(*a).distance(Vec3::from(*b)) < 1e-5, "{a:?} {b:?}");
    }
    let raised = hairpin(0.5, 0.);
    let (lifted, _) = saved.follow(&input, &lookup, |_| Ok(&raised))?;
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
    let mut saved = Connections::default();
    let change = json!({"id":"p","support":"base","point_ids":[10,20,30],"kind":"pivot"});
    edit(&mut saved, &input, &input, &change, |_| Ok(&rest))?;
    let (moved, _) = saved.follow(&input, &rows(&input), |_| Ok(&tilted))?;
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
fn rebinding_explicit_template_to_nearest_clears_explicit_flag() -> Result<(), String> {
    let input = tile(0.5, 0.25);
    let rest = tile(1., 0.);
    let lookup = rows(&input);
    let patch = Patch {
        support: "base".into(),
        point_ids: vec![10],
        support_ids: Some(vec![[10, 20, 30]]),
        bary: Some(vec![[0.5, 0.25, 0.25]]),
    };
    let mut saved = Connections::from_links(bind_patches(&[patch], &input, &[&rest], &lookup)?)?;
    let (_, before) = saved.follow(&input, &lookup, |_| Ok(&rest))?;
    assert_eq!(before["patches"][0]["explicit"], true);
    edit(
        &mut saved,
        &input,
        &input,
        &json!({"id":"patch0","support":"base","point_ids":[10]}),
        |_| Ok(&rest),
    )?;
    let (_, after) = saved.follow(&input, &lookup, |_| Ok(&rest))?;
    assert_eq!(after["patches"][0]["explicit"], false);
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

    let mut saved = Connections::default();
    let rest_resolve = |name: &str| Ok(if name == "a" { &support_a } else { &support_b });
    edit(
        &mut saved,
        &input,
        &input,
        &json!({"id":"bone_a","support":"a","point_ids":[10,11,12],"kind":"pivot"}),
        rest_resolve,
    )?;
    edit(
        &mut saved,
        &input,
        &input,
        &json!({"id":"bone_b","support":"b","point_ids":[13,14,15],"kind":"pivot"}),
        rest_resolve,
    )?;

    let (moved, notes) = saved.follow(&input, &rows(&input), |name| {
        Ok(if name == "a" { &support_a } else { &moved_b })
    })?;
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

    let mut saved = Connections::default();
    let rest_resolve = |name: &str| match name {
        "a" => Ok(&plate_a),
        "b0" => Ok(&plate_b0),
        _ => Ok(&plate_b1),
    };
    for change in [
        json!({"id":"shell_a","support":"a","point_ids":[100,101,102,103],"kind":"pivot"}),
        json!({"id":"shell_b0","support":"b0","point_ids":[200,201],"kind":"pivot"}),
        json!({"id":"shell_b1","support":"b1","point_ids":[202],"kind":"pivot"}),
    ] {
        edit(&mut saved, &input, &input, &change, rest_resolve)?;
    }

    let (moved, notes) = saved.follow(&input, &rows(&input), |name| match name {
        "a" => Ok(&moved_a),
        "b0" => Ok(&plate_b0),
        _ => Ok(&moved_b1),
    })?;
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
fn well_conditioned_3d_affine_field_interpolates_smoothly() {
    use glam::{DMat3, DQuat, DVec3};

    let linear = DMat3::from_cols(
        DVec3::new(0.2, 0.0, 0.0),
        DVec3::new(0.05, -0.1, 0.0),
        DVec3::new(0.0, 0.02, 0.15),
    );
    let translate = DVec3::new(0.1, -0.2, 0.3);
    let affine = |point: DVec3| translate + linear * point;
    let corners: Vec<_> = [-1.0, 1.0]
        .into_iter()
        .flat_map(|sx| {
            [-1.0, 1.0]
                .into_iter()
                .flat_map(move |sy| [-1.0, 1.0].into_iter().map(move |sz| DVec3::new(sx, sy, sz)))
        })
        .map(|point| (point, affine(point)))
        .collect();
    let field = crate::Field::new(corners.iter().copied(), DMat3::ZERO);
    for query in [DVec3::ZERO, DVec3::new(0.5, 0.2, -0.3), DVec3::new(-0.6, 0.4, 0.1)] {
        let got = field.shift(query);
        let want = affine(query);
        assert!(got.distance(want) < 5e-3, "query {query:?}: got {got:?}, want {want:?}");
    }
    assert!(field.shift(DVec3::ONE).distance(affine(DVec3::ONE)) < 1e-12);

    // Exact rigid rotation matching `prior` stays exact even on collinear sites.
    let rot = DMat3::from_quat(DQuat::from_axis_angle(DVec3::new(1.0, 2.0, -1.0).normalize(), 0.7));
    let prior = rot - DMat3::IDENTITY;
    let line = [DVec3::new(0.0, 0.0, 0.0), DVec3::new(1.0, 0.0, 0.0)]
        .into_iter()
        .map(|point| (point, prior * point + translate));
    let rigid = crate::Field::new(line, prior);
    let sample = DVec3::new(0.3, 0.8, -0.5);
    assert!(rigid.shift(sample).distance(prior * sample + translate) < 1e-12);

    // Two-ended stretch preserves longitudinal interpolation along the muscle axis.
    let mut ends = Vec::new();
    for sx in [-0.05, 0.05] {
        for sz in [-0.05, 0.05] {
            ends.push((DVec3::new(sx, 0.0, sz), DVec3::ZERO));
            ends.push((DVec3::new(sx, 1.0, sz), DVec3::new(0.0, 0.2, 0.0)));
        }
    }
    let stretched = crate::Field::new(ends.into_iter(), DMat3::ZERO);
    for (frac, expected) in [(0.25, 0.05), (0.5, 0.1), (0.75, 0.15)] {
        let got = stretched.shift(DVec3::new(0.0, frac, 0.0));
        assert!(
            (got.y - expected).abs() < 1e-3,
            "at y={frac}: got {got:?}, expected y={expected}"
        );
    }

    // Thin well-spanned 3D strap box: directional leverage avoids cross-axis shrinkage.
    let strap_field = crate::Field::new(
        [-0.1, 0.1]
            .into_iter()
            .flat_map(|x| {
                [0.0, 1.0]
                    .into_iter()
                    .flat_map(move |y| [-0.02, 0.02].into_iter().map(move |z| DVec3::new(x, y, z)))
            })
            .map(|point| (point, DVec3::new(0.0, 0.0, 0.5 * point.z))),
        DMat3::ZERO,
    );
    let strap_got = strap_field.shift(DVec3::new(0.0, 0.25, 0.02));
    assert!(
        (strap_got.z - 0.01).abs() < 5e-4,
        "thin 3D box z-shift suffered cross-axis shrinkage: {strap_got:?}"
    );

    // Unbalanced 25:1 two-ended fan (100 origin pins vs 4 insertion pins) keeps low lag.
    let mut fan = Vec::new();
    for ix in 0_u8..10 {
        for iz in 0_u8..10 {
            let x = 0.01_f64.mul_add(f64::from(ix), -0.05);
            let z = 0.01_f64.mul_add(f64::from(iz), -0.05);
            fan.push((DVec3::new(x, 0.0, z), DVec3::ZERO));
        }
    }
    for sx in [-0.01, 0.01] {
        for sz in [-0.01, 0.01] {
            fan.push((DVec3::new(sx, 1.0, sz), DVec3::new(0.0, 0.2, 0.0)));
        }
    }
    let fan_field = crate::Field::new(fan.into_iter(), DMat3::ZERO);
    let mid = fan_field.shift(DVec3::new(0.0, 0.5, 0.0));
    assert!(
        (mid.y - 0.1).abs() < 5e-3,
        "25:1 unbalanced fan midpoint lagged: {mid:?}"
    );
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
    let mut saved = Connections::default();
    edit(
        &mut saved,
        &driven,
        &driven,
        &json!({"id":"flat","support":"s","point_ids":[10,11,12],"kind":"stick"}),
        |_| Ok(&support),
    )?;
    let (_, notes) = saved.follow(&driven, &rows(&driven), |_| Ok(&moved_support))?;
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
