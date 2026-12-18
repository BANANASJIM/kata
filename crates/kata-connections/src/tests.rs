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
