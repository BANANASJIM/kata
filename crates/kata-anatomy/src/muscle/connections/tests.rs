use super::{Binding, Connections, Mesh, Rows, json};
use crate::muscle::{Shape, follow::Settings};
use glam::Vec3;
use serde::Deserialize;

fn strip() -> (Mesh, Rows) {
    let mesh = Mesh {
        positions: [
            [-0.2, 0., 0.],
            [0.2, 0., 0.],
            [-0.3, 1., 0.1],
            [0.3, 1., 0.1],
            [-0.2, 2., 0.],
            [0.2, 2., 0.],
        ]
        .into(),
        indices: [[0, 1, 2], [1, 3, 2], [2, 3, 4], [3, 5, 4]].into(),
        point_ids: Some([11, 12, 13, 14, 15, 16].into()),
        ..Mesh::default()
    };
    let rows = mesh
        .point_keys()
        .iter()
        .enumerate()
        .map(|(i, &id)| (id, vec![i]))
        .collect();
    (mesh, rows)
}

fn plate(y: f32) -> Mesh {
    Mesh {
        positions: [[-1., y, -1.], [1., y, -1.], [0., y, 1.]].into(),
        indices: [[0, 1, 2]].into(),
        ..Mesh::default()
    }
}

#[test]
fn release_keeps_the_rotated_offset_and_allows_the_other_end_to_move() -> Result<(), String> {
    let (mesh, rows) = strip();
    let lower = plate(-0.1);
    let upper = plate(2.);
    let params = json!({
        "origin":{"bone":"a","point_ids":[11,12]}, "insertion":{"bone":"b","point_ids":[15,16]},
        "width_axis":[1,0,0], "width_scale": 0.8, "guide_m":[0.1,0.,0.1]
    });
    let shape = Shape::deserialize(&params).expect("two ends");
    let bindings = [
        Binding::capture(&mesh, &lower, &shape.origin, &rows)?,
        Binding::capture(&mesh, &upper, &shape.insertion, &rows)?,
    ];
    let mut turned = lower;
    turned.positions = [[-1., 1., -0.1], [1., 1., -0.1], [0., -1., -0.1]].into();
    let mut links = super::from_bindings(bindings)?;
    let (before, _) = super::shape(&links, &shape, &mesh, &rows, |name| {
        Ok(if name == "a" { &turned } else { &upper })
    })?;
    assert!(links.change(
        &json!({"id":"origin","detach":true}),
        &mesh,
        &before,
        &rows,
        None,
        |_| { Err("detached support was read".into()) }
    )?);
    super::release(&mut links, &json!({"shape":params}), &mesh, &before, &rows, &|name| {
        if name == "b" {
            Ok(&upper)
        } else {
            Err("detached support was read".into())
        }
    })?;
    let opened = super::load(&json!(links))?;
    let evaluate = |support: &Mesh| {
        super::shape(&opened, &shape, &mesh, &rows, |name| {
            if name == "b" {
                Ok(support)
            } else {
                Err("released support was read".into())
            }
        })
        .map(|(out, _)| out.positions)
    };
    for dy in [0., 0.25] {
        let moved = evaluate(&plate(2. + dy))?;
        for (&actual, &was) in moved.iter().zip(before.positions.iter()) {
            assert!(Vec3::from(actual).abs_diff_eq(Vec3::from(was) + Vec3::Y * dy, 1e-6));
        }
    }
    Ok(())
}

#[test]
fn paused_sheet_uses_the_last_strained_triangle_without_reading_it() -> Result<(), String> {
    let (mesh, rows) = strip();
    let mut settings =
        Settings::deserialize(json!({"patches":[{"support":"plate","point_ids":[11,12]}]})).expect("patch");
    let links = settings.bind(&mesh, &[&plate(0.)], &rows)?;
    let mut strained = plate(0.);
    strained.positions = [[-1.4, 0., -1.], [1., 0.2, -1.], [0., 0., 1.]].into();
    let mut state = super::from_links(links)?;
    let (before, _) = super::attach(&state, &settings, &mesh, &rows, |_| Ok(&strained))?;
    assert_ne!(before.positions, mesh.positions);
    state.change(
        &json!({"id":"patch0","paused":true}),
        &mesh,
        &before,
        &rows,
        None,
        |_| Ok(&strained),
    )?;
    let mut opened = Connections::load(&json!(state))?;
    let no_read = |_: &str| Err("inactive support was read".to_owned());
    let (after, notes) = super::attach(&opened, &settings, &mesh, &rows, no_read)?;
    assert_eq!(after.positions, before.positions);
    assert_eq!(notes["unbound_component_ids"], json!([11]));
    opened.change(&json!({"detach":true}), &mesh, &after, &rows, None, no_read)?;
    super::release(
        &mut opened,
        &json!({"settings":settings}),
        &mesh,
        &after,
        &rows,
        &no_read,
    )?;
    settings.fixed.push(11);
    let (fixed, _) = super::attach(&opened, &settings, &mesh, &rows, no_read)?;
    assert_eq!(Vec3::from(fixed.positions[0]), Vec3::from(mesh.positions[0]));
    Ok(())
}
