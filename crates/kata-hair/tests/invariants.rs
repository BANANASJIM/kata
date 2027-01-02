//! Geometric invariants of forks that open gradually, on the shared fixtures.

mod fixtures;

use std::collections::BTreeMap;

use fixtures::all;
use kata_model::{Mesh, Values};
use serde_json::{Value, json};

fn number(value: &Value) -> f64 {
    value.as_f64().expect("number")
}

/// Largest fold of a zone.
fn fold(report: &Value, zone: &str) -> f64 {
    let zones = report["diagnostics"]["zones"].as_array().expect("zones");
    let found = zones.iter().find(|z| z["zone"] == zone).expect(zone);
    number(&found["max_fold_deg"]["value"])
}

fn ints<'a>(mesh: &'a Mesh, name: &str) -> &'a [i32] {
    let Values::I32(values) = &mesh.attributes[name].values else {
        panic!("{name} must hold integers");
    };
    values
}

#[test]
fn every_section_and_tip_sweeps_closed_and_outward() {
    let mut failures = Vec::new();
    for fixture in all() {
        for (section, grooves) in [("crescent", 0), ("diamond", 0), ("crescent", 1), ("crescent", 2)] {
            for tip in ["welded_point", "quad_chisel", "blunt_cap"] {
                let (_, report) = fixture.sweep_with(&json!({"section": section, "grooves": grooves, "tip": tip}));
                let diagnostics = &report["diagnostics"];
                let inverted: i64 = diagnostics["zones"]
                    .as_array()
                    .expect("zones")
                    .iter()
                    .map(|zone| zone["inverted_faces"].as_i64().expect("count"))
                    .sum();
                let counts = [&diagnostics["open_boundary_loops"], &diagnostics["nonmanifold_edges"]];
                if inverted != 0 || counts.iter().any(|count| **count != 0) {
                    failures.push(format!(
                        "{} {section} {grooves} {tip}: {inverted} inverted, {counts:?}",
                        fixture.name
                    ));
                }
            }
        }
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn steps_shrink_with_the_ring_spacing() {
    let [fork, _] = all();
    let steps = [4, 8, 16].map(|rings| {
        let (_, report) = fork.sweep_with(&json!({"release_rings": rings}));
        number(&report["forks"][0]["max_normal_step_m"]["value"])
    });
    // A jump would keep its size; a slope halves with the spacing.
    assert!(steps.windows(2).all(|pair| pair[1] <= 0.6 * pair[0]), "{steps:?}");
}

#[test]
fn transitions_fold_little_more_than_the_body() {
    // The trunk's crescent folds by itself: from strip 0 to strip 1 of a 50 x 12 mm section.
    let trunk = (0.75f64 * 5.9).atan2(0.28 * 25.0) - (0.25f64 * 5.9).atan2(0.72 * 25.0);
    for fixture in all() {
        let (_, report) = fixture.sweep_with(&json!({}));
        let [body, release, stitch] = ["body", "release", "fork_stitch"].map(|zone| fold(&report, zone));
        assert!(release <= body + 10.0, "{}: {release} {body}", fixture.name);
        assert!(stitch <= trunk.to_degrees() + 5.0, "{}: {stitch}", fixture.name);
    }
}

#[test]
fn every_new_face_and_point_keeps_the_attribute_contract() {
    let [fork, _] = all();
    let (mesh, report) = fork.sweep_with(&json!({}));
    let Values::F32(u) = &mesh.attributes["curve_u"].values else {
        panic!("curve_u must hold floats");
    };
    let ids = mesh.point_ids.as_ref().expect("point ids");
    let u_of: BTreeMap<u64, f32> = ids.iter().copied().zip(u.iter().copied()).collect();
    let outer = ints(&mesh, "region/outer");
    for (polygon, &is_outer) in mesh.polygons().iter().zip(outer) {
        let along: Vec<f32> = polygon.corners.iter().map(|&row| u_of[&ids[row as usize]]).collect();
        if let ([a, b, c, d], 1) = (&along[..], is_outer) {
            assert!(a <= b && d <= c, "{along:?}");
        }
    }
    let strands = i32::try_from(report["strands"].as_u64().expect("strands")).expect("strands");
    assert!(
        ints(&mesh, "curve_index")
            .iter()
            .all(|strand| (0..strands).contains(strand))
    );
    let regions = outer.iter().zip(ints(&mesh, "region/inner"));
    assert!(regions.into_iter().all(|(outer, inner)| outer + inner == 1));
}

#[test]
fn a_guide_too_short_for_the_release_is_reported() {
    let [fork, _] = all();
    for (aspect, clamped) in [(1.0, false), (50.0, true)] {
        let (_, report) = fork.sweep_with(&json!({"release_aspect": aspect}));
        assert_eq!(report["forks"][0]["release_clamped"], clamped);
    }
}

#[test]
fn a_vanishing_release_aspect_stays_finite() {
    for fixture in all() {
        let (mesh, report) = fixture.sweep_with(&json!({"release_aspect": 1e-200}));
        let normals = mesh.normals.as_ref().expect("normals");
        let uvs = mesh.uvs.as_ref().expect("uvs");
        for values in [
            mesh.positions.as_flattened(),
            normals.as_flattened(),
            uvs.as_flattened(),
        ] {
            assert!(values.iter().all(|x| x.is_finite()), "{}", fixture.name);
        }
        let fork = &report["forks"][0];
        assert!(number(&fork["release_end_u"]) > number(&fork["junction_u"]), "{fork}");
    }
}
