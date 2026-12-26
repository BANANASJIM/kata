//! Releases at the limits: without any length, next to a junction, and beside a much longer one.

mod fixtures;

use std::collections::BTreeMap;

use fixtures::all;
use glam::DVec3;
use kata_hair::{CanopySpec, canopy};
use kata_lib::curve::CurveGraph;
use kata_model::Mesh;
use serde_json::{Value, json};

/// Unbranched guides that face +Z, 40 mm wide.
fn guides(strands: &[&[[f64; 3]]]) -> Mesh {
    let positions: Vec<DVec3> = strands.iter().copied().flatten().map(|&p| p.into()).collect();
    let mut edges = Vec::new();
    let mut start = 0;
    for strand in strands {
        edges.extend((start + 1..start + strand.len()).map(|i| [i - 1, i]));
        start += strand.len();
    }
    let n = positions.len();
    CurveGraph::from_parts(
        positions,
        vec![0.04; n],
        vec![0.01; n],
        vec![0.0; n],
        vec![DVec3::Z; n],
        true,
        edges,
        BTreeMap::new(),
    )
    .expect("graph")
    .to_mesh()
    .expect("mesh")
}

fn sweep(guides: &Mesh, spec: Value) -> (Mesh, Value) {
    let spec: CanopySpec = serde_json::from_value(spec).expect("canopy spec");
    let (mesh, report) = canopy(guides, &spec, None, kata_hair::Around::default()).expect("canopy");
    (mesh, json!(report))
}

fn assert_finite(mesh: &Mesh, name: &str) {
    let normals = mesh.normals.as_ref().expect("normals");
    let uvs = mesh.uvs.as_ref().expect("uvs");
    assert!(mesh.polygon_count() > 0, "{name}");
    assert!(
        mesh.positions.as_flattened().iter().all(|x| x.is_finite()),
        "{name}: positions"
    );
    assert!(normals.as_flattened().iter().all(|x| x.is_finite()), "{name}: normals");
    assert!(uvs.as_flattened().iter().all(|x| x.is_finite()), "{name}: uvs");
}

#[test]
fn strands_that_cross_where_they_split_stay_finite() {
    let crossing = guides(&[
        &[[-0.05, 1.0, 0.0], [0.0, 0.5, 0.0], [0.05, 0.0, 0.0]],
        &[[0.05, 1.0, 0.0], [0.0, 0.5, 0.0], [-0.05, 0.0, 0.0]],
    ]);
    let (mesh, report) = sweep(&crossing, json!({"split_u": 0.5}));
    assert_finite(&mesh, "crossing strands");
    // Without a distance to go by, the release is as long as half a strand is wide.
    let length = report["seams"][0]["release_len_m"].as_f64().expect("length");
    assert!((length - 0.02).abs() < 1e-7, "{length}");
}

#[test]
fn a_vanishing_release_aspect_stays_finite() {
    for fixture in all() {
        let (mesh, report) = fixture.sweep_with(&json!({"release_aspect": 1e-200}));
        assert_finite(&mesh, fixture.name);
        for (events, start) in [("seams", "split_u"), ("forks", "junction_u")] {
            for event in report[events].as_array().into_iter().flatten() {
                let [start, end] = [start, "release_end_u"].map(|key| event[key].as_f64().expect("number"));
                assert!(end > start, "{}: {event}", fixture.name);
            }
        }
    }
}

#[test]
fn a_long_release_elsewhere_keeps_the_guide_vertices_of_a_short_one() {
    let straight = |x: f64| [1.0, 0.5, 0.0].map(|y| [x, y, 0.0]);
    let bent = [[0.04, 1.0, 0.0], [0.04, 0.5, 0.10], [0.04, 0.0, 0.0]];
    let bent = guides(&[&straight(-0.4), &straight(0.0), &bent]);
    let (mesh, _) = sweep(&bent, json!({"split_u": 0.30, "release_rings": 1}));
    let front = mesh.positions.iter().map(|p| p[2]).fold(f32::NEG_INFINITY, f32::max);
    // The bend sits at 0.10 m, and half of the 10 mm of a card is in front of its guide.
    assert!((front - 0.105).abs() < 1e-3, "{front}");
}

#[test]
fn canopy_tests_its_swept_walls_against_cover() {
    let layer = |z| guides(&[&[[-0.02, 0.2, z], [-0.02, 0.0, z]], &[[0.02, 0.2, z], [0.02, 0.0, z]]]);
    let spec = serde_json::from_value(json!({"split_u": 0.5})).expect("spec");
    let (cover, _) = sweep(&layer(0.0), json!({"split_u": 0.5}));
    let around = kata_hair::Around {
        body: None,
        cover: Some(&cover),
    };
    for (z, outside) in [(-0.01, 0), (0.01, 2)] {
        let (_, report) = canopy(&layer(z), &spec, None, around).expect("canopy");
        let coverage = report.cover.expect("cover");
        assert_eq!(coverage.strands, 2);
        assert_eq!(coverage.outside, outside);
    }
}
