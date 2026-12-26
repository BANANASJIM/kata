//! Geometric invariants of the continuous opening model, on the shared fixtures.

mod fixtures;

use std::collections::{BTreeMap, BTreeSet};

use fixtures::{Fixture, Sweep, all, seam};
use glam::DVec3;
use kata_model::{Mesh, Values};
use serde_json::{Value, json};

const ZONES: [&str; 5] = ["body", "crown", "release", "fork_stitch", "tip"];

fn fixture(name: &str) -> Fixture {
    all().into_iter().find(|f| f.name == name).expect(name)
}

fn report(name: &str, overrides: &Value) -> Value {
    fixture(name).sweep_with(overrides).1
}

fn number(value: &Value) -> f64 {
    value.as_f64().expect("number")
}

/// Largest fold of a zone, or nothing when the sweep has no such zone.
fn fold(report: &Value, zone: &str) -> Option<f64> {
    let zones = report["diagnostics"]["zones"].as_array().expect("zones");
    let found = zones.iter().find(|z| z["zone"] == zone)?;
    Some(number(&found["max_fold_deg"]["value"]))
}

/// A swept mesh by topological point, with the strip columns of its outer wall.
struct Surface {
    position: BTreeMap<u64, DVec3>,
    u: BTreeMap<u64, f64>,
    /// Outer points of every strand.
    outer: BTreeMap<i32, BTreeSet<u64>>,
    /// Points of the inner wall and of side walls.
    inner: BTreeSet<u64>,
    /// Column edges of the outer wall, from a ring to the next one.
    below: BTreeSet<(u64, u64)>,
}

fn ints<'a>(mesh: &'a Mesh, name: &str) -> &'a [i32] {
    let Values::I32(values) = &mesh.attributes[name].values else {
        panic!("{name} must hold integers");
    };
    values
}

impl Surface {
    fn new(mesh: &Mesh) -> Self {
        let ids = mesh.point_ids.as_ref().expect("point ids");
        let Values::F32(u) = &mesh.attributes["curve_u"].values else {
            panic!("curve_u must hold floats");
        };
        let (is_outer, strand) = (ints(mesh, "region/outer"), ints(mesh, "curve_index"));
        let mut surface = Self {
            position: BTreeMap::new(),
            u: BTreeMap::new(),
            outer: BTreeMap::new(),
            inner: BTreeSet::new(),
            below: BTreeSet::new(),
        };
        for (row, &id) in ids.iter().enumerate() {
            surface
                .position
                .insert(id, DVec3::from_array(mesh.positions[row].map(f64::from)));
            surface.u.insert(id, f64::from(u[row]));
        }
        for (face, polygon) in mesh.polygons().into_iter().enumerate() {
            let points: Vec<u64> = polygon.corners.iter().map(|&row| ids[row as usize]).collect();
            if is_outer[face] == 0 {
                surface.inner.extend(&points);
                continue;
            }
            surface.outer.entry(strand[face]).or_default().extend(&points);
            if let [a, b, c, d] = points[..] {
                surface.below.extend([(a, b), (d, c)]);
            }
        }
        surface
    }

    /// Angle in degrees by which column `a -> b -> c` turns.
    fn turn(&self, [a, b, c]: [u64; 3]) -> f64 {
        let [a, b, c] = [a, b, c].map(|p| self.position[&p]);
        (b - a).angle_between(c - b).to_degrees()
    }

    /// All column corners `a -> b -> c`.
    fn corners(&self) -> Vec<[u64; 3]> {
        let from = |b: u64| self.below.range((b, 0)..=(b, u64::MAX)).map(|&(_, c)| c);
        self.below
            .iter()
            .flat_map(|&(a, b)| from(b).map(move |c| [a, b, c]))
            .collect()
    }
}

#[test]
fn i1_every_section_and_tip_sweeps_closed_and_outward() {
    let mut failures = Vec::new();
    for fixture in all() {
        for (section, grooves) in [("crescent", 0), ("diamond", 0), ("crescent", 1), ("crescent", 2)] {
            for tip in ["welded_point", "quad_chisel", "blunt_cap"] {
                let (_, report) = fixture
                    .sweep_with(&json!({"section": section, "custom_section": null, "grooves": grooves, "tip": tip}));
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
fn i2_the_first_free_ring_has_the_authored_width() {
    let (mesh, report) = fixture("f1").sweep_with(&json!({"tip_width": 1.0}));
    let surface = Surface::new(&mesh);
    let end = number(&report["seams"][0]["release_end_u"]);
    for (strand, points) in &surface.outer {
        let ring: Vec<DVec3> = points
            .iter()
            .filter(|p| (surface.u[p] - end).abs() < 1e-6)
            .map(|p| surface.position[p])
            .collect();
        assert_eq!(ring.len(), 5, "strand {strand}");
        let width = ring
            .iter()
            .flat_map(|a| ring.iter().map(|b| a.distance(*b)))
            .fold(0.0, f64::max);
        assert!((width - 0.05).abs() < 1e-6, "strand {strand} is {width} wide");
    }
}

#[test]
fn i3_the_gap_between_two_lobes_only_grows() {
    let (mesh, report) = fixture("f1").sweep_with(&json!({"release_rings": 16}));
    let surface = Surface::new(&mesh);
    let seam = &report["seams"][0];
    let [start, end] = ["split_u", "release_end_u"].map(|key| number(&seam[key]));
    let mut rows: BTreeMap<u32, [Vec<DVec3>; 2]> = BTreeMap::new();
    for (side, strand) in seam["strands"].as_array().expect("strands").iter().enumerate() {
        let strand = i32::try_from(strand.as_i64().expect("strand")).expect("strand");
        for point in &surface.outer[&strand] {
            let u = surface.u[point];
            if u > start - 1e-6 && u < end + 1e-6 {
                #[allow(clippy::cast_possible_truncation)]
                rows.entry((u as f32).to_bits()).or_default()[side].push(surface.position[point]);
            }
        }
    }
    let gaps: Vec<f64> = rows
        .values()
        .map(|[left, right]| {
            left.iter()
                .flat_map(|a| right.iter().map(|b| a.distance(*b)))
                .fold(f64::INFINITY, f64::min)
        })
        .collect();
    assert!(gaps.len() > 16 && gaps[0].abs() < 1e-9, "{gaps:?}");
    // The outer rim starts above the guide's own rim, on a wider circle around the head, so the last rings may lose
    // a little of the gap while it settles.
    let slack = 0.01 * gaps[gaps.len() - 1];
    assert!(gaps.windows(2).all(|pair| pair[1] >= pair[0] - slack), "{gaps:?}");
}

#[test]
fn i4_steps_shrink_with_the_ring_spacing() {
    let steps = |fixture: &Fixture, events: &str| -> Vec<[f64; 3]> {
        let runs = [4, 8, 16].map(|rings| fixture.sweep_with(&json!({"release_rings": rings})).1);
        let count = runs[0][events].as_array().expect("events").len();
        (0..count)
            .flat_map(|event| ["max_normal_step_m", "max_lateral_step_m"].map(|key| (event, key)))
            .filter(|&(event, key)| !runs[0][events][event][key].is_null())
            .map(|(event, key)| runs.each_ref().map(|run| number(&run[events][event][key]["value"])))
            .collect()
    };
    // A jump would keep its size; a slope halves with the spacing.
    for (fixture, events) in [(fixtures::smooth_f1(), "seams"), (fixture("f5"), "forks")] {
        for steps in steps(&fixture, events) {
            assert!(
                steps.windows(2).all(|pair| pair[1] <= 0.6 * pair[0]),
                "{}: {steps:?}",
                fixture.name
            );
        }
    }
    // The facets of coarse guides and the rings of other seams in between make single doublings uneven here.
    for name in ["f1", "f3"] {
        for steps in steps(&fixture(name), "seams") {
            assert!(steps[2] <= 0.45 * steps[0], "{name}: {steps:?}");
        }
    }
}

#[test]
fn i5_transitions_fold_little_more_than_the_body() {
    for name in ["f1", "f2", "f3", "f4", "f5", "f6"] {
        let report = report(name, &json!({}));
        let folds: BTreeMap<&str, f64> = ZONES
            .iter()
            .filter_map(|&zone| Some((zone, fold(&report, zone)?)))
            .collect();
        // Under the crown the inner wall turns up to the ridge beside the rims.
        for (zone, margin) in [("release", 10.0), ("crown", 25.0)] {
            if let Some(&value) = folds.get(zone) {
                assert!(value <= folds["body"] + margin, "{name} {zone}: {folds:?}");
            }
        }
        // The trunk's crescent folds by itself: from strip 0 to strip 1 of a 50 x 12 mm section.
        let trunk = (0.75f64 * 5.9).atan2(0.28 * 25.0) - (0.25f64 * 5.9).atan2(0.72 * 25.0);
        if let Some(&stitch) = folds.get("fork_stitch") {
            assert!(stitch <= trunk.to_degrees() + 5.0, "{name}: {folds:?}");
        }
    }
}

#[test]
fn i6_crown_columns_run_smoothly_into_the_shell() {
    // F4's strands are wider than their distance from the middle: its free edges cross it, turn back below the first
    // ring and pull the columns beside them along.
    for (name, margin, free_limit) in [("f1", 8.0, 0.0), ("f2", 8.0, 0.0), ("f4", 16.0, 36.0)] {
        let surface = Surface::new(&fixture(name).sweep_with(&json!({})).0);
        let [mut joint, mut free_edge, mut body] = [0.0_f64; 3];
        for corner in surface.corners() {
            let [above, at] = [corner[0], corner[1]].map(|p| surface.u[&p] > 0.0);
            let next = surface.u[&corner[2]] > 0.0;
            if above {
                body = body.max(surface.turn(corner));
            } else if !at && next {
                // At a free edge both walls meet in one point.
                let edge = surface.inner.contains(&corner[1]);
                let largest = if edge { &mut free_edge } else { &mut joint };
                *largest = largest.max(surface.turn(corner));
            }
        }
        assert!(free_edge <= free_limit, "{name}: free edge {free_edge:.1}");
        assert!(
            joint > 0.0 && joint <= body + margin,
            "{name}: joint {joint:.1}, body {body:.1}"
        );
    }
}

#[test]
fn i7_roots_beyond_the_seam_fan_around_one_pole() {
    let (mesh, report) = fixture("f2").sweep_with(&json!({}));
    let surface = Surface::new(&mesh);
    for strands in report["parting"]["pole_strands"].as_array().expect("poles") {
        let strands: Vec<i32> = serde_json::from_value(strands.clone()).expect("strands");
        assert_eq!(strands.len(), 4);
        let shared = strands[1..]
            .iter()
            .fold(surface.outer[&strands[0]].clone(), |shared, strand| {
                &shared & &surface.outer[strand]
            });
        assert_eq!(shared.len(), 1);
    }
    let owned = number(&report["parting"]["min_owned_seam_len_m"]["value"]);
    assert!(owned >= 0.01 * 0.02, "{owned}");
}

#[test]
fn i8_the_ridge_has_no_stairs() {
    let mut fixture = fixture("f7");
    let steps = [5, 9, 17].map(|points| {
        if let Sweep::Canopy(_, line) = &mut fixture.sweep {
            *line = seam(0.02, points);
        }
        number(&fixture.sweep_with(&json!({})).1["parting"]["max_ridge_step_m"]["value"])
    });
    // Stairs would keep their height; the first doubling still resolves the fade at the seam's ends.
    assert!(steps[1] <= 0.8 * steps[0] && steps[2] <= 0.65 * steps[1], "{steps:?}");
}

#[test]
fn i9_the_valley_fades_out_at_the_seam_ends() {
    // The crest of its strands lies half their thickness up. The depth is that of the valley along the seam.
    let (crest_m, depth_m) = (0.00426, 0.0022);
    let (mesh, report) = fixture("f2").sweep_with(&json!({}));
    let surface = Surface::new(&mesh);
    assert_eq!(report["parting"]["seam_inset_m"], json!([0.0, 0.0]));
    // The seam is straight and level, so a ridge point's height is its distance from the seam point below it.
    let height = |tau: f64| {
        let foot = DVec3::new(0.0, 0.09, 0.02f64.mul_add(tau, -0.01));
        let crest = foot + DVec3::Y * crest_m;
        let nearest = surface
            .position
            .values()
            .min_by(|a, b| a.distance(crest).total_cmp(&b.distance(crest)))
            .expect("points");
        nearest.distance(foot)
    };
    for (end, next) in [(0.0, 0.125), (1.0, 0.875)] {
        assert!((height(end) - crest_m).abs() < 1e-7, "{}", height(end));
        // Beyond half the seam length the fade is as long as it can be.
        let bound = 3.0 * depth_m * (0.125f64 / 0.5).powi(2);
        assert!(crest_m - height(next) <= bound + 1e-7, "{}", height(next));
    }
    assert!((crest_m - height(0.5) - depth_m).abs() < 1e-7, "{}", height(0.5));
}

#[test]
fn i10_neighbors_with_different_splits_open_at_the_earlier_one() {
    let report = report("f3", &json!({}));
    let seams = report["seams"].as_array().expect("seams");
    let split: BTreeSet<u64> = seams.iter().map(|seam| number(&seam["split_u"]).to_bits()).collect();
    assert_eq!(split.len(), 4);
    let body = fold(&report, "body").expect("body");
    for seam in seams {
        assert!(number(&seam["max_fold_deg"]["value"]) <= body + 10.0, "{seam}");
        assert!(seam["rings_in_release"].as_u64().expect("rings") >= 4, "{seam}");
    }
}

#[test]
fn i12_every_new_face_and_point_keeps_the_attribute_contract() {
    for name in ["f1", "f5"] {
        let (mesh, report) = fixture(name).sweep_with(&json!({}));
        let surface = Surface::new(&mesh);
        assert!(surface.below.iter().all(|(a, b)| surface.u[a] <= surface.u[b]));
        let strands = i32::try_from(report["strands"].as_u64().expect("strands")).expect("strands");
        assert!(
            ints(&mesh, "curve_index")
                .iter()
                .all(|strand| (0..strands).contains(strand))
        );
        let regions = ints(&mesh, "region/outer").iter().zip(ints(&mesh, "region/inner"));
        assert!(regions.into_iter().all(|(outer, inner)| outer + inner == 1));
    }
}

#[test]
fn a_guide_too_short_for_the_release_is_reported() {
    let clamped = |aspect: f64, events: &str, name: &str| {
        report(name, &json!({"release_aspect": aspect}))[events][0]["release_clamped"].clone()
    };
    for (name, events) in [("f1", "seams"), ("f5", "forks")] {
        assert_eq!(clamped(1.0, events, name), false);
        assert_eq!(clamped(50.0, events, name), true);
    }
}
