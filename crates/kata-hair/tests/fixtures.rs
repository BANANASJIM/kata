//! Forked guides shared by the crate tests; `tests/algorithms/hair_fixtures.py` builds the same ones.

use std::collections::BTreeMap;

use glam::DVec3;
use kata_hair::{Around, CardsSpec, cards};
use kata_lib::curve::{CurveGraph, to_f32};
use kata_model::Mesh;
use serde_json::{Value, json};

pub struct Fixture {
    pub name: &'static str,
    pub guides: Mesh,
}

impl Fixture {
    /// The swept mesh and its report as JSON, with some parameters set.
    #[must_use]
    pub fn sweep_with(&self, settings: &Value) -> (Mesh, Value) {
        let spec: CardsSpec = serde_json::from_value(settings.clone()).expect("cards spec");
        let (mesh, report) = cards(&self.guides, &spec, Around::default()).expect(self.name);
        (mesh, json!(report))
    }
}

#[derive(Default)]
struct Curves {
    positions: Vec<DVec3>,
    normals: Vec<DVec3>,
    widths: Vec<f32>,
    thicknesses: Vec<f32>,
    twists: Vec<f32>,
    edges: Vec<[usize; 2]>,
}

impl Curves {
    fn push(&mut self, parent: Option<usize>, points: &[(DVec3, DVec3)], width: f32, thickness: f32, twists: &[f32]) {
        let mut previous = parent;
        for (&(position, normal), &twist) in points.iter().zip(twists) {
            let vertex = self.positions.len();
            self.positions.push(position);
            self.normals.push(normal);
            self.widths.push(width);
            self.thicknesses.push(thickness);
            self.twists.push(twist);
            self.edges.extend(previous.map(|from| [from, vertex]));
            previous = Some(vertex);
        }
    }

    fn mesh(self) -> Mesh {
        CurveGraph::from_parts(
            self.positions,
            self.widths,
            self.thicknesses,
            self.twists,
            self.normals,
            true,
            self.edges,
            BTreeMap::new(),
        )
        .expect("fixture graph")
        .to_mesh()
        .expect("fixture mesh")
    }
}

/// A trunk that bends by `bend_deg` and twists by `twist_deg` before it splits along the twisted width.
fn fork(lateral: &[f64], bend_deg: f64, twist_deg: f64) -> Mesh {
    let heading = |deg: f64| DVec3::new(0.0, -deg.to_radians().cos(), deg.to_radians().sin());
    let outward = |deg: f64| DVec3::new(0.0, deg.to_radians().sin(), deg.to_radians().cos());
    let mut position = DVec3::new(0.0, 0.30, 0.0);
    let lean = DVec3::Z * (0.004 / 3.0);
    let mut trunk = vec![(position, outward(0.0))];
    for i in 0..3 {
        let deg = bend_deg * f64::from(i) / 2.0;
        position += heading(deg) * 0.06 + lean;
        trunk.push((position, outward(deg)));
    }
    let twists: Vec<f32> = (0..4).map(|i| to_f32(twist_deg * f64::from(i) / 3.0)).collect();
    let mut curves = Curves::default();
    curves.push(None, &trunk, 0.05, 0.00852, &twists);
    let (down, normal, turn) = (heading(bend_deg), outward(bend_deg), twist_deg.to_radians());
    let across = DVec3::X * turn.cos() + normal * turn.sin();
    let out = normal * turn.cos() - DVec3::X * turn.sin();
    for &x in lateral {
        let child: Vec<_> = [(0.25, 0.030, 0.002), (0.70, 0.075, 0.004), (1.0, 0.120, 0.006)]
            .into_iter()
            .map(|(spread, drop, lift)| {
                let offset = across * (x * spread) + down * drop + out * lift;
                (position + offset, normal)
            })
            .collect();
        curves.push(Some(3), &child, 0.026, 0.0071, &[to_f32(twist_deg); 3]);
    }
    curves.mesh()
}

#[must_use]
pub fn all() -> [Fixture; 2] {
    [
        Fixture {
            name: "fork",
            guides: fork(&[-0.04, 0.04], 0.0, 0.0),
        },
        Fixture {
            name: "threefold",
            guides: fork(&[-0.04, 0.0, 0.04], 30.0, 40.0),
        },
    ]
}

#[test]
fn every_fixture_sweeps() {
    for fixture in all() {
        assert!(fixture.sweep_with(&json!({})).0.polygon_count() > 0, "{}", fixture.name);
    }
}
