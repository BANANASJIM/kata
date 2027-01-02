//! Synthetic hair fixtures F1 to F7 shared by the crate tests; `tests/algorithms/hair_fixtures.py` builds the same ones.

use std::collections::BTreeMap;

use glam::DVec3;
use kata_hair::{Around, CanopySpec, CardsSpec, canopy, cards};
use kata_lib::curve::{CurveGraph, to_f32};
use kata_model::Mesh;
use serde::Serialize;
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

const RADIUS: f64 = 0.09;
const BANK_AZIMUTHS: [f64; 5] = [18.0, 54.0, 90.0, 126.0, 162.0];
const OPEN_AZIMUTHS: [f64; 5] = [30.0, 60.0, 90.0, 120.0, 150.0];
const ARCHED_SECTION: [[f64; 2]; 8] = [
    [-1.0, 0.40],
    [-0.8, 0.62],
    [-0.42, 0.94],
    [0.0, 1.0],
    [0.42, 0.94],
    [0.8, 0.62],
    [1.0, 0.4],
    [0.0, -0.62],
];

pub enum Sweep {
    Cards(CardsSpec),
    Canopy(Box<CanopySpec>, Mesh),
}

pub struct Fixture {
    pub name: &'static str,
    pub guides: Mesh,
    pub sweep: Sweep,
}

impl Fixture {
    /// The swept mesh and its report as JSON, with some parameters replaced.
    #[must_use]
    pub fn sweep_with(&self, overrides: &Value) -> (Mesh, Value) {
        match &self.sweep {
            Sweep::Cards(spec) => {
                let (mesh, report) =
                    cards(&self.guides, &replaced(spec, overrides), Around::default()).expect(self.name);
                (mesh, json!(report))
            }
            Sweep::Canopy(spec, seam) => {
                let spec: CanopySpec = replaced(spec.as_ref(), overrides);
                let (mesh, report) =
                    canopy(&self.guides, &spec, Some(seam), kata_hair::Around::default()).expect(self.name);
                (mesh, json!(report))
            }
        }
    }
}

fn replaced<T: Serialize + DeserializeOwned>(spec: &T, overrides: &Value) -> T {
    let mut spec = json!(spec);
    for (key, value) in overrides.as_object().expect("overrides") {
        spec[key] = value.clone();
    }
    serde_json::from_value(spec).expect("overridden spec")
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

/// Points that a guide has on the scalp, unless a test asks for more.
const SCALP_POINTS: u32 = 12;

/// A guide that follows the scalp sphere from `root_deg` to 95 degrees, then hangs straight down.
fn scalp_guide(azimuth_deg: f64, side: f64, root_deg: f64, scalp_points: u32) -> Vec<(DVec3, DVec3)> {
    let (sin_az, cos_az) = pxfm::f_sincos(azimuth_deg.to_radians());
    let outward = DVec3::new(side * sin_az, 0.0, -cos_az);
    let mut points: Vec<_> = (0..scalp_points)
        .map(|i| {
            let theta = (root_deg + (95.0 - root_deg) * f64::from(i) / f64::from(scalp_points - 1)).to_radians();
            let (sin_th, cos_th) = pxfm::f_sincos(theta);
            let radial = DVec3::Y * cos_th + outward * sin_th;
            (radial * RADIUS, radial)
        })
        .collect();
    let (last, _) = points[points.len() - 1];
    points.extend((1..=8).map(|i| (last - DVec3::Y * (0.02 * f64::from(i)), outward)));
    points
}

fn banks(azimuths: &[f64], root_deg: f64, thicknesses: &[f32]) -> Mesh {
    sampled_banks(azimuths, root_deg, thicknesses, SCALP_POINTS)
}

fn sampled_banks(azimuths: &[f64], root_deg: f64, thicknesses: &[f32], scalp_points: u32) -> Mesh {
    let mut curves = Curves::default();
    for (index, &thickness) in thicknesses.iter().enumerate() {
        let side = if index < azimuths.len() { -1.0 } else { 1.0 };
        let guide = scalp_guide(azimuths[index % azimuths.len()], side, root_deg, scalp_points);
        curves.push(None, &guide, 0.05, thickness, &vec![0.0; guide.len()]);
    }
    curves.mesh()
}

#[must_use]
pub fn seam(half: f64, points: u32) -> Mesh {
    let count = points as usize;
    let points: Vec<_> = (0..points)
        .map(|i| {
            (
                DVec3::new(
                    0.0,
                    RADIUS,
                    2.0f64.mul_add(half * f64::from(i) / f64::from(points - 1), -half),
                ),
                DVec3::Y,
            )
        })
        .collect();
    let mut curves = Curves::default();
    curves.push(None, &points, 0.02, 0.005, &vec![0.0; count]);
    curves.mesh()
}

/// A trunk that bends by `bend_deg` and twists by `twist_deg` before it splits along the twisted width.
fn fork(lateral: &[f64], bend_deg: f64, twist_deg: f64) -> Mesh {
    let heading = |deg: f64| {
        let (s, c) = pxfm::f_sincos(deg.to_radians());
        DVec3::new(0.0, -c, s)
    };
    let outward = |deg: f64| {
        let (s, c) = pxfm::f_sincos(deg.to_radians());
        DVec3::new(0.0, s, c)
    };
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
    let (sin_t, cos_t) = pxfm::f_sincos(turn);
    let across = DVec3::X * cos_t + normal * sin_t;
    let out = normal * cos_t - DVec3::X * sin_t;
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

fn parted(name: &'static str, guides: Mesh, seam: Mesh, overrides: &Value) -> Fixture {
    let mut spec = json!({
        "split_u": 0.35,
        "wrap": true,
        "seam_depth_m": 0.0022,
        "flute_depth": 0.30,
        "flute_depth_profile": [0.30, 0.35, 0.34],
        "section": "crescent",
    });
    for (key, value) in overrides.as_object().expect("overrides") {
        spec[key] = value.clone();
    }
    let spec = Box::new(serde_json::from_value(spec).expect("canopy spec"));
    Fixture {
        name,
        guides,
        sweep: Sweep::Canopy(spec, seam),
    }
}

fn forked(name: &'static str, guides: Mesh) -> Fixture {
    let spec = serde_json::from_value(json!({"section": "crescent"})).expect("cards spec");
    Fixture {
        name,
        guides,
        sweep: Sweep::Cards(spec),
    }
}

/// F1 with guides so fine that their own facets do not show in a step.
#[must_use]
pub fn smooth_f1() -> Fixture {
    let guides = sampled_banks(&BANK_AZIMUTHS, 12.0, &[0.00852; 10], 4 * SCALP_POINTS);
    parted("smooth_f1", guides, seam(0.02, 5), &json!({}))
}

/// F1 to F7, then F1 again with an arched custom section.
#[must_use]
pub fn all() -> Vec<Fixture> {
    let even = [0.00852_f32; 10];
    let mut thick_strand = even;
    thick_strand[7] *= 2.0;
    let staggered = [0.5, 0.392, 0.346, 0.346, 0.016].repeat(2);
    vec![
        parted("f1", banks(&BANK_AZIMUTHS, 12.0, &even), seam(0.02, 5), &json!({})),
        parted("f2", banks(&BANK_AZIMUTHS, 20.0, &even), seam(0.01, 5), &json!({})),
        parted(
            "f3",
            banks(&BANK_AZIMUTHS, 20.0, &even),
            seam(0.02, 5),
            &json!({"split_u_per_strand": staggered}),
        ),
        parted(
            "f4",
            banks(&OPEN_AZIMUTHS, 20.0, &even),
            seam(0.02, 5),
            &json!({"wrap": false}),
        ),
        forked("f5", fork(&[-0.04, 0.04], 0.0, 0.0)),
        forked("f6", fork(&[-0.04, 0.0, 0.04], 30.0, 40.0)),
        parted(
            "f7",
            banks(&BANK_AZIMUTHS, 12.0, &thick_strand),
            seam(0.02, 5),
            &json!({}),
        ),
        parted(
            "f1_arched",
            banks(&BANK_AZIMUTHS, 12.0, &even),
            seam(0.02, 5),
            &json!({"custom_section": ARCHED_SECTION}),
        ),
    ]
}

#[test]
fn every_fixture_sweeps() {
    for fixture in all().into_iter().chain([smooth_f1()]) {
        assert!(fixture.sweep_with(&json!({})).0.polygon_count() > 0, "{}", fixture.name);
    }
}
