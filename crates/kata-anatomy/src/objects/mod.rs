//! Coupled quasi-static equilibrium for separate, nonconforming surfaces.
mod contact;
mod material;
mod minimize;
mod prepare;
mod rest;
mod shell;
mod volume;

use glam::DVec3;
use kata_model::Mesh;
pub use material::Material;
pub use rest::{Measures, Turned, hold_rest, measure, reshape_rest, rest_rows};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{collections::BTreeMap, ops::Range};
use volume::{Fiber, Tet};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub bodies: BTreeMap<String, Body>,
    contacts: Vec<contact::Pair>,
    iterations: usize,
    history: usize,
    armijo: f64,
    tolerance_n: f64,
    barrier: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Body {
    #[serde(default)]
    pub fixed: Vec<u64>,
    #[serde(default)]
    pub attachments: bool,
    #[serde(default)]
    guide_n_m: f64,
    #[serde(default)]
    loads_n: BTreeMap<u64, [f64; 3]>,
    volume: Option<Volume>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Volume {
    cells: Vec<[usize; 4]>,
    fiber: Fiber,
    stretch: f64,
    #[serde(default)]
    interior: Vec<[[f64; 3]; 2]>,
}

struct Object {
    surface: Range<usize>,
    interior: Range<usize>,
    cells: Range<usize>,
    mesh: Mesh,
}

#[derive(Default)]
struct Scene {
    bodies: BTreeMap<String, Object>,
    pairs: Vec<contact::Pair>,
    start: Vec<DVec3>,
    scale: Vec<f64>,
    fixed: Vec<bool>,
    guide: Vec<f64>,
    loads: Vec<DVec3>,
    tets: Vec<Tet>,
    triangles: Vec<([usize; 3], f64, f64)>,
    springs: Vec<([usize; 2], f64, f64)>,
}

struct Evaluation {
    energy: f64,
    gradient: Vec<DVec3>,
    residual: f64,
    contacts: Vec<Value>,
}

impl Scene {
    fn evaluate(&self, x: &[DVec3], barrier: f64) -> Result<Evaluation, String> {
        let mut g = vec![DVec3::ZERO; x.len()];
        let mut energy = 0.;
        for tet in &self.tets {
            energy += tet.energy(x, &mut g, barrier);
        }
        for &(ids, area, k) in &self.triangles {
            energy += shell::membrane(x, &mut g, ids, area, k);
        }
        for &(ids, len, k) in &self.springs {
            energy += shell::spring(x, &mut g, ids, len, k);
        }
        let mut contacts = vec![];
        let mut targets = BTreeMap::new();
        for pair in &self.pairs {
            let name = &pair.surface;
            if !targets.contains_key(name) {
                targets.insert(name, self.bodies[name].projector(x)?);
            }
            let (value, report) = pair.energy(self, &targets[name], x, &mut g)?;
            energy += value;
            contacts.push(report);
        }
        let mut residual = 0_f64;
        for (i, grad) in g.iter_mut().enumerate() {
            if self.fixed[i] {
                *grad = DVec3::ZERO;
                continue;
            }
            let d = x[i] - self.start[i];
            energy += (0.5 * self.guide[i]).mul_add(d.length_squared(), -d.dot(self.loads[i]));
            *grad += d * self.guide[i] - self.loads[i];
            residual = residual.max(grad.length());
        }
        Ok(Evaluation {
            energy,
            gradient: g,
            residual,
            contacts,
        })
    }

    fn safe(&self, x: &[DVec3], trial: &[DVec3]) -> bool {
        trial.iter().all(|p| p.as_vec3().is_finite())
            && self
                .tets
                .iter()
                .all(|tet| tet.elastic(trial).determinant() > 0. && tet.positive_path(x, trial))
    }

    fn scale(&self, values: &[DVec3], inverse: bool) -> Vec<f64> {
        values
            .iter()
            .zip(&self.scale)
            .flat_map(|(&v, &s)| {
                if inverse {
                    (v / s).to_array()
                } else {
                    (v * s).to_array()
                }
            })
            .collect()
    }
}

impl Settings {
    pub fn solve(&self, meshes: &BTreeMap<String, &Mesh>) -> Result<Value, String> {
        if self.bodies.is_empty() {
            return Err("bodies cannot be empty".into());
        }
        if self.iterations == 0 {
            return Err("iterations must be positive".into());
        }
        if self.history == 0 {
            return Err("history must be positive".into());
        }
        if self.tolerance_n <= 0. {
            return Err(format!("tolerance_n must be positive, got {}", self.tolerance_n));
        }
        if !(0. ..1.).contains(&self.armijo) {
            return Err(format!("armijo must be in [0,1), got {}", self.armijo));
        }
        if !(0. ..=1.).contains(&self.barrier) {
            return Err(format!("barrier must be in [0,1], got {}", self.barrier));
        }
        let mut scene = Scene::default();
        for (name, body) in &self.bodies {
            let mesh = meshes.get(name).ok_or_else(|| format!("missing body {name}"))?;
            scene.add(name, mesh, body).map_err(|e| format!("{name}: {e}"))?;
        }
        for pair in &self.contacts {
            pair.validate(&scene)?;
        }
        scene.pairs.clone_from(&self.contacts);
        if scene.fixed.iter().all(|v| *v) {
            return Err("select at least one free point on a soft body".into());
        }
        let (x, progress) = minimize::run(&scene, scene.start.clone(), self)?;
        let geometry = scene.audit(&x)?;
        let mut parts = BTreeMap::new();
        for (name, o) in &scene.bodies {
            let peak = o
                .surface
                .clone()
                .map(|i| x[i].distance(scene.start[i]))
                .fold(0., f64::max);
            let cells = &scene.tets[o.cells.clone()];
            let volume: f64 = cells.iter().map(|c| c.volume).sum();
            let ratio = (!cells.is_empty()).then(|| {
                cells
                    .iter()
                    .map(|c| c.volume * c.elastic(&x).determinant())
                    .sum::<f64>()
                    / volume
            });
            let xyz = |range: Range<usize>| x[range].iter().map(DVec3::to_array).collect::<Vec<_>>();
            parts.insert(name,json!({"positions_m":xyz(o.surface.clone()),"interior_m":xyz(o.interior.clone()),"volume_ratio":ratio,"peak_m":peak}));
        }
        Ok(json!({"bodies":parts,"progress":progress,"geometry":geometry}))
    }
}
