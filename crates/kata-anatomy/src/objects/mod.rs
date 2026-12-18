//! Coupled quasi-static equilibrium for separate, nonconforming surfaces, solved by Stark.
//!
//! Kata reads the request, builds the simulation meshes, checks the start and audits the result;
//! the energies' minimization, Newton's method and the contact are Stark's.
mod audit;
mod material;
mod prepare;
mod rest;
mod start;
mod volume;
mod weld;

use glam::DVec3;
use kata_model::Mesh;
pub use material::Material;
pub use rest::{Measures, Turned, hold_rest, measure, reshape_rest, rest_rows};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{collections::BTreeMap, sync::OnceLock};

/// Bumped whenever Kata changes how it builds a Stark request from the same settings.
const ADAPTER: u32 = 2;
const CONFIG: &str = include_str!("../../../../assets/soft_solve.json");

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    /// Movable soft parts in contact with surface points this close are refused.
    near_m: f64,
    min_gap_m: f64,
    stark: kata_stark::Config,
}

fn config() -> &'static Config {
    static PARSED: OnceLock<Config> = OnceLock::new();
    PARSED.get_or_init(|| serde_json::from_str(CONFIG).expect("assets/soft_solve.json is valid"))
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub bodies: BTreeMap<String, Body>,
    #[serde(default)]
    contacts: Vec<[String; 2]>,
    iterations: u32,
    tolerance_n: f64,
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
    #[serde(default)]
    thickness_m: f64,
    volume: Option<Volume>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Volume {
    cells: Vec<[usize; 4]>,
    fiber: volume::Fiber,
    stretch: f64,
    #[serde(default)]
    interior: Vec<[[f64; 3]; 2]>,
}

/// A body as Kata sees it: the part's surface points first, then any interior nodes.
struct Object {
    mesh: Mesh,
    surface: usize,
    start: Vec<DVec3>,
    fixed: Vec<bool>,
    cells: Vec<volume::Cell>,
    /// For each point, its point in the body Stark solves (pinned parts are welded), and where that solver point
    /// started.
    solver_points: Vec<Option<usize>>,
    solver_start: Vec<DVec3>,
    /// The faces that take part in contact, the start checks and the receipt, in the part's point indices, and
    /// each one's index among the part's triangles.
    faces: Vec<[u32; 3]>,
    face_ids: Vec<u32>,
}

impl Object {
    fn pinned(&self) -> bool {
        self.fixed.iter().all(|f| *f)
    }
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Input(String),
    #[error(transparent)]
    Solver(#[from] kata_stark::Error),
}

impl From<String> for Error {
    fn from(message: String) -> Self {
        Self::Input(message)
    }
}

impl Settings {
    pub fn solve(&self, meshes: &BTreeMap<String, &Mesh>) -> Result<Value, Error> {
        if self.bodies.is_empty() {
            return Err(Error::Input("bodies cannot be empty".into()));
        }
        if self.iterations == 0 {
            return Err(Error::Input("iterations must be positive".into()));
        }
        if self.tolerance_n.is_nan() || self.tolerance_n <= 0. {
            return Err(format!("tolerance_n must be positive, got {}", self.tolerance_n).into());
        }
        let names: Vec<&String> = self.bodies.keys().collect();
        let pairs = self.pairs(&names)?;
        let mut objects = vec![];
        let mut bodies = vec![];
        let mut warnings = vec![];
        for (index, (name, body)) in self.bodies.iter().enumerate() {
            let mesh = meshes.get(name).ok_or_else(|| format!("missing body {name}"))?;
            let touches = pairs.iter().flatten().any(|&i| i as usize == index);
            let (object, solver, note) = prepare::body(mesh, body, touches).map_err(|e| format!("{name}: {e}"))?;
            warnings.extend(note.map(|n| format!("{name}: {n}")));
            objects.push(object);
            bodies.push(solver);
        }
        start::check(&names, &objects, &pairs, config().near_m, config().min_gap_m)?;
        if objects.iter().all(Object::pinned) {
            return Err(Error::Input("select at least one free point on a soft body".into()));
        }
        let request = kata_stark::Request {
            tolerance_n: self.tolerance_n,
            iterations: self.iterations,
            bodies,
            pairs: pairs.clone(),
        };
        let reply = kata_stark::solve(&request, &config().stark)?;
        let x: Vec<Vec<DVec3>> = reply
            .positions
            .iter()
            .zip(&objects)
            .map(|(solved, object)| {
                // Pins are stiff springs, so fixed points end slightly off. Report Stark's displacement of each
                // point, so a welded point keeps its own position.
                (0..object.start.len())
                    .map(|i| {
                        object.solver_points[i].map_or(object.start[i], |s| {
                            object.start[i] + DVec3::from(solved[s]) - object.solver_start[s]
                        })
                    })
                    .collect()
            })
            .collect();
        let geometry = audit::geometry(&names, &objects, &pairs, &x)?;
        let drift = audit::fixed_drift(&objects, &x);
        if drift > config().stark.pin_tolerance_m {
            warnings.push(format!("fixed points moved up to {drift} m"));
        }
        if !reply.converged {
            warnings.push(format!(
                "not converged: force residual {} N after {} Newton steps; positions are where it stopped",
                reply.residual_n, reply.newton_steps
            ));
        }
        let parts: BTreeMap<_, _> = names
            .iter()
            .zip(objects.iter().zip(&x))
            .map(|(name, (object, x))| (*name, audit::body(object, x)))
            .collect();
        Ok(json!({
            "bodies": parts,
            "progress": {
                "converged": reply.converged,
                "residual_n": reply.residual_n,
                "newton_steps": reply.newton_steps,
                "retries": reply.retries,
                "seconds": reply.seconds,
                "fixed_drift_m": drift,
            },
            "geometry": geometry,
            "solver": {"name": "stark", "commit": kata_stark::COMMIT, "adapter": ADAPTER},
            "warnings": warnings,
        }))
    }

    fn pairs(&self, names: &[&String]) -> Result<Vec<[u32; 2]>, Error> {
        let index = |name: &String| {
            names
                .iter()
                .position(|n| *n == name)
                .map(|i| u32::try_from(i).expect("bodies are few"))
                .ok_or_else(|| format!("contact part {name} is missing from bodies"))
        };
        let mut pairs = vec![];
        for [a, b] in &self.contacts {
            let mut pair = [index(a)?, index(b)?];
            pair.sort_unstable();
            if pairs.contains(&pair) {
                return Err(format!("contact {a} and {b} is listed twice").into());
            }
            pairs.push(pair);
        }
        Ok(pairs)
    }
}
