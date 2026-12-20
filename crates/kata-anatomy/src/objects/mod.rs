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
pub(crate) use material::REST;
pub use rest::{Measures, Turned, hold_rest, measure, reshape_rest, rest_rows};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{collections::BTreeMap, sync::OnceLock};

/// Bumped whenever Kata changes how it builds a Stark request from the same settings.
const ADAPTER: u32 = 5;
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
    #[serde(default)]
    audit_contacts: Vec<[String; 2]>,
    #[serde(default)]
    pair_friction: Vec<f64>,
    #[serde(default)]
    seams: Vec<Seam>,
    iterations: u32,
    tolerance_n: f64,
    /// Where to start: bodies from a previous solve. Omitted bodies start from their stored
    /// positions, which are always the targets of fixed points.
    #[serde(default)]
    start: Option<BTreeMap<String, Start>>,
    /// Stark's thread count. One thread gives the same result on every run; more are faster but differ by
    /// round-off between runs.
    threads: Option<u32>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Seam {
    bodies: [String; 2],
    pairs: Vec<[u64; 2]>,
    stiffness: f64,
    tolerance: f64,
}

impl Seam {
    fn group(&self, names: &[&String], objects: &[Object]) -> Result<kata_stark::SeamGroup, String> {
        let mut indices = [0; 2];
        let mut pairs = vec![[0; 2]; self.pairs.len()];
        for (side, name) in self.bodies.iter().enumerate() {
            let i = names
                .iter()
                .position(|n| *n == name)
                .ok_or_else(|| format!("unknown seam body {name}"))?;
            indices[side] = u32::try_from(i).expect("body index");
            let o = &objects[i];
            let ids: BTreeMap<_, _> = o.mesh.point_keys().iter().copied().zip(&o.solver_points).collect();
            for (source, target) in self.pairs.iter().zip(&mut pairs) {
                let id = source[side];
                let point = ids
                    .get(&id)
                    .and_then(|p| **p)
                    .ok_or_else(|| format!("unknown seam point {id}"))?;
                target[side] = u32::try_from(point).expect("point index");
            }
        }
        Ok(kata_stark::SeamGroup {
            body_a: indices[0],
            body_b: indices[1],
            pairs,
            stiffness: self.stiffness,
            tolerance: self.tolerance,
        })
    }
}

/// One body of a previous result; its other fields are ignored.
#[derive(Deserialize)]
pub(crate) struct Start {
    positions_m: Vec<[f64; 3]>,
    #[serde(default)]
    interior_m: Vec<[f64; 3]>,
    rest_digest: Option<String>,
}

impl Start {
    fn positions(&self, surface: usize, total: usize) -> Result<Vec<DVec3>, String> {
        if self.positions_m.len() != surface || surface + self.interior_m.len() != total {
            return Err(format!(
                "start has {} surface and {} interior points; this part has {surface} and {}",
                self.positions_m.len(),
                self.interior_m.len(),
                total - surface
            ));
        }
        Ok(self
            .positions_m
            .iter()
            .chain(&self.interior_m)
            .map(|p| DVec3::from(*p))
            .collect())
    }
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
    /// Solids only: optional 2D surface membrane shear and area moduli (N/m).
    #[serde(default, deserialize_with = "surface_moduli")]
    surface_moduli_n_m: Option<SurfaceModuli>,
    /// Stark's discrete-shell bending stiffness (N m) about the rest shape's fold angles.
    #[serde(default)]
    bending_nm: f64,
    volume: Option<Volume>,
    #[serde(default)]
    tri_rest: Vec<kata_stark::TriRest>,
    #[serde(default)]
    segments: Vec<kata_stark::Segment>,
    #[serde(default)]
    hinges: Vec<kata_stark::Hinge>,
}

#[derive(Clone, Copy, Deserialize)]
#[serde(deny_unknown_fields)]
struct SurfaceModuli {
    tension_n_m: f64,
    area_n_m: f64,
}

impl SurfaceModuli {
    const fn pair(self) -> [f64; 2] {
        [self.tension_n_m, self.area_n_m]
    }
}

// Serde also accepts positional arrays for structs. Require the modulus names at this boundary.
fn surface_moduli<'de, D: serde::Deserializer<'de>>(de: D) -> Result<Option<SurfaceModuli>, D::Error> {
    Option::<serde_json::Map<String, Value>>::deserialize(de)?
        .map(|fields| SurfaceModuli::deserialize(Value::Object(fields)).map_err(serde::de::Error::custom))
        .transpose()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Volume {
    cells: Vec<[usize; 4]>,
    fiber: volume::Fiber,
    stretch: f64,
    #[serde(default)]
    interior: Vec<[[f64; 3]; 2]>,
    /// Optional per-cell shear and bulk moduli (Pa); empty uses the body's uniform moduli.
    #[serde(default)]
    cell_moduli_pa: Vec<[f64; 2]>,
}

/// Bodies as Kata audits them, as Stark solves them, and notes for the receipt.
type Prepared = (Vec<Object>, Vec<kata_stark::Body>, Vec<String>);

/// A body as Kata sees it: the part's surface points first, then any interior nodes.
struct Object {
    mesh: Mesh,
    surface: usize,
    start: Vec<DVec3>,
    /// Where fixed points are pulled: the stored, posed positions.
    target: Vec<DVec3>,
    fixed: Vec<bool>,
    cells: Vec<volume::Cell>,
    /// For each point, its point in the body Stark solves (pinned parts are welded), and where that solver point
    /// started.
    solver_points: Vec<Option<usize>>,
    /// For a fully fixed part, the welded points' targets.
    pinned_target: Option<Vec<DVec3>>,
    /// The faces that take part in contact, the start checks and the receipt, in the part's point indices, and
    /// each one's index among the part's triangles.
    faces: Vec<[u32; 3]>,
    face_ids: Vec<u32>,
    rest_digest: Option<String>,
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
        self.validate()?;
        let names: Vec<&String> = self.bodies.keys().collect();
        let pairs = Self::parse_pairs(&self.contacts, &names, "contact")?;
        let audit_pairs = Self::parse_pairs(&self.audit_contacts, &names, "audit_contact")?;
        let (objects, bodies, mut warnings) = self.prepare(meshes, &names, &pairs, &audit_pairs)?;
        start::check(
            &names,
            &objects,
            &pairs,
            (config().near_m, config().min_gap_m),
            self.start.is_some(),
        )?;
        if objects.iter().all(Object::pinned) {
            return Err(Error::Input("select at least one free point on a soft body".into()));
        }
        let request = kata_stark::Request {
            tolerance_n: self.tolerance_n,
            iterations: self.iterations,
            bodies,
            pairs,
            pair_friction: self.pair_friction.clone(),
            seams: self
                .seams
                .iter()
                .map(|s| s.group(&names, &objects))
                .collect::<Result<_, _>>()?,
        };
        let threads = self.threads.unwrap_or_else(|| config().stark.threads);
        let reply = kata_stark::solve(
            &request,
            &kata_stark::Config {
                threads,
                ..config().stark.clone()
            },
        )?;
        let x: Vec<Vec<DVec3>> = reply
            .positions
            .iter()
            .zip(&objects)
            .map(|(solved, object)| {
                // Pins are stiff springs, so fixed points end slightly off. A fully fixed part is reported at its
                // targets plus how far Stark left each welded point from its own, so welded copies keep their own
                // positions and points no contact face uses sit at their targets.
                (0..object.start.len())
                    .map(|i| match (&object.pinned_target, object.solver_points[i]) {
                        (Some(welded), Some(s)) => object.target[i] + DVec3::from(solved[s]) - welded[s],
                        (Some(_), None) => object.target[i],
                        (None, s) => s.map_or(object.start[i], |s| DVec3::from(solved[s])),
                    })
                    .collect()
            })
            .collect();
        let geometry = audit::geometry(&names, &objects, &request, &audit_pairs, &x)?;
        let reached = audit::reached(&objects, &x);
        for (name, miss) in names.iter().zip(&reached) {
            if let Some((d, id)) = miss
                && *d > config().stark.pin_tolerance_m
            {
                warnings.push(format!(
                    "{name}: fixed points end up to {d} m from their targets (point ID {id})"
                ));
            }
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
                "start": if self.start.is_some() { "given" } else { "stored" },
                "reached": names
                    .iter()
                    .zip(&reached)
                    .filter_map(|(name, miss)| miss.map(|(d, id)| (*name, json!({"max_m": d, "point_id": id}))))
                    .collect::<BTreeMap<_, _>>(),
            },
            "geometry": geometry,
            "solver": {"name": "stark", "commit": kata_stark::COMMIT, "adapter": ADAPTER, "threads": threads},
            "warnings": warnings,
        }))
    }

    fn validate(&self) -> Result<(), Error> {
        if self.bodies.is_empty() {
            return Err(Error::Input("bodies cannot be empty".into()));
        }
        if self.iterations == 0 {
            return Err(Error::Input("iterations must be positive".into()));
        }
        if self.tolerance_n.is_nan() || self.tolerance_n <= 0. {
            return Err(format!("tolerance_n must be positive, got {}", self.tolerance_n).into());
        }
        if self.threads == Some(0) {
            return Err(Error::Input("threads must be at least 1".into()));
        }
        Ok(())
    }

    /// Each body as Kata audits it and as Stark solves it, with notes for the receipt.
    fn prepare(
        &self,
        meshes: &BTreeMap<String, &Mesh>,
        names: &[&String],
        pairs: &[[u32; 2]],
        audit_pairs: &[[u32; 2]],
    ) -> Result<Prepared, Error> {
        if let Some(given) = &self.start
            && let Some(name) = given.keys().find(|n| !names.contains(n))
        {
            return Err(format!("start has part {name}, which is not in bodies").into());
        }
        let mut objects = vec![];
        let mut bodies = vec![];
        let mut warnings = vec![];
        for (index, (name, body)) in self.bodies.iter().enumerate() {
            let mesh = meshes.get(name).ok_or_else(|| format!("missing body {name}"))?;
            let includes = |list: &[[u32; 2]]| list.iter().flatten().any(|&i| i as usize == index);
            let touches = includes(pairs);
            let needs_faces = touches || includes(audit_pairs);
            let given = self.start.as_ref().and_then(|all| all.get(name));
            let (object, solver, note) =
                prepare::body(mesh, body, touches, needs_faces, given).map_err(|e| format!("{name}: {e}"))?;
            warnings.extend(note.map(|n| format!("{name}: {n}")));
            if let Some(old) = given.and_then(|g| g.rest_digest.as_ref())
                && object.rest_digest.as_ref() != Some(old)
            {
                warnings.push(format!(
                    "{name}: the rest shape changed since the start was solved; this reshapes the part, it is not a pose"
                ));
            }
            objects.push(object);
            bodies.push(solver);
        }
        Ok((objects, bodies, warnings))
    }

    fn parse_pairs(list: &[[String; 2]], names: &[&String], label: &str) -> Result<Vec<[u32; 2]>, Error> {
        let index = |name: &String| {
            names
                .iter()
                .position(|n| *n == name)
                .map(|i| u32::try_from(i).expect("bodies are few"))
                .ok_or_else(|| format!("{label} part {name} is missing from bodies"))
        };
        let mut pairs = vec![];
        for [a, b] in list {
            let mut pair = [index(a)?, index(b)?];
            pair.sort_unstable();
            if pairs.contains(&pair) {
                return Err(format!("{label} {a} and {b} is listed twice").into());
            }
            pairs.push(pair);
        }
        Ok(pairs)
    }
}
