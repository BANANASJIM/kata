//! Quasi-static equilibrium of separate soft and pinned bodies, solved by Stark in a child process.
//!
//! Stark ends its process on many errors, so it runs as the `kata-stark` program and a failure there
//! becomes an [`Error`] here instead of taking the caller down.
mod process;
mod wire;

use serde::Deserialize;

/// The Stark commit the helper was built from.
pub const COMMIT: &str = env!("KATA_STARK_COMMIT");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Every point held at its start position; takes part in contact only.
    Pinned,
    /// Tetrahedra with shear and bulk moduli in pascals.
    Solid,
    /// Triangles with in-plane shear and area moduli in newtons per metre.
    Membrane,
}

#[derive(Clone, Debug)]
pub struct Body {
    pub kind: Kind,
    pub rest: Vec<[f64; 3]>,
    pub start: Vec<[f64; 3]>,
    /// Where fixed points are pulled and guide springs pull, per point.
    pub target: Vec<[f64; 3]>,
    /// Surface triangles over the first `surface_points` points.
    pub triangles: Vec<[u32; 3]>,
    pub surface_points: u32,
    /// Distance this body keeps from others; a pair keeps the sum. Zero outside contact.
    pub thickness_m: f64,
    pub moduli: [f64; 2],
    pub bending_nm: f64,
    pub tets: Vec<[u32; 4]>,
    /// Per tet, row-major: the inverse of the rest edge matrix times the inverse active stretch.
    pub shape: Vec<[f64; 9]>,
    pub volume: Vec<f64>,
    pub fixed: Vec<u32>,
    pub guide_n_m: f64,
    pub loads: Vec<(u32, [f64; 3])>,
}

#[derive(Clone, Debug)]
pub struct Request {
    pub tolerance_n: f64,
    pub iterations: u32,
    pub bodies: Vec<Body>,
    /// Body indices that collide; a body paired with itself has self contact.
    pub pairs: Vec<[u32; 2]>,
}

/// How the helper runs, from Kata's bundled settings.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub threads: u32,
    pub attempts: u32,
    /// Line-search halvings allowed when a trial flips a cell or could make a declared pair meet.
    pub halvings: u32,
    pub timeout_s: f64,
    /// How long to wait for the output pipes once the helper has ended.
    pub drain_s: f64,
    pub pin_stiffness_n_m: f64,
    pub pin_tolerance_m: f64,
    /// Largest point movement in one trial step when contact is declared; longer trials are cut back.
    pub step_reach_m: f64,
}

#[derive(Clone, Debug)]
pub struct Reply {
    /// The residual at `positions` is within the requested tolerance.
    pub converged: bool,
    pub newton_steps: u32,
    /// Restarts after Stark stiffened a pin or the contact.
    pub retries: u32,
    /// Largest point force at `positions`.
    pub residual_n: f64,
    pub seconds: f64,
    /// Per body, in request order: the last state whose residual was taken.
    pub positions: Vec<Vec<[f64; 3]>>,
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Unavailable(String),
    #[error("{0}")]
    Failed(String),
}

pub fn solve(request: &Request, config: &Config) -> Result<Reply, Error> {
    let run = process::Run::prepare()?;
    let bytes = wire::encode(request, config, &run.codegen, &run.output);
    let reply = run.execute(&bytes, config)?;
    wire::decode(&reply, request)
}
