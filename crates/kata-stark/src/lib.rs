//! Quasi-static equilibrium of separate soft and pinned bodies, solved by Stark in a child process.
//!
//! Stark ends its process on many errors, so it runs as the `kata-stark` program and a failure there
//! becomes an [`Error`] here instead of taking the caller down.
mod codegen;
mod process;
mod wire;

use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct TriRest {
    /// Row-major inverse of the two flat material edges as columns.
    pub dm_inv: [f64; 4],
    pub area: f64,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Segment {
    pub a: u32,
    pub b: u32,
    pub rest_m: f64,
    pub stiffness_n_m: f64,
    pub tension_only: bool,
}
#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Hinge {
    /// Oriented edge followed by the opposite vertex on each side.
    pub verts: [u32; 4],
    pub rest_angle: f64,
    pub edge_over_height: f64,
    pub stiffness: f64,
}
#[derive(Clone, Debug)]
pub struct SeamGroup {
    pub body_a: u32,
    pub body_b: u32,
    pub pairs: Vec<[u32; 2]>,
    pub stiffness: f64,
    pub tolerance: f64,
}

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
    pub tri_rest: Vec<TriRest>,
    pub segments: Vec<Segment>,
    pub hinges: Vec<Hinge>,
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
    /// Optional 2D surface membrane shear and area moduli (N/m) on a `Solid` body; `[0, 0]` disables it.
    pub surface_moduli: [f64; 2],
    pub bending_nm: f64,
    pub tets: Vec<[u32; 4]>,
    /// Per tet, row-major: the inverse of the rest edge matrix times the inverse active stretch.
    pub shape: Vec<[f64; 9]>,
    pub volume: Vec<f64>,
    /// Optional per-tet shear and bulk moduli (Pa) on a `Solid` body; empty uses `moduli` uniformly.
    pub cell_moduli: Vec<[f64; 2]>,
    pub fixed: Vec<u32>,
    pub guide_n_m: f64,
    pub loads: Vec<(u32, [f64; 3])>,
}

#[derive(Clone, Debug)]
pub struct Request {
    pub tolerance_n: f64,
    pub iterations: u32,
    pub bodies: Vec<Body>,
    pub seams: Vec<SeamGroup>,
    pub pair_friction: Vec<f64>,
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

fn positive(value: f64) -> bool {
    value.is_finite() && value > 0.
}

fn nonnegative(value: f64) -> bool {
    value.is_finite() && value >= 0.
}

impl Hinge {
    fn valid(&self, points: u32) -> bool {
        let mut ids = self.verts;
        ids.sort_unstable();
        ids[3] < points
            && ids.windows(2).all(|pair| pair[0] != pair[1])
            && self.rest_angle.is_finite()
            && self.rest_angle.abs() < std::f64::consts::PI
            && positive(self.edge_over_height)
            && nonnegative(self.stiffness)
    }
}

impl Request {
    fn validate(&self) -> Result<(), Error> {
        if self.pairs.iter().flatten().any(|&i| i as usize >= self.bodies.len()) {
            return Err(Error::Failed("contact pair references an unknown body".into()));
        }
        if (!self.pair_friction.is_empty() && self.pair_friction.len() != self.pairs.len())
            || self.pair_friction.iter().any(|&mu| !nonnegative(mu))
        {
            return Err(Error::Failed(
                "give one nonnegative friction coefficient per contact pair".into(),
            ));
        }
        for b in &self.bodies {
            if b.kind == Kind::Pinned && (!b.segments.is_empty() || !b.hinges.is_empty() || b.bending_nm != 0.) {
                return Err(Error::Failed("segments, hinges and bending require a soft body".into()));
            }
            let has_surface_membrane = b.surface_moduli.iter().any(|&v| v != 0.);
            if has_surface_membrane && (b.kind != Kind::Solid || !b.surface_moduli.into_iter().all(positive)) {
                return Err(Error::Failed(
                    "surface_moduli require a solid body with positive finite shear and area moduli".into(),
                ));
            }
            if !b.cell_moduli.is_empty()
                && (b.kind != Kind::Solid
                    || b.cell_moduli.len() != b.tets.len()
                    || !b.cell_moduli.iter().flatten().copied().all(positive))
            {
                return Err(Error::Failed(
                    "cell_moduli require one positive finite [mu, kappa] pair per tet on a solid body".into(),
                ));
            }
            if !b.tri_rest.is_empty() && b.kind != Kind::Membrane && !has_surface_membrane {
                return Err(Error::Failed(
                    "tri_rest requires a membrane or a solid with surface_moduli".into(),
                ));
            }
            if (!b.tri_rest.is_empty() && b.tri_rest.len() != b.triangles.len())
                || b.tri_rest
                    .iter()
                    .any(|t| !positive(t.area) || !t.dm_inv.iter().all(|n| n.is_finite()))
            {
                return Err(Error::Failed(
                    "supply one finite inverse and positive rest area per triangle".into(),
                ));
            }
            if b.segments.iter().any(|s| {
                s.a as usize >= b.rest.len()
                    || s.b as usize >= b.rest.len()
                    || !positive(s.rest_m)
                    || !nonnegative(s.stiffness_n_m)
                    || s.a == s.b
            }) || b.hinges.iter().any(|h| !h.valid(b.surface_points))
            {
                return Err(Error::Failed("invalid segment or hinge geometry or stiffness".into()));
            }
        }
        for s in &self.seams {
            if s.body_a as usize >= self.bodies.len()
                || s.body_b as usize >= self.bodies.len()
                || !positive(s.stiffness)
                || !positive(s.tolerance)
                || s.pairs.iter().any(|&[i, j]| {
                    (s.body_a == s.body_b && i == j)
                        || i >= self.bodies[s.body_a as usize].surface_points
                        || j >= self.bodies[s.body_b as usize].surface_points
                })
            {
                return Err(Error::Failed("invalid seam pair, stiffness or tolerance".into()));
            }
        }
        Ok(())
    }
}

pub fn solve(request: &Request, config: &Config) -> Result<Reply, Error> {
    request.validate()?;
    let run = process::Run::prepare()?;
    let bytes = wire::encode(request, config, &run.codegen, &run.output);
    let reply = run.execute(&bytes, config)?;
    wire::decode(&reply, request)
}
