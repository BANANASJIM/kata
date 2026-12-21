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
pub struct PinGroup {
    pub points: Vec<u32>,
    /// Empty uses `body.target[p]` for each point; otherwise one target per point.
    pub targets: Vec<[f64; 3]>,
    pub stiffness_n_m: f64,
    /// Zero disables penalty hardening (soft elastic pin).
    pub tolerance_m: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum AttachmentKind {
    PointPoint = 0,
    PointEdge = 1,
    PointTriangle = 2,
}

impl AttachmentKind {
    const fn target_arity(self) -> usize {
        match self {
            Self::PointPoint => 1,
            Self::PointEdge => 2,
            Self::PointTriangle => 3,
        }
    }

    const fn bary_arity(self) -> usize {
        match self {
            Self::PointPoint => 0,
            Self::PointEdge => 2,
            Self::PointTriangle => 3,
        }
    }
}

#[derive(Clone, Debug)]
pub struct AttachmentGroup {
    pub body_a: u32,
    pub body_b: u32,
    pub kind: AttachmentKind,
    pub points_a: Vec<u32>,
    /// Flattened target point indices on `body_b`: `k * points_a.len()` for `k` in 1..=3.
    pub targets_b: Vec<u32>,
    /// Flattened barycentric weights on `body_b`: `0`, `2 * n`, or `3 * n` entries.
    pub bary_b: Vec<f64>,
    pub stiffness_n_m: f64,
    /// Zero disables penalty hardening (soft elastic attachment).
    pub tolerance_m: f64,
}

#[derive(Clone, Debug)]
pub struct CrossLink {
    pub body_a: u32,
    pub node_a: u32,
    pub body_b: u32,
    pub node_b: u32,
    pub rest_m: f64,
    pub stiffness_n_m: f64,
    pub tension_only: bool,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ContactParams {
    pub min_stiffness: f64,
    pub max_stiffness: f64,
    pub friction_stick_slide_threshold: f64,
    pub triangle_point_enabled: bool,
    pub edge_edge_enabled: bool,
}

impl Default for ContactParams {
    fn default() -> Self {
        Self {
            min_stiffness: 1e6,
            max_stiffness: 1e20,
            friction_stick_slide_threshold: 0.1,
            triangle_point_enabled: true,
            edge_edge_enabled: true,
        }
    }
}

/// The Stark commit the helper was built from.
pub const COMMIT: &str = env!("KATA_STARK_COMMIT");

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Every point held at its target position; takes part in contact and attachments only.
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
    /// Optional contact subset of triangles over `0..surface_points`; empty uses `triangles`.
    pub contact_triangles: Vec<[u32; 3]>,
    pub surface_points: u32,
    /// Distance this body keeps from others; a pair keeps the sum. Zero outside contact.
    pub thickness_m: f64,
    /// Mass density (`kg/m^3` for solids, `kg/m^2` for membranes, `0.0` for pinned).
    pub density: f64,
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
    pub pin_groups: Vec<PinGroup>,
    pub guide_n_m: f64,
    /// Proximal damping stiffness (N/m) pulling free points toward `start`.
    pub proximal_n_m: f64,
    pub loads: Vec<(u32, [f64; 3])>,
}

#[derive(Clone, Debug)]
pub struct Request {
    pub tolerance_n: f64,
    pub iterations: u32,
    pub gravity: [f64; 3],
    pub contact: ContactParams,
    pub bodies: Vec<Body>,
    pub attachments: Vec<AttachmentGroup>,
    pub links: Vec<CrossLink>,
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

impl Config {
    pub(crate) fn validate(&self) -> Result<(), Error> {
        if !positive(self.timeout_s) {
            return Err(Error::Failed(format!(
                "config.timeout_s must be finite and positive, got {}",
                self.timeout_s
            )));
        }
        if !nonnegative(self.drain_s) {
            return Err(Error::Failed(format!(
                "config.drain_s must be finite and nonnegative, got {}",
                self.drain_s
            )));
        }
        Ok(())
    }
}

impl Body {
    fn validate_geometry(&self) -> Result<(), Error> {
        if self.start.len() != self.rest.len() || self.target.len() != self.rest.len() {
            return Err(Error::Failed("body start and target lengths must match rest".into()));
        }
        if (self.surface_points as usize) > self.rest.len() {
            return Err(Error::Failed("surface_points exceeds body point count".into()));
        }
        if self.triangles.iter().flatten().any(|&v| v >= self.surface_points) {
            return Err(Error::Failed(
                "triangles references a vertex outside surface_points".into(),
            ));
        }
        if self.tets.iter().flatten().any(|&v| v as usize >= self.rest.len()) {
            return Err(Error::Failed("tets references a vertex outside body points".into()));
        }
        if self.shape.len() != self.tets.len() || self.volume.len() != self.tets.len() {
            return Err(Error::Failed("shape and volume lengths must match tets".into()));
        }
        if self
            .loads
            .iter()
            .any(|&(idx, force)| idx as usize >= self.rest.len() || !force.iter().all(|v| v.is_finite()))
        {
            return Err(Error::Failed(
                "loads references an out-of-range point or non-finite force".into(),
            ));
        }
        Ok(())
    }

    fn validate(&self) -> Result<(), Error> {
        self.validate_geometry()?;
        if !nonnegative(self.density) || (self.kind == Kind::Pinned && self.density != 0.) {
            return Err(Error::Failed(
                "density must be nonnegative and zero on pinned bodies".into(),
            ));
        }
        if !nonnegative(self.proximal_n_m) || (self.kind == Kind::Pinned && self.proximal_n_m != 0.) {
            return Err(Error::Failed(
                "proximal_n_m must be nonnegative and zero on pinned bodies".into(),
            ));
        }
        if self
            .contact_triangles
            .iter()
            .flatten()
            .any(|&v| v >= self.surface_points)
        {
            return Err(Error::Failed(
                "contact_triangles references a vertex outside surface_points".into(),
            ));
        }
        if self.kind == Kind::Pinned && (!self.segments.is_empty() || !self.hinges.is_empty() || self.bending_nm != 0.)
        {
            return Err(Error::Failed("segments, hinges and bending require a soft body".into()));
        }
        let has_surface_membrane = self.surface_moduli.iter().any(|&v| v != 0.);
        if has_surface_membrane && (self.kind != Kind::Solid || !self.surface_moduli.into_iter().all(positive)) {
            return Err(Error::Failed(
                "surface_moduli require a solid body with positive finite shear and area moduli".into(),
            ));
        }
        if !self.cell_moduli.is_empty()
            && (self.kind != Kind::Solid
                || self.cell_moduli.len() != self.tets.len()
                || !self.cell_moduli.iter().flatten().copied().all(positive))
        {
            return Err(Error::Failed(
                "cell_moduli require one positive finite [mu, kappa] pair per tet on a solid body".into(),
            ));
        }
        if !self.tri_rest.is_empty() && self.kind != Kind::Membrane && !has_surface_membrane {
            return Err(Error::Failed(
                "tri_rest requires a membrane or a solid with surface_moduli".into(),
            ));
        }
        if (!self.tri_rest.is_empty() && self.tri_rest.len() != self.triangles.len())
            || self
                .tri_rest
                .iter()
                .any(|t| !positive(t.area) || !t.dm_inv.iter().all(|n| n.is_finite()))
        {
            return Err(Error::Failed(
                "supply one finite inverse and positive rest area per triangle".into(),
            ));
        }
        if self.segments.iter().any(|s| {
            s.a as usize >= self.rest.len()
                || s.b as usize >= self.rest.len()
                || !positive(s.rest_m)
                || !nonnegative(s.stiffness_n_m)
                || s.a == s.b
        }) || self.hinges.iter().any(|h| !h.valid(self.surface_points))
        {
            return Err(Error::Failed("invalid segment or hinge geometry or stiffness".into()));
        }
        for group in &self.pin_groups {
            if !positive(group.stiffness_n_m)
                || !nonnegative(group.tolerance_m)
                || (!group.targets.is_empty() && group.targets.len() != group.points.len())
                || group.targets.iter().flatten().any(|v| !v.is_finite())
                || group.points.iter().any(|&p| p as usize >= self.rest.len())
            {
                return Err(Error::Failed(
                    "invalid pin group points, targets, stiffness or tolerance".into(),
                ));
            }
        }
        Ok(())
    }
}

impl Request {
    fn validate(&self) -> Result<(), Error> {
        if !self.gravity.iter().all(|v| v.is_finite()) {
            return Err(Error::Failed("gravity must be finite".into()));
        }
        if !positive(self.contact.min_stiffness)
            || !positive(self.contact.max_stiffness)
            || self.contact.max_stiffness < self.contact.min_stiffness
            || !positive(self.contact.friction_stick_slide_threshold)
        {
            return Err(Error::Failed("invalid contact stiffness or friction threshold".into()));
        }
        for &[a, b] in &self.pairs {
            for idx in [a, b] {
                let Some(body) = self.bodies.get(idx as usize) else {
                    return Err(Error::Failed("contact pair references an unknown body".into()));
                };
                if body.contact_triangles.is_empty() && body.triangles.is_empty() {
                    return Err(Error::Failed("contact pair references a body with no triangles".into()));
                }
            }
        }
        if (!self.pair_friction.is_empty() && self.pair_friction.len() != self.pairs.len())
            || self.pair_friction.iter().any(|&mu| !nonnegative(mu))
        {
            return Err(Error::Failed(
                "give one nonnegative friction coefficient per contact pair".into(),
            ));
        }
        for body in &self.bodies {
            body.validate()?;
        }
        for att in &self.attachments {
            self.validate_attachment(att)?;
        }
        for link in &self.links {
            if link.body_a as usize >= self.bodies.len()
                || link.body_b as usize >= self.bodies.len()
                || link.node_a as usize >= self.bodies[link.body_a as usize].rest.len()
                || link.node_b as usize >= self.bodies[link.body_b as usize].rest.len()
                || (link.body_a == link.body_b && link.node_a == link.node_b)
                || !nonnegative(link.rest_m)
                || !positive(link.stiffness_n_m)
            {
                return Err(Error::Failed(
                    "invalid cross link endpoints, rest length or stiffness".into(),
                ));
            }
        }
        Ok(())
    }

    fn validate_attachment(&self, att: &AttachmentGroup) -> Result<(), Error> {
        let arity = att.kind.target_arity();
        let bary_arity = att.kind.bary_arity();
        if att.body_a as usize >= self.bodies.len()
            || att.body_b as usize >= self.bodies.len()
            || !positive(att.stiffness_n_m)
            || !nonnegative(att.tolerance_m)
            || att.targets_b.len() != arity * att.points_a.len()
            || att.bary_b.len() != bary_arity * att.points_a.len()
        {
            return Err(Error::Failed(
                "invalid attachment group dimensions, stiffness or tolerance".into(),
            ));
        }
        let len_a = self.bodies[att.body_a as usize].rest.len();
        let len_b = self.bodies[att.body_b as usize].rest.len();
        if att.points_a.iter().any(|&p| p as usize >= len_a) || att.targets_b.iter().any(|&q| q as usize >= len_b) {
            return Err(Error::Failed("attachment references a point outside its body".into()));
        }
        if att.kind == AttachmentKind::PointPoint
            && att.body_a == att.body_b
            && att.points_a.iter().zip(&att.targets_b).any(|(&a, &b)| a == b)
        {
            return Err(Error::Failed(
                "point-point attachment cannot connect a node to itself".into(),
            ));
        }
        if bary_arity > 0 {
            for chunk in att.bary_b.chunks_exact(bary_arity) {
                let sum: f64 = chunk.iter().sum();
                if chunk.iter().any(|&w| !w.is_finite() || w < -1e-6) || (sum - 1.0).abs() > 1e-4 {
                    return Err(Error::Failed(
                        "attachment barycentric weights must be finite, nonnegative and sum to 1".into(),
                    ));
                }
            }
        }
        Ok(())
    }
}

pub fn solve(request: &Request, config: &Config) -> Result<Reply, Error> {
    request.validate()?;
    config.validate()?;
    let run = process::Run::prepare()?;
    let bytes = wire::encode(request, config, &run.codegen, &run.output);
    let reply = run.execute(&bytes, config)?;
    wire::decode(&reply, request)
}
