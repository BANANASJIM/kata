//! Solver-neutral quasi-static equilibrium IR and backend [`Solver`] contract.
//!
//! Simulation and domain crates (`kata-simulate`, `kata-garment`) build and audit problems using only these types;
//! concrete solver backends implement [`Solver`] to translate [`Problem`] into their own
//! representation.
mod capabilities;

pub use capabilities::Capabilities;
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

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct PinGroup {
    pub points: Vec<u32>,
    /// Empty uses `body.target[p]` for each point; otherwise one target per point.
    pub targets: Vec<[f64; 3]>,
    pub stiffness_n_m: f64,
    /// Zero disables penalty hardening (soft elastic pin).
    pub tolerance_m: f64,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub enum AttachmentKind {
    PointPoint,
    PointEdge,
    PointTriangle,
    /// Oriented surface triangles seed a local walk. Only the signed normal distance is constrained.
    Slide {
        gaps_m: Vec<f64>,
        /// Half-width of the differentiable transition between adjacent facet planes.
        transition_m: f64,
    },
}

impl AttachmentKind {
    #[must_use]
    pub const fn target_arity(&self) -> usize {
        match self {
            Self::PointPoint => 1,
            Self::PointEdge => 2,
            Self::PointTriangle | Self::Slide { .. } => 3,
        }
    }

    #[must_use]
    pub const fn bary_arity(&self) -> usize {
        match self {
            Self::PointPoint => 0,
            Self::PointEdge => 2,
            Self::PointTriangle | Self::Slide { .. } => 3,
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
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

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct CrossLink {
    pub body_a: u32,
    pub node_a: u32,
    pub body_b: u32,
    pub node_b: u32,
    pub rest_m: f64,
    pub stiffness_n_m: f64,
    pub tension_only: bool,
}

#[derive(Clone, Debug, PartialEq, Deserialize, Serialize)]
pub struct ContactParams {
    /// Body pair and local contact triangle pair excluded from both the barrier and continuous detection.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub exclusions: Vec<[u32; 4]>,
    pub min_stiffness: f64,
    pub max_stiffness: f64,
    pub friction_stick_slide_threshold: f64,
    pub triangle_point_enabled: bool,
    pub edge_edge_enabled: bool,
}

impl Default for ContactParams {
    fn default() -> Self {
        Self {
            exclusions: vec![],
            min_stiffness: 1e6,
            max_stiffness: 1e20,
            friction_stick_slide_threshold: 0.1,
            triangle_point_enabled: true,
            edge_edge_enabled: true,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
pub enum Kind {
    /// Every point held at its target position; participates in contact and attachments only.
    Pinned,
    /// Deformable body carrying any non-empty combination of 3D tets, 2D membrane/bending, and 1D segments.
    Soft,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Body {
    pub kind: Kind,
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
    /// 3D volume mass density (`kg/m^3`); requires `tets`.
    pub volume_density: f64,
    /// 2D surface mass density (`kg/m^2`); requires `triangles`.
    pub surface_density: f64,
    /// Uniform 3D tet shear and bulk moduli (`Pa`); `[0, 0]` when no tets or when `cell_moduli` is set.
    pub solid_moduli: [f64; 2],
    /// Optional per-tet shear and bulk moduli (`Pa`); empty uses `solid_moduli` uniformly.
    pub cell_moduli: Vec<[f64; 2]>,
    /// 2D surface membrane shear and area moduli (`N/m`); `[0, 0]` disables membrane energy.
    pub membrane_moduli: [f64; 2],
    /// Optional explicit 2D rest metric per triangle; requires positive `membrane_moduli`.
    pub tri_rest: Vec<TriRest>,
    /// Implicit discrete-shell bending stiffness (`N m`) about rest fold angles when `hinges` is empty.
    pub bending_nm: f64,
    /// Dimensionless multipliers per surface point for implicit bending. Empty means uniform.
    pub bending_scale: Vec<f64>,
    pub tets: Vec<[u32; 4]>,
    /// Per tet, row-major: the inverse of the rest edge matrix times the inverse active stretch.
    pub shape: Vec<[f64; 9]>,
    pub volume: Vec<f64>,
    pub segments: Vec<Segment>,
    pub hinges: Vec<Hinge>,
    pub pin_groups: Vec<PinGroup>,
    pub guide_n_m: f64,
    /// Proximal damping stiffness (`N/m`) pulling free points toward `start`.
    pub proximal_n_m: f64,
    pub loads: Vec<(u32, [f64; 3])>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
pub struct Problem {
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

/// Solver-neutral execution, step, contact, and pin budgets.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Config {
    pub threads: u32,
    pub attempts: u32,
    /// Line-search halvings allowed when a trial flips a cell or could make a declared pair meet.
    pub halvings: u32,
    pub timeout_s: f64,
    /// How long to wait for output pipes once a child solver process has ended.
    pub drain_s: f64,
    pub pin_stiffness_n_m: f64,
    pub pin_tolerance_m: f64,
    /// Largest point movement in one trial step when contact is declared; longer trials are cut back.
    pub step_reach_m: f64,
    /// Number of incremental continuation steps ramping kinematic/pin targets from `start` to `target`.
    pub continuation_steps: u32,
    /// Extra motion subdivisions allowed after failed equilibrium solves. Zero fixes the schedule.
    #[serde(default)]
    pub max_bisections: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BackendMeta {
    pub name: &'static str,
    pub version: &'static str,
}

#[derive(Clone, Debug)]
pub struct Reply {
    /// Backend that produced this reply.
    pub backend: BackendMeta,
    /// The residual at `positions` is within the requested tolerance.
    pub converged: bool,
    pub newton_steps: u32,
    /// Restarts after the solver stiffened a pin or contact penalty.
    pub retries: u32,
    /// Number of rejected motion steps split into smaller increments.
    pub bisections: u32,
    /// Fraction of the prescribed motion at which the returned residual was evaluated.
    pub target_fraction: f64,
    /// Largest point force at `positions`.
    pub residual_n: f64,
    pub seconds: f64,
    /// Per body, in problem order: the last state whose residual was taken.
    pub positions: Vec<Vec<[f64; 3]>>,
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Invalid(String),
    #[error("{0}")]
    Unavailable(String),
    #[error("{0}")]
    Failed(String),
}

/// Quasi-static equilibrium solver backend consuming the solver-neutral [`Problem`] IR.
pub trait Solver: Send + Sync {
    fn name(&self) -> &'static str;
    fn meta(&self) -> BackendMeta;
    /// Or why it cannot run here, and what to do about it.
    fn available(&self) -> Result<(), String>;
    fn capabilities(&self) -> Capabilities;
    fn solve(&self, problem: &Problem, config: &Config) -> Result<Reply, Error>;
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
    pub fn validate(&self) -> Result<(), Error> {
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
        if !nonnegative(self.step_reach_m) {
            return Err(Error::Failed(format!(
                "config.step_reach_m must be finite and nonnegative, got {}",
                self.step_reach_m
            )));
        }
        if self.continuation_steps == 0 {
            return Err(Error::Invalid("config.continuation_steps must be at least 1".into()));
        }
        Ok(())
    }
}

impl Body {
    fn validate_geometry(&self) -> Result<(), Error> {
        if self.start.len() != self.rest.len() || self.target.len() != self.rest.len() {
            return Err(Error::Failed("body start and target lengths must match rest".into()));
        }
        if self
            .rest
            .iter()
            .chain(&self.start)
            .chain(&self.target)
            .flatten()
            .any(|v| !v.is_finite())
        {
            return Err(Error::Failed("body rest, start and target must be finite".into()));
        }
        if (self.surface_points as usize) > self.rest.len() {
            return Err(Error::Failed("surface_points exceeds body point count".into()));
        }
        if self.triangles.iter().flatten().any(|&v| v >= self.surface_points) {
            return Err(Error::Failed(
                "triangles references a vertex outside surface_points".into(),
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

    fn validate_layers(&self) -> Result<(), Error> {
        let has_tets = !self.tets.is_empty();
        let has_solid_moduli = self.solid_moduli.iter().any(|&v| v != 0.);
        let has_membrane = self.membrane_moduli.iter().any(|&v| v != 0.);
        if self.kind == Kind::Pinned {
            if self.volume_density != 0. || self.surface_density != 0. {
                return Err(Error::Failed(
                    "density must be nonnegative and zero on pinned bodies".into(),
                ));
            }
            if self.proximal_n_m != 0. {
                return Err(Error::Failed(
                    "proximal_n_m must be nonnegative and zero on pinned bodies".into(),
                ));
            }
            if has_tets
                || has_solid_moduli
                || !self.cell_moduli.is_empty()
                || has_membrane
                || !self.tri_rest.is_empty()
                || !self.segments.is_empty()
                || !self.hinges.is_empty()
                || self.bending_nm != 0.
            {
                return Err(Error::Failed(
                    "tets, membrane, segments, hinges and bending require a soft body".into(),
                ));
            }
            return Ok(());
        }

        if !has_tets && !has_membrane && self.segments.is_empty() && self.hinges.is_empty() && self.bending_nm == 0. {
            return Err(Error::Failed(
                "soft body must carry at least one constitutive layer (tets, membrane, bending, hinges, or segments)"
                    .into(),
            ));
        }
        if has_tets {
            if self.cell_moduli.is_empty() {
                if !self.solid_moduli.into_iter().all(positive) {
                    return Err(Error::Failed(
                        "solid_moduli must be positive and finite when tets are present without cell_moduli".into(),
                    ));
                }
            } else if self.cell_moduli.len() != self.tets.len()
                || !self.cell_moduli.iter().flatten().copied().all(positive)
            {
                return Err(Error::Failed(
                    "cell_moduli require one positive finite [mu, kappa] pair per tet".into(),
                ));
            }
            if self.volume.iter().any(|&v| !positive(v)) || self.shape.iter().flatten().any(|v| !v.is_finite()) {
                return Err(Error::Failed(
                    "tets require positive finite volumes and finite shape matrices".into(),
                ));
            }
        } else if has_solid_moduli || !self.cell_moduli.is_empty() || self.volume_density > 0. {
            return Err(Error::Failed(
                "solid_moduli, cell_moduli and volume_density require tets".into(),
            ));
        }
        if has_membrane && (self.triangles.is_empty() || !self.membrane_moduli.into_iter().all(positive)) {
            return Err(Error::Failed(
                "membrane_moduli require triangles with positive finite shear and area moduli".into(),
            ));
        }
        if self.surface_density > 0. && self.triangles.is_empty() {
            return Err(Error::Failed("surface_density requires triangles".into()));
        }
        if self.bending_nm > 0. && self.hinges.is_empty() && self.triangles.is_empty() {
            return Err(Error::Failed(
                "bending_nm without explicit hinges requires triangles".into(),
            ));
        }
        if !self.tri_rest.is_empty() && !has_membrane {
            return Err(Error::Failed("tri_rest requires positive membrane_moduli".into()));
        }
        self.validate_panels()
    }

    fn validate_panels(&self) -> Result<(), Error> {
        if !self.tri_rest.is_empty() && self.tri_rest.len() != self.triangles.len() {
            return Err(Error::Failed("supply one tri_rest entry per triangle".into()));
        }
        for (panel, t) in self.tri_rest.iter().enumerate() {
            if !positive(t.area) {
                return Err(Error::Invalid(format!(
                    "panel {panel} requires a positive finite rest area"
                )));
            }
            let [a, b, c, d] = t.dm_inv;
            // Round both products alike so identical rows cancel even for inexact products.
            let (ad, bc) = (a * d, b * c);
            let det = ad - bc;
            if det == 0. || !det.is_finite() {
                return Err(Error::Invalid(format!(
                    "panel {panel} requires an invertible dm_inv (finite inverse material edge matrix)"
                )));
            }
        }
        Ok(())
    }

    pub fn validate(&self) -> Result<(), Error> {
        self.validate_geometry()?;
        if !nonnegative(self.volume_density) || !nonnegative(self.surface_density) {
            return Err(Error::Failed("density must be finite and nonnegative".into()));
        }
        if !nonnegative(self.proximal_n_m) || !nonnegative(self.bending_nm) {
            return Err(Error::Failed(
                "proximal_n_m and bending_nm must be finite and nonnegative".into(),
            ));
        }
        if !self.bending_scale.is_empty()
            && (self.bending_scale.len() != self.surface_points as usize
                || !self.bending_scale.iter().copied().all(nonnegative))
        {
            return Err(Error::Failed(
                "bending_scale requires one finite nonnegative value per surface point".into(),
            ));
        }
        if !nonnegative(self.thickness_m) || !nonnegative(self.guide_n_m) {
            return Err(Error::Failed(
                "thickness_m and guide_n_m must be finite and nonnegative".into(),
            ));
        }
        self.validate_layers()?;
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

impl Body {
    #[must_use]
    pub fn contact_faces(&self) -> &[[u32; 3]] {
        if self.contact_triangles.is_empty() {
            &self.triangles
        } else {
            &self.contact_triangles
        }
    }
}

impl Problem {
    pub fn validate(&self) -> Result<(), Error> {
        if !positive(self.tolerance_n) {
            return Err(Error::Failed(format!(
                "tolerance_n must be finite and positive, got {}",
                self.tolerance_n
            )));
        }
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
        for (index, body) in self.bodies.iter().enumerate() {
            body.validate().map_err(|error| match error {
                Error::Invalid(message) => Error::Invalid(format!("body {index}: {message}")),
                other => other,
            })?;
        }
        for &[a, b, i, j] in &self.contact.exclusions {
            if a == b
                || !self.pairs.contains(&[a, b])
                || i as usize >= self.bodies[a as usize].contact_faces().len()
                || j as usize >= self.bodies[b as usize].contact_faces().len()
            {
                return Err(Error::Invalid("invalid contact triangle pair exclusion".into()));
            }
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
        if let AttachmentKind::Slide { gaps_m, transition_m } = &att.kind {
            if !positive(*transition_m) {
                return Err(Error::Invalid("slide transition_m must be positive and finite".into()));
            }
            let support = &self.bodies[att.body_b as usize];
            let driven = &self.bodies[att.body_a as usize];
            if att.body_a == att.body_b
                || gaps_m.is_empty()
                || gaps_m.len() != att.points_a.len()
                || gaps_m.iter().any(|v| !v.is_finite())
                || att.points_a.iter().any(|&i| i >= driven.surface_points)
                || att.points_a.iter().collect::<std::collections::HashSet<_>>().len() != gaps_m.len()
            {
                return Err(Error::Invalid(
                    "slide requires distinct bodies, unique surface points and one finite signed gap per point".into(),
                ));
            }
            let mut faces = std::collections::HashSet::new();
            for &[a, b, c] in &support.triangles {
                faces.extend([[a, b, c], [b, c, a], [c, a, b]]);
            }
            if att.targets_b.as_chunks::<3>().0.iter().any(|tri| !faces.contains(tri)) {
                return Err(Error::Invalid(
                    "slide requires oriented triangles on the support surface".into(),
                ));
            }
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

#[cfg(test)]
mod tests {
    use super::*;

    fn empty_body(kind: Kind, n: usize) -> Body {
        Body {
            kind,
            rest: vec![[0.; 3]; n],
            start: vec![[0.; 3]; n],
            target: vec![[0.; 3]; n],
            triangles: vec![],
            contact_triangles: vec![],
            surface_points: u32::try_from(n).expect("small"),
            thickness_m: 0.,
            volume_density: 0.,
            surface_density: 0.,
            solid_moduli: [0., 0.],
            cell_moduli: vec![],
            membrane_moduli: [0., 0.],
            tri_rest: vec![],
            bending_nm: 0.,
            bending_scale: vec![],
            tets: vec![],
            shape: vec![],
            volume: vec![],
            segments: vec![],
            hinges: vec![],
            pin_groups: vec![],
            guide_n_m: 0.,
            proximal_n_m: 0.,
            loads: vec![],
        }
    }

    #[test]
    fn soft_body_accepts_any_non_empty_combination_of_layers() {
        // Pure 1D cable body without tets or triangles.
        let mut cable = empty_body(Kind::Soft, 2);
        cable.surface_points = 0;
        cable.segments.push(Segment {
            a: 0,
            b: 1,
            rest_m: 0.1,
            stiffness_n_m: 50.,
            tension_only: true,
        });
        assert!(cable.validate().is_ok());

        // Composite 3D tet + 2D membrane + 1D cable + hinge on shared vertices.
        let mut composite = empty_body(Kind::Soft, 4);
        composite.triangles = vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
        composite.tets = vec![[0, 1, 2, 3]];
        composite.shape = vec![[1., 0., 0., 0., 1., 0., 0., 0., 1.]];
        composite.volume = vec![1. / 6.];
        composite.solid_moduli = [500., 1500.];
        composite.volume_density = 1000.;
        composite.membrane_moduli = [20., 40.];
        composite.surface_density = 0.5;
        composite.segments.push(Segment {
            a: 0,
            b: 3,
            rest_m: 0.9,
            stiffness_n_m: 100.,
            tension_only: true,
        });
        composite.hinges.push(Hinge {
            verts: [0, 1, 2, 3],
            rest_angle: 0.,
            edge_over_height: 1.,
            stiffness: 1.,
        });
        assert!(composite.validate().is_ok());

        // Soft body with zero constitutive layers is rejected.
        let empty_soft = empty_body(Kind::Soft, 3);
        assert!(empty_soft.validate().is_err());
    }

    fn sample_solid_problem() -> Problem {
        let mut body = empty_body(Kind::Soft, 4);
        body.triangles = vec![[0, 1, 2]];
        body.tets = vec![[0, 1, 2, 3]];
        body.shape = vec![[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]];
        body.volume = vec![1.0];
        body.solid_moduli = [100.0, 300.0];
        Problem {
            tolerance_n: 1e-6,
            iterations: 10,
            gravity: [0.0; 3],
            contact: ContactParams::default(),
            bodies: vec![body],
            pairs: vec![],
            pair_friction: vec![],
            attachments: vec![],
            links: vec![],
        }
    }

    #[test]
    fn problem_and_config_validate_reject_malformed_inputs() {
        let problem = sample_solid_problem();
        assert!(problem.validate().is_ok());

        let mut bad_start = problem.clone();
        bad_start.bodies[0].start.pop();
        assert!(bad_start.validate().is_err());

        let mut bad_target = problem.clone();
        bad_target.bodies[0].target.pop();
        assert!(bad_target.validate().is_err());

        let mut bad_surface = problem.clone();
        bad_surface.bodies[0].surface_points = 5;
        assert!(bad_surface.validate().is_err());

        let mut bad_tri = problem.clone();
        bad_tri.bodies[0].triangles = vec![[0, 1, 4]];
        assert!(bad_tri.validate().is_err());

        let mut bad_tet = problem.clone();
        bad_tet.bodies[0].tets = vec![[0, 1, 2, 9]];
        assert!(bad_tet.validate().is_err());

        let mut bad_shape = problem.clone();
        bad_shape.bodies[0].shape.clear();
        assert!(bad_shape.validate().is_err());

        let mut bad_vol = problem.clone();
        bad_vol.bodies[0].volume.clear();
        assert!(bad_vol.validate().is_err());

        let mut bad_load = problem;
        bad_load.bodies[0].loads.push((9, [0.0, 1.0, 0.0]));
        assert!(bad_load.validate().is_err());

        let cfg = Config {
            threads: 1,
            attempts: 5,
            halvings: 5,
            timeout_s: 10.,
            drain_s: 1.,
            pin_stiffness_n_m: 1e6,
            pin_tolerance_m: 1e-6,
            step_reach_m: 0.01,
            continuation_steps: 1,
            max_bisections: 0,
        };
        assert!(cfg.validate().is_ok());
        assert!(matches!(
            Config {
                continuation_steps: 0,
                ..cfg
            }
            .validate(),
            Err(Error::Invalid(_))
        ));
        assert!(Config { timeout_s: 0.0, ..cfg }.validate().is_err());
        assert!(
            Config {
                timeout_s: f64::NAN,
                ..cfg
            }
            .validate()
            .is_err()
        );
        assert!(Config { drain_s: -1.0, ..cfg }.validate().is_err());
        assert!(
            Config {
                drain_s: f64::INFINITY,
                ..cfg
            }
            .validate()
            .is_err()
        );
        assert!(
            Config {
                step_reach_m: -0.01,
                ..cfg
            }
            .validate()
            .is_err()
        );
        assert!(
            Config {
                step_reach_m: f64::NAN,
                ..cfg
            }
            .validate()
            .is_err()
        );
    }

    #[test]
    fn validate_rejects_nonfinite_tolerances_scalars_and_coordinates() {
        let problem = sample_solid_problem();
        for bad_tol in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let mut bad = problem.clone();
            bad.tolerance_n = bad_tol;
            assert!(bad.validate().is_err());
        }
        for bad_val in [-1e-3, f64::NAN, f64::INFINITY] {
            let mut bad_thick = problem.clone();
            bad_thick.bodies[0].thickness_m = bad_val;
            assert!(bad_thick.validate().is_err());

            let mut bad_guide = problem.clone();
            bad_guide.bodies[0].guide_n_m = bad_val;
            assert!(bad_guide.validate().is_err());
        }
        let mut bad_rest = problem.clone();
        bad_rest.bodies[0].rest[0][0] = f64::NAN;
        assert!(bad_rest.validate().is_err());

        let mut bad_start = problem.clone();
        bad_start.bodies[0].start[0][1] = f64::INFINITY;
        assert!(bad_start.validate().is_err());

        let mut bad_target = problem;
        bad_target.bodies[0].target[0][2] = f64::NEG_INFINITY;
        assert!(bad_target.validate().is_err());
    }

    fn unit_tet_body() -> Body {
        let mut body = empty_body(Kind::Soft, 4);
        let rest = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        body.rest = rest.to_vec();
        body.start = rest.to_vec();
        body.target = rest.to_vec();
        body.triangles = vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
        body.tets = vec![[0, 1, 2, 3]];
        body.shape = vec![[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]];
        body.volume = vec![1.0 / 6.0];
        body.volume_density = 1000.0;
        body.solid_moduli = [500.0, 1500.0];
        body.pin_groups.push(PinGroup {
            points: vec![0, 1, 2],
            targets: vec![],
            stiffness_n_m: 1e6,
            tolerance_m: 1e-6,
        });
        body
    }

    #[test]
    fn slides_require_oriented_surface_triangles_and_signed_gaps() {
        let mut problem = sample_solid_problem();
        problem.bodies.push(unit_tet_body());
        problem.attachments.push(AttachmentGroup {
            body_a: 0,
            body_b: 1,
            kind: AttachmentKind::Slide {
                gaps_m: vec![-0.002, 0.],
                transition_m: 1e-4,
            },
            points_a: vec![0, 1],
            targets_b: vec![0, 2, 1, 1, 2, 3],
            bary_b: vec![1., 0., 0., 0., 0.5, 0.5],
            stiffness_n_m: 1e6,
            tolerance_m: 1e-4,
        });
        assert!(problem.validate().is_ok());
        let required = problem.required_capabilities();
        assert!(required.surface_slide);
        assert!(!required.arbitrary_barycentric_attachments);
        let mut other = Capabilities::all();
        other.surface_slide = false;
        assert_eq!(other.missing(&required), ["surface_slide"]);
        assert!(!other.satisfies(&required));
        problem.attachments[0].targets_b.swap(0, 1);
        assert!(problem.validate().is_err());
        problem.attachments[0].targets_b.swap(0, 1);
        for gaps_m in [vec![1.], vec![0., f64::NAN]] {
            problem.attachments[0].kind = AttachmentKind::Slide {
                gaps_m,
                transition_m: 1e-4,
            };
            assert!(problem.validate().is_err());
        }
    }

    #[test]
    fn capabilities_satisfies_and_missing_report_exact_gaps() {
        let required = Capabilities {
            composite_body: true,
            active_prestrain: true,
            pair_contact_matrix: true,
            ..Capabilities::default()
        };
        let limited = Capabilities {
            pair_contact_matrix: true,
            ..Capabilities::default()
        };
        assert!(Capabilities::all().satisfies(&required));
        assert_eq!(Capabilities::all().missing(&required), Vec::<&str>::new());
        assert!(!limited.satisfies(&required));
        assert_eq!(limited.missing(&required), vec!["composite_body", "active_prestrain"]);
    }

    #[test]
    fn required_capabilities_distinguishes_plain_and_specialized_problems() {
        // Plain tet body with identity active stretch and stationary hard pins needs no advanced features.
        let mut problem = Problem {
            tolerance_n: 1e-6,
            iterations: 50,
            gravity: [0.0, -9.81, 0.0],
            contact: ContactParams::default(),
            bodies: vec![unit_tet_body()],
            pairs: vec![],
            pair_friction: vec![],
            attachments: vec![],
            links: vec![],
        };
        assert_eq!(problem.required_capabilities(), Capabilities::default());

        // Adding pairs requests only pair_contact_matrix.
        problem.pairs = vec![[0, 0]];
        problem.pair_friction = vec![0.3];
        assert_eq!(
            problem.required_capabilities(),
            Capabilities {
                pair_contact_matrix: true,
                ..Capabilities::default()
            }
        );

        // Active prestrain (non-identity Dm * shape) flags active_prestrain.
        let mut prestrained = problem.clone();
        prestrained.bodies[0].shape[0] = [1.2, 0.0, 0.0, 0.0, 0.9, 0.0, 0.0, 0.0, 0.9];
        assert!(prestrained.required_capabilities().active_prestrain);

        // Composite body (tet + membrane), tri_rest, hinges, tension_only segment, loads, soft pin.
        let mut rich = problem.clone();
        rich.bodies[0].membrane_moduli = [10.0, 20.0];
        rich.bodies[0].tri_rest = vec![
            TriRest {
                dm_inv: [1.0, 0.0, 0.0, 1.0],
                area: 0.5,
            };
            4
        ];
        rich.bodies[0].hinges.push(Hinge {
            verts: [0, 1, 2, 3],
            rest_angle: 0.25,
            edge_over_height: 1.0,
            stiffness: 1.0,
        });
        rich.bodies[0].segments.push(Segment {
            a: 0,
            b: 3,
            rest_m: 1.0,
            stiffness_n_m: 100.0,
            tension_only: true,
        });
        rich.bodies[0].loads.push((3, [0.0, -1.0, 0.0]));
        rich.bodies[0].pin_groups[0].tolerance_m = 0.0;
        let caps = rich.required_capabilities();
        assert!(caps.composite_body);
        assert!(caps.explicit_tri_rest);
        assert!(caps.explicit_rest_angle);
        assert!(caps.segments);
        assert!(caps.tension_only);
        assert!(caps.nodal_loads);
        assert!(caps.soft_pins);

        // Weightless soft body under nonzero gravity requires exact quasistatic solving.
        let mut weightless = problem.clone();
        weightless.bodies[0].volume_density = 0.0;
        assert!(weightless.required_capabilities().quasistatic);

        // Soft tet body carrying nonzero surface_density requires composite_body support.
        let mut tet_surface_mass = problem.clone();
        tet_surface_mass.bodies[0].surface_density = 0.5;
        assert!(tet_surface_mass.required_capabilities().composite_body);

        // Pinned body with start == target still inspects pin_groups (soft elastic pin or shifted target).
        let mut pinned_soft_pin = problem;
        let mut pinned = empty_body(Kind::Pinned, 3);
        pinned.rest = vec![[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]];
        pinned.start = pinned.rest.clone();
        pinned.target = pinned.rest.clone();
        pinned.triangles = vec![[0, 1, 2]];
        pinned.pin_groups.push(PinGroup {
            points: vec![0, 1, 2],
            targets: vec![],
            stiffness_n_m: 1e6,
            tolerance_m: 0.0,
        });
        pinned_soft_pin.bodies.push(pinned);
        assert!(pinned_soft_pin.required_capabilities().soft_pins);

        // Per-body contact_triangles sets contact_subsets only; disabling contact channels sets contact_primitive_filter only.
        let mut subset_prob = sample_solid_problem();
        subset_prob.bodies[0].contact_triangles = vec![[0, 1, 2]];
        let subset_caps = subset_prob.required_capabilities();
        assert!(subset_caps.contact_subsets);
        assert!(!subset_caps.contact_primitive_filter);

        let mut filter_tp = sample_solid_problem();
        filter_tp.contact.triangle_point_enabled = false;
        let filter_tp_caps = filter_tp.required_capabilities();
        assert!(!filter_tp_caps.contact_subsets);
        assert!(filter_tp_caps.contact_primitive_filter);

        let mut filter_ee = sample_solid_problem();
        filter_ee.contact.edge_edge_enabled = false;
        let filter_ee_caps = filter_ee.required_capabilities();
        assert!(!filter_ee_caps.contact_subsets);
        assert!(filter_ee_caps.contact_primitive_filter);
    }

    #[test]
    fn arbitrary_barycentric_attachments_distinguishes_coincident_from_general() {
        let mut att_prob = sample_solid_problem();
        att_prob.bodies[0] = unit_tet_body();
        let mut second = unit_tet_body();
        for p in second
            .rest
            .iter_mut()
            .chain(&mut second.start)
            .chain(&mut second.target)
        {
            p[0] += 0.5;
        }
        // Place vertex 0 of body 1 at midpoint [0.5, 0.0, 0.0] of edge (0, 1) on body 0.
        att_prob.bodies.push(second);
        att_prob.attachments.push(AttachmentGroup {
            body_a: 1,
            body_b: 0,
            kind: AttachmentKind::PointEdge,
            points_a: vec![0],
            targets_b: vec![0, 1],
            bary_b: vec![0.5, 0.5],
            stiffness_n_m: 1e5,
            tolerance_m: 1e-4,
        });
        let caps_coincident = att_prob.required_capabilities();
        assert!(caps_coincident.attachments);
        assert!(!caps_coincident.arbitrary_barycentric_attachments);

        let mut att_soft = att_prob.clone();
        att_soft.attachments[0].tolerance_m = 0.0;
        assert!(att_soft.required_capabilities().arbitrary_barycentric_attachments);

        let mut att_gapped = att_prob.clone();
        att_gapped.bodies[1].rest[0][2] += 0.05;
        assert!(att_gapped.required_capabilities().arbitrary_barycentric_attachments);

        // Soft<->Soft PointTriangle with 0.5 mm rest gap, separated start, or gap > tolerance_m must route to Stark.
        let mut pt_prob = sample_solid_problem();
        pt_prob.bodies[0] = unit_tet_body();
        let mut pt_second = unit_tet_body();
        for p in pt_second
            .rest
            .iter_mut()
            .chain(&mut pt_second.start)
            .chain(&mut pt_second.target)
        {
            p[0] += 0.25;
            p[1] += 0.25;
        }
        pt_prob.bodies.push(pt_second);
        pt_prob.attachments.push(AttachmentGroup {
            body_a: 1,
            body_b: 0,
            kind: AttachmentKind::PointTriangle,
            points_a: vec![0],
            targets_b: vec![0, 1, 2],
            bary_b: vec![0.5, 0.25, 0.25],
            stiffness_n_m: 1e5,
            tolerance_m: 1e-4,
        });
        assert!(!pt_prob.required_capabilities().arbitrary_barycentric_attachments);

        let mut pt_half_mm_gap = pt_prob.clone();
        pt_half_mm_gap.bodies[1].rest[0][2] += 5e-4;
        pt_half_mm_gap.bodies[1].start[0][2] += 5e-4;
        assert!(pt_half_mm_gap.required_capabilities().arbitrary_barycentric_attachments);

        let mut pt_separated_start = pt_prob.clone();
        pt_separated_start.bodies[1].start[0][2] += 5e-4;
        assert!(
            pt_separated_start
                .required_capabilities()
                .arbitrary_barycentric_attachments
        );

        let mut pt_tight_tol = pt_prob;
        pt_tight_tol.attachments[0].tolerance_m = 1e-6;
        pt_tight_tol.bodies[1].rest[0][2] += 5e-6;
        pt_tight_tol.bodies[1].start[0][2] += 5e-6;
        assert!(pt_tight_tol.required_capabilities().arbitrary_barycentric_attachments);
    }
}
