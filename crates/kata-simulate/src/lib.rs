//! Coupled quasi-static equilibrium for separate, nonconforming surfaces.
//!
//! Kata reads the request, builds the simulation meshes, checks the start and audits the result;
//! energy minimization, Newton steps, and contact are delegated through `backend`.
mod audit;
mod backend;
mod hinges;
mod material;
mod motion;
mod prepare;
mod rest;
pub mod spring_settle;
mod start;
mod volume;
mod weld;

use glam::DVec3;
pub use hinges::oriented_hinges;
use kata_model::Mesh;
pub use material::{Material, surface_rest_digest};
pub use rest::{Measures, Turned, measure, reshape_rest, rest_rows};
use serde::Deserialize;
use serde_json::{Value, json};
pub use start::contact_gap;
use std::{collections::BTreeMap, sync::OnceLock};
pub use volume::{BodyVolume, Fiber};

/// Bumped whenever Kata changes how it builds a solver problem from the same settings.
const ADAPTER: u32 = 9;
const CONFIG: &str = include_str!("../../../assets/soft_solve.json");

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Config {
    /// Movable soft parts in contact with surface points this close are refused.
    near_m: f64,
    min_gap_m: f64,
    slide_transition_m: f64,
    solver: kata_physics::Config,
    motion: motion::Limits,
}

fn config() -> &'static Config {
    static PARSED: OnceLock<Config> = OnceLock::new();
    PARSED.get_or_init(|| serde_json::from_str(CONFIG).expect("assets/soft_solve.json is valid"))
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
struct SolverOverrides {
    near_m: Option<f64>,
    min_gap_m: Option<f64>,
    attempts: Option<u32>,
    halvings: Option<u32>,
    timeout_s: Option<f64>,
    pin_stiffness_n_m: Option<f64>,
    pin_tolerance_m: Option<f64>,
    step_reach_m: Option<f64>,
    min_contact_stiffness: Option<f64>,
    max_contact_stiffness: Option<f64>,
    friction_stick_slide_threshold: Option<f64>,
    triangle_point_enabled: Option<bool>,
    edge_edge_enabled: Option<bool>,
}

impl SolverOverrides {
    fn resolve(
        &self,
        threads: Option<u32>,
        continuation_steps: Option<u32>,
    ) -> Result<(f64, f64, kata_physics::Config, kata_physics::ContactParams), Error> {
        let base = config();
        let positive = |name: &str, v: f64| -> Result<f64, Error> {
            if !v.is_finite() || v <= 0.0 {
                return Err(Error::Input(format!(
                    "solver.{name} must be positive and finite, got {v}"
                )));
            }
            Ok(v)
        };
        let near_m = positive("near_m", self.near_m.unwrap_or(base.near_m))?;
        let min_gap_m = positive("min_gap_m", self.min_gap_m.unwrap_or(base.min_gap_m))?;
        let attempts = self.attempts.unwrap_or(base.solver.attempts);
        let halvings = self.halvings.unwrap_or(base.solver.halvings);
        if attempts == 0 {
            return Err(Error::Input("solver.attempts must be positive".into()));
        }
        if halvings == 0 {
            return Err(Error::Input("solver.halvings must be positive".into()));
        }
        let solver_config = kata_physics::Config {
            threads: threads.unwrap_or(base.solver.threads),
            attempts,
            halvings,
            timeout_s: positive("timeout_s", self.timeout_s.unwrap_or(base.solver.timeout_s))?,
            drain_s: base.solver.drain_s,
            pin_stiffness_n_m: positive(
                "pin_stiffness_n_m",
                self.pin_stiffness_n_m.unwrap_or(base.solver.pin_stiffness_n_m),
            )?,
            pin_tolerance_m: positive(
                "pin_tolerance_m",
                self.pin_tolerance_m.unwrap_or(base.solver.pin_tolerance_m),
            )?,
            step_reach_m: positive("step_reach_m", self.step_reach_m.unwrap_or(base.solver.step_reach_m))?,
            continuation_steps: continuation_steps.unwrap_or(base.solver.continuation_steps),
            max_bisections: 0,
        };
        let defaults = kata_physics::ContactParams::default();
        let min_stiffness = positive(
            "min_contact_stiffness",
            self.min_contact_stiffness.unwrap_or(defaults.min_stiffness),
        )?;
        let max_stiffness = positive(
            "max_contact_stiffness",
            self.max_contact_stiffness.unwrap_or(defaults.max_stiffness),
        )?;
        if max_stiffness < min_stiffness {
            return Err(Error::Input(format!(
                "solver.max_contact_stiffness ({max_stiffness}) must be >= solver.min_contact_stiffness ({min_stiffness})"
            )));
        }
        let contact = kata_physics::ContactParams {
            exclusions: vec![],
            min_stiffness,
            max_stiffness,
            friction_stick_slide_threshold: positive(
                "friction_stick_slide_threshold",
                self.friction_stick_slide_threshold
                    .unwrap_or(defaults.friction_stick_slide_threshold),
            )?,
            triangle_point_enabled: self.triangle_point_enabled.unwrap_or(defaults.triangle_point_enabled),
            edge_edge_enabled: self.edge_edge_enabled.unwrap_or(defaults.edge_edge_enabled),
        };
        Ok((near_m, min_gap_m, solver_config, contact))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    #[serde(default)]
    cross_contact_mode: CrossContactMode,
    pub bodies: BTreeMap<String, Body>,
    #[serde(default)]
    contacts: Vec<[String; 2]>,
    #[serde(default)]
    audit_contacts: Vec<[String; 2]>,
    #[serde(default)]
    pair_friction: Vec<f64>,
    #[serde(default)]
    seams: Vec<Seam>,
    #[serde(default)]
    attachments: Vec<AttachmentSpec>,
    #[serde(default)]
    links: Vec<LinkSpec>,
    #[serde(default)]
    gravity: [f64; 3],
    #[serde(default)]
    solver: SolverOverrides,
    iterations: u32,
    tolerance_n: f64,
    /// Where to start: bodies from a previous solve. Omitted bodies start from their stored
    /// positions, which are always the targets of fixed points.
    #[serde(default)]
    start: Option<BTreeMap<String, Start>>,
    /// Solver thread count. One thread gives the same result on every run; more are faster but differ by
    /// round-off between runs.
    threads: Option<u32>,
    /// Number of incremental continuation steps ramping kinematic/pin targets from `start` to `target`.
    #[serde(default)]
    continuation_steps: Option<u32>,
    /// Explicit physics backend preference ("auto", "uipc", or "stark"); never read from environment variables.
    #[serde(default)]
    backend: Option<String>,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct InteriorRef {
    pub(crate) interior: u32,
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(untagged)]
pub(crate) enum NodeRef {
    Surface(u64),
    Interior(InteriorRef),
}

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct SegmentSpec {
    pub(crate) a: NodeRef,
    pub(crate) b: NodeRef,
    pub(crate) rest_m: f64,
    pub(crate) stiffness_n_m: f64,
    pub(crate) tension_only: bool,
}

#[derive(Clone, Copy, Debug, Deserialize, serde::Serialize)]
#[serde(deny_unknown_fields)]
pub struct HingeSpec {
    pub verts: [u64; 4],
    pub rest_angle: f64,
    pub edge_over_height: f64,
    pub stiffness: f64,
}

fn resolve_node(object: &Object, node: NodeRef, body_name: &str) -> Result<u32, String> {
    let idx = match node {
        NodeRef::Surface(id) => object
            .point_rows
            .get(&id)
            .copied()
            .ok_or_else(|| format!("{body_name}: unknown surface point ID {id}"))?,
        NodeRef::Interior(InteriorRef { interior }) => {
            let count = object.start.len() - object.surface;
            let local = interior as usize;
            if local >= count {
                return Err(format!(
                    "{body_name}: interior node {interior} out of range (has {count})"
                ));
            }
            object.surface + local
        }
    };
    let solver = object.solver_points[idx].ok_or_else(|| {
        format!("{body_name}: referenced node {node:?} is not part of any nondegenerate solver element")
    })?;
    Ok(u32::try_from(solver).expect("point index fits u32"))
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
    fn group(&self, names: &[&String], objects: &[Object]) -> Result<kata_physics::AttachmentGroup, String> {
        let mut indices = [0u32; 2];
        for (side, name) in self.bodies.iter().enumerate() {
            let i = names
                .iter()
                .position(|n| *n == name)
                .ok_or_else(|| format!("unknown seam body {name}"))?;
            indices[side] = u32::try_from(i).expect("body index");
        }
        let mut points_a = Vec::with_capacity(self.pairs.len());
        let mut targets_b = Vec::with_capacity(self.pairs.len());
        let oa = &objects[indices[0] as usize];
        let ob = &objects[indices[1] as usize];
        for &[id_a, id_b] in &self.pairs {
            points_a.push(resolve_node(oa, NodeRef::Surface(id_a), &self.bodies[0])?);
            targets_b.push(resolve_node(ob, NodeRef::Surface(id_b), &self.bodies[1])?);
        }
        Ok(kata_physics::AttachmentGroup {
            body_a: indices[0],
            body_b: indices[1],
            kind: kata_physics::AttachmentKind::PointPoint,
            points_a,
            targets_b,
            bary_b: vec![],
            stiffness_n_m: self.stiffness,
            tolerance_m: self.tolerance,
        })
    }
}

#[derive(Clone, Copy, Deserialize)]
enum AttachmentKindSpec {
    #[serde(rename = "point_point")]
    Point,
    #[serde(rename = "point_edge")]
    Edge,
    #[serde(rename = "point_triangle")]
    Triangle,
    #[serde(rename = "slide")]
    Slide,
}

impl AttachmentKindSpec {
    const fn arity(self) -> usize {
        match self {
            Self::Point => 1,
            Self::Edge => 2,
            Self::Triangle | Self::Slide => 3,
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct AttachmentSpec {
    body: String,
    support: String,
    kind: AttachmentKindSpec,
    points: Vec<NodeRef>,
    targets: Vec<Vec<NodeRef>>,
    #[serde(default)]
    bary: Vec<Vec<f64>>,
    gaps_m: Option<Vec<f64>>,
    stiffness_n_m: f64,
    #[serde(default)]
    tolerance_m: Option<f64>,
}

fn parse_bary(row_w: &[f64], arity: usize, index: usize) -> Result<Vec<f64>, String> {
    if row_w.len() != arity {
        return Err(format!(
            "attachment bary[{index}] needs {arity} weights, got {}",
            row_w.len()
        ));
    }
    let sum: f64 = row_w.iter().sum();
    if row_w.iter().any(|&w| !w.is_finite() || w < -1e-6) || (sum - 1.0).abs() > 1e-4 {
        return Err(format!(
            "attachment bary[{index}] must be finite, nonnegative and sum to 1, got {row_w:?}"
        ));
    }
    let clamped: Vec<f64> = row_w.iter().map(|&w| w.max(0.0)).collect();
    let csum: f64 = clamped.iter().sum();
    Ok(clamped.into_iter().map(|w| w / csum).collect())
}

fn fold_targets(
    ob: &Object,
    support_name: &str,
    row_targets: &[NodeRef],
    weights: &[f64],
) -> Result<Vec<(u32, f64)>, String> {
    let mut folded: Vec<(u32, f64)> = Vec::with_capacity(row_targets.len());
    for (&target_ref, &w) in row_targets.iter().zip(weights) {
        let node = resolve_node(ob, target_ref, support_name)?;
        if let Some((_, existing)) = folded.iter_mut().find(|(n_id, _)| *n_id == node) {
            *existing += w;
        } else {
            folded.push((node, w));
        }
    }
    folded.retain(|&(_, w)| w > 1e-12);
    let sum: f64 = folded.iter().map(|&(_, w)| w).sum();
    for (_, w) in &mut folded {
        *w /= sum;
    }
    Ok(folded)
}

#[derive(Default)]
struct AttachmentBuckets {
    point_src: Vec<u32>,
    point_dst: Vec<u32>,
    edge_src: Vec<u32>,
    edge_dst: Vec<u32>,
    edge_bary: Vec<f64>,
    tri_src: Vec<u32>,
    tri_dst: Vec<u32>,
    tri_bary: Vec<f64>,
}

impl AttachmentBuckets {
    fn into_groups(
        self,
        body_a: u32,
        body_b: u32,
        stiffness_n_m: f64,
        tolerance_m: f64,
    ) -> Vec<kata_physics::AttachmentGroup> {
        let mut groups = Vec::new();
        for (kind, points_a, targets_b, bary_b) in [
            (
                kata_physics::AttachmentKind::PointPoint,
                self.point_src,
                self.point_dst,
                vec![],
            ),
            (
                kata_physics::AttachmentKind::PointEdge,
                self.edge_src,
                self.edge_dst,
                self.edge_bary,
            ),
            (
                kata_physics::AttachmentKind::PointTriangle,
                self.tri_src,
                self.tri_dst,
                self.tri_bary,
            ),
        ] {
            if !points_a.is_empty() {
                groups.push(kata_physics::AttachmentGroup {
                    body_a,
                    body_b,
                    kind,
                    points_a,
                    targets_b,
                    bary_b,
                    stiffness_n_m,
                    tolerance_m,
                });
            }
        }
        groups
    }
}

impl AttachmentSpec {
    fn tolerance(&self) -> Result<f64, String> {
        if !self.stiffness_n_m.is_finite() || self.stiffness_n_m <= 0.0 {
            return Err(format!(
                "attachment stiffness_n_m must be positive and finite, got {}",
                self.stiffness_n_m
            ));
        }
        let tolerance_m = match self.tolerance_m {
            None => 0.0,
            Some(t) if t.is_finite() && t >= 0.0 => t,
            Some(t) => {
                return Err(format!(
                    "attachment tolerance_m must be nonnegative and finite, got {t}"
                ));
            }
        };
        Ok(tolerance_m)
    }

    fn lower(&self, names: &[&String], objects: &[Object]) -> Result<Vec<kata_physics::AttachmentGroup>, String> {
        let body_idx = |name: &String, role: &str| -> Result<u32, String> {
            names
                .iter()
                .position(|n| *n == name)
                .map(|i| u32::try_from(i).expect("body index"))
                .ok_or_else(|| format!("unknown attachment {role} body {name}"))
        };
        let body_a = body_idx(&self.body, "driven")?;
        let body_b = body_idx(&self.support, "support")?;
        let tolerance_m = self.tolerance()?;
        let n = self.points.len();
        let arity = self.kind.arity();
        if self.targets.len() != n {
            return Err(format!("attachment has {n} points but {} targets", self.targets.len()));
        }
        let needs_bary = arity > 1;
        if needs_bary && self.bary.len() != n {
            return Err(format!("attachment has {n} points but {} bary rows", self.bary.len()));
        }
        if !needs_bary && !self.bary.is_empty() {
            return Err("point_point attachments do not take bary weights".into());
        }

        let (oa, ob) = (&objects[body_a as usize], &objects[body_b as usize]);
        let slide = matches!(self.kind, AttachmentKindSpec::Slide);
        if slide != self.gaps_m.is_some() {
            return Err("supply gaps_m exactly for slide attachments".into());
        }
        let mut buckets = AttachmentBuckets::default();
        for i in 0..n {
            let pa = resolve_node(oa, self.points[i], &self.body)?;
            let row_targets = &self.targets[i];
            if row_targets.len() != arity {
                return Err(format!(
                    "attachment targets[{i}] needs {arity} nodes, got {}",
                    row_targets.len()
                ));
            }
            let weights = if needs_bary {
                parse_bary(&self.bary[i], arity, i)?
            } else {
                vec![1.0]
            };
            if slide {
                buckets.tri_src.push(pa);
                for &target in row_targets {
                    buckets.tri_dst.push(resolve_node(ob, target, &self.support)?);
                }
                buckets.tri_bary.extend(weights);
                continue;
            }
            let folded = fold_targets(ob, &self.support, row_targets, &weights)?;
            match folded.as_slice() {
                [(b0, _)] => {
                    if body_a == body_b && pa == *b0 {
                        return Err(format!("attachment[{i}] connects node {pa} on {} to itself", self.body));
                    }
                    buckets.point_src.push(pa);
                    buckets.point_dst.push(*b0);
                }
                [(b0, w0), (b1, w1)] => {
                    buckets.edge_src.push(pa);
                    buckets.edge_dst.extend([*b0, *b1]);
                    buckets.edge_bary.extend([*w0, *w1]);
                }
                [(b0, w0), (b1, w1), (b2, w2)] => {
                    buckets.tri_src.push(pa);
                    buckets.tri_dst.extend([*b0, *b1, *b2]);
                    buckets.tri_bary.extend([*w0, *w1, *w2]);
                }
                _ => return Err(format!("attachment[{i}] collapsed to empty weights")),
            }
        }
        if let Some(gaps_m) = &self.gaps_m {
            return Ok(vec![kata_physics::AttachmentGroup {
                body_a,
                body_b,
                kind: kata_physics::AttachmentKind::Slide {
                    gaps_m: gaps_m.clone(),
                    transition_m: config().slide_transition_m,
                },
                points_a: buckets.tri_src,
                targets_b: buckets.tri_dst,
                bary_b: buckets.tri_bary,
                stiffness_n_m: self.stiffness_n_m,
                tolerance_m,
            }]);
        }
        Ok(buckets.into_groups(body_a, body_b, self.stiffness_n_m, tolerance_m))
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct LinkSpec {
    bodies: [String; 2],
    a: NodeRef,
    b: NodeRef,
    rest_m: f64,
    stiffness_n_m: f64,
    #[serde(default)]
    tension_only: bool,
}

impl LinkSpec {
    fn build(&self, names: &[&String], objects: &[Object]) -> Result<kata_physics::CrossLink, String> {
        let mut indices = [0u32; 2];
        for (side, name) in self.bodies.iter().enumerate() {
            let i = names
                .iter()
                .position(|n| *n == name)
                .ok_or_else(|| format!("unknown link body {name}"))?;
            indices[side] = u32::try_from(i).expect("body index");
        }
        if !self.rest_m.is_finite() || self.rest_m < 0.0 {
            return Err(format!(
                "link rest_m must be nonnegative and finite, got {}",
                self.rest_m
            ));
        }
        if !self.stiffness_n_m.is_finite() || self.stiffness_n_m <= 0.0 {
            return Err(format!(
                "link stiffness_n_m must be positive and finite, got {}",
                self.stiffness_n_m
            ));
        }
        let node_a = resolve_node(&objects[indices[0] as usize], self.a, &self.bodies[0])?;
        let node_b = resolve_node(&objects[indices[1] as usize], self.b, &self.bodies[1])?;
        if indices[0] == indices[1] && node_a == node_b {
            return Err(format!("link connects node {node_a} on {} to itself", self.bodies[0]));
        }
        Ok(kata_physics::CrossLink {
            body_a: indices[0],
            node_a,
            body_b: indices[1],
            node_b,
            rest_m: self.rest_m,
            stiffness_n_m: self.stiffness_n_m,
            tension_only: self.tension_only,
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
struct PinSpec {
    #[serde(default)]
    points: Vec<u64>,
    #[serde(default)]
    interior: Vec<u32>,
    #[serde(default)]
    targets: Vec<[f64; 3]>,
    stiffness_n_m: f64,
    #[serde(default)]
    tolerance_m: Option<f64>,
}

#[derive(Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Body {
    #[serde(default)]
    pub fixed: Vec<u64>,
    #[serde(default)]
    pub fixed_interior: Vec<u32>,
    #[serde(default)]
    pins: Vec<PinSpec>,
    #[serde(default)]
    guide_n_m: f64,
    #[serde(default)]
    proximal_n_m: f64,
    #[serde(default)]
    density_kg_m3: f64,
    #[serde(default)]
    density_kg_m2: f64,
    #[serde(default)]
    loads_n: BTreeMap<u64, [f64; 3]>,
    #[serde(default)]
    thickness_m: f64,
    #[serde(default)]
    contact_faces: Option<Vec<u32>>,
    #[serde(default)]
    exclude_contact_faces: Vec<u32>,
    #[serde(default)]
    contact_regions: Option<Vec<String>>,
    #[serde(default)]
    exclude_contact_regions: Vec<String>,
    /// Solids only: optional 2D surface membrane shear and area moduli (N/m).
    #[serde(default, deserialize_with = "surface_moduli")]
    surface_moduli_n_m: Option<SurfaceModuli>,
    /// Discrete-shell bending stiffness (N m) about the rest shape's fold angles.
    #[serde(default)]
    bending_nm: f64,
    #[serde(default)]
    bending_regions: BTreeMap<String, f64>,
    /// Solids only: optional override for the volume's fiber direction(s).
    #[serde(default)]
    fiber: Option<Fiber>,
    /// Solids only: optional override for the volume's active fiber stretch.
    #[serde(default)]
    stretch: Option<f64>,
    /// Solids only: optional per-cell shear and bulk moduli (Pa), overriding the volume's array.
    #[serde(default)]
    cell_moduli_pa: Option<Vec<[f64; 2]>>,
    #[serde(default)]
    tri_rest: Vec<kata_physics::TriRest>,
    #[serde(default)]
    segments: Vec<SegmentSpec>,
    #[serde(default)]
    hinges: Vec<HingeSpec>,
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

/// Bodies as Kata audits them, as the solver solves them, and notes for the receipt.
type Prepared = (Vec<Object>, Vec<kata_physics::Body>, Vec<String>);

/// A body as Kata sees it: the part's surface points first, then any interior nodes.
struct Object {
    mesh: Mesh,
    point_rows: BTreeMap<u64, usize>,
    surface: usize,
    start: Vec<DVec3>,
    /// Where hard-pinned points and guide springs are pulled.
    target: Vec<DVec3>,
    fixed: Vec<bool>,
    /// Hard pin tolerance per node; `None` for free or soft-pinned nodes.
    pin_tolerance: Vec<Option<f64>>,
    cells: Vec<volume::Cell>,
    /// For each point, its point in the body the solver receives (pinned parts are welded).
    solver_points: Vec<Option<usize>>,
    /// For a fully fixed part, the welded points' targets.
    pinned_target: Option<Vec<DVec3>>,
    /// Contact triangles in the part's point indices and their source polygon IDs.
    faces: Vec<[u32; 3]>,
    face_keys: Vec<u64>,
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
    Solver(#[from] kata_physics::Error),
}

impl From<String> for Error {
    fn from(message: String) -> Self {
        Self::Input(message)
    }
}

#[derive(Clone, Copy, Default, Deserialize, serde::Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
enum CrossContactMode {
    #[default]
    Strict,
    IgnoreRestOverlap,
}

impl Settings {
    pub fn solve(
        &self,
        meshes: &BTreeMap<String, &Mesh>,
        volumes: &BTreeMap<String, BodyVolume>,
    ) -> Result<Value, Error> {
        self.validate()?;
        let (near_m, min_gap_m, mut solver_config, contact_params) =
            self.solver.resolve(self.threads, self.continuation_steps)?;
        let names: Vec<&String> = self.bodies.keys().collect();
        let pairs = Self::parse_pairs(&self.contacts, &names, "contact")?;
        let audit_pairs = Self::parse_pairs(&self.audit_contacts, &names, "audit_contact")?;
        let default_pin = (solver_config.pin_stiffness_n_m, solver_config.pin_tolerance_m);
        let (objects, bodies, mut warnings) =
            self.prepare(meshes, volumes, &names, &pairs, &audit_pairs, default_pin)?;
        let attachments = self.attachment_groups(&names, &objects)?;
        let links: Vec<kata_physics::CrossLink> = self
            .links
            .iter()
            .map(|l| l.build(&names, &objects))
            .collect::<Result<_, _>>()?;
        let mut problem = kata_physics::Problem {
            tolerance_n: self.tolerance_n,
            iterations: self.iterations,
            gravity: self.gravity,
            contact: contact_params,
            bodies,
            pairs,
            pair_friction: self.pair_friction.clone(),
            attachments,
            links,
        };
        let overlaps = start::check(
            &names,
            &objects,
            &mut problem,
            (near_m, min_gap_m),
            self.start.is_some(),
            self.cross_contact_mode,
            &audit_pairs,
        )?;
        if objects.iter().all(Object::pinned) {
            return Err(Error::Input("select at least one free point on a soft body".into()));
        }
        if self.continuation_steps.is_none()
            && let Some(steps) = config().motion.steps(&problem.bodies)
        {
            solver_config.continuation_steps = steps;
            solver_config.max_bisections = config().motion.max_bisections;
        }
        let reply = backend::solve(&problem, &solver_config, self.backend.as_deref())?;
        let x = Self::unpack_positions(&reply, &objects);
        let mut geometry = audit::geometry(&names, &objects, &problem, &audit_pairs, &x, &overlaps)?;
        geometry["cross_contact_mode"] = json!(self.cross_contact_mode);
        let reached = audit::reached(&objects, &x);
        for (name, miss) in names.iter().zip(&reached) {
            if let Some(entry) = miss
                && let Some((d, label)) = &entry.worst_excess
            {
                warnings.push(format!(
                    "{name}: fixed points end up to {d} m from their targets ({label})"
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
        let reached_map = Self::reached_json(&names, &reached);
        Ok(json!({
            "bodies": parts,
            "progress": {
                "converged": reply.converged,
                "residual_n": reply.residual_n,
                "newton_steps": reply.newton_steps,
                "retries": reply.retries,
                "bisections": reply.bisections,
                "target_fraction": reply.target_fraction,
                "seconds": reply.seconds,
                "start": if self.start.is_some() { "given" } else { "stored" },
                "reached": reached_map,
            },
            "geometry": geometry,
            "solver": solver_json(
                &reply.backend,
                self.backend.as_deref(),
                near_m,
                min_gap_m,
                &solver_config,
                &problem.contact,
            ),
            "warnings": warnings,
        }))
    }

    fn attachment_groups(
        &self,
        names: &[&String],
        objects: &[Object],
    ) -> Result<Vec<kata_physics::AttachmentGroup>, String> {
        let mut attachments: Vec<kata_physics::AttachmentGroup> = self
            .seams
            .iter()
            .map(|s| s.group(names, objects))
            .collect::<Result<_, _>>()?;
        for spec in &self.attachments {
            attachments.extend(spec.lower(names, objects)?);
        }
        Ok(attachments)
    }

    fn unpack_positions(reply: &kata_physics::Reply, objects: &[Object]) -> Vec<Vec<DVec3>> {
        reply
            .positions
            .iter()
            .zip(objects)
            .map(|(solved, object)| {
                (0..object.start.len())
                    .map(|i| match (&object.pinned_target, object.solver_points[i]) {
                        (Some(welded), Some(s)) => object.target[i] + DVec3::from(solved[s]) - welded[s],
                        (Some(_), None) => object.target[i],
                        (None, s) => s.map_or(object.start[i], |s| DVec3::from(solved[s])),
                    })
                    .collect()
            })
            .collect()
    }

    fn reached_json<'a>(names: &[&'a String], reached: &[Option<audit::Reached>]) -> BTreeMap<&'a String, Value> {
        names
            .iter()
            .zip(reached)
            .filter_map(|(name, miss)| {
                miss.as_ref().map(|entry| {
                    let record = entry.point_id.map_or_else(
                        || json!({"max_m": entry.max_m, "interior": entry.interior}),
                        |id| json!({"max_m": entry.max_m, "point_id": id}),
                    );
                    (*name, record)
                })
            })
            .collect()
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
        if !self.gravity.iter().all(|v| v.is_finite()) {
            return Err(Error::Input("gravity must be finite".into()));
        }
        if self.threads == Some(0) {
            return Err(Error::Input("threads must be at least 1".into()));
        }
        if self.continuation_steps == Some(0) {
            return Err(Error::Input("continuation_steps must be at least 1".into()));
        }
        Ok(())
    }

    /// Each body as Kata audits it and as the solver solves it, with notes for the receipt.
    fn prepare(
        &self,
        meshes: &BTreeMap<String, &Mesh>,
        volumes: &BTreeMap<String, BodyVolume>,
        names: &[&String],
        pairs: &[[u32; 2]],
        audit_pairs: &[[u32; 2]],
        default_pin: (f64, f64),
    ) -> Result<Prepared, Error> {
        if let Some(given) = &self.start
            && let Some(name) = given.keys().find(|n| !names.contains(n))
        {
            return Err(format!("start has part {name}, which is not in bodies").into());
        }
        if let Some(name) = volumes.keys().find(|n| !names.contains(n)) {
            return Err(format!("volume has part {name}, which is not in bodies").into());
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
            let vol = volumes.get(name);
            let (object, solver, note) = prepare::body(mesh, body, vol, touches, needs_faces, given, default_pin)
                .map_err(|e| format!("{name}: {e}"))?;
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

fn solver_json(
    meta: &kata_physics::BackendMeta,
    requested_backend: Option<&str>,
    near_m: f64,
    min_gap_m: f64,
    solver_config: &kata_physics::Config,
    contact: &kata_physics::ContactParams,
) -> Value {
    json!({
        "name": meta.name,
        "requested_backend": requested_backend.unwrap_or("auto"),
        "commit": meta.version,
        "adapter": ADAPTER,
        "threads": solver_config.threads,
        "near_m": near_m,
        "min_gap_m": min_gap_m,
        "attempts": solver_config.attempts,
        "halvings": solver_config.halvings,
        "timeout_s": solver_config.timeout_s,
        "pin_stiffness_n_m": solver_config.pin_stiffness_n_m,
        "pin_tolerance_m": solver_config.pin_tolerance_m,
        "step_reach_m": solver_config.step_reach_m,
        "continuation_steps": solver_config.continuation_steps,
        "max_bisections": solver_config.max_bisections,
        "min_contact_stiffness": contact.min_stiffness,
        "max_contact_stiffness": contact.max_stiffness,
        "friction_stick_slide_threshold": contact.friction_stick_slide_threshold,
        "triangle_point_enabled": contact.triangle_point_enabled,
        "edge_edge_enabled": contact.edge_edge_enabled,
    })
}
