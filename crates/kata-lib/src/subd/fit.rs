mod boundary;
mod constraints;
pub use constraints::Constraints;
mod against;
mod crossings;
pub use crossings::shapes;
mod damp;
mod fair;
mod guard;
pub(super) use guard::preserves_faces;
use guard::{Guard, StepLimit, rounded};
mod held;
use held::{Course, Leg, Stopped};
mod hinge;
mod lines;
mod meets;
mod parted;
pub use fair::{Smoothing, fair};
use lines::{Aim, HARDEST, Line, Site, Smooth, Start, TOLERANCE, View};
mod read;
pub use read::{Tolerance, read};
mod regularize;
mod report;
use report::Look;
mod separation;
mod settle;
mod twins;

use std::collections::{BTreeMap, BTreeSet};

use glam::{DMat3, DQuat, DVec3};
use kata_model::Mesh;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{
    Cage, Edge, ProbeQuery, Row, Surface, Topology, UNMARKED, apply, double, float,
    inspect::inspect_at,
    solve::{self, Term},
};
use crate::cage::polar_rotation;
use crate::mesh::boundary_loops;
use crate::project::{Projection, Projector, gpu::Batch};
use crate::topology::edge_key;
pub(super) use regularize::fair_strips;
use regularize::{barrier_edges, fair_strips_with_barriers, regularizers};
use twins::Twins;

/// One pair of representative mesh rows per reflected point pair, including self-paired midline points.
pub fn mirror_pairs(mesh: &Mesh) -> Result<Vec<(usize, usize)>, String> {
    let cage = Cage::new(mesh)?;
    let twins = Twins::new(&cage)?;
    Ok(twins
        .all()
        .iter()
        .enumerate()
        .filter(|&(i, &j)| i <= j)
        .map(|(i, &j)| (cage.first[i], cage.first[j]))
        .collect())
}

const AUTO_GPU_PROBES: usize = 16_384;
/// A step below this ends a stage.
const SETTLED_M: f64 = 1e-6;
/// The same for curves alone, as a part of the tightest tolerance.
const SETTLED: f64 = 0.25;
/// Steps in which places slide along their curves, and pulls without a start turn with the moving surface. Then both
/// hold, or a tight spot could throw one back and forth forever.
const TURNS: usize = 12;
/// Tolerance, as a part of a cage edge, at which a curve pulls as hard per edge as a target pulls per cage face.
const EVEN_PULL: f64 = 0.15;
/// Pull along a curve towards the place that belongs there, as a part of the pull onto it.
const SPACING: f64 = 0.01;
/// Pull that keeps neighbors on a curve as far apart as on the start, as a part of the first pull onto it. Without it
/// points of the cage pile up where curves beside this one tug at some of them.
const EVENLY: f64 = 0.3;
/// Part of the start that curves have to span, along each axis, to move it as a whole.
const COVERS: f64 = 0.5;
/// The same beside a target, which then corrects the rest.
const COVERS_BESIDE: f64 = 0.25;
/// Rounds of pairing the curves with the start and bringing it to them. Each looks at it from the side it ended on.
const ROUNDS: usize = 2;
const REGION_TOLERANCE_M: f64 = 5e-4;
/// Part of an edge within which a place counts as on the mirror plane.
const MIDDLE: f64 = 1e-3;
/// Part of the way from the cage to its nearest place on the target that this place has to have to the cage as well.
const PARTNER: f64 = 0.5;
/// How often the pull to a target is made at most, each time with more faces free where it passed through itself.
const PARTINGS: usize = 3;
/// Edges of the cage over which a target lets go towards its end, and the part of its pull that is left there.
const LET_GO: f64 = 4.;
const LOOSEST: f64 = 1e-3;
/// How much further than the nearest place, and than an edge of the cage, one that faces the same way may be.
const AROUND: f64 = 4.;
/// Fairing beside a target that a region multiplies where the stage has none. Found by eye on the head of a game with its
/// facets: with 0.3 of it some still show on the skull. From there on it also draws out the corners of the lips, so small
/// forms want less.
const LAID_FAIR: f64 = 0.1;
/// Part of that where no region says anything: enough to keep a smooth target smooth where curves pulled the rows apart.
/// A third of it leaves grooves, and ten times as much softens lips.
const SMOOTH: f64 = 0.01;
/// Tolerance of a feature region as a part of the general one.
const FEATURE: f64 = 0.3;

#[derive(Default, Clone, Copy, PartialEq, Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
enum Backend {
    #[default]
    Auto,
    Cpu,
    Gpu,
}

#[derive(Deserialize, Serialize, Clone)]
#[serde(default, deny_unknown_fields)]
pub struct Stage {
    pub level: u32,
    iterations: usize,
    /// Where a stage does not say, beside a target a standard one.
    fair: Option<f64>,
    hinge: f64,
    bend: f64,
    stretch: f64,
    tangent: f64,
    step_m: f64,
    huber_m: f64,
}

impl Default for Stage {
    fn default() -> Self {
        Self {
            level: 2,
            iterations: 8,
            fair: None,
            hinge: 0.,
            bend: 0.01,
            stretch: 0.002,
            tangent: 0.04,
            step_m: 0.003,
            huber_m: 0.002,
        }
    }
}

#[derive(Deserialize, Serialize, Default)]
#[serde(default, deny_unknown_fields)]
struct Region {
    fair: Option<f64>,
    target: Option<String>,
    feature: Option<bool>,
    weight: Option<f64>,
    tolerance_m: Option<f64>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Slide {
    vertices: Vec<usize>,
    direction: Option<[f64; 3]>,
    normal: Option<[f64; 3]>,
}

#[derive(Deserialize, Serialize, Default)]
#[serde(default, deny_unknown_fields)]
pub struct Settings {
    separate: Option<separation::Separation>,
    coverage: Option<super::coverage::Coverage>,
    backend: Backend,
    stages: Option<Vec<Stage>>,
    regions: BTreeMap<String, Region>,
    feature_regions: BTreeSet<String>,
    curves: BTreeMap<String, lines::Spec>,
    /// Paired same-mesh limit-curve contact constraints (`seal` / `clear`).
    meets: Vec<meets::Spec>,
    /// Limit positions for chosen cage vertices: `(vertex, [x, y, z])`.
    points: Vec<(usize, [f64; 3])>,
    fixed: Vec<usize>,
    boundary_locks: BTreeMap<String, boundary::Spec>,
    slides: Vec<Slide>,
    reach_m: Option<f64>,
    /// Pull both sides of a cage that is the same on both sides of x = 0 alike.
    mirror: bool,
    /// Factor on the size of the start before the pull.
    size: Option<f64>,
    /// Distance to allow where a curve or region does not say.
    tolerance_m: Option<f64>,
    feature_m: Option<f64>,
    /// Reduce residuals after pulling by curves and points.
    settle: bool,
    details: bool,
}

impl Settings {
    fn guided(&self) -> bool {
        !self.curves.is_empty() || !self.points.is_empty() || !self.meets.is_empty()
    }

    /// The given stages, or defaults that keep curves alone smoother than a dense target, which shows its own shape.
    fn schedule(&self, target: bool) -> Vec<Stage> {
        self.stages.clone().unwrap_or_else(|| {
            let smooth = Stage {
                level: 1,
                iterations: 5,
                bend: 0.3,
                stretch: 0.05,
                tangent: 0.2,
                ..Stage::default()
            };
            if target && !self.guided() {
                vec![smooth, Stage::default()]
            } else if target {
                // Far from the curves the start still has some way to go, in steps that a tight spot shortens.
                let long = |stage: Stage| Stage {
                    iterations: 4 * stage.iterations,
                    ..stage
                };
                vec![smooth, long(Stage::default())]
            } else {
                vec![Stage {
                    level: 2,
                    iterations: 32,
                    bend: 1.,
                    stretch: 0.01,
                    tangent: Stage::default().tangent,
                    ..smooth
                }]
            }
        })
    }
}

fn outer(v: DVec3) -> DMat3 {
    DMat3::from_cols(v * v.x, v * v.y, v * v.z)
}

impl Settings {
    fn motion(&self, cage: &Cage) -> Result<Vec<DMat3>, String> {
        let mut free = vec![DMat3::IDENTITY; cage.first.len()];
        for slide in &self.slides {
            let axis = slide.axis()?;
            let p = outer(axis);
            for i in cage.controls(&slide.vertices)? {
                if free[i] != DMat3::IDENTITY {
                    return Err(format!("multiple slides on vertex {}", cage.first[i]));
                }
                free[i] = if slide.direction.is_some() {
                    p
                } else {
                    DMat3::IDENTITY - p
                };
            }
        }
        for i in cage.controls(&self.fixed)? {
            free[i] = DMat3::ZERO;
        }
        Ok(free)
    }

    /// Whether a part of the cage has to stay where it is.
    fn held(&self) -> bool {
        self.reach_m.is_some() || !self.fixed.is_empty() || !self.slides.is_empty() || !self.boundary_locks.is_empty()
    }

    fn validate(&self, cage: &Cage, stages: &[Stage]) -> Result<(), String> {
        if stages.is_empty() {
            return Err("give at least one stage".into());
        }
        if self
            .size
            .is_some_and(|size| !size.is_finite() || size <= 0. || self.reach_m.is_some() || !self.slides.is_empty())
        {
            return Err("size must be positive and finite. Give it without reach_m and slides".into());
        }
        for s in stages {
            if s.iterations == 0
                || s.step_m <= 0.
                || s.huber_m <= 0.
                || s.fair.is_some_and(|fair| fair < 0.)
                || s.hinge < 0.
                || s.bend < 0.
                || s.stretch < 0.
                || !(0.0..=1.0).contains(&s.tangent)
            {
                return Err(
                    "positive iterations, step_m, huber_m, nonnegative fair/hinge/bend/stretch and tangent in [0,1] required"
                        .into(),
                );
            }
        }
        for (name, rule) in &self.regions {
            if rule.fair.is_some_and(|fair| !fair.is_finite() || fair < 0.) {
                return Err(format!("{name}: fair must be finite and nonnegative"));
            }
            if !cage.regions.contains_key(name) && *name != cage.unmarked() {
                return Err(format!(
                    "no cage region {name}, available: {:?}, and {} for the faces without one",
                    cage.regions.keys(),
                    cage.unmarked()
                ));
            }
        }
        Ok(())
    }
}

struct Patch {
    name: String,
    tolerance: f64,
    weight: f64,
    projector: usize,
}

struct PointGoal {
    control: usize,
    goal: DVec3,
    tolerance: f64,
    pull: f64,
}

impl PointGoal {
    fn resolve(cage: &Cage, settings: &Settings, edges: &[f64], edge: f64) -> Result<Vec<Self>, String> {
        let mut seen = BTreeSet::new();
        settings
            .points
            .iter()
            .map(|&(vertex, xyz)| {
                let control = cage.controls(&[vertex])?[0];
                let id = cage.point_ids[control];
                let goal = DVec3::from(xyz);
                if !goal.as_vec3().is_finite() {
                    return Err(format!("point {id} needs a finite goal in mesh coordinates"));
                }
                if !seen.insert(control) {
                    return Err(format!("duplicate limit point goal on point {id}"));
                }
                if edges[control] == 0. {
                    return Err(format!("point {id} needs an incident edge of positive length"));
                }
                let tolerance = settings.tolerance_m.unwrap_or(edges[control] * TOLERANCE);
                Ok(Self {
                    control,
                    goal,
                    tolerance,
                    pull: pull_weight(edge, tolerance),
                })
            })
            .collect()
    }
}

fn pull_weight(edge: f64, tolerance: f64) -> f64 {
    (EVEN_PULL * edge / tolerance).powi(2).min(HARDEST)
}

struct Goal<'a> {
    cage: &'a Cage,
    /// Mean length of an edge of the start, and of the edges at each control.
    edge: f64,
    edges: Vec<f64>,
    settings: &'a Settings,
    stages: Vec<Stage>,
    patches: Vec<Patch>,
    owner: Vec<usize>,
    /// Empty without a target surface.
    targets: Vec<Projector>,
    /// Edges where the target ends. Only curves need them.
    rims: Vec<[DVec3; 2]>,
    lines: Vec<Line<'a>>,
    meet_chains: Vec<(Vec<usize>, Vec<usize>)>,
    point_goals: Vec<PointGoal>,
    /// Per-control compliance (`1 - stiffness`) in `[0, 1]`. At 0 the control is held in the pull. Another one is free
    /// there, and keeps that part of its move afterwards.
    compliance: Vec<f64>,
    /// Valence of each interior pole touched by just one chain.
    lone_poles: BTreeMap<usize, usize>,
    /// Edges across which the move may turn: the starts of folds.
    folds: BTreeSet<Edge>,
    /// For each control the one on the other side, when both sides are pulled alike.
    twins: Option<Twins>,
    locks: boundary::Locks,
    free: Vec<DMat3>,
    /// Probes that lay between two walls of the target before the pull, with a triangle of each wall.
    torn: Vec<(usize, [usize; 2])>,
    /// Where curves lie on the wrong side of a thin part of the target.
    slipped: Vec<against::Slip>,
    /// Lines that lie there with most of their length.
    behind: Vec<usize>,
    /// Where separate pieces of a target run through one another.
    seams: Vec<[DVec3; 2]>,
    /// Faces pulled by a target out of reach of hard constraints.
    free_faces: crossings::Triangles,
    /// Faces that the target lets go of.
    parted: BTreeSet<usize>,
    /// Whether on some face at least half of the probes with a place on the target were torn.
    adrift: bool,
    /// For each cage face whether it lies beside a hard constraint.
    constrained: Vec<bool>,
    /// The start as a whole brought to its curves. The pull goes from here.
    rest: Vec<DVec3>,
    whole: Whole,
    /// For each line, how its points move along the curve to meet the curves they cross.
    pins: Vec<Smooth>,
}

/// How a face of the cage lies to the target, in the order in which one sample of it outdoes another.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Lie {
    /// The target has nothing for it.
    Beside,
    /// All that it has places for could go to either of two walls, so nothing pulls it, not even its own shape.
    Between,
    On,
}

/// How the start moved as a whole.
struct Whole {
    size: f64,
    turn: DMat3,
    shift: DVec3,
    /// Why it kept its place, where it did.
    kept: Option<&'static str>,
}

impl Whole {
    const fn still(why: &'static str) -> Self {
        Self {
            size: 1.,
            turn: DMat3::IDENTITY,
            shift: DVec3::ZERO,
            kept: Some(why),
        }
    }

    fn apply(&self, p: DVec3) -> DVec3 {
        self.turn * p * self.size + self.shift
    }

    /// The turn in degrees.
    fn angle(&self) -> f64 {
        let spin = DQuat::from_mat3(&self.turn);
        2. * spin.xyz().length().atan2(spin.w.abs()).to_degrees()
    }
}

impl<'a> Goal<'a> {
    fn new(cage: &'a Cage, target: Option<&Mesh>, settings: &'a Settings) -> Result<Self, String> {
        Self::with_stiffness(cage, None, target, settings)
    }

    fn with_stiffness(
        cage: &'a Cage,
        stiffness: Option<&[f32]>,
        target: Option<&Mesh>,
        settings: &'a Settings,
    ) -> Result<Self, String> {
        if settings.tolerance_m.is_some_and(|m| !m.is_finite() || m <= 0.) {
            return Err("tolerance_m must be positive".into());
        }
        let stages = settings.schedule(target.is_some());
        settings.validate(cage, &stages)?;
        let lines = settings
            .curves
            .iter()
            .map(|(name, spec)| Line::new(name, spec, cage))
            .collect::<Result<Vec<_>, _>>()?;
        let meet_chains = meets::resolve_chains(&settings.meets, cage)?;
        let mut folds = BTreeSet::new();
        for (line, _) in lines.iter().zip(settings.curves.values()).filter(|(_, spec)| spec.fold) {
            let Start::Chain(chain) = &line.start else {
                return Err(format!(
                    "curve {}: a fold runs along cage edges, so its start must be a chain of cage points",
                    line.name
                ));
            };
            folds.extend(chain.windows(2).map(|e| edge_key(e[0], e[1])));
        }
        let mut max_stiff = vec![0.0_f64; cage.first.len()];
        if let Some(stiff) = stiffness {
            for (v, &s) in stiff.iter().enumerate() {
                let c = cage.column[v];
                max_stiff[c] = max_stiff[c].max(f64::from(s));
            }
        }
        let compliance: Vec<f64> = max_stiff.iter().map(|&s| (1.0 - s).clamp(0.0, 1.0)).collect();
        let twins = settings.mirror.then(|| Twins::new(cage)).transpose()?;
        let mut free = settings.motion(cage)?;
        for (slot, &c) in free.iter_mut().zip(&compliance) {
            if c == 0.0 {
                *slot = DMat3::ZERO;
            }
        }
        if let Some(twins) = &twins {
            twins.share_edges(&mut folds);
            twins.share(&mut free);
        }
        let edge = cage.mean_edge();
        let edges = cage.edges_at();
        let point_goals = PointGoal::resolve(cage, settings, &edges, edge)?;
        let lone_poles = Self::lone_poles(cage, &lines, twins.as_ref())?;
        let mut goal = Self {
            cage,
            edge,
            edges,
            settings,
            stages,
            patches: Vec::new(),
            owner: Vec::new(),
            targets: Vec::new(),
            rims: Vec::new(),
            lines,
            meet_chains,
            point_goals,
            compliance,
            lone_poles,
            folds,
            twins,
            locks: boundary::Locks::default(),
            free,
            torn: Vec::new(),
            slipped: Vec::new(),
            behind: Vec::new(),
            seams: Vec::new(),
            free_faces: crossings::Triangles::default(),
            parted: BTreeSet::new(),
            adrift: false,
            constrained: Vec::new(),
            rest: cage.positions.clone(),
            whole: Whole::still("it is compared as it is"),
            pins: Vec::new(),
        };
        goal.pins = goal.spread(&goal.sample(1)?);
        if let Some(reach) = settings.reach_m {
            goal.confine(reach)?;
        }
        goal.locks = boundary::Locks::resolve(&settings.boundary_locks, cage, goal.twins.as_ref(), &mut goal.free)?;
        goal.constrained = goal.beside_constraints(&[], guard::TIGHT);
        if let Some(target) = target {
            goal.cover(target)?;
        } else if !settings.guided() {
            return Err("give a target surface, curves or limit point goals".into());
        } else if settings.regions.values().any(|rule| {
            rule.target.is_some() || rule.feature.is_some() || rule.weight.is_some() || rule.tolerance_m.is_some()
        }) || !settings.feature_regions.is_empty()
            || settings.coverage.is_some()
        {
            return Err(
                "regions, feature_regions and coverage compare with a target surface; give one or remove them".into(),
            );
        }
        Ok(goal)
    }

    fn lone_poles(cage: &Cage, lines: &[Line], twins: Option<&Twins>) -> Result<BTreeMap<usize, usize>, String> {
        let mut touches = vec![0_usize; cage.first.len()];
        for line in lines {
            if let Start::Chain(chain) = &line.start {
                let unique: BTreeSet<_> = chain.iter().copied().collect();
                for &c in &unique {
                    touches[c] += 1;
                }
                if let Some(twins) = twins {
                    let mirrored: BTreeSet<_> = unique.iter().map(|&c| twins.of(c)).collect();
                    if mirrored != unique {
                        for c in mirrored {
                            touches[c] += 1;
                        }
                    }
                }
            }
        }
        if !touches.contains(&1) {
            return Ok(BTreeMap::new());
        }
        let topo = Topology::new(&cage.base(Vec::new(), false))?;
        Ok(topo
            .rings
            .iter()
            .enumerate()
            .filter_map(|(c, ring)| {
                let valence = ring.neighbors.len();
                (touches[c] == 1 && ring.boundary.is_empty() && valence != 4).then_some((c, valence))
            })
            .collect())
    }

    /// Anchor point for scaling free controls when `fixed` is also set: centroid of fixed controls
    /// bordering free controls (falling back to all fixed controls), on `x = 0` when mirrored.
    fn fixed_anchor(&self) -> DVec3 {
        let is_fixed = |i: usize| self.free[i] == DMat3::ZERO;
        let mut border = BTreeSet::new();
        for (a, b) in self.cage.edges() {
            if is_fixed(a) && !is_fixed(b) {
                border.insert(a);
            } else if is_fixed(b) && !is_fixed(a) {
                border.insert(b);
            }
        }
        if border.is_empty() {
            border.extend((0..self.free.len()).filter(|&i| is_fixed(i)));
        }
        if border.is_empty() {
            border.extend(0..self.free.len());
        }
        let mut anchor = border.iter().map(|&i| self.cage.positions[i]).sum::<DVec3>() / border.len() as f64;
        if self.twins.is_some() {
            anchor.x = 0.;
        }
        anchor
    }

    /// Hold every control further than `reach` from the curves or pinned points, walking over the start.
    fn confine(&mut self, reach: f64) -> Result<(), String> {
        if !self.settings.guided() || !reach.is_finite() || reach <= 0. {
            return Err(
                "reach_m limits how far curves or points move the cage; give curves or points and a positive distance"
                    .into(),
            );
        }
        let x = &self.cage.positions;
        let far = self.distances(&self.sites(&self.sample(1)?, x)?);
        for (free, d) in self.free.iter_mut().zip(&far) {
            if *d > reach {
                *free = DMat3::ZERO;
            }
        }
        if self.free.iter().all(|m| *m == DMat3::ZERO) {
            return Err(format!(
                "no cage point is free to move within reach_m {reach}; cage edges are {:.4} m long on average",
                self.edge
            ));
        }
        Ok(())
    }

    /// Way over the start from each control to the nearest curve or pinned limit point.
    fn distances(&self, sites: &[Site]) -> Vec<f64> {
        let x = &self.cage.positions;
        let mut from: Vec<_> = sites
            .iter()
            .flat_map(|site| {
                let p = apply(&site.row, x);
                site.row
                    .iter()
                    .filter(|c| c.1 != 0.)
                    .map(move |&(i, _)| (i, x[i].distance(p)))
            })
            .collect();
        from.extend(self.point_goals.iter().map(|point| (point.control, 0.)));
        if let Some(twins) = &self.twins {
            from.extend(from.clone().into_iter().map(|(i, d)| (twins.of(i), d)));
        }
        self.cage.distances(&from)
    }

    fn region_feature(&self, name: &str) -> Option<bool> {
        self.settings
            .regions
            .get(name)
            .and_then(|rule| rule.feature)
            .or_else(|| self.settings.feature_regions.contains(name).then_some(true))
    }

    fn has_cover_rule(&self, name: &str) -> bool {
        self.settings.feature_regions.contains(name)
            || self.settings.regions.get(name).is_some_and(|rule| {
                rule.feature.is_some() || rule.tolerance_m.is_some() || rule.weight.is_some() || rule.target.is_some()
            })
    }

    /// Resolve a region's effective target-fit settings, inheriting unspecified fields from its mirrored twin region.
    fn resolve_region_cover(
        &self,
        name: &str,
        twin_names: &[&String],
        target: &Mesh,
        coarse: f64,
        fine: f64,
    ) -> Result<(f64, f64, Option<String>), String> {
        let rule = self.settings.regions.get(name);
        let explicit_feature = self.region_feature(name);
        let explicit_tol = rule.and_then(|r| r.tolerance_m);
        let explicit_weight = rule.and_then(|r| r.weight);
        let explicit_target = rule.and_then(|r| r.target.clone());

        let twin_feature = if explicit_feature.is_none() && explicit_tol.is_none_or(|t| t < coarse) {
            twin_names
                .iter()
                .filter_map(|twin| self.region_feature(twin))
                .reduce(|acc, f| acc || f)
        } else {
            None
        };
        let feature = explicit_feature.or(twin_feature).unwrap_or(false);

        let tolerance = explicit_tol
            .or_else(|| {
                twin_names
                    .iter()
                    .filter_map(|twin| self.settings.regions.get(*twin).and_then(|r| r.tolerance_m))
                    .filter(|&t| !feature || t < coarse)
                    .reduce(f64::min)
            })
            .unwrap_or(if feature { fine } else { coarse });

        let weight = explicit_weight
            .or_else(|| {
                let mut twin_weights = twin_names
                    .iter()
                    .filter_map(|twin| self.settings.regions.get(*twin).and_then(|r| r.weight));
                let first = twin_weights.next()?;
                Some(twin_weights.fold(first, |acc, w| if acc == 0. || w == 0. { 0. } else { acc.max(w) }))
            })
            .unwrap_or(if feature { 4. } else { 1. });

        if tolerance <= 0. || feature && tolerance >= coarse || weight < 0. {
            return Err(format!(
                "{name}: use positive tolerance_m (features below global tolerance), nonnegative weight"
            ));
        }

        let region_target = explicit_target.or_else(|| {
            twin_names
                .iter()
                .filter_map(|twin| self.settings.regions.get(*twin).and_then(|r| r.target.as_deref()))
                .find_map(|t| mirror_target_region(target, t))
        });

        Ok((tolerance, weight, region_target))
    }

    /// Pair the faces of the cage with the target surface.
    fn cover(&mut self, target: &Mesh) -> Result<(), String> {
        target.validate()?;
        let (cage, settings) = (self.cage, self.settings);
        let coarse = settings.tolerance_m.unwrap_or(REGION_TOLERANCE_M);
        let fine = settings.feature_m.unwrap_or(coarse * FEATURE);
        if !(0. < fine && fine < coarse) {
            return Err("require positive tolerance_m, and feature_m below it (meters)".into());
        }
        let face_twins = self.twins.as_ref().map(|twins| twins.face_twins(cage));
        let mut by_faces: BTreeMap<&BTreeSet<usize>, Vec<&String>> = BTreeMap::new();
        let mut has_unilateral_cover = vec![false; cage.faces.len()];
        if let Some(ft) = &face_twins {
            for (name, faces) in &cage.regions {
                by_faces.entry(faces).or_default().push(name);
                let bilateral = faces.iter().all(|&f| ft[f].is_some_and(|mf| faces.contains(&mf)));
                if !bilateral && self.has_cover_rule(name) {
                    for &f in faces {
                        has_unilateral_cover[f] = true;
                    }
                }
            }
        }
        let unmarked = (cage.unmarked(), BTreeSet::new());
        let mut patches = Vec::<Patch>::new();
        let mut owner = vec![0; cage.faces.len()];
        let mut targets = vec![Projector::new(target, None)?];
        let mut selected = BTreeMap::<String, usize>::new();
        let mut projector_for = |region: Option<&str>| -> Result<usize, String> {
            let Some(region) = region else {
                return Ok(0);
            };
            if let Some(&idx) = selected.get(region) {
                return Ok(idx);
            }
            let idx = targets.len();
            targets.push(target_part(target, region)?);
            selected.insert(region.to_owned(), idx);
            Ok(idx)
        };
        // The faces without a region come first: every face starts there, and any region takes it over.
        for (name, faces) in std::iter::once((&unmarked.0, &unmarked.1)).chain(&cage.regions) {
            let mirrored = face_twins
                .as_ref()
                .filter(|_| !faces.is_empty())
                .and_then(|ft| faces.iter().map(|&f| ft[f]).collect::<Option<BTreeSet<usize>>>());
            let is_bilateral = mirrored.as_ref().is_none_or(|m| m == faces);
            let twin_names = if is_bilateral {
                &[][..]
            } else {
                mirrored
                    .as_ref()
                    .and_then(|m| by_faces.get(m))
                    .map_or(&[][..], Vec::as_slice)
            };
            let (tolerance, weight, region_target) =
                self.resolve_region_cover(name, twin_names, target, coarse, fine)?;
            let projector = projector_for(region_target.as_deref())?;
            let patch_idx = patches.len();
            patches.push(Patch {
                name: name.clone(),
                tolerance,
                weight,
                projector,
            });
            claim_faces(&mut owner, &patches, patch_idx, faces.iter().copied());
            if !is_bilateral
                && twin_names.is_empty()
                && let Some(mirrored) = mirrored
            {
                let extra: Vec<usize> = mirrored
                    .into_iter()
                    .filter(|&mf| !faces.contains(&mf) && !has_unilateral_cover[mf])
                    .collect();
                if !extra.is_empty() {
                    let mirror_target = region_target.as_deref().and_then(|t| mirror_target_region(target, t));
                    let mirror_proj = projector_for(mirror_target.as_deref())?;
                    let mirror_idx = if mirror_proj == projector {
                        patch_idx
                    } else {
                        let idx = patches.len();
                        patches.push(Patch {
                            name: format!("{name} (mirror)"),
                            tolerance,
                            weight,
                            projector: mirror_proj,
                        });
                        idx
                    };
                    claim_faces(&mut owner, &patches, mirror_idx, extra);
                }
            }
        }
        self.patches = patches;
        self.owner = owner;
        self.targets = targets;
        if !self.lines.is_empty() {
            self.rims = rims(target);
        }
        Ok(())
    }

    fn is_held(&self) -> bool {
        self.settings.held() || self.compliance.contains(&0.)
    }

    fn sample(&self, level: u32) -> Result<Grid, String> {
        let mut chains: Vec<_> = self.lines.iter().filter_map(Line::cage_chain).collect();
        let meet_chain_start = chains.len();
        for (a, b) in &self.meet_chains {
            chains.push(a.clone());
            chains.push(b.clone());
        }
        let surface = self.cage.surface(level, chains, false)?;
        let mut masses = BTreeMap::new();
        if !self.targets.is_empty() {
            let mut count = vec![0; self.cage.faces.len()];
            for &id in &surface.parents {
                count[id] += 1;
            }
            for (face, &id) in surface.faces.iter().zip(&surface.parents) {
                let owner = self.owner[id];
                for &i in face {
                    let m = masses.entry((owner, i)).or_insert((0., id));
                    m.0 += 0.25 / f64::from(count[id]);
                }
            }
        }
        // One unit of fit energy per original polygon, regardless of
        // tessellation or how narrow a support loop is.
        let probes = masses
            .into_iter()
            .map(|((patch, sample), (mass, polygon))| Probe {
                sample,
                patch,
                polygon,
                weight: mass * self.patches[patch].weight,
            })
            .collect();
        Ok(Grid {
            surface,
            original: None,
            level,
            probes,
            meet_chain_start,
        })
    }

    /// Places of the curves on the surface, those without a start at the nearest one with the cage at `near`.
    fn sites(&self, grid: &Grid, near: &[DVec3]) -> Result<Vec<Site>, String> {
        let mut out = self.paired(grid)?;
        self.look_up(grid, near, &mut out, |start| matches!(start, Start::Nearest))?;
        self.weigh(&mut out);
        for slip in &self.slipped {
            let on = slip.homes[0].min(slip.homes[1])..=slip.homes[0].max(slip.homes[1]);
            let there = out
                .iter_mut()
                .filter(|site| site.line == slip.line && on.contains(&site.home));
            there.for_each(Site::release);
        }
        Ok(out)
    }

    /// How far the surface may stay from a curve at a place.
    fn tolerance(&self, line: &Line, row: &Row) -> f64 {
        let given = line.given_m().or(self.settings.tolerance_m);
        given.unwrap_or_else(|| self.edge_at(row) * TOLERANCE)
    }

    /// Say at each site how far the surface may stay from the curve, and so how strongly it is pulled there.
    fn weigh(&self, sites: &mut [Site]) {
        let edge = self.edge * self.whole.size;
        for site in sites {
            site.tolerance = self.tolerance(&self.lines[site.line], &site.row);
            site.pull = pull_weight(edge, site.tolerance);
            if site.end_control.is_some_and(|c| self.lone_poles.contains_key(&c)) {
                site.weight = site.anchor_weight();
            }
        }
    }

    /// Add places for the lines with such a start, each at the nearest one with the cage at `x`.
    fn look_up(&self, grid: &Grid, x: &[DVec3], out: &mut Vec<Site>, such: fn(&Start) -> bool) -> Result<(), String> {
        if self.lines.iter().any(|line| such(&line.start)) {
            let view = View::from_positions(&grid.surface, x, grid.source_positions(x))?;
            for (i, line) in self.lines.iter().enumerate().filter(|(_, line)| such(&line.start)) {
                // A drawn line is as large as the start, a goal as large as what comes out.
                let drawn = matches!(line.start, Start::Drawn(..));
                let edge = if drawn { self.edge } else { self.edge * self.whole.size };
                out.extend(line.upon(i, edge, grid.level, &view, &self.rest)?);
            }
        }
        Ok(())
    }

    /// Places of the curves that have a line on the start. Each depends on that line only, whatever another one does.
    fn paired(&self, grid: &Grid) -> Result<Vec<Site>, String> {
        let mut edge_faces = BTreeMap::<Edge, Vec<usize>>::new();
        if self.lines.iter().any(|line| matches!(line.start, Start::Chain(_))) {
            for (f, face) in self.cage.faces.iter().enumerate() {
                for k in 0..face.len() {
                    edge_faces
                        .entry(edge_key(face[k], face[(k + 1) % face.len()]))
                        .or_default()
                        .push(f);
                }
            }
        }
        let mut samples = grid.surface.chains.iter();
        let mut out = Vec::new();
        for (i, line) in self.lines.iter().enumerate() {
            if let Start::Chain(chain) = &line.start {
                let samples = samples.next().expect("one for each chain");
                out.extend(line.along(i, chain, samples, grid, &edge_faces, &self.rest, &self.pins[i]));
            }
        }
        self.look_up(grid, &self.cage.positions, &mut out, |start| {
            matches!(start, Start::Drawn(..))
        })?;
        self.weigh(&mut out);
        Ok(out)
    }

    fn initial(&self) -> Result<Vec<DVec3>, String> {
        // Shrinking the distance between rigid rims without shrinking their widths can swap them.
        // Start the whole cage in the bind frame and let the solver fit the scaled rest lengths.
        let rigid_pair = self.twins.is_some()
            && self
                .settings
                .boundary_locks
                .values()
                .any(|spec| spec.mode == boundary::Mode::Rigid);
        let mut x = if self.settings.size.is_some() && (rigid_pair || !self.settings.fixed.is_empty()) {
            self.cage.positions.clone()
        } else {
            self.rest.clone()
        };
        self.project_from_start(&mut x)?;
        Ok(x)
    }

    /// Where curves without a start look for their places: the start, pulled by the others.
    fn near(&self, grid: &Grid) -> Result<Vec<DVec3>, String> {
        let mut near = self.initial()?;
        let paired = self.paired(grid)?;
        if (!paired.is_empty() || !self.point_goals.is_empty())
            && self.lines.iter().any(|line| matches!(line.start, Start::Nearest))
        {
            self.optimize(
                None,
                &self.settings.schedule(false)[0],
                (grid, grid),
                &paired,
                &mut near,
                false,
            )?;
        }
        Ok(near)
    }

    /// Bring the start as a whole to its curves, so that parts without a curve keep in proportion.
    /// Where they cover a smaller part of it than `least` along an axis it stays.
    fn bring(&mut self, least: f64) -> Result<(), String> {
        let grid = self.sample(1)?;
        for _ in 0..ROUNDS {
            self.whole = self.place(&self.paired(&grid)?, least);
            self.rest = self.cage.positions.iter().map(|&p| self.whole.apply(p)).collect();
            self.pins = self.spread(&grid);
        }
        for point in &mut self.point_goals {
            if self.settings.tolerance_m.is_none() {
                point.tolerance *= self.whole.size;
            }
            point.pull = pull_weight(self.edge * self.whole.size, point.tolerance);
        }
        if let Some(twins) = &self.twins {
            twins.even(&mut self.rest, &self.free);
        }
        Ok(())
    }

    /// The size, turn and shift that bring the start nearest to its curves.
    fn place(&self, sites: &[Site], least: f64) -> Whole {
        if self.is_held() {
            if let Some(size) = self.settings.size {
                let anchor = self.fixed_anchor();
                return Whole {
                    size,
                    turn: DMat3::IDENTITY,
                    shift: anchor * (1. - size),
                    kept: Some("fixed holds a part of it"),
                };
            }
            if !self.settings.boundary_locks.is_empty() {
                return Whole::still("boundary locks hold a part of it");
            }
            if !self.settings.held() {
                return Whole::still("stiffness holds a part of it");
            }
            return Whole::still("fixed, slides or reach_m hold a part of it");
        }
        if sites.is_empty() {
            if let Some(size) = self.settings.size {
                let center = self.cage.positions.iter().sum::<DVec3>() / self.cage.positions.len() as f64;
                return Whole {
                    size,
                    turn: DMat3::IDENTITY,
                    shift: center * (1. - size),
                    kept: Some("no curve says where it lies on the start"),
                };
            }
            return Whole::still("no curve says where it lies on the start");
        }
        let mut count = vec![0.; self.lines.len()];
        for site in sites {
            count[site.line] += site.weight;
        }
        let mut pairs = Vec::new();
        for site in sites {
            let line = &self.lines[site.line];
            let (p, q) = (apply(&site.row, &self.cage.positions), line.station(site.home));
            let weight = line.length() * site.weight / count[site.line];
            pairs.push((p, q, weight));
            // A place on x = 0 is its own image and counts once.
            if self.twins.is_some() && self.beside(p) {
                pairs.push((twins::flip(p), twins::flip(q), weight));
            }
        }
        let total: f64 = pairs.iter().map(|k| k.2).sum();
        let from = pairs.iter().map(|k| k.0 * k.2).sum::<DVec3>() / total;
        let to = pairs.iter().map(|k| k.1 * k.2).sum::<DVec3>() / total;
        let extent = |points: &mut dyn Iterator<Item = DVec3>| {
            let ends = points.fold([DVec3::INFINITY, DVec3::NEG_INFINITY], |e, p| {
                [e[0].min(p), e[1].max(p)]
            });
            (ends[1] - ends[0]).to_array()
        };
        let whole = extent(&mut self.cage.positions.iter().copied());
        let spanned = extent(&mut pairs.iter().map(|k| k.0));
        let kept = if spanned.iter().zip(whole).any(|(part, whole)| *part < least * whole) {
            Some("the curves only cover a part of it")
        } else {
            None
        };
        if kept.is_some() {
            let size = self.settings.size.unwrap_or(1.);
            return Whole {
                size,
                turn: DMat3::IDENTITY,
                shift: from * (1. - size),
                kept,
            };
        }
        let outer = |q: DVec3, p: DVec3| DMat3::from_cols(q * p.x, q * p.y, q * p.z);
        let across = pairs
            .iter()
            .map(|k| outer(k.1 - to, k.0 - from) * k.2)
            .fold(DMat3::ZERO, |a, b| a + b);
        let turn = polar_rotation(across);
        let spread: f64 = pairs.iter().map(|k| k.2 * (k.0 - from).length_squared()).sum();
        let alike: f64 = pairs.iter().map(|k| k.2 * (turn * (k.0 - from)).dot(k.1 - to)).sum();
        let size = self.settings.size.unwrap_or(alike / spread);
        Whole {
            size,
            turn,
            shift: to - turn * from * size,
            kept,
        }
    }

    /// Whether a place on the start lies beside the plane x = 0.
    fn beside(&self, p: DVec3) -> bool {
        p.x.abs() > self.edge * MIDDLE
    }

    /// Mean length of the cage edges around a place, on the start as a whole brought to its curves.
    fn edge_at(&self, row: &Row) -> f64 {
        let weight: f64 = row.iter().map(|k| k.1).sum();
        row.iter().map(|&(i, w)| w * self.edges[i]).sum::<f64>() / weight * self.whole.size
    }

    /// How the points of each chain move along its curve. Where two chains cross, both curves have the place where they
    /// meet, and the points between such places are spread as on the start.
    fn spread(&self, grid: &Grid) -> Vec<Smooth> {
        let chains: Vec<_> = self.lines.iter().map(Line::cage_chain).collect();
        let mut samples = grid.surface.chains.iter();
        let mut base = Vec::new();
        for (line, chain) in self.lines.iter().zip(&chains) {
            base.push(chain.as_ref().map_or_else(Vec::new, |chain| {
                let samples = samples.next().expect("one for each chain");
                let places: Vec<_> = samples
                    .iter()
                    .map(|&k| apply(&grid.surface.rows[k], &self.rest))
                    .collect();
                let stride = (samples.len() - 1) / (chain.len() - 1);
                line.spread(&places).into_iter().step_by(stride).collect()
            }));
        }
        let mut users = BTreeMap::<usize, Vec<(usize, usize)>>::new();
        for (i, chain) in chains.iter().enumerate() {
            let chain = chain.as_deref().unwrap_or_default();
            // A loop has its first point twice.
            let count = if self.lines[i].looped() {
                chain.len().saturating_sub(1)
            } else {
                chain.len()
            };
            for (k, &control) in chain[..count].iter().enumerate() {
                users.entry(control).or_default().push((i, k));
            }
        }
        let mut meets = vec![Vec::new(); self.lines.len()];
        for (&control, users) in users.iter().filter(|(_, users)| users.len() > 1) {
            let row = &grid.surface.rows[control];
            for &one in users {
                for &two in users.iter().filter(|two| two.0 != one.0) {
                    let station = self.crossing(&chains, &base, one, two, row);
                    meets[one.0].extend(station.map(|station| (one.1, station)));
                }
            }
        }
        let lines = self.lines.iter().zip(&base).zip(&meets);
        lines.map(|((line, base), meets)| line.pin(base, meets)).collect()
    }

    /// The station at which a curve meets another one, for the point that their chains share, at `row`. None where the chains run
    /// side by side.
    fn crossing(
        &self,
        chains: &[Option<Vec<usize>>],
        stations: &[Vec<f64>],
        (i, k): (usize, usize),
        (j, l): (usize, usize),
        row: &Row,
    ) -> Option<f64> {
        let [one, two] = [&self.lines[i], &self.lines[j]];
        let [own, other] = [i, j].map(|i| chains[i].as_deref().unwrap_or_default());
        let beside =
            |chain: &[usize], k: usize| [k.checked_sub(1), Some(k + 1)].map(|k| k.and_then(|k| chain.get(k).copied()));
        let along = beside(own, k)
            .iter()
            .flatten()
            .any(|i| beside(other, l).contains(&Some(*i)));
        (!along).then(|| {
            let apart = self.tolerance(one, row) + self.tolerance(two, row);
            one.crossing(two, [stations[i][k], stations[j][l]], apart)
        })
    }

    /// The place of the target that belongs to each probe, where there is one.
    fn correspond(&self, grid: &Grid, positions: &[DVec3]) -> Result<Vec<Option<Hit>>, String> {
        self.matched(grid, positions, self.closest(grid, positions))
    }

    /// For each probe the nearest place of the target that faces the same way, given the nearest one of all. Left out is a
    /// place that has a nearer partner on the cage, as where the target ends or a finger lies beside the next, and one
    /// on the far side of something else, as the rim of an eyelid that the cage does not have.
    fn matched(&self, grid: &Grid, positions: &[DVec3], nearest: Vec<Hit>) -> Result<Vec<Option<Hit>>, String> {
        let own = Self::own(grid, positions)?;
        let normals = grid.surface.normals(positions);
        let meet = |(probe, near): (&Probe, Hit)| {
            let (p, up) = (positions[probe.sample], normals[probe.sample]);
            let facing = up.dot(near.normal) > 0.;
            let hit = if facing {
                near
            } else {
                #[allow(clippy::cast_possible_truncation)]
                let most = AROUND.mul_add(p.distance(near.point), AROUND * self.edges_near(probe)) as f32;
                let projector = &self.targets[self.patches[probe.patch].projector];
                let hit = Hit::of(&projector.closest_aligned(float(p), up.as_vec3(), 0., most)?);
                // Behind a wall that faces the other way lies its other side, if the cage has a side for that wall as well.
                if (hit.point - p).dot(near.point - p) > 0. {
                    own.closest_aligned(float(near.point), near.normal.as_vec3(), 0., most)?;
                }
                hit
            };
            let (back, other) = own.oriented(float(hit.point));
            let gap = p.distance(hit.point);
            let nearer = f64::from(back.distance) < PARTNER.mul_add(gap, -SETTLED_M);
            // Under a lump the inner side of the fold is nearer. It cannot go there, and the lump would stay.
            let inner =
                facing && gap < self.edges_near(probe) && other.is_some_and(|n| n.as_dvec3().dot(hit.normal) < 0.);
            (!nearer || inner).then_some(hit)
        };
        Ok(grid.probes.par_iter().zip(nearest).map(meet).collect())
    }

    /// Whether the target has something for each face of the cage, and the controls of the large parts of the cage for
    /// which it has nothing, as a skull under hair and not an eye.
    fn missing(&self, grid: &Grid, hits: &[Option<Hit>]) -> (Vec<bool>, BTreeSet<usize>) {
        let mut has = vec![false; self.cage.faces.len()];
        for (probe, hit) in grid.probes.iter().zip(hits) {
            has[probe.polygon] |= hit.is_some();
        }
        let faces = || has.iter().zip(&self.cage.faces);
        let inside = self.beyond(faces().filter(|(has, _)| **has).map(|k| k.1));
        let deep = |face: &[usize]| face.iter().any(|&i| inside[i] > LET_GO * self.edge);
        // Everything without a place on the target that hangs together with a deep part.
        let hidden = || faces().filter(|(has, _)| !**has).map(|k| k.1);
        let mut large: BTreeSet<_> = hidden().filter(|face| deep(face)).flatten().copied().collect();
        loop {
            let count = large.len();
            for face in hidden() {
                if face.iter().any(|i| large.contains(i)) {
                    large.extend(face);
                }
            }
            if large.len() == count {
                return (has, large);
            }
        }
    }

    /// Way over the start from these faces to each control.
    fn beyond<'f>(&self, faces: impl Iterator<Item = &'f Vec<usize>>) -> Vec<f64> {
        self.cage
            .distances(&faces.flatten().map(|&i| (i, 0.)).collect::<Vec<_>>())
    }

    /// Part of its pull that the target keeps on each face of the cage. It lets go over the last edges before a large part
    /// that it does not have: a border that nobody sees is seldom right, and the surface goes over into the shape of the
    /// start. The edge of a small hole, as an eye, is drawn on purpose.
    fn ease(&self, grid: &Grid, hits: &[Option<Hit>]) -> Vec<f64> {
        let (has, large) = self.missing(grid, hits);
        let ends = has.iter().zip(&self.cage.faces);
        let far = self.beyond(
            ends.filter(|(has, face)| !**has && large.contains(&face[0]))
                .map(|k| k.1),
        );
        let part = |face: &Vec<usize>| {
            let mean = |of: &[f64]| face.iter().map(|&i| of[i]).sum::<f64>() / face.len() as f64;
            let way = (mean(&far) / (LET_GO * mean(&self.edges))).min(1.);
            LOOSEST.max(way * way * 2_f64.mul_add(-way, 3.))
        };
        self.cage.faces.iter().map(part).collect()
    }

    fn own(grid: &Grid, positions: &[DVec3]) -> Result<Projector, String> {
        let points: Vec<_> = positions.iter().copied().map(float).collect();
        Projector::from_triangles(&points, grid.surface.triangles()?, None)
    }

    /// Mean length of the cage edges around the face of a probe.
    fn edges_near(&self, probe: &Probe) -> f64 {
        let face = &self.cage.faces[probe.polygon];
        face.iter().map(|&i| self.edges[i]).sum::<f64>() / face.len() as f64 * self.whole.size
    }

    fn closest(&self, grid: &Grid, positions: &[DVec3]) -> Vec<Hit> {
        grid.probes
            .par_iter()
            .map(|probe| {
                let p = positions[probe.sample];
                Hit::of(&self.targets[self.patches[probe.patch].projector].oriented(float(p)))
            })
            .collect()
    }

    fn gpu_hits(&self, batch: &Batch, grid: &Grid, pos: &[DVec3]) -> Result<Vec<Hit>, String> {
        let queries = grid
            .probes
            .iter()
            .map(|probe| (float(pos[probe.sample]), self.patches[probe.patch].projector));
        Ok(batch
            .project(queries)?
            .into_iter()
            .map(|(p, n, index)| Hit {
                point: double(p),
                normal: n.as_dvec3(),
                index,
            })
            .collect())
    }

    /// What each site is pulled to with the cage at `x`, starting from the `last` answer.
    fn aims(&self, stage: &Stage, sites: &[Site], x: &[DVec3], last: Vec<Aim>, still: bool) -> Vec<Aim> {
        let mut last = last.into_iter();
        let mut out = Vec::<Aim>::with_capacity(sites.len());
        for (k, site) in sites.iter().enumerate() {
            let line = &self.lines[site.line];
            let before = k.checked_sub(1).filter(|&j| sites[j].line == site.line);
            let before = before.map(|j| [sites[j].home, out[j].station]);
            out.push(line.aim(site, x, last.next(), stage.tangent, before, still));
        }
        out
    }

    /// Terms that keep neighbors on a curve as far apart as on the start.
    fn spacings(&self, sites: &[Site], aims: &[Aim]) -> Vec<(Row, DMat3, DVec3)> {
        let pairs = sites.windows(2).zip(aims.windows(2));
        let mut terms = pairs
            .filter_map(|(s, a)| self.spacing([&s[0], &s[1]], [&a[0], &a[1]]))
            .collect();
        self.both_sides(&mut terms);
        terms
    }

    /// Add the mirror images of terms where both sides are pulled alike.
    fn both_sides(&self, terms: &mut Vec<(Row, DMat3, DVec3)>) {
        if let Some(twins) = &self.twins {
            let mut other: Vec<_> = terms.iter().map(|term| twins.image(term)).collect();
            for (one, two) in terms.iter_mut().zip(&mut other).filter(|(one, two)| one.0 == two.0) {
                // A place on x = 0 is its own image and still counts once.
                one.1 *= 0.5;
                two.1 *= 0.5;
            }
            terms.extend(other);
        }
    }

    /// A term that keeps two neighbors on a curve as far apart as on the start. Both may still slide together.
    fn spacing(&self, [a, b]: [&Site; 2], [p, q]: [&Aim; 2]) -> Option<(Row, DMat3, DVec3)> {
        if a.line != b.line || !(a.runs() && b.runs()) {
            return None;
        }
        let gap = b.home - a.home;
        let way = (q.point - p.point).normalize_or_zero() * (gap * (q.station - p.station)).signum();
        let mut row = BTreeMap::new();
        for (site, sign) in [(a, -1.), (b, 1.)] {
            for &(i, w) in &site.row {
                *row.entry(i).or_insert(0.) += if sign < 0. { -w } else { w };
            }
        }
        let weight = EVENLY * a.pull.min(b.pull) / a.weight.max(b.weight);
        let length = gap.abs() * self.lines[a.line].length();
        Some((row.into_iter().collect(), outer(way) * weight, way * length))
    }

    fn tilt(&self, site: &Site, normal: DVec3, terms: &mut Vec<(Row, DMat3, DVec3)>) {
        if !site.counts() {
            return;
        }
        let weight = site.weight * self.lines[site.line].tilt_pull(self.edge * self.whole.size);
        terms.extend(
            site.tangents
                .iter()
                .map(|(row, w)| (row.clone(), outer(normal) * (w * weight), DVec3::ZERO)),
        );
    }

    fn guide_terms(&self, grid: &Grid, sites: &[Site], aims: &[Aim], firms: &[f64]) -> Vec<(Row, DMat3, DVec3)> {
        let mut terms = Vec::new();
        for (site, aim) in sites.iter().zip(aims) {
            let pull = site.weight * site.pull;
            let metric = (aim.onto + aim.along * SPACING) * (aim.firm * pull);
            terms.push((site.row.clone(), metric, aim.point + aim.back));
            if let Some(n) = aim.normal {
                self.tilt(site, n, &mut terms);
            }
        }
        for (point, firm) in self.point_goals.iter().zip(firms) {
            terms.push((
                grid.surface.rows[point.control].clone(),
                DMat3::IDENTITY * (point.pull * firm),
                point.goal,
            ));
        }
        self.both_sides(&mut terms);
        terms
    }

    fn solve(&self, terms: &[Term], x: &[DVec3]) -> Result<Vec<DVec3>, String> {
        let mut dx = solve_step(terms, &self.free, x, self.twins.as_ref())?;
        if let Some(twins) = &self.twins {
            twins.keep_sides(self, x, &mut dx);
        }
        Ok(dx)
    }
}

fn solve_step(terms: &[Term], free: &[DMat3], x: &[DVec3], twins: Option<&Twins>) -> Result<Vec<DVec3>, String> {
    twins.map_or_else(
        || solve::step(terms, free, x),
        |twins| solve::step_mirrored(terms, free, x, twins.all()),
    )
}

/// Full weight along `normal`, and `tangent` across it. Without a normal the weight is full everywhere.
fn toward(normal: DVec3, tangent: f64) -> DMat3 {
    if normal == DVec3::ZERO {
        DMat3::IDENTITY
    } else {
        DMat3::IDENTITY * tangent + outer(normal) * (1. - tangent)
    }
}

struct Probe {
    sample: usize,
    patch: usize,
    polygon: usize,
    weight: f64,
}

struct Grid {
    surface: Surface,
    original: Option<Vec<Row>>,
    level: u32,
    probes: Vec<Probe>,
    meet_chain_start: usize,
}

impl Grid {
    fn source_rows(&self) -> &[Row] {
        self.original.as_deref().unwrap_or(&self.surface.rows)
    }

    fn source_positions(&self, x: &[DVec3]) -> Vec<DVec3> {
        self.source_rows().iter().map(|row| apply(row, x)).collect()
    }
}

struct Hit {
    point: DVec3,
    normal: DVec3,
    index: usize,
}

impl Hit {
    fn of((place, normal): &(Projection, Option<glam::Vec3>)) -> Self {
        Self {
            point: double(place.point),
            normal: normal.map_or(DVec3::ZERO, glam::Vec3::as_dvec3),
            index: place.anchor.face as usize,
        }
    }
}

fn claim_faces(owner: &mut [usize], patches: &[Patch], patch_idx: usize, faces: impl IntoIterator<Item = usize>) {
    let candidate = &patches[patch_idx];
    for id in faces {
        let old = &patches[owner[id]];
        // What the settings free stays free, whatever else covers it.
        if old.weight == 0. {
            continue;
        }
        if owner[id] == 0
            || candidate.weight == 0.
            || candidate.tolerance < old.tolerance
            || (candidate.tolerance.total_cmp(&old.tolerance).is_eq() && candidate.weight > old.weight)
        {
            owner[id] = patch_idx;
        }
    }
}

/// The edges where a mesh ends.
fn rims(mesh: &Mesh) -> Vec<[DVec3; 2]> {
    let place = |&i: &u32| double(mesh.positions[i as usize]);
    let mut out = Vec::new();
    for ends in boundary_loops(&mesh.positions, &mesh.indices) {
        let next = ends.iter().cycle().skip(1);
        out.extend(ends.iter().zip(next).map(|(a, b)| [place(a), place(b)]));
    }
    out
}

/// The faces of the target that a region of the cage goes to.
fn target_part(target: &Mesh, region: &str) -> Result<Projector, String> {
    if region != UNMARKED || target.regions.contains_key(region) {
        return Projector::new(target, Some(region));
    }
    let marked: BTreeSet<_> = target
        .regions
        .values()
        .flat_map(|faces| faces.iter().copied())
        .collect();
    let (faces, triangles): (Vec<_>, Vec<_>) = (0..)
        .zip(target.indices.iter().copied())
        .filter(|(i, _)| !marked.contains(i))
        .unzip();
    if faces.is_empty() {
        return Err("every face of the target is in a region, so none is unmarked".into());
    }
    Projector::from_triangles(&target.positions, triangles, Some(faces.into()))
}

fn region_bounds(mesh: &Mesh, triangles: &[u32]) -> Option<(DVec3, DVec3)> {
    let mut lo = DVec3::INFINITY;
    let mut hi = DVec3::NEG_INFINITY;
    let mut any = false;
    for &tri_id in triangles {
        let Some(&tri) = mesh.indices.get(tri_id as usize) else {
            continue;
        };
        for vi in tri {
            if let Some(&pos) = mesh.positions.get(vi as usize) {
                let p = double(pos);
                lo = lo.min(p);
                hi = hi.max(p);
                any = true;
            }
        }
    }
    any.then_some((lo, hi))
}

/// Find the target region corresponding to `name` on the opposite side of `x = 0`, returning `name` itself when
/// it straddles or lies on the midline, its unique closest geometrically reflected region when one-sided, or `None`.
fn mirror_target_region(target: &Mesh, name: &str) -> Option<String> {
    let Some(tris) = target.regions.get(name) else {
        return (name == UNMARKED).then(|| name.to_owned());
    };
    let (lo, hi) = region_bounds(target, tris)?;
    let [mesh_lo, mesh_hi] = kata_model::bounds(target.positions.iter().copied());
    let span = (double(mesh_hi) - double(mesh_lo)).max_element().max(1e-6);
    let mid_eps = span * 1e-3;
    let straddles_midline = lo.x < -mid_eps && hi.x > mid_eps;
    let lies_on_midline = lo.x.abs() <= mid_eps && hi.x.abs() <= mid_eps;
    if straddles_midline || lies_on_midline {
        return Some(name.to_owned());
    }
    let ref_lo = DVec3::new(-hi.x, lo.y, lo.z);
    let ref_hi = DVec3::new(-lo.x, hi.y, hi.z);
    let region_extent = (hi - lo).max_element();
    let tol = (region_extent * 0.05).min(span * 2e-3).max(1e-4);
    let mut candidates: Vec<(f64, &String)> = target
        .regions
        .iter()
        .filter(|(other, _)| other.as_str() != name)
        .filter_map(|(other, other_tris)| {
            let (olo, ohi) = region_bounds(target, other_tris)?;
            let err = olo.distance(ref_lo).max(ohi.distance(ref_hi));
            (err <= tol).then_some((err, other))
        })
        .collect();
    candidates.sort_by(|a, b| a.0.total_cmp(&b.0));
    let &(best_err, best_name) = candidates.first()?;
    let tie_margin = (best_err * 2.0).max(1e-5);
    if candidates
        .get(1)
        .is_some_and(|&(second_err, _)| second_err <= tie_margin)
    {
        return None;
    }
    Some(best_name.clone())
}

impl Goal<'_> {
    /// Whether the cage has faces for a rule in `regions`.
    fn has_faces(&self, name: &str) -> bool {
        self.cage.regions.get(name).map_or_else(
            || {
                let marked: BTreeSet<_> = self.cage.regions.values().flatten().collect();
                marked.len() < self.cage.faces.len()
            },
            |faces| !faces.is_empty(),
        )
    }

    /// What multiplies the fairing at each control. `others` is for the faces of which no region says it.
    fn region_fair(&self, others: impl Fn(usize) -> f64) -> Vec<f64> {
        let fair_of = |name: &str| self.settings.regions.get(name).and_then(|r| r.fair);
        let unmarked = fair_of(&self.cage.unmarked());
        let face_twins = self.twins.as_ref().map(|twins| twins.face_twins(self.cage));
        let n_faces = self.cage.faces.len();
        let mut bilateral = vec![f64::INFINITY; n_faces];
        let mut unilateral = vec![f64::INFINITY; n_faces];
        let mut marked = vec![false; n_faces];
        for (name, region) in &self.cage.regions {
            let fair = fair_of(name);
            let is_bilateral = face_twins
                .as_ref()
                .is_none_or(|ft| region.iter().all(|&f| ft[f].is_some_and(|mf| region.contains(&mf))));
            for &face in region {
                marked[face] = true;
                if let Some(mf) = face_twins.as_ref().and_then(|ft| ft[face]) {
                    marked[mf] = true;
                }
                if let Some(fair) = fair {
                    let slot = if is_bilateral {
                        &mut bilateral[face]
                    } else {
                        &mut unilateral[face]
                    };
                    *slot = slot.min(fair);
                }
            }
        }
        if let Some(ft) = &face_twins {
            let given = unilateral.clone();
            for (face, slot) in unilateral.iter_mut().enumerate() {
                if !slot.is_finite()
                    && let Some(mf) = ft[face]
                    && given[mf].is_finite()
                {
                    *slot = given[mf];
                }
            }
        }
        let mut points = vec![f64::INFINITY; self.cage.positions.len()];
        for (f, face) in self.cage.faces.iter().enumerate() {
            let given = Some(bilateral[f].min(unilateral[f])).filter(|fair| fair.is_finite());
            let fair = given
                .or_else(|| unmarked.filter(|_| !marked[f]))
                .unwrap_or_else(|| others(f));
            for &i in face {
                points[i] = points[i].min(fair);
            }
        }
        points
    }

    /// How each face of the cage lies to the target.
    fn lies(&self, grid: &Grid, hits: &[Option<Hit>], between: &[Option<[usize; 2]>]) -> Vec<Lie> {
        let mut lies = vec![Lie::Beside; self.cage.faces.len()];
        for ((probe, hit), between) in grid.probes.iter().zip(hits).zip(between) {
            let lie = &mut lies[probe.polygon];
            if between.is_some() {
                *lie = (*lie).max(Lie::Between);
            } else if probe.weight > 0. && hit.is_some() {
                *lie = Lie::On;
            }
        }
        lies
    }

    /// Rows, weights and goals that keep the result smooth: how it bends away from the start, and how the shape bends.
    /// The standard fairing is only for the faces on a target, for it would shrink the others. There the points may slide,
    /// so the rows even out; a start alone keeps the spacing it has.
    fn prior(&self, stage: &Stage, lies: &[Lie]) -> Vec<(Row, DMat3, DVec3)> {
        let rest = &self.rest;
        let barriers = barrier_edges(self.cage, &self.folds, &[]);
        let mut out: Vec<_> = regularizers(self.cage, stage, &barriers)
            .into_iter()
            .map(|(row, weight)| {
                let goal = apply(&row, rest);
                (row, DMat3::IDENTITY * weight, goal)
            })
            .collect();
        let standard = if self.targets.is_empty() { 0. } else { LAID_FAIR };
        let strength = stage.fair.unwrap_or(standard);
        if strength > 0. {
            let mut slides = vec![true; self.cage.positions.len()];
            for (lie, face) in lies.iter().zip(&self.cage.faces) {
                for &i in face {
                    slides[i] &= *lie == Lie::On;
                }
            }
            let rows = fair_strips_with_barriers(self.cage, &barriers, |ids| ids.iter().all(|&i| slides[i]));
            let mut rules = self.settings.regions.iter();
            let named = rules.any(|(name, rule)| rule.fair.is_some() && self.has_faces(name));
            let mut fair = self.region_fair(|face| match stage.fair {
                None if lies[face] != Lie::On => 0.,
                None if !named => SMOOTH,
                _ => 1.,
            });
            for (_, face) in lies.iter().zip(&self.cage.faces).filter(|k| *k.0 == Lie::Between) {
                for &i in face {
                    fair[i] = 0.;
                }
            }
            out.extend(rows.into_iter().map(|row| {
                let scale = row.iter().map(|&(i, _)| fair[i]).fold(f64::INFINITY, f64::min);
                (row, DMat3::IDENTITY * (strength * scale), DVec3::ZERO)
            }));
        }
        if stage.hinge > 0. {
            let rows = hinge::Hinges::new(self.cage, &barriers).slopes(rest);
            out.extend(
                rows.into_iter()
                    .map(|row| (row, DMat3::IDENTITY * stage.hinge, DVec3::ZERO)),
            );
        }
        out
    }

    fn tightest(&self, sites: &[Site], meets: &[meets::Meet]) -> f64 {
        sites
            .iter()
            .map(|site| site.tolerance)
            .chain(self.point_goals.iter().map(|pg| pg.tolerance))
            .chain(meets.iter().flat_map(|m| m.pairs.iter().map(|p| p.tolerance)))
            .fold(f64::INFINITY, f64::min)
    }

    /// Pull the cage from `x` for one stage. Without a `search` only the curves and pinned points count.
    fn optimize(
        &self,
        mut search: Option<&mut Search>,
        stage: &Stage,
        grids: (&Grid, &Grid),
        sites: &[Site],
        x: &mut Vec<DVec3>,
        run_settle: bool,
    ) -> Result<(Value, Stopped), String> {
        let (grid, output) = grids;
        let meets = self.build_meets(grid);
        let searching = search.is_some();
        let mut trace = Vec::new();
        let mut stopped = Stopped::default();
        let mut pos = grid.surface.positions(x);
        let hits = search.as_mut().map_or(Ok(Vec::new()), |s| s.hits(self, grid, &pos))?;
        let between = self.between(grid, &pos, &hits);
        let prior = self.prior(stage, &self.lies(grid, &hits, &between));
        let guard = (searching || self.settings.settle && !self.lines.is_empty() || self.constrained.contains(&true))
            .then(|| Guard::new(self, grid, output, searching));
        let mut aims = Vec::new();
        let mut firmness = vec![1.; self.point_goals.len()];
        let mut meet_firm: Vec<Vec<f64>> = meets.iter().map(|m| vec![1.; m.pairs.len()]).collect();
        let mut settled_down = false;
        let settled = if searching {
            SETTLED_M
        } else {
            SETTLED * self.tightest(sites, &meets)
        };
        for k in 0..stage.iterations {
            aims = self.aims(stage, sites, x, aims, k >= TURNS);
            let mut point_short = false;
            let meet_short = if k > 0 {
                for (pg, firm) in self.point_goals.iter().zip(&mut firmness) {
                    let miss = apply(&grid.surface.rows[pg.control], x).distance(pg.goal) / pg.tolerance;
                    point_short |= lines::tighten(firm, miss, pg.pull, k >= TURNS);
                }
                meets::tighten(&meets, x, &mut meet_firm, k >= TURNS)
            } else {
                false
            };
            let hits = search.as_mut().map_or(Ok(Vec::new()), |s| s.hits(self, grid, &pos))?;
            let mut curves = self.guide_terms(grid, sites, &aims, &firmness);
            curves.extend(self.meet_terms(&meets, x, &meet_firm));
            // The faces of a target hold the points beside a curve.
            if !searching {
                curves.extend(self.spacings(sites, &aims));
            }
            let mut terms: Vec<_> = curves.iter().chain(&prior).map(term).collect();
            let ease = self.ease(grid, &hits);
            let between = self.between(grid, &pos, &hits);
            for ((probe, hit), between) in grid.probes.iter().zip(hits).zip(between) {
                let free = between.is_some() || self.parted.contains(&probe.polygon);
                let Some(hit) = hit.filter(|_| !free) else {
                    continue;
                };
                let d = pos[probe.sample].distance(hit.point);
                let robust = stage.huber_m / d.max(stage.huber_m);
                terms.push(Term {
                    row: &grid.surface.rows[probe.sample],
                    metric: toward(hit.normal, stage.tangent) * (probe.weight * robust * ease[probe.polygon]),
                    goal: hit.point,
                });
            }
            let dx = self.solve(&terms, x)?;
            let max = longest(&dx);
            let done = !aims.iter().any(|aim| aim.short) && !point_short && !meet_short;
            if max < SETTLED_M && done {
                settled_down = true;
                break;
            }
            let (next, at) = guard.as_ref().map_or_else(
                || {
                    let next: Vec<_> = x.iter().zip(&dx).map(|(p, d)| p + d).collect();
                    let at = grid.surface.positions(&next);
                    (next, at)
                },
                |guard| {
                    let limit = if searching {
                        StepLimit::Distance(stage.step_m)
                    } else {
                        StepLimit::Guides
                    };
                    let step = guard.careful(x, &pos, &dx, limit);
                    stopped = Stopped::new(x, &dx, &step.part, step.because);
                    (step.x, step.at)
                },
            );
            let step = x.iter().zip(&next).map(|(p, q)| p.distance(*q)).fold(0., f64::max);
            trace.push(step);
            (*x, pos) = (next, at);
            if !stopped.held.is_empty() && step < SETTLED_M && !searching {
                break;
            }
            if max < settled && done {
                settled_down = true;
                break;
            }
        }
        if run_settle && !searching {
            // From here on the surface may not fold anew anywhere, for it is about details of what the pull gave.
            let guard = Guard::new(self, grid, output, true);
            self.settle(&prior, &meets, &meet_firm, &guard, sites, x, pos, &mut trace)?;
        }
        if let Some(twins) = &self.twins {
            twins.even(x, &self.free);
        }
        let held: Vec<_> = stopped.held.keys().map(|&i| self.cage.point_ids[i]).collect();
        let told = json!({"stage":stage,"max_steps_m":trace,"held_point_ids":held,"settled":settled_down});
        Ok((told, stopped))
    }
}

/// Looks up the closest points of the target, on the GPU while that works.
struct Search {
    batch: Option<Batch>,
    failed: Option<String>,
    backend: Backend,
}

impl Search {
    fn new(target: &Mesh, goal: &Goal, probes: usize) -> Result<Self, String> {
        let backend = goal.settings.backend;
        let wanted = backend == Backend::Gpu || backend == Backend::Auto && probes >= AUTO_GPU_PROBES;
        let (batch, failed) = match wanted.then(|| Batch::new(target, &goal.targets)).transpose() {
            Err(e) if backend == Backend::Auto => (None, Some(e)),
            batch => (batch?, None),
        };
        Ok(Self { batch, failed, backend })
    }

    fn hits(&mut self, goal: &Goal, grid: &Grid, pos: &[DVec3]) -> Result<Vec<Option<Hit>>, String> {
        let hits = self.closest(goal, grid, pos)?;
        goal.matched(grid, pos, hits)
    }

    fn closest(&mut self, goal: &Goal, grid: &Grid, pos: &[DVec3]) -> Result<Vec<Hit>, String> {
        match self.batch.as_ref().map(|batch| goal.gpu_hits(batch, grid, pos)) {
            Some(Err(e)) if self.backend == Backend::Auto => {
                self.batch = None;
                self.failed = Some(e);
                Ok(goal.closest(grid, pos))
            }
            Some(hits) => hits,
            None => Ok(goal.closest(grid, pos)),
        }
    }

    /// The GPU adapter, or the CPU with the reason the GPU failed under auto.
    fn name(&self) -> String {
        let cpu = || {
            self.failed
                .as_ref()
                .map_or_else(|| "cpu".to_owned(), |e| format!("cpu: {e}"))
        };
        self.batch.as_ref().map_or_else(cpu, |batch| batch.name().to_owned())
    }
}

const fn term((row, metric, goal): &(Row, DMat3, DVec3)) -> Term<'_> {
    Term {
        row,
        metric: *metric,
        goal: *goal,
    }
}

fn longest(steps: &[DVec3]) -> f64 {
    steps.iter().map(|v| v.length()).fold(0., f64::max)
}

/// Compare a cage with the guides and target or inspect local curvature and control weights.
///
/// With `start` the guides use the same places as in the original pull.
pub fn measure(
    mesh: &Mesh,
    start: Option<&Mesh>,
    target: Option<&Mesh>,
    settings: &Settings,
    level: u32,
    at: Option<&ProbeQuery>,
) -> Result<Value, String> {
    let local = at.map(|query| inspect_at(mesh, query, level)).transpose()?;
    if target.is_none()
        && !settings.guided()
        && let Some(places) = local
    {
        return Ok(json!({"level": level, "at": places}));
    }
    let fitted = Cage::new(mesh)?;
    let cage = start.map_or_else(|| Cage::new(mesh), Cage::new)?;
    if cage.point_ids != fitted.point_ids || cage.faces != fitted.faces {
        return Err("start must have the points and faces of the cage, which was fitted from it".into());
    }
    let mut goal = Goal::new(&cage, target, settings)?;
    if start.is_some() {
        // The target is only compared with.
        goal.bring(if target.is_some() { COVERS_BESIDE } else { COVERS })?;
    }
    let mut grid = goal.sample(level)?;
    let x = &fitted.positions;
    let near = if start.is_some() { goal.near(&grid)? } else { x.clone() };
    if cage.sharp != fitted.sharp {
        // Sharpness changes the limit weights, but the sample indices and guide correspondences stay the same.
        let current = fitted.surface(level, Vec::new(), false)?;
        grid.original = Some(std::mem::replace(&mut grid.surface.rows, current.rows));
    }
    let mut sites = goal.sites(&grid, &near)?;
    if target.is_some() {
        (goal.slipped, goal.behind) = goal.slips(&grid, &sites, x);
        sites = goal.sites(&grid, &near)?;
    }
    let look = Look::new(&goal, &grid, &sites, x)?;
    let mut report = goal.audit(&look, target)?;
    report["level"] = json!(level);
    report["whole"] = goal.moved();
    report["lines"] = goal.lines_on(&look)?;
    report["reach_m"] = json!(goal.undecided(&look)?);
    report["edge_m"] = json!(goal.edge);
    report["crossings"] = goal.crossings_on(&look)?;
    report["cage_crossings"] = goal.cage_crossings_on(&look)?;
    if target.is_some() {
        report["against"] = goal.offs(&look)?;
        let words: Vec<_> = if let Some(word) = goal.strangers(&look)? {
            vec![word]
        } else {
            let off_target = goal.off_target_warning(look.off_target_curves(&goal)?);
            goal.slip_warnings(&look).into_iter().chain(off_target).collect()
        };
        if !words.is_empty() {
            report["warnings"] = json!(words);
        }
    }
    if let Some(places) = local {
        report["at"] = places;
    }
    Ok(report)
}

/// A cage after the pull, with what a report on it needs.
struct Pulled {
    x: Vec<DVec3>,
    grid: Grid,
    sites: Vec<Site>,
    near: Vec<DVec3>,
    course: Course,
    search: Option<Search>,
}

impl Goal<'_> {
    /// Bring the start to its curves and pull it through all stages.
    fn pull(&mut self, target: Option<&Mesh>) -> Result<Pulled, String> {
        self.bring(if target.is_some() { COVERS_BESIDE } else { COVERS })?;
        let level = self.stages.last().expect("validated stages").level;
        let grid = self.sample(level)?;
        let near = self.near(&grid)?;
        let mut sites = self.sites(&grid, &near)?;
        let mut x = self.initial()?;
        let search = target.map(|target| Search::new(target, self, grid.probes.len()));
        let mut search = search.transpose()?;
        let mut course = Course::default();
        // Let the curves bring the cage near before the closest points of a target count.
        if search.is_some() && self.settings.guided() {
            let alone = &self.settings.schedule(false)[0];
            let (mut told, _) = self.optimize(None, alone, (&grid, &grid), &sites, &mut x, self.settings.settle)?;
            (self.slipped, self.behind) = self.slips(&grid, &sites, &x);
            if !self.slipped.is_empty() {
                (sites, x) = (self.sites(&grid, &near)?, self.initial()?);
                (told, _) = self.optimize(None, alone, (&grid, &grid), &sites, &mut x, self.settings.settle)?;
            }
            course.history.push(told);
        }
        if let Some(target) = target {
            self.facing(&grid, &x)?;
            self.free_faces = self.free_walls(&sites)?;
            self.seams = parted::seams(target);
        }
        let (before, count) = (x.clone(), course.history.len());
        let mut last = None::<(usize, Vec<DVec3>, Course, BTreeSet<usize>)>;
        for round in 1..=PARTINGS {
            for stage in &self.stages {
                let other;
                let (current, sites) = if stage.level == level {
                    (&grid, &sites)
                } else {
                    let grid = self.sample(stage.level)?;
                    let sites = self.sites(&grid, &near)?;
                    other = (grid, sites);
                    (&other.0, &other.1)
                };
                let settle = self.settings.settle;
                let (told, stopped) = self.optimize(search.as_mut(), stage, (current, &grid), sites, &mut x, settle)?;
                course.history.push(told);
                course.stopped = stopped;
            }
            if last.is_none() && !self.near_seam(&x) {
                break;
            }
            let through = self.came_through(level, &sites, &x)?;
            // The first one stands unless this one passes through itself less.
            if let Some((_, old, told, faces)) = last.take_if(|last| last.0 <= through.len()) {
                (x, course, self.parted) = (old, told, faces);
                break;
            }
            let faces = self.parted.clone();
            if round == PARTINGS || !self.let_go(&through) {
                break;
            }
            let mut told = std::mem::take(&mut course);
            course.history.extend_from_slice(&told.history[..count]);
            told.legs.clear();
            last = Some((through.len(), std::mem::replace(&mut x, before.clone()), told, faces));
        }
        course.legs.push((Leg::Pull, x.clone()));
        Ok(Pulled {
            x,
            grid,
            sites,
            near,
            course,
            search,
        })
    }
}

pub fn fit(mesh: &Mesh, target: Option<&Mesh>, settings: &Settings) -> Result<(Mesh, Value), String> {
    let cage = Cage::new(mesh)?;
    let stiffness = mesh.stiffness();
    let mut goal = Goal::with_stiffness(&cage, stiffness.as_deref(), target, settings)?;
    super::saved_level(mesh)?;
    let Pulled {
        mut x,
        grid,
        sites,
        near,
        mut course,
        search,
    } = goal.pull(target)?;
    let level = grid.level;
    let needs_post_guard = goal.has_partial_stiffness() || settings.separate.is_some();
    let post_guard = needs_post_guard.then(|| Guard::new(&goal, &grid, &grid, true));
    if goal.has_partial_stiffness() {
        let guard = post_guard.as_ref().expect("post guard");
        let [damped, guarded] = goal.damp(guard, &x)?;
        x.clone_from(&guarded);
        course.legs.extend([(Leg::Damp, damped), (Leg::DampGuard, guarded)]);
    }
    let mut separation = None;
    if settings.separate.is_some() {
        let mut proposed = x.clone();
        if let Some(mut sep) = goal.separate(mesh, &mut proposed)? {
            let sep_dx: Vec<_> = (0..x.len()).map(|i| proposed[i] - x[i]).collect();
            if longest(&sep_dx) > 0. {
                let cur_pos = grid.surface.positions(&x);
                let guard = post_guard.as_ref().expect("post guard");
                let next = guard.careful(&x, &cur_pos, &sep_dx, StepLimit::Guides).x;
                let achieved = x.iter().zip(&next).map(|(a, b)| a.distance(*b)).fold(0., f64::max);
                sep["max_move_m"] = json!(achieved);
                x = next;
                course.legs.push((Leg::Separate, x.clone()));
            }
            separation = Some(sep);
        }
    }
    if let Some(twins) = &goal.twins {
        twins.even(&mut x, &goal.free);
    }
    // Report the actual saved f32 control mesh, including quantization.
    rounded(&mut x);
    let mut look = Look::new(&goal, &grid, &sites, &x)?;
    if let Some(clear) = goal.clear_cage(&look)? {
        x = clear;
        look = Look::new(&goal, &grid, &sites, &x)?;
    }
    let mut result = mesh.clone();
    super::set_level(&mut result, level)?;
    result.positions = cage.column.iter().map(|&i| float(x[i])).collect();
    result.normals = Some(crate::mesh::vertex_normals(&result.positions, &result.indices));
    let mut report = goal.audit(&look, target)?;
    goal.review(&look, &near, &course, &mut report)?;
    goal.report_locks(&x, &mut report);
    report["level"] = json!(level);
    report["whole"] = goal.moved();
    if let Some(separation) = separation {
        report["separation"] = separation;
    }
    if let Some(search) = search {
        report["projector"] = json!(search.name());
    }
    if settings.details {
        goal.torn.clear();
        let look = Look::new(&goal, &grid, &sites, &cage.positions)?;
        report["before"] = goal.audit(&look, target)?;
    }
    Ok((result, report))
}

#[cfg(test)]
mod tests;
