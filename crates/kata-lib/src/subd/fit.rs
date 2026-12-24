mod constraints;
pub use constraints::Constraints;
mod fair;
mod hinge;
mod lines;
pub use fair::{Smoothing, fair};
use lines::{Aim, Chain, Line, Site, View};
mod regularize;
mod report;
mod separation;

use std::collections::{BTreeMap, BTreeSet};

use glam::{DMat3, DVec3};
use kata_model::Mesh;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{
    Cage, Row, Surface, apply, double, float,
    solve::{self, Term},
};
use crate::project::{Projector, gpu::Batch};
pub(super) use regularize::fair_strips;
use regularize::regularizers;

const AUTO_GPU_PROBES: usize = 16_384;
/// A step below this ends a stage.
const SETTLED_M: f64 = 1e-7;
/// Steps in which the pulls of curves alone follow the moving surface. Then they hold, or a tight spot could flip one
/// back and forth forever.
const TURNS: usize = 5;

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
    fair: f64,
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
            fair: 0.,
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

#[derive(Deserialize, Serialize)]
#[serde(default, deny_unknown_fields)]
pub struct Settings {
    separate: Option<separation::Separation>,
    coverage: Option<super::coverage::Coverage>,
    backend: Backend,
    stages: Option<Vec<Stage>>,
    regions: BTreeMap<String, Region>,
    feature_regions: BTreeSet<String>,
    curves: BTreeMap<String, lines::Spec>,
    fixed: Vec<usize>,
    slides: Vec<Slide>,
    reach_m: Option<f64>,
    tolerance_m: f64,
    pub feature_m: f64,
    pub(super) cg_iterations: usize,
    maps: bool,
}

impl Settings {
    #[must_use]
    pub const fn tolerance(&self, feature: bool) -> f64 {
        if feature { self.feature_m } else { self.tolerance_m }
    }
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            separate: None,
            coverage: None,
            backend: Backend::Auto,
            stages: None,
            regions: BTreeMap::new(),
            feature_regions: BTreeSet::new(),
            curves: BTreeMap::new(),
            fixed: Vec::new(),
            slides: Vec::new(),
            reach_m: None,
            tolerance_m: 0.0005,
            feature_m: 0.00015,
            cg_iterations: 1000,
            maps: false,
        }
    }
}

impl Settings {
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
            if target {
                vec![smooth, Stage::default()]
            } else {
                vec![Stage {
                    level: 2,
                    iterations: 40,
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

    fn validate(&self, cage: &Cage, stages: &[Stage]) -> Result<(), String> {
        if self.tolerance_m <= 0. || self.feature_m <= 0. || self.feature_m >= self.tolerance_m {
            return Err("require 0 < feature_m < tolerance_m (meters)".into());
        }
        if stages.is_empty() || self.cg_iterations == 0 {
            return Err("give at least one stage and positive cg_iterations".into());
        }
        for s in stages {
            if s.iterations == 0
                || s.step_m <= 0.
                || s.huber_m <= 0.
                || s.fair < 0.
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
        for name in self.regions.keys() {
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

struct Goal<'a> {
    cage: &'a Cage,
    settings: &'a Settings,
    stages: Vec<Stage>,
    patches: Vec<Patch>,
    owner: Vec<usize>,
    /// Empty without a target surface.
    targets: Vec<Projector>,
    lines: Vec<Line<'a>>,
    /// Lines on a chain of cage edges.
    chains: BTreeMap<usize, Chain>,
    free: Vec<DMat3>,
}

impl<'a> Goal<'a> {
    fn new(cage: &'a Cage, target: Option<&Mesh>, settings: &'a Settings) -> Result<Self, String> {
        let stages = settings.schedule(target.is_some());
        settings.validate(cage, &stages)?;
        let lines = settings
            .curves
            .iter()
            .map(|(name, spec)| Line::new(name, spec, settings.feature_m))
            .collect::<Result<Vec<_>, _>>()?;
        let mut chains = BTreeMap::new();
        for (i, line) in lines.iter().enumerate() {
            if let Some(chain) = line.chain(cage)? {
                chains.insert(i, chain);
            }
        }
        let mut goal = Self {
            cage,
            settings,
            stages,
            patches: Vec::new(),
            owner: Vec::new(),
            targets: Vec::new(),
            lines,
            chains,
            free: settings.motion(cage)?,
        };
        if let Some(reach) = settings.reach_m {
            goal.confine(reach)?;
        }
        if let Some(target) = target {
            goal.cover(target)?;
        } else if goal.lines.is_empty() {
            return Err("give a target surface, curves, or both".into());
        } else if !settings.regions.is_empty() || !settings.feature_regions.is_empty() || settings.coverage.is_some() {
            return Err(
                "regions, feature_regions and coverage compare with a target surface; give one or remove them".into(),
            );
        }
        Ok(goal)
    }

    /// Hold every control further than `reach` from the curves, walking over the start.
    fn confine(&mut self, reach: f64) -> Result<(), String> {
        if self.lines.is_empty() || reach <= 0. {
            return Err("reach_m limits how far curves move the cage; give curves and a positive distance".into());
        }
        let x = &self.cage.positions;
        let from: Vec<_> = self
            .sites(&self.sample(1)?, x)?
            .iter()
            .flat_map(|site| {
                let p = apply(&site.row, x);
                site.row
                    .iter()
                    .filter(|c| c.1 != 0.)
                    .map(move |&(i, _)| (i, x[i].distance(p)))
            })
            .collect();
        let far = self.cage.distances(&from);
        for (free, d) in self.free.iter_mut().zip(&far) {
            if *d > reach {
                *free = DMat3::ZERO;
            }
        }
        if self.free.iter().all(|m| *m == DMat3::ZERO) {
            return Err(format!(
                "no cage point is free to move within reach_m {reach}; cage edges are {:.4} m long on average",
                self.cage.mean_edge()
            ));
        }
        Ok(())
    }

    /// Pair the faces of the cage with the target surface.
    fn cover(&mut self, target: &Mesh) -> Result<(), String> {
        target.validate()?;
        let (cage, settings) = (self.cage, self.settings);
        let unmarked = (cage.unmarked(), BTreeSet::new());
        let mut patches = Vec::<Patch>::new();
        let mut owner = vec![0; cage.faces.len()];
        let mut targets = vec![Projector::new(target, None)?];
        let mut selected = BTreeMap::new();
        let default = Region::default();
        // The faces without a region come first: every face starts there, and any region takes it over.
        for (name, faces) in std::iter::once((&unmarked.0, &unmarked.1)).chain(&cage.regions) {
            let rule = settings.regions.get(name).unwrap_or(&default);
            let feature = rule.feature.unwrap_or_else(|| settings.feature_regions.contains(name));
            let tolerance = rule.tolerance_m.unwrap_or_else(|| settings.tolerance(feature));
            let weight = rule.weight.unwrap_or(if feature { 4. } else { 1. });
            if tolerance <= 0. || feature && tolerance >= settings.tolerance_m || weight < 0. {
                return Err(format!(
                    "{name}: use positive tolerance_m (features below global tolerance), nonnegative weight"
                ));
            }
            let projector = if let Some(region) = rule.target.as_deref() {
                if !selected.contains_key(region) {
                    selected.insert(region, targets.len());
                    targets.push(Projector::new(target, Some(region))?);
                }
                selected[region]
            } else {
                0
            };
            for &id in faces {
                let old = &patches[owner[id]];
                if owner[id] == 0
                    || tolerance < old.tolerance
                    || (tolerance.total_cmp(&old.tolerance).is_eq() && weight > old.weight)
                {
                    owner[id] = patches.len();
                }
            }
            patches.push(Patch {
                name: name.clone(),
                tolerance,
                weight,
                projector,
            });
        }
        self.patches = patches;
        self.owner = owner;
        self.targets = targets;
        Ok(())
    }

    fn sample(&self, level: u32) -> Result<Grid, String> {
        let surface = self
            .cage
            .surface(level, self.chains.values().map(|c| c.controls.clone()).collect(), false)?;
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
        Ok(Grid { surface, level, probes })
    }

    fn chain_sites(&self, grid: &Grid, x: &[DVec3]) -> Vec<Site> {
        self.chains
            .iter()
            .zip(&grid.surface.chains)
            .flat_map(|((&line, chain), samples)| self.lines[line].along(line, chain, samples, &grid.surface, x))
            .collect()
    }

    /// Find where each curve sits on the surface at `x`. This depends on that curve and `x` only, so a curve keeps its
    /// place when another one changes.
    fn sites(&self, grid: &Grid, x: &[DVec3]) -> Result<Vec<Site>, String> {
        let mut out = self.chain_sites(grid, x);
        if self.chains.len() < self.lines.len() {
            let view = View::new(&grid.surface, x)?;
            let edge = self.cage.mean_edge();
            for (i, line) in self.lines.iter().enumerate() {
                if !self.chains.contains_key(&i) {
                    out.extend(line.under(i, edge, grid.level, &view)?);
                }
            }
        }
        Ok(out)
    }

    fn correspond(&self, grid: &Grid, positions: &[DVec3]) -> Vec<Hit> {
        grid.probes
            .par_iter()
            .map(|probe| {
                let p = positions[probe.sample];
                let (proj, normal) = self.targets[self.patches[probe.patch].projector].oriented(float(p));
                Hit {
                    point: double(proj.point),
                    normal: normal.map_or(DVec3::ZERO, glam::Vec3::as_dvec3),
                    index: proj.anchor.face as usize,
                }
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
    fn aims(&self, stage: &Stage, sites: &[Site], x: &[DVec3], last: &[Aim]) -> Vec<Aim> {
        sites
            .iter()
            .enumerate()
            .map(|(k, site)| self.lines[site.line].aim(site, x, last.get(k).map(|aim| aim.t), stage.tangent))
            .collect()
    }

    /// Terms that pull the surface to the curves and turn it to their normals.
    fn curve_terms<'s>(&self, sites: &'s [Site], aims: &[Aim]) -> Vec<Term<'s>> {
        let reference = self.settings.tolerance_m;
        let mut terms = Vec::new();
        for (site, aim) in sites.iter().zip(aims) {
            let line = &self.lines[site.line];
            terms.push(Term {
                row: &site.row,
                metric: aim.metric * (site.weight * line.pull(reference)),
                goal: aim.point,
            });
            if let Some(n) = aim.normal {
                let weight = site.weight * line.tilt_pull(reference);
                terms.extend(site.tangents.iter().map(|(row, w)| Term {
                    row,
                    metric: outer(n) * (w * weight),
                    goal: DVec3::ZERO,
                }));
            }
        }
        terms
    }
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
    level: u32,
    probes: Vec<Probe>,
}

struct Hit {
    point: DVec3,
    normal: DVec3,
    index: usize,
}

pub(super) fn preserves_faces(faces: &[Vec<usize>], x: &[DVec3], y: &[DVec3]) -> bool {
    faces.iter().all(|f| {
        (1..f.len() - 1).all(|k| {
            let normal = |p: &[DVec3]| (p[f[k]] - p[f[0]]).cross(p[f[k + 1]] - p[f[0]]);
            let n = normal(x);
            n.dot(normal(y)) >= 0.1 * n.length_squared()
        })
    })
}

impl Goal<'_> {
    /// Rows, weights and goals that keep the result smooth: how it bends away from the start, and how the shape bends.
    fn prior(&self, stage: &Stage) -> Vec<(Row, f64, DVec3)> {
        let start = &self.cage.positions;
        let mut out: Vec<_> = regularizers(self.cage, stage)
            .into_iter()
            .map(|(row, weight)| {
                let goal = apply(&row, start);
                (row, weight, goal)
            })
            .collect();
        if stage.fair > 0. {
            let rows = fair_strips(self.cage, &[]);
            out.extend(rows.into_iter().map(|row| (row, stage.fair, DVec3::ZERO)));
        }
        if stage.hinge > 0. {
            let rows = hinge::Hinges::new(self.cage, &[]).slopes(start);
            out.extend(rows.into_iter().map(|row| (row, stage.hinge, DVec3::ZERO)));
        }
        out
    }

    /// Let the curves alone pull the cage from `x`, holding each at its sites.
    fn settle(&self, stage: &Stage, sites: &[Site], mut x: Vec<DVec3>) -> Result<Vec<DVec3>, String> {
        let prior = self.prior(stage);
        let mut aims = Vec::new();
        for k in 0..stage.iterations {
            if k < TURNS {
                aims = self.aims(stage, sites, &x, &aims);
            }
            let mut terms = self.curve_terms(sites, &aims);
            terms.extend(prior.iter().map(hold));
            let dx = self.step(&terms, &x)?;
            for (p, d) in x.iter_mut().zip(&dx) {
                *p += d;
            }
            if longest(&dx) < SETTLED_M {
                break;
            }
        }
        Ok(x)
    }

    /// Two views of the start: with the chains of cage points on their curves, where the other curves find their place,
    /// and with all curves met, where the closest points of a target can be trusted.
    ///
    /// Without the first, a curve can land on the wrong side of an opening that has yet to move.
    fn pose(&self) -> Result<[Vec<DVec3>; 2], String> {
        let start = self.cage.positions.clone();
        let stage = &self.settings.schedule(false)[0];
        let grid = self.sample(stage.level)?;
        let bound = if self.chains.is_empty() || self.chains.len() == self.lines.len() {
            start.clone()
        } else {
            self.settle(stage, &self.chain_sites(&grid, &start), start.clone())?
        };
        let met = if self.targets.is_empty() || self.lines.is_empty() {
            start
        } else {
            self.settle(stage, &self.sites(&grid, &bound)?, start)?
        };
        Ok([bound, met])
    }

    fn step(&self, terms: &[Term], x: &[DVec3]) -> Result<Vec<DVec3>, String> {
        let dx = solve::step(terms, &self.free, x, self.settings.cg_iterations);
        if dx.iter().any(|v| !v.is_finite()) {
            return Err("nonfinite fit step, check weights and positions".into());
        }
        Ok(dx)
    }

    fn optimize(
        &self,
        mut batch: Option<&Batch>,
        gpu_error: Option<&str>,
        stage: &Stage,
        grid: &Grid,
        sites: &[Site],
        x: &mut Vec<DVec3>,
    ) -> Result<Value, String> {
        let prior = self.prior(stage);
        let mut failed = gpu_error.map(str::to_owned);
        let mut trace = Vec::new();
        let mut stalled = false;
        let mut pos = grid.surface.positions(x);
        let searching = !self.targets.is_empty();
        let mut aims = Vec::new();
        for k in 0..stage.iterations {
            if k < TURNS || searching {
                aims = self.aims(stage, sites, x, &aims);
            }
            let hits = match batch {
                None => self.correspond(grid, &pos),
                Some(b) => match self.gpu_hits(b, grid, &pos) {
                    Ok(h) => h,
                    Err(e) if self.settings.backend == Backend::Auto => {
                        batch = None;
                        failed = Some(e);
                        self.correspond(grid, &pos)
                    }
                    Err(e) => return Err(e),
                },
            };
            let mut terms = self.curve_terms(sites, &aims);
            terms.extend(prior.iter().map(hold));
            for (probe, hit) in grid.probes.iter().zip(hits) {
                let d = pos[probe.sample].distance(hit.point);
                let robust = stage.huber_m / d.max(stage.huber_m);
                terms.push(Term {
                    row: &grid.surface.rows[probe.sample],
                    metric: toward(hit.normal, stage.tangent) * (probe.weight * robust),
                    goal: hit.point,
                });
            }
            let dx = self.step(&terms, x)?;
            let max = longest(&dx);
            if max < SETTLED_M {
                break;
            }
            // The closest points of a target only hold for a short step without folds. Curves keep their place on the
            // surface, and a shortened step would let one tight spot hold back the whole surface.
            let mut alpha = if searching { (stage.step_m / max).min(1.) } else { 1. };
            // Shorten the entire step together so that a near-fold cannot
            // tear a ring or break a slide by clamping individual axes.
            loop {
                let next: Vec<_> = x.iter().zip(&dx).map(|(&p, &d)| p + alpha * d).collect();
                let new_pos = grid.surface.positions(&next);
                if !searching
                    || preserves_faces(&self.cage.faces, x, &next)
                        && preserves_faces(&grid.surface.faces, &pos, &new_pos)
                {
                    *x = next;
                    pos = new_pos;
                    trace.push(max * alpha);
                    break;
                }
                alpha *= 0.5;
                if alpha * max < SETTLED_M {
                    stalled = true;
                    break;
                }
            }
            if stalled {
                break;
            }
        }
        Ok(
            json!({"projector":projector(batch, failed),"stage":stage,"max_steps_m":trace,"fold_stall":stalled,"result":self.report(grid,x,false)?}),
        )
    }
}

fn hold((row, weight, goal): &(Row, f64, DVec3)) -> Term<'_> {
    Term {
        row,
        metric: DMat3::IDENTITY * *weight,
        goal: *goal,
    }
}

fn longest(steps: &[DVec3]) -> f64 {
    steps.iter().map(|v| v.length()).fold(0., f64::max)
}

pub fn measure(mesh: &Mesh, target: Option<&Mesh>, settings: &Settings, level: u32) -> Result<Value, String> {
    let cage = Cage::new(mesh)?;
    let goal = Goal::new(&cage, target, settings)?;
    let grid = goal.sample(level)?;
    let mut report = goal.audit(&grid, &cage.positions, target, settings.maps)?;
    report["level"] = json!(level);
    Ok(report)
}

/// The projector a stage used: the GPU adapter, or the CPU with the reason the GPU failed under auto.
fn projector(batch: Option<&Batch>, failed: Option<String>) -> String {
    batch.map_or_else(
        || failed.map_or_else(|| "cpu".to_owned(), |e| format!("cpu: {e}")),
        |batch| batch.name().to_owned(),
    )
}

pub fn fit(mesh: &Mesh, target: Option<&Mesh>, settings: &Settings) -> Result<(Mesh, Value), String> {
    let cage = Cage::new(mesh)?;
    let goal = Goal::new(&cage, target, settings)?;
    super::saved_level(mesh)?;
    let level = goal.stages.last().expect("validated stages").level;
    let final_grid = goal.sample(level)?;
    let before = goal.audit(&final_grid, &cage.positions, target, false)?;
    // Curves are bound once, on the start. Moving one of them then leaves distant places alone.
    let [bound, mut x] = goal.pose()?;
    let mut history = Vec::new();
    let (batch, gpu_error) = match (target, settings.backend) {
        (None, _) | (_, Backend::Cpu) => (None, None),
        (Some(_), Backend::Auto) if final_grid.probes.len() < AUTO_GPU_PROBES => (None, None),
        (Some(target), Backend::Auto) => match Batch::new(target, &goal.targets) {
            Ok(batch) => (Some(batch), None),
            Err(e) => (None, Some(e)),
        },
        (Some(target), Backend::Gpu) => (Some(Batch::new(target, &goal.targets)?), None),
    };
    for stage in &goal.stages {
        let grid;
        let use_grid = if stage.level == level {
            &final_grid
        } else {
            grid = goal.sample(stage.level)?;
            &grid
        };
        let sites = goal.sites(use_grid, &bound)?;
        history.push(goal.optimize(batch.as_ref(), gpu_error.as_deref(), stage, use_grid, &sites, &mut x)?);
    }
    let separation = goal.separate(mesh, &mut x)?;
    // Report the actual saved f32 control mesh, including quantization.
    for p in &mut x {
        *p = double(float(*p));
    }
    let mut result = mesh.clone();
    super::set_level(&mut result, level)?;
    result.positions = cage.column.iter().map(|&i| float(x[i])).collect();
    result.normals = Some(crate::mesh::vertex_normals(&result.positions, &result.indices));
    let after = goal.audit(&final_grid, &x, target, settings.maps)?;
    let conflicts = goal.conflicts(&final_grid, &x)?;
    let folded = goal.folds(&final_grid.surface, &x);
    let ranked = goal.ranked(&after["curves"]);
    let warnings = Goal::warnings(&ranked, &after["curves"], &conflicts, folded.len());
    let mut report = json!({"level":level,"separation":separation,"before":before,"history":history,"after":after,
        "worst_curves":ranked.iter().map(|line| line.name).collect::<Vec<_>>(),
        "conflicts":conflicts.iter().map(report::Conflict::json).collect::<Vec<_>>(),
        "folded_face_ids":folded.iter().map(|&f| cage.face_ids[f]).collect::<Vec<_>>()});
    if !warnings.is_empty() {
        report["warnings"] = json!(warnings);
    }
    Ok((result, report))
}
