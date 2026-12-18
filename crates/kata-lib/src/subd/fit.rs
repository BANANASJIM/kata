mod constraints;
pub use constraints::Constraints;
mod fair;
mod hinge;
pub use fair::{Smoothing, fair};
mod regularize;
mod report;
mod separation;

use std::collections::BTreeMap;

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
use report::crossings;

const AUTO_GPU_PROBES: usize = 16_384;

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
struct Curve {
    vertices: Vec<usize>,
    points: Vec<[f64; 3]>,
    #[serde(default)]
    paired: bool,
    #[serde(default)]
    weight: Option<f64>,
    #[serde(default)]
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
    pub stages: Vec<Stage>,
    regions: BTreeMap<String, Region>,
    curves: BTreeMap<String, Curve>,
    fixed: Vec<usize>,
    slides: Vec<Slide>,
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
            stages: vec![
                Stage {
                    level: 1,
                    iterations: 5,
                    bend: 0.3,
                    stretch: 0.05,
                    tangent: 0.2,
                    ..Stage::default()
                },
                Stage::default(),
            ],
            regions: BTreeMap::new(),
            curves: BTreeMap::new(),
            fixed: Vec::new(),
            slides: Vec::new(),
            tolerance_m: 0.0005,
            feature_m: 0.00015,
            cg_iterations: 60,
            maps: false,
        }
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

    fn validate(&self, cage: &Cage) -> Result<Vec<Vec<usize>>, String> {
        if self.tolerance_m <= 0. || self.feature_m <= 0. || self.feature_m >= self.tolerance_m {
            return Err("require 0 < feature_m < tolerance_m (meters)".into());
        }
        if self.stages.is_empty() || self.cg_iterations == 0 {
            return Err("give at least one stage and positive cg_iterations".into());
        }
        for s in &self.stages {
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
            if !cage.regions.contains_key(name) {
                return Err(format!("no cage region {name}, available: {:?}", cage.regions.keys()));
            }
        }
        self.curves
            .iter()
            .map(|(name, c)| {
                let invalid = c.vertices.len() < 2
                    || c.points.len() < 2
                    || c.paired && c.vertices.len() != c.points.len()
                    || c.weight.is_some_and(|w| w < 0.)
                    || c.tolerance_m.is_some_and(|t| t <= 0.);
                if invalid {
                    return Err(format!(
                        "{name}: use >=2 vertices and points (equal counts if paired), weight >=0, tolerance_m >0"
                    ));
                }
                cage.controls(&c.vertices)
            })
            .collect()
    }
}

#[must_use]
pub fn is_feature(name: &str) -> bool {
    let mut tokens = String::new();
    let mut lower = false;
    for c in name.chars() {
        if lower && c.is_ascii_uppercase() {
            tokens.push(' ');
        }
        tokens.push(c.to_ascii_lowercase());
        lower = c.is_ascii_lowercase();
    }
    tokens.split(|c: char| !c.is_alphabetic()).any(|s| {
        matches!(
            s,
            "eye"
                | "eyes"
                | "orbit"
                | "orbital"
                | "eyelid"
                | "eyelash"
                | "eyelashes"
                | "eyelids"
                | "lid"
                | "lids"
                | "rim"
                | "nose"
                | "nasal"
                | "nostril"
                | "nostrils"
                | "mouth"
                | "lip"
                | "lips"
                | "brow"
                | "brows"
                | "eyebrow"
                | "eyebrows"
                | "ear"
                | "ears"
        )
    })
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
    patches: Vec<Patch>,
    owner: Vec<usize>,
    targets: Vec<Projector>,
    chains: Vec<Vec<usize>>,
    free: Vec<DMat3>,
}

impl<'a> Goal<'a> {
    fn new(cage: &'a Cage, target: &Mesh, settings: &'a Settings) -> Result<Self, String> {
        target.validate()?;
        let chains = settings.validate(cage)?;
        let free = settings.motion(cage)?;
        let mut fallback = "unmarked".to_owned();
        while cage.regions.contains_key(&fallback) {
            fallback.push('_');
        }
        let mut patches = vec![Patch {
            name: fallback,
            tolerance: settings.tolerance_m,
            weight: 1.,
            projector: 0,
        }];
        let mut owner = vec![0; cage.faces.len()];
        let mut targets = vec![Projector::new(target, None)?];
        let mut selected = BTreeMap::new();
        let default = Region::default();
        for (name, faces) in &cage.regions {
            let rule = settings.regions.get(name).unwrap_or(&default);
            let feature = rule.feature.unwrap_or_else(|| is_feature(name));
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
        Ok(Self {
            cage,
            settings,
            patches,
            owner,
            targets,
            chains,
            free,
        })
    }

    fn sample(&self, level: u32) -> Result<Grid<'_>, String> {
        let surface = self.cage.surface(level, self.chains.clone(), false)?;
        let mut masses = BTreeMap::new();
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
        // One unit of fit energy per original polygon, regardless of
        // tessellation or how narrow a support loop is.
        let mut probes: Vec<_> = masses
            .into_iter()
            .map(|((r, i), (mass, id))| Probe {
                sample: i,
                group: Group::Patch(r, id),
                weight: mass * self.patches[r].weight,
            })
            .collect();
        for ((name, curve), chain) in self.settings.curves.iter().zip(&surface.chains) {
            let stride = 1_usize << level;
            let last = chain.len() - 1;
            for (k, &sample) in chain.iter().enumerate() {
                let end = if k == 0 || k == last { 0.5 } else { 1. };
                probes.push(Probe {
                    sample,
                    group: Group::Line(name, curve, k, stride),
                    weight: end * curve.weight.unwrap_or(8.) / stride as f64,
                });
            }
        }
        Ok(Grid { surface, probes })
    }

    fn correspond(&self, grid: &Grid, positions: &[DVec3]) -> Vec<Hit> {
        grid.probes
            .par_iter()
            .map(|probe| {
                let p = positions[probe.sample];
                match probe.group {
                    Group::Patch(r, _) => {
                        let (proj, normal) = self.targets[self.patches[r].projector].oriented(float(p));
                        Hit {
                            point: double(proj.point),
                            normal: normal.map_or(DVec3::ZERO, glam::Vec3::as_dvec3),
                            index: proj.anchor.face as usize,
                        }
                    }
                    Group::Line(_, c, i, stride) => c.closest(p, i, stride),
                }
            })
            .collect()
    }
}

enum Group<'a> {
    Patch(usize, usize),
    Line(&'a str, &'a Curve, usize, usize),
}

struct Probe<'a> {
    sample: usize,
    group: Group<'a>,
    weight: f64,
}

struct Grid<'a> {
    surface: Surface,
    probes: Vec<Probe<'a>>,
}

struct Hit {
    point: DVec3,
    normal: DVec3,
    index: usize,
}

impl Curve {
    fn closest(&self, p: DVec3, k: usize, stride: usize) -> Hit {
        let mut hit = Hit {
            point: DVec3::splat(f64::INFINITY),
            normal: DVec3::ZERO,
            index: 0,
        };
        if self.paired {
            let i = (k / stride).min(self.points.len() - 2);
            let t = (k - i * stride) as f64 / stride as f64;
            hit.point = DVec3::from(self.points[i]).lerp(self.points[i + 1].into(), t);
            hit.index = i;
        } else {
            for (i, seg) in self.points.windows(2).enumerate() {
                let a = DVec3::from(seg[0]);
                let d = DVec3::from(seg[1]) - a;
                let q = a + super::curve::project_segment(p - a, d);
                if q.distance_squared(p) < hit.point.distance_squared(p) {
                    hit.point = q;
                    hit.index = i;
                }
            }
        }
        hit
    }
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
    fn gpu_hits(&self, batch: &Batch, grid: &Grid, pos: &[DVec3]) -> Result<Vec<Hit>, String> {
        let queries = grid.probes.iter().filter_map(|probe| match probe.group {
            Group::Patch(r, _) => Some((float(pos[probe.sample]), self.patches[r].projector)),
            Group::Line(..) => None,
        });
        let mut hits: Vec<_> = batch
            .project(queries)?
            .into_iter()
            .map(|(p, n, index)| Hit {
                point: double(p),
                normal: n.as_dvec3(),
                index,
            })
            .collect();
        for pr in &grid.probes[hits.len()..] {
            if let Group::Line(_, c, k, stride) = pr.group {
                hits.push(c.closest(pos[pr.sample], k, stride));
            }
        }
        Ok(hits)
    }

    fn optimize(
        &self,
        mut batch: Option<&Batch>,
        gpu_error: Option<&str>,
        stage: &Stage,
        grid: &Grid,
        x: &mut Vec<DVec3>,
    ) -> Result<Value, String> {
        let reg = regularizers(self.cage, stage);
        let fair = if stage.fair > 0. {
            fair_strips(self.cage, &self.chains)
        } else {
            Vec::new()
        };
        let slopes = if stage.hinge > 0. {
            hinge::Hinges::new(self.cage, &self.chains).slopes(&self.cage.positions)
        } else {
            Vec::new()
        };
        let mut failed = gpu_error.map(str::to_owned);
        let mut trace = Vec::new();
        let mut stalled = false;
        let mut pos = grid.surface.positions(x);
        for _ in 0..stage.iterations {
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
            let mut terms = Vec::new();
            for (probe, hit) in grid.probes.iter().zip(hits) {
                let d = pos[probe.sample].distance(hit.point);
                let robust = stage.huber_m / d.max(stage.huber_m);
                let metric = if hit.normal == DVec3::ZERO {
                    DMat3::IDENTITY
                } else {
                    DMat3::IDENTITY * stage.tangent + outer(hit.normal) * (1. - stage.tangent)
                };
                terms.push(Term {
                    row: &grid.surface.rows[probe.sample],
                    metric: metric * (probe.weight * robust),
                    goal: hit.point,
                });
            }
            for (row, w) in &reg {
                terms.push(Term {
                    row,
                    metric: DMat3::IDENTITY * *w,
                    goal: apply(row, &self.cage.positions),
                });
            }
            for (rows, weight) in [(&fair, stage.fair), (&slopes, stage.hinge)] {
                for row in rows {
                    terms.push(Term {
                        row,
                        metric: DMat3::IDENTITY * weight,
                        goal: DVec3::ZERO,
                    });
                }
            }
            let dx = solve::step(&terms, &self.free, x, self.settings.cg_iterations);
            if dx.iter().any(|v| !v.is_finite()) {
                return Err("nonfinite fit step, check weights and positions".into());
            }
            let max = dx.iter().map(|v| v.length()).fold(0., f64::max);
            if max < 1e-9 {
                break;
            }
            let mut alpha = (stage.step_m / max).min(1.);
            // Shorten the entire step together so that a near-fold cannot
            // tear a ring or break a slide by clamping individual axes.
            loop {
                let next: Vec<_> = x.iter().zip(&dx).map(|(&p, &d)| p + alpha * d).collect();
                let new_pos = grid.surface.positions(&next);
                if preserves_faces(&self.cage.faces, x, &next) && preserves_faces(&grid.surface.faces, &pos, &new_pos) {
                    *x = next;
                    pos = new_pos;
                    trace.push(max * alpha);
                    break;
                }
                alpha *= 0.5;
                if alpha * max < 1e-9 {
                    stalled = true;
                    break;
                }
            }
            if stalled {
                break;
            }
        }
        Ok(
            json!({"projector":projector(batch, failed),"stage":stage,"max_steps_m":trace,"fold_stall":stalled,"result":self.report(grid,x,false)}),
        )
    }
}

pub fn measure(mesh: &Mesh, target: &Mesh, settings: &Settings, level: u32) -> Result<Value, String> {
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

pub fn fit(mesh: &Mesh, target: &Mesh, settings: &Settings) -> Result<(Mesh, Value), String> {
    let cage = Cage::new(mesh)?;
    let goal = Goal::new(&cage, target, settings)?;
    super::saved_level(mesh)?;
    let level = settings.stages.last().ok_or("give at least one stage")?.level;
    let final_grid = goal.sample(level)?;
    let mut x = cage.positions.clone();
    let before = goal.audit(&final_grid, &x, target, false)?;
    let mut history = Vec::new();
    let (batch, gpu_error) = match settings.backend {
        Backend::Cpu => (None, None),
        Backend::Auto if final_grid.probes.len() < AUTO_GPU_PROBES => (None, None),
        Backend::Auto => match Batch::new(target, &goal.targets) {
            Ok(batch) => (Some(batch), None),
            Err(e) => (None, Some(e)),
        },
        Backend::Gpu => (Some(Batch::new(target, &goal.targets)?), None),
    };
    for stage in &settings.stages {
        let grid;
        let use_grid = if stage.level == level {
            &final_grid
        } else {
            grid = goal.sample(stage.level)?;
            &grid
        };
        history.push(goal.optimize(batch.as_ref(), gpu_error.as_deref(), stage, use_grid, &mut x)?);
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
    let samples: Vec<_> = final_grid.surface.positions(&x).into_iter().map(float).collect();
    let checks = json!({"cage":crossings(&result.positions,&result.indices),"surface":crossings(&samples,&final_grid.surface.triangles()?)});

    Ok((
        result,
        json!({"level":level,"separation":separation,"crossings":checks,"before":before,"history":history,"after":after}),
    ))
}
