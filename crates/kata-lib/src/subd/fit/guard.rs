//! Local step damping on the working grid and the surface that will be saved.
use super::{Cage, Edge, Goal, Grid, Surface, apply, double, float, meets::Meet, report};
use glam::DVec3;
use std::collections::BTreeSet;

/// Edges of the cage around a place that would turn over within which the others slow down for it, and how often a step
/// is halved there before the place stops.
const SLOWER: usize = 4;
pub(super) const HALVINGS: usize = 6;
/// Minimum fraction of projected triangle area retained in one step.
const MIN_STEP_AREA: f64 = 0.1;

#[derive(Clone, Copy)]
enum Orientation {
    Step,
    Start,
    Bend,
}

impl Orientation {
    /// Use the same triangle fan as the drawing. Opposite turns can cancel in a quad normal.
    fn reversed(self, face: &[usize], x: &[DVec3], y: &[DVec3]) -> bool {
        (1..face.len() - 1).any(|k| {
            let normal = |p: &[DVec3]| (p[face[k]] - p[face[0]]).cross(p[face[k + 1]] - p[face[0]]);
            let before = normal(x);
            let after = normal(y);
            if after == DVec3::ZERO {
                return before != DVec3::ZERO;
            }
            let projected = before.dot(after);
            match self {
                Self::Step => projected < MIN_STEP_AREA * before.length_squared(),
                Self::Start => projected < 0.,
                Self::Bend => projected < report::BACK * before.length() * after.length(),
            }
        })
    }
}

fn turned_over<'a>(faces: &'a [Vec<usize>], x: &'a [DVec3], y: &'a [DVec3]) -> impl Iterator<Item = &'a Vec<usize>> {
    faces.iter().filter(|face| Orientation::Step.reversed(face, x, y))
}

pub(in crate::subd) fn preserves_faces(faces: &[Vec<usize>], x: &[DVec3], y: &[DVec3]) -> bool {
    turned_over(faces, x, y).next().is_none()
}

pub(super) fn folding_controls(
    cage: &Cage,
    surface: &Surface,
    x: &[DVec3],
    y: &[DVec3],
    before: &[DVec3],
    after: &[DVec3],
) -> BTreeSet<usize> {
    let mut tight: BTreeSet<_> = turned_over(&cage.faces, x, y).flatten().copied().collect();
    for face in turned_over(&surface.faces, before, after) {
        tight.extend(contributors(surface, face));
    }
    tight
}

pub(super) fn slow_neighbors(edges: &BTreeSet<Edge>, part: &mut [f64]) {
    for _ in 0..SLOWER {
        for &(a, b) in edges {
            let slow = part[a].min(part[b]) + 1. / SLOWER as f64;
            part[a] = part[a].min(slow);
            part[b] = part[b].min(slow);
        }
    }
}

pub(super) fn rounded(points: &mut [DVec3]) {
    for p in points {
        *p = double(float(*p));
    }
}

/// Evaluation first reads rounded controls, then writes the limit samples as f32.
fn saved_samples(surface: &Surface, controls: &[DVec3]) -> Vec<DVec3> {
    let mut samples = surface.positions(controls);
    rounded(&mut samples);
    samples
}

impl Goal<'_> {
    // Free curves can deliberately roll a sheet through more than a right angle.
    pub(super) fn guarded(&self) -> bool {
        self.settings.settle
            || !self.point_goals.is_empty()
            || !self.settings.meets.is_empty()
            || self.is_held()
            || self.settings.separate.is_some()
            || self.stages.len() > 1
    }

    fn orientation(&self) -> Orientation {
        if self.guarded() {
            Orientation::Start
        } else {
            Orientation::Bend
        }
    }

    pub(super) fn reversals(&self, surface: &Surface, x: &[DVec3]) -> BTreeSet<usize> {
        let mut rest = self.rest.clone();
        rounded(&mut rest);
        let start = saved_samples(surface, &rest);
        let positions = saved_samples(surface, x);
        let cage = self
            .cage
            .faces
            .iter()
            .enumerate()
            .filter(|(_, f)| self.orientation().reversed(f, &rest, x))
            .map(|(i, _)| i);
        let evaluated = surface
            .faces
            .iter()
            .zip(&surface.parents)
            .filter(|(f, _)| self.orientation().reversed(f, &start, &positions))
            .map(|(_, &parent)| parent);
        cage.chain(evaluated).collect()
    }
}

#[derive(Clone, Copy)]
pub(super) enum StepLimit {
    Distance(f64),
    Guides,
    Settle,
}

pub(super) struct Guard<'a, 'c> {
    goal: &'a Goal<'c>,
    pub(super) grid: &'a Grid,
    output: &'a Surface,
    controls: Vec<DVec3>,
    samples: Vec<DVec3>,
    meets: Vec<Meet>,
}

fn contributors(surface: &Surface, face: &[usize]) -> impl Iterator<Item = usize> {
    face.iter()
        .flat_map(|&k| &surface.rows[k])
        .filter(|c| c.1 != 0.)
        .map(|c| c.0)
}

impl<'a, 'c> Guard<'a, 'c> {
    pub(super) fn new(goal: &'a Goal<'c>, grid: &'a Grid, output: &'a Grid) -> Self {
        let mut controls = goal.rest.clone();
        rounded(&mut controls);
        let meets = goal.build_meets(output);
        let output = &output.surface;
        let samples = saved_samples(output, &controls);
        Self {
            goal,
            grid,
            output,
            controls,
            samples,
            meets,
        }
    }

    fn blocked(&self, x: &[DVec3], pos: &[DVec3], next: &[DVec3], at: &[DVec3], limit: StepLimit) -> BTreeSet<usize> {
        let mut tight = folding_controls(self.goal.cage, &self.grid.surface, x, next, pos, at);
        let mut saved = next.to_vec();
        rounded(&mut saved);
        let orientation = self.goal.orientation();
        for face in &self.goal.cage.faces {
            if orientation.reversed(face, &self.controls, &saved) {
                tight.extend(face);
            }
        }
        // The following stage may have no residual and never take a step of its own.
        let samples = saved_samples(self.output, &saved);
        for face in &self.output.faces {
            // A concave corner can hide a reversal from the drawing diagonal until the next refinement.
            let opposite = [face[1], face[2], face[3], face[0]];
            if orientation.reversed(face, &self.samples, &samples)
                || (!self.goal.point_goals.is_empty() && orientation.reversed(&opposite, &self.samples, &samples))
            {
                tight.extend(contributors(self.output, face));
            }
        }
        if matches!(limit, StepLimit::Settle) {
            let folded = self.goal.folds(self.output, &samples, report::BACK);
            for (face, parent) in self.output.faces.iter().zip(&self.output.parents) {
                if folded.contains(parent) {
                    tight.extend(contributors(self.output, face));
                }
            }
        }
        for meet in &self.meets {
            for pair in &meet.pairs {
                let before_signed = apply(&pair.row_diff, x).dot(pair.normal);
                let pa = apply(&pair.row_a, &saved);
                let pb = apply(&pair.row_b, &saved);
                let after_signed = (pa - pb).dot(pair.normal);
                let rounding = f64::from(f32::EPSILON) * pa.length().max(pb.length()).max(1.0) * 4.0;
                if after_signed < -rounding && (before_signed >= -rounding || after_signed < before_signed) {
                    tight.extend(pair.row_diff.iter().map(|&(i, _)| i));
                }
            }
        }
        tight
    }

    /// Slow the controls around a face that would turn over, so a tight spot neither tears nor holds back the rest.
    pub(super) fn careful(
        &self,
        x: &[DVec3],
        pos: &[DVec3],
        dx: &[DVec3],
        limit: StepLimit,
    ) -> (Vec<DVec3>, Vec<DVec3>, Vec<f64>) {
        let mut part = match limit {
            StepLimit::Distance(most) => dx.iter().map(|d| (most / d.length()).min(1.)).collect(),
            StepLimit::Guides | StepLimit::Settle => vec![1.; x.len()],
        };
        let edges = std::cell::LazyCell::new(|| self.goal.cage.edges());
        for round in 0.. {
            if round > 0 || matches!(limit, StepLimit::Distance(_)) {
                slow_neighbors(&edges, &mut part);
                if let Some(twins) = &self.goal.twins {
                    part = (0..part.len()).map(|i| part[i].min(part[twins.of(i)])).collect();
                }
            }
            self.goal.locks.limit(&mut part);
            let mut next: Vec<_> = (0..x.len()).map(|i| x[i] + dx[i] * part[i]).collect();
            self.goal.locks.project(&self.goal.cage.positions, &mut next);
            let at = self.grid.surface.positions(&next);
            let mut tight = self.blocked(x, pos, &next, &at, limit);
            tight.retain(|&i| part[i] > 0.);
            if tight.is_empty() {
                return (next, at, part);
            }
            for i in tight {
                part[i] = if round < HALVINGS { part[i] / 2. } else { 0. };
            }
        }
        unreachable!("each round stops some of the controls")
    }
}
