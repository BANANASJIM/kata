//! Local step damping on the working grid and the surface that will be saved.
use super::{Cage, Edge, Goal, Grid, Surface, apply, double, float, held::Tight, meets::Meet, report};
use glam::DVec3;
use std::collections::BTreeSet;

/// Edges of the cage around a place that would turn over within which the others slow down for it, and how often a step
/// is halved there before the place stops.
const SLOWER: usize = 4;
pub(super) const HALVINGS: usize = 6;
/// Edges of the cage around a hard constraint within which a pull by curves must not turn a triangle over. Found by
/// trial: a curve that runs one row past a fixed half of a flat sheet turns over 450 triangles with 0, 262 with 1, 6 with
/// 2 and none with 3. The mouths and ears of three heads come out alike with 0 to 3, so it stays small.
pub(super) const TIGHT: usize = 2;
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

pub(in crate::subd) fn preserves_faces(faces: &[Vec<usize>], x: &[DVec3], y: &[DVec3]) -> bool {
    !faces.iter().any(|face| Orientation::Step.reversed(face, x, y))
}

/// Note a face that would turn over at each of the controls that move it.
fn blame(tight: &mut Tight, face: usize, controls: impl IntoIterator<Item = usize>) {
    for i in controls {
        tight.entry(i).or_default().insert(face);
    }
}

/// Controls of the `checked` cage faces that turn over from the first controls and samples to the second.
pub(super) fn folding_controls(
    cage: &Cage,
    surface: &Surface,
    (x, y): (&[DVec3], &[DVec3]),
    (before, after): (&[DVec3], &[DVec3]),
    checked: impl Fn(&usize) -> bool,
) -> Tight {
    let turned = |face: &[usize], x: &[DVec3], y: &[DVec3]| Orientation::Step.reversed(face, x, y);
    let mut tight = Tight::new();
    for (i, face) in cage.faces.iter().enumerate() {
        if checked(&i) && turned(face, x, y) {
            blame(&mut tight, i, face.iter().copied());
        }
    }
    for (face, parent) in surface.faces.iter().zip(&surface.parents) {
        if checked(parent) && turned(face, before, after) {
            blame(&mut tight, *parent, contributors(surface, face));
        }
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
    /// Cage faces beside a hard constraint, where a pull without room turns triangles over. Elsewhere narrow rows, as of
    /// lids and lips, fold on the way to their curves and open again, or roll through more than a right angle.
    pub(super) fn beside_constraints(&self) -> Vec<bool> {
        let mut near = vec![false; self.free.len()];
        for i in self.constraints().into_iter().flat_map(|(_, on)| on) {
            near[i] = true;
        }
        if let Some(twins) = &self.twins {
            near = (0..near.len()).map(|i| near[i] || near[twins.of(i)]).collect();
        }
        let edges = self.cage.edges();
        for _ in 0..TIGHT {
            let last = near.clone();
            for &(a, b) in &edges {
                near[a] |= last[b];
                near[b] |= last[a];
            }
        }
        self.cage
            .faces
            .iter()
            .map(|face| face.iter().any(|&i| near[i]))
            .collect()
    }

    fn orientation(&self, face: usize) -> Orientation {
        if self.constrained[face] {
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
            .filter(|&(i, f)| self.orientation(i).reversed(f, &rest, x))
            .map(|(i, _)| i);
        let evaluated = surface
            .faces
            .iter()
            .zip(&surface.parents)
            .filter(|&(f, &parent)| self.orientation(parent).reversed(f, &start, &positions))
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
    /// Whether to check every face, or only those beside a hard constraint.
    everywhere: bool,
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

/// A move that turns nothing over.
pub(super) struct Step {
    pub(super) x: Vec<DVec3>,
    pub(super) at: Vec<DVec3>,
    /// Part of the wanted move that each control made, and for the slowed ones the faces that would have turned over.
    pub(super) part: Vec<f64>,
    pub(super) because: Tight,
}

impl<'a, 'c> Guard<'a, 'c> {
    pub(super) fn new(goal: &'a Goal<'c>, grid: &'a Grid, output: &'a Grid, everywhere: bool) -> Self {
        let mut controls = goal.rest.clone();
        rounded(&mut controls);
        let meets = goal.build_meets(output);
        let output = &output.surface;
        let samples = saved_samples(output, &controls);
        Self {
            goal,
            everywhere,
            grid,
            output,
            controls,
            samples,
            meets,
        }
    }

    fn blocked(&self, x: &[DVec3], pos: &[DVec3], next: &[DVec3], at: &[DVec3], limit: StepLimit) -> Tight {
        let cage = self.goal.cage;
        let checked = |face: &usize| self.everywhere || self.goal.constrained[*face];
        let mut tight = folding_controls(cage, &self.grid.surface, (x, next), (pos, at), checked);
        let mut saved = next.to_vec();
        rounded(&mut saved);
        for (i, face) in cage.faces.iter().enumerate().filter(|(i, _)| checked(i)) {
            if self.goal.orientation(i).reversed(face, &self.controls, &saved) {
                blame(&mut tight, i, face.iter().copied());
            }
        }
        // The following stage may have no residual and never take a step of its own.
        let samples = saved_samples(self.output, &saved);
        let faces = self.output.faces.iter().zip(&self.output.parents);
        for (face, &parent) in faces.filter(|(_, parent)| checked(parent)) {
            let orientation = self.goal.orientation(parent);
            // A concave corner can hide a reversal from the drawing diagonal until the next refinement.
            let opposite = [face[1], face[2], face[3], face[0]];
            if orientation.reversed(face, &self.samples, &samples)
                || (!self.goal.point_goals.is_empty() && orientation.reversed(&opposite, &self.samples, &samples))
            {
                blame(&mut tight, parent, contributors(self.output, face));
            }
        }
        if matches!(limit, StepLimit::Settle) {
            let folded = self.goal.folds(self.output, &samples, report::BACK);
            for (face, parent) in self.output.faces.iter().zip(&self.output.parents) {
                if folded.contains(parent) {
                    blame(&mut tight, *parent, contributors(self.output, face));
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
                    let of_pair = |i: &usize| pair.row_diff.iter().any(|c| c.0 == *i);
                    for (i, face) in cage
                        .faces
                        .iter()
                        .enumerate()
                        .filter(|(_, face)| face.iter().any(of_pair))
                    {
                        blame(&mut tight, i, face.iter().copied().filter(|i| of_pair(i)));
                    }
                }
            }
        }
        tight
    }

    /// Slow the controls around a face that would turn over, so a tight spot neither tears nor holds back the rest.
    pub(super) fn careful(&self, x: &[DVec3], pos: &[DVec3], dx: &[DVec3], limit: StepLimit) -> Step {
        let mut part = match limit {
            StepLimit::Distance(most) => dx.iter().map(|d| (most / d.length()).min(1.)).collect(),
            StepLimit::Guides | StepLimit::Settle => vec![1.; x.len()],
        };
        let edges = std::cell::LazyCell::new(|| self.goal.cage.edges());
        let mut because = Tight::new();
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
            tight.retain(|&i, _| part[i] > 0.);
            if tight.is_empty() {
                return Step {
                    x: next,
                    at,
                    part,
                    because,
                };
            }
            for (i, faces) in tight {
                because.entry(i).or_default().extend(faces);
                part[i] = if round < HALVINGS { part[i] / 2. } else { 0. };
            }
        }
        unreachable!("each round stops some of the controls")
    }
}
