//! Local step damping on the working grid and the surface that will be saved.
use super::{Cage, Edge, Goal, Grid, Site, Surface, apply, double, float, held::Tight, meets::Meet, report};
use glam::DVec3;
use std::collections::BTreeSet;
use std::sync::OnceLock;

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

/// A turn can reverse across the other diagonal without reversing either triangle of the drawing.
fn nonconvex(face: &[usize], points: &[DVec3]) -> bool {
    let &[a, b, c, d] = face else { return false };
    crate::topology::nonconvex_corners([a, b, c, d].map(|i| double(float(points[i]))))
        .next()
        .is_some()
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

/// The start and the end of a move, with the cage faces that are folded at the end.
pub(super) struct Ends {
    shapes: [Saved; 2],
    folded: BTreeSet<usize>,
}

/// A cage and samples of its surface as they are saved.
struct Saved {
    controls: Vec<DVec3>,
    samples: Vec<DVec3>,
}

impl Saved {
    /// Evaluation first reads rounded controls, then writes the limit samples as f32.
    fn new(surface: &Surface, mut controls: Vec<DVec3>) -> Self {
        rounded(&mut controls);
        let mut samples = surface.positions(&controls);
        rounded(&mut samples);
        Self { controls, samples }
    }
}

/// A concave corner can hide a reversal from the drawing diagonal until the next refinement.
const fn opposite(face: &[usize]) -> [usize; 4] {
    [face[1], face[2], face[3], face[0]]
}

impl Goal<'_> {
    /// A curve or partial stiffness can leave controls through the opposite wall while their limit surface
    /// stays clear. Move only those controls towards their own limit points, as little as clears the cage.
    pub(super) fn clear_cage(&self, look: &report::Look) -> Result<Option<Vec<DVec3>>, String> {
        if self.targets.is_empty() && self.lines.is_empty() {
            return Ok(None);
        }
        let crossed = look.cage_crossings(self)?;
        if crossed.iter().all(|c| c.on_start) {
            return Ok(None);
        }
        let (grid, x) = (look.grid, look.x);
        let positions = grid.surface.positions(x);
        let mut moves = vec![DVec3::ZERO; x.len()];
        for &face in crossed.iter().filter(|c| !c.on_start).flat_map(|c| &c.faces) {
            for &i in &self.cage.faces[face] {
                moves[i] = self.free[i] * (positions[i] - x[i]) * self.compliance[i];
                if let Some(twins) = &self.twins {
                    moves[twins.of(i)] = super::twins::flip(moves[i]);
                }
            }
        }
        for (i, sites) in look.tracks.iter().enumerate() {
            let moves_line = sites
                .iter()
                .any(|(_, _, site)| site.row.iter().any(|&(j, _)| moves[j] != DVec3::ZERO));
            if moves_line
                && self
                    .lines
                    .iter()
                    .enumerate()
                    .any(|(j, line)| i != j && self.lines[i].coincides(line))
            {
                return Ok(None);
            }
        }
        let guard = Guard::new(self, grid, grid, true);
        let folded = self.turned_back(&grid.surface, x);
        let walls = super::crossings::Triangles::new(&self.cage.faces, |i| i, |_, _| true)?;
        for halves in (0..=HALVINGS).rev() {
            let dx: Vec<_> = moves.iter().map(|d| *d / f64::from(1_u32 << halves)).collect();
            let mut step = guard.careful(x, &positions, &dx, StepLimit::Settle(&folded));
            rounded(&mut step.x);
            if walls.pairs(&step.x).is_empty() {
                for meet in &guard.meets {
                    for pair in &meet.pairs {
                        let miss = |p| meet.violation(pair, apply(&pair.row_diff, p));
                        if miss(&step.x) > pair.tolerance.max(miss(x)) {
                            return Ok(None);
                        }
                    }
                }
                let next = report::Look::new(self, grid, look.sites, &step.x)?;
                if self
                    .crossings(&next, &grid.surface.positions(&step.x))?
                    .iter()
                    .all(|c| c.on_start)
                {
                    return Ok(Some(step.x));
                }
            }
        }
        Ok(None)
    }

    /// Cage faces beside a hard constraint, where a pull without room turns triangles over. Elsewhere narrow rows, as of
    /// lids and lips, fold on the way to their curves and open again, or roll through more than a right angle.
    pub(super) fn beside_constraints(&self, sites: &[Site], steps: usize) -> Vec<bool> {
        let mut near = vec![false; self.free.len()];
        for &(i, _) in sites.iter().flat_map(|site| &site.row) {
            near[i] = true;
        }
        for i in self.constraints().into_iter().flat_map(|(_, on)| on) {
            near[i] = true;
        }
        if let Some(twins) = &self.twins {
            near = (0..near.len()).map(|i| near[i] || near[twins.of(i)]).collect();
        }
        let edges = self.cage.edges();
        for _ in 0..steps {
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

    /// Keep the slowdown around a new crossing out of the rows that have to reach a guide.
    pub(super) fn free_walls(&mut self, sites: &[Site]) -> Result<super::crossings::Triangles, String> {
        let near = self.beside_constraints(sites, SLOWER);
        let free = |f: usize| !near[f] && self.patches[self.owner[f]].weight > 0.;
        if let Some(twins) = &mut self.twins {
            for (f, face) in self.cage.faces.iter().enumerate() {
                if free(f) {
                    twins.free_wall(face, &self.rest);
                }
            }
        }
        super::crossings::Triangles::new(&self.cage.faces, |f| f, |_, f| free(f))
    }

    fn orientation(&self, face: usize) -> Orientation {
        if self.constrained[face] {
            Orientation::Start
        } else {
            Orientation::Bend
        }
    }

    /// Cage faces where the surface turns back onto itself and did not on the start.
    pub(super) fn turned_back(&self, surface: &Surface, x: &[DVec3]) -> BTreeSet<usize> {
        let least = if self.settings.guided() { report::BACK } else { 0. };
        let mut folded = self.folds(surface, &surface.positions(x), least);
        folded.extend(self.reversals(surface, x));
        folded
    }

    fn reversals(&self, surface: &Surface, x: &[DVec3]) -> BTreeSet<usize> {
        let start = Saved::new(surface, self.rest.clone());
        let now = Saved::new(surface, x.to_vec());
        let cage = self
            .cage
            .faces
            .iter()
            .enumerate()
            .filter(|&(i, f)| self.orientation(i).reversed(f, &start.controls, x))
            .map(|(i, _)| i);
        let evaluated = surface
            .faces
            .iter()
            .zip(&surface.parents)
            .filter(|&(f, &parent)| self.orientation(parent).reversed(f, &start.samples, &now.samples))
            .map(|(_, &parent)| parent);
        cage.chain(evaluated).collect()
    }
}

#[derive(Clone, Copy)]
pub(super) enum StepLimit<'a> {
    Distance(f64),
    Guides,
    /// Without folds but for those on these cage faces.
    Settle(&'a BTreeSet<usize>),
}

pub(super) struct Guard<'a, 'c> {
    goal: &'a Goal<'c>,
    /// Whether to check every face, or only those beside a hard constraint.
    everywhere: bool,
    pub(super) grid: &'a Grid,
    output: &'a Surface,
    start: Saved,
    meets: Vec<Meet>,
    edges: OnceLock<BTreeSet<Edge>>,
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
    /// Part of the wanted move that each control made, and for the slowed ones the faces that would have turned over or crossed.
    pub(super) part: Vec<f64>,
    pub(super) because: Tight,
}

impl<'a, 'c> Guard<'a, 'c> {
    pub(super) fn new(goal: &'a Goal<'c>, grid: &'a Grid, output: &'a Grid, everywhere: bool) -> Self {
        let meets = goal.build_meets(output);
        let output = &output.surface;
        Self {
            goal,
            everywhere,
            grid,
            output,
            start: Saved::new(output, goal.rest.clone()),
            meets,
            edges: OnceLock::new(),
        }
    }

    fn blocked(&self, x: &[DVec3], pos: &[DVec3], next: &[DVec3], at: &[DVec3], limit: StepLimit) -> Tight {
        let cage = self.goal.cage;
        let checked = |face: &usize| self.everywhere || self.goal.constrained[*face];
        let mut tight = folding_controls(cage, &self.grid.surface, (x, next), (pos, at), checked);
        // Without settle, a curve can roll a loose part back on itself, as when closing a slit.
        for (i, face) in cage.faces.iter().enumerate() {
            if (checked(&i) || self.goal.settings.settle) && nonconvex(face, next) && !nonconvex(face, x) {
                blame(&mut tight, i, face.iter().copied());
            }
        }
        if let StepLimit::Settle(folded) = limit {
            let mut new = self.goal.turned_back(self.output, next);
            new.retain(|face| !folded.contains(face));
            let faces = self.output.faces.iter().zip(&self.output.parents);
            for (face, parent) in faces.filter(|(_, parent)| new.contains(parent)) {
                blame(&mut tight, *parent, contributors(self.output, face));
            }
            self.cross(x, next, &mut tight);
            return tight;
        }
        if !self.everywhere && !self.goal.constrained.contains(&true) {
            return tight;
        }
        // The following stage may have no residual and never take a step of its own.
        let Saved { controls, samples } = Saved::new(self.output, next.to_vec());
        for (i, face) in cage.faces.iter().enumerate().filter(|(i, _)| checked(i)) {
            if self.goal.orientation(i).reversed(face, &self.start.controls, &controls) {
                blame(&mut tight, i, face.iter().copied());
            }
        }
        let faces = self.output.faces.iter().zip(&self.output.parents);
        for (face, &parent) in faces.filter(|(_, parent)| checked(parent)) {
            let orientation = self.goal.orientation(parent);
            let reversed = |face: &[usize]| orientation.reversed(face, &self.start.samples, &samples);
            if reversed(face) || (!self.goal.point_goals.is_empty() && reversed(&opposite(face))) {
                blame(&mut tight, parent, contributors(self.output, face));
            }
        }
        self.cross(x, &controls, &mut tight);
        tight
    }

    /// The ends of a move that goes from the first controls to the second.
    pub(super) fn ends(&self, x: [&[DVec3]; 2]) -> Ends {
        let shapes = x.map(|x| Saved::new(self.output, x.to_vec()));
        let folded = self.goal.turned_back(self.output, &shapes[1].controls);
        Ends { shapes, folded }
    }

    /// Controls of the faces that turned over between the two ends of a move: they face away from both, or the report
    /// would name them as folded there but not at the end.
    pub(super) fn between(&self, ends: &Ends, next: &[DVec3]) -> Tight {
        let now = Saved::new(self.output, next.to_vec());
        let turned = |face: &[usize], of: fn(&Saved) -> &[DVec3]| {
            let turned_from = |end: &Saved| Orientation::Start.reversed(face, of(end), of(&now));
            ends.shapes.iter().all(turned_from)
        };
        let mut tight = Tight::new();
        for (i, face) in self.goal.cage.faces.iter().enumerate() {
            if turned(face, |shape| &shape.controls)
                || (nonconvex(face, &now.controls) && ends.shapes.iter().all(|s| !nonconvex(face, &s.controls)))
            {
                blame(&mut tight, i, face.iter().copied());
            }
        }
        let mut folded = self.goal.turned_back(self.output, &now.controls);
        folded.retain(|face| !ends.folded.contains(face));
        for (face, parent) in self.output.faces.iter().zip(&self.output.parents) {
            let turned = |face: &[usize]| turned(face, |shape| &shape.samples);
            if folded.contains(parent) || turned(face) || turned(&opposite(face)) {
                blame(&mut tight, *parent, contributors(self.output, face));
            }
        }
        self.cross(&ends.shapes[0].controls, &now.controls, &mut tight);
        tight
    }

    fn cross(&self, x: &[DVec3], saved: &[DVec3], tight: &mut Tight) {
        // A boundary projection can carry a whole group across the plane after the solve.
        // Shorten the projected step as a group so the lock stays rigid.
        if let Some(twins) = &self.goal.twins {
            for (i, (&p, &q)) in x.iter().zip(saved).enumerate() {
                if twins.swaps(i, p, q) {
                    tight.entry(i).or_default();
                }
            }
        }
        for pair in self.meets.iter().flat_map(|meet| &meet.pairs) {
            let before_signed = apply(&pair.row_diff, x).dot(pair.normal);
            let pa = apply(&pair.row_a, saved);
            let pb = apply(&pair.row_b, saved);
            let after_signed = (pa - pb).dot(pair.normal);
            let rounding = f64::from(f32::EPSILON) * pa.length().max(pb.length()).max(1.0) * 4.0;
            if after_signed < -rounding && (before_signed >= -rounding || after_signed < before_signed) {
                let of_pair = |i: &usize| pair.row_diff.iter().any(|c| c.0 == *i);
                let faces = self.goal.cage.faces.iter().enumerate();
                for (i, face) in faces.filter(|(_, face)| face.iter().any(of_pair)) {
                    blame(tight, i, face.iter().copied().filter(|i| of_pair(i)));
                }
            }
        }
    }

    /// Slow the controls around a face that would turn over, so a tight spot neither tears nor holds back the rest.
    pub(super) fn careful(&self, x: &[DVec3], pos: &[DVec3], dx: &[DVec3], limit: StepLimit) -> Step {
        let mut part = match limit {
            StepLimit::Distance(most) => dx.iter().map(|d| (most / d.length()).min(1.)).collect(),
            StepLimit::Guides | StepLimit::Settle(_) => vec![1.; x.len()],
        };
        let cage = self.goal.cage;
        let walls = &self.goal.free_faces;
        let prior = std::cell::LazyCell::new(|| walls.pairs(x));
        let mut because = Tight::new();
        for round in 0.. {
            if round > 0 || matches!(limit, StepLimit::Distance(_)) {
                slow_neighbors(self.edges.get_or_init(|| cage.edges()), &mut part);
                if let Some(twins) = &self.goal.twins {
                    twins.limit(&mut part);
                }
            }
            self.goal.locks.limit(&mut part);
            let mut next: Vec<_> = (0..x.len()).map(|i| x[i] + dx[i] * part[i]).collect();
            self.goal.locks.project(&self.goal.cage.positions, &mut next);
            let at = self.grid.surface.positions(&next);
            let mut tight = self.blocked(x, pos, &next, &at, limit);
            tight.retain(|&i, _| part[i] > 0.);
            // Opposing faces can pass through each other without either turning over. Where separate target
            // pieces intersect, let the pull finish so it can release the affected patch as a whole.
            if tight.is_empty() && matches!(limit, StepLimit::Distance(_)) {
                for (pair, point) in walls.pairs(&next) {
                    if self.goal.beside_seam(point) || prior.contains_key(&pair) {
                        continue;
                    }
                    for face in pair {
                        blame(
                            &mut tight,
                            face,
                            cage.faces[face].iter().copied().filter(|&i| part[i] > 0.),
                        );
                    }
                }
            }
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
