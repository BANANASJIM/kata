//! Order direct writes across parts. All selections at one time read the same
//! input. Other parts follow that change once before the next edit begins.
use super::{Replayed, articulation, extend, members, rebuild, rewind, supports};
use crate::{Error, recipe::edit::Release, typed};
use kata_model::{Mesh, PartTree, SemanticPath, Step};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

type Parts = BTreeMap<SemanticPath, Vec<Arc<Step>>>;
#[derive(Default)]
pub struct Stages {
    steps: BTreeMap<u64, Parts>,
    /// Where each part with timed steps from the start is cut.
    cuts: BTreeMap<SemanticPath, usize>,
    changes: articulation::history::Changes,
    paint_overrides: BTreeMap<SemanticPath, Option<String>>,
}

pub(super) fn order(step: &Step) -> Option<u64> {
    step.order.or_else(|| match step.op.as_str() {
        crate::recipe::DEFORM | crate::recipe::edit::EDIT => step.stash["order"]
            .as_u64()
            .or_else(|| step.stash["transform"].as_u64()),
        _ => None,
    })
}

pub(super) fn is_transform(step: &Step) -> bool {
    articulation::motion::is_motion(step)
        || matches!(step.op.as_str(), crate::recipe::DEFORM | crate::recipe::JOINT_POSE)
}

fn local(step: &Step) -> bool {
    is_transform(step) || matches!(step.op.as_str(), crate::recipe::SCULPT | crate::recipe::edit::EDIT)
}

pub fn next(tree: &PartTree) -> u64 {
    tree.parts
        .values()
        .flat_map(|m| &m.recipe)
        .filter_map(|s| order(s))
        .max()
        .unwrap_or(0)
        + 1
}

/// Record and apply a new edit with the same downstream replay as a revision.
pub fn append_step(tree: &PartTree, path: &SemanticPath, mut step: Step) -> Result<(PartTree, Replayed), Error> {
    step.order = Some(next(tree));
    let mesh = &tree.parts[path];
    let mut work = tree.clone();
    crate::recipe::edit::checkpoint(&mut work.parts.get_mut(path).expect("part").recipe, mesh);
    let mut report = Replayed::default();
    let applied = extend(work, path, &[Arc::new(step)], &mut report)?;
    let value = Placements::default().advance(tree, applied, BTreeSet::from([path.clone()]), &mut report)?;
    Ok((value, report))
}

/// Install a precomputed write, including simultaneous group members.
pub fn stamp(before: &Mesh, mesh: &mut Mesh, mut step: Step, at: u64) {
    mesh.recipe.clone_from(&before.recipe);
    crate::recipe::edit::checkpoint(&mut mesh.recipe, before);
    step.order = Some(at);
    crate::recipe::edit::push(&mut mesh.recipe, step, before.bare());
}

pub fn resolve(tree: &PartTree, step: &mut Step) -> Result<(), Error> {
    let mut raw = step.params["field"].clone();
    let field: crate::reshape::FieldSpec = typed("field", &raw)?;
    let mut refs = Vec::new();
    for term in field.terms {
        term.collect_parts(&mut refs);
    }
    if let Some(stash) = step.stash.as_object_mut() {
        stash.remove("resolved");
    }
    if !refs.is_empty() {
        for input in refs {
            members::pin(&mut raw, &input, tree)?;
        }
        step.stash["resolved"] = raw;
    }
    Ok(())
}

// A retired operation can leave a later step with a saved output but
// no way to recover its input. Only writes above that checkpoint can run.
fn history_start(mesh: &Mesh) -> usize {
    mesh.recipe
        .iter()
        .enumerate()
        .rfind(|(i, s)| s.output.is_some() && order(s).is_some() && super::origin(mesh, *i).is_err())
        .map_or(0, |(i, _)| i + 1)
}

pub(super) fn cut(mesh: &Mesh, start: u64) -> usize {
    mesh.recipe
        .iter()
        .enumerate()
        .skip(history_start(mesh))
        .find(|(_, s)| order(s).is_some_and(|i| i >= start))
        .map_or(mesh.recipe.len(), |(i, _)| i)
}

/// Until the first local field the initial dependency graph is enough.
/// Later writes, including new readers, must run in installation order.
pub fn first(tree: &PartTree) -> Option<u64> {
    tree.parts
        .values()
        .flat_map(|m| {
            let mut attached = false;
            m.recipe[history_start(m)..].iter().filter(move |s| {
                let after_link = attached;
                attached |= crate::core::connections::is_link(s);
                local(s) || (after_link && !crate::core::connections::is_link(s) && !members::is_layout(s))
            })
        })
        .filter_map(|s| order(s))
        .min()
}

pub fn after_layout(tree: &PartTree, driver: &SemanticPath, index: usize) -> Option<u64> {
    tree.parts[driver].recipe[index + 1..]
        .iter()
        .filter(|s| local(s))
        .filter_map(|s| order(s))
        .min()
}

// A field reads the start of the stage even if that field also moved the rig.
fn prepare_inputs(before: &PartTree, tree: &mut PartTree, parts: &mut Parts) -> Result<bool, Error> {
    let mut rig_edit = false;
    for (path, steps) in parts {
        let root = &mut steps[0];
        if root.reads.is_empty() {
            let motion = articulation::motion::is_motion(root);
            if root.op == crate::recipe::JOINT_POSE {
                articulation::capture(tree, Arc::make_mut(root))?;
            } else if motion || (root.op == crate::recipe::DEFORM && root.stash.get("rig").is_some()) {
                rig_edit |= motion;
                articulation::motion::prepare(tree, Arc::make_mut(root))?;
            }
        }
        if root.op == crate::recipe::DEFORM && !root.params["field"].is_null() {
            resolve(before, Arc::make_mut(root))
                .map_err(|error| super::at_step(&super::label(path, steps, 0), error))?;
        }
    }
    Ok(rig_edit)
}

impl Stages {
    pub fn take(tree: &PartTree, start: u64) -> Result<(PartTree, Self), Error> {
        Self::split(tree, start, &BTreeSet::new(), false, &mut Replayed::scratch())
    }
    /// The parts with a caller's step that reads a part whose timed steps were cut, as a whole or at or after the
    /// cut, or reads such a part: run on the cut part, it would see a result the character never had.
    #[must_use]
    pub fn held(&self, tree: &PartTree) -> BTreeSet<SemanticPath> {
        let mut held = BTreeSet::new();
        loop {
            let unfinished = |read: &SemanticPath, at: Option<usize>| {
                held.contains(read) || self.cuts.get(read).is_some_and(|&cut| at.is_none_or(|at| at >= cut))
            };
            let waits = |step: &Step| {
                step.op == crate::recipe::FREEFORM
                    && (supports::inputs(step).iter().any(|read| unfinished(read, None))
                        || super::pinned(step).iter().any(|(read, name)| {
                            let at = tree
                                .parts
                                .get(read)
                                .and_then(|m| super::find(m, read.as_str(), name).ok());
                            unfinished(read, Some(at.unwrap_or(usize::MAX)))
                        }))
            };
            let more: Vec<SemanticPath> = tree
                .parts
                .iter()
                .filter(|(path, mesh)| !held.contains(*path) && mesh.recipe.iter().any(|s| waits(s)))
                .map(|(path, _)| path.clone())
                .collect();
            if more.is_empty() {
                return held;
            }
            held.extend(more);
        }
    }

    /// Whether `path` has timed steps from the start.
    #[must_use]
    pub fn cuts(&self, path: &SemanticPath) -> bool {
        self.cuts.contains_key(path)
    }

    /// Editing a layer may need to run older steps to recover its input
    /// after loading. Their warnings belong in the receipt.
    pub fn before_edit(tree: &PartTree, start: u64, report: &mut Replayed) -> Result<(PartTree, Self), Error> {
        let mut earlier = Replayed::scratch();
        let result = Self::split(tree, start, &BTreeSet::new(), false, &mut earlier)?;
        report.absorb(earlier);
        Ok(result)
    }

    fn split(
        tree: &PartTree,
        start: u64,
        recapture: &BTreeSet<SemanticPath>,
        whole: bool,
        report: &mut Replayed,
    ) -> Result<(PartTree, Self), Error> {
        let mut base = tree.clone();
        let mut stages = Self::default();
        let mut changed = BTreeSet::new();

        let cuts: BTreeMap<_, _> = tree
            .parts
            .iter()
            .map(|(path, mesh)| (path.clone(), cut(mesh, start)))
            .collect();
        stages.cuts = cuts
            .iter()
            .filter(|(path, at)| **at < tree.parts[*path].recipe.len())
            .map(|(path, at)| (path.clone(), *at))
            .collect();
        // A caller's step that reads what the timed steps finish does not run on the unfinished part: it hands on
        // its sample here, and runs when they are re-applied.
        let outer = std::mem::replace(&mut report.held, stages.held(tree));
        for (path, mesh) in &tree.parts {
            let later = &mesh.recipe[cuts[path]..];
            if later.iter().any(|s| s.params["paint_slot"].is_string()) && !super::painted(mesh, later) {
                stages.paint_overrides.insert(path.clone(), mesh.material.clone());
            }
            let mut key = start;
            for (index, s) in mesh.recipe.iter().enumerate().skip(cuts[path]) {
                if let Some(id) = order(s) {
                    key = id;
                }
                let mut kept = s.clone();
                Arc::make_mut(&mut kept).id = Some(s.name(index));
                stages
                    .steps
                    .entry(key)
                    .or_default()
                    .entry(path.clone())
                    .or_default()
                    .push(kept);
            }
        }
        let mut started = BTreeSet::new();
        let mut rewound = BTreeSet::new();
        for (path, from, until) in supports::segments(tree, &tree.parts.keys().cloned().collect())? {
            let mesh = &tree.parts[&path];
            let cut = cuts[&path];
            let until = until.min(cut);
            let reads = |s: &Arc<Step>| {
                (recapture.contains(&path) && crate::core::connections::is_link(s))
                    || (s.op != crate::recipe::FREEFORM && supports::all_inputs(s).iter().any(|p| changed.contains(p)))
            };
            let begin = if whole || started.contains(&path) {
                Some(from)
            } else {
                mesh.recipe[from..until.max(from)]
                    .iter()
                    .position(reads)
                    .map(|i| from + i)
            };
            if let Some(begin) = begin.filter(|&begin| begin < until) {
                base = rebuild(&base, &path, begin, &mesh.recipe[begin..until], report)?;
                started.insert(path.clone());
                changed.insert(path.clone());
            }
            if until == cut && !started.contains(&path) && cut < mesh.recipe.len() && rewound.insert(path.clone()) {
                let mut prior = rewind(&base, &path, cut, report)?;
                super::retain_skin(mesh, &mut prior);
                // A checkpoint predates appearance overrides made outside the recipe.
                if !super::painted(mesh, &mesh.recipe[cut..]) {
                    prior.material.clone_from(&mesh.material);
                }
                prior.layer = mesh.layer;
                prior.smooth_grazing = mesh.smooth_grazing;
                base.parts.insert(path.clone(), prior);
                changed.insert(path);
            }
        }
        report.held = outer;
        stages.changes = articulation::history::rewind(
            &mut base,
            stages.steps.iter_mut().flat_map(|(&at, parts)| {
                parts
                    .values_mut()
                    .flat_map(|steps| steps.iter_mut())
                    .map(move |step| (at, step))
            }),
        )?;
        Ok((base, stages))
    }

    pub(super) fn revise_material(&mut self, path: &SemanticPath, prior: &Step, next: &Step) {
        if super::material_changed(prior, next) {
            self.paint_overrides.remove(path);
        }
    }

    /// Recover just the simultaneous write at this cut, excluding later local edits.
    pub fn first_write(mut self, tree: &PartTree, at: u64) -> Result<PartTree, Error> {
        self.steps.retain(|&order, _| order == at);
        for steps in self.steps.values_mut().flat_map(|parts| parts.values_mut()) {
            steps.truncate(1);
        }
        self.replay(tree.clone(), &mut Replayed::scratch())
    }

    pub fn replay(self, mut tree: PartTree, report: &mut Replayed) -> Result<PartTree, Error> {
        let mut placements = Placements::default();
        for (at, mut parts) in self.steps {
            let before = tree.clone();
            let rig_edit = prepare_inputs(&before, &mut tree, &mut parts)?;
            // A former member keeps just its difference from its supports.
            // Let it follow those supports first. The members still selected
            // by the layout must not also follow that difference.
            let offsets: Parts = if parts.values().any(|s| members::is_layout(&s[0])) {
                parts
                    .extract_if(.., |_, s| s[0].op == crate::recipe::edit::EDIT)
                    .collect()
            } else {
                Parts::new()
            };
            let roots: BTreeSet<_> = parts.keys().cloned().collect();
            // Every driver must be present before a member looks up its field.
            for children in [false, true] {
                for (path, steps) in &parts {
                    if steps[0].reads.is_empty() == children {
                        continue;
                    }
                    tree = extend(tree, path, &steps[..1], report)?;
                }
            }
            for root in parts
                .values()
                .map(|steps| &steps[0])
                .filter(|s| s.op == crate::recipe::JOINT_POSE && s.reads.is_empty())
            {
                articulation::rig::advance(&mut tree, root)?;
            }
            self.changes.apply(at, &mut tree)?;
            // with_part edits a local layer. At a cut these layers already
            // include each reader's own difference from the surviving graph.
            if !rig_edit && parts.values().any(|s| s[0].op != crate::recipe::edit::EDIT) {
                tree = placements.advance(&before, tree, roots, report)?;
            } else {
                placements.0.clear();
            }
            if !offsets.is_empty() {
                let before = tree.clone();
                let direct = parts.keys().chain(offsets.keys()).cloned().collect();
                for (path, steps) in offsets {
                    tree = extend(tree, &path, &steps, report)?;
                }
                tree = placements.advance(&before, tree, direct, report)?;
            }
            // The selection ends with the field. A later local edit (including
            // one that holds a lost support) also reaches fellow members.
            for (path, steps) in parts {
                if steps.len() > 1 {
                    let before = tree.clone();
                    tree = extend(tree, &path, &steps[1..], report)?;
                    tree = placements.advance(&before, tree, BTreeSet::from([path]), report)?;
                }
            }
        }
        // Paint must refresh its image even when a later material override hides it.
        for (path, material) in self.paint_overrides {
            if let Some(part) = tree.parts.get_mut(&path) {
                part.material = material;
            }
        }
        Ok(tree)
    }
}

pub fn revise(
    tree: &PartTree,
    path: &SemanticPath,
    index: usize,
    next: Step,
    start: u64,
    report: &mut Replayed,
) -> Result<PartTree, Error> {
    let mut original = tree.clone();
    original.parts.get_mut(path).expect("selected").recipe[index] = Arc::new(next);
    let (mut base, mut stages) = Stages::take(&original, start)?;
    let prior = &tree.parts[path].recipe[index];
    let revised = &original.parts[path].recipe[index];
    stages.revise_material(path, prior, revised);
    if members::is_layout(prior) && prior.reads.is_empty() {
        articulation::layout::revise(&mut base, prior, revised)?;
    }
    stages.replay(base, report)
}

/// Ordered edits carry the change in placement on top of their visible result.
/// Attachments on either side of such an edit still share one placement.
pub fn placement(steps: &[Arc<Step>]) -> (&[Arc<Step>], impl Iterator<Item = (usize, &Arc<Step>)>) {
    use crate::core::connections::is_link;
    let attachment = is_link(&steps[0]);
    let end = steps
        .iter()
        .enumerate()
        .position(|(i, s)| {
            members::is_layout(s) || (order(s).is_some() && (is_transform(s) || (attachment && i > 0 && !is_link(s))))
        })
        .unwrap_or(steps.len());
    let peers = steps
        .iter()
        .enumerate()
        .skip(end)
        .filter(move |(_, s)| attachment && is_link(s));
    (&steps[..end], peers)
}

/// During one replay a placement just computed on the new supports is
/// the starting placement for the next step. Keep only consecutive
/// readers of the same recipe prefix. Never persist a second mesh.
#[derive(Default)]
pub struct Placements(BTreeMap<(SemanticPath, usize), Mesh>);

impl Placements {
    /// Direct selections have already been written. For each other reader,
    /// measure the change of its placement on the same input on both sides of
    /// this step. Apply that difference to its visible points. This also works
    /// for fields without an inverse, such as masks and overlapping falloffs.
    pub fn advance(
        &mut self,
        before: &PartTree,
        tree: PartTree,
        roots: BTreeSet<SemanticPath>,
        report: &mut Replayed,
    ) -> Result<PartTree, Error> {
        self.advance_group(before, tree, roots, report, None)
    }

    pub fn advance_group(
        &mut self,
        before: &PartTree,
        tree: PartTree,
        roots: BTreeSet<SemanticPath>,
        report: &mut Replayed,
        group: Option<&super::Members>,
    ) -> Result<PartTree, Error> {
        // Each root gained steps after those it had.
        let changed = roots
            .into_iter()
            .map(|root| {
                let from = before.parts.get(&root).map_or(0, |mesh| mesh.recipe.len());
                (root, from)
            })
            .collect();
        self.advance_from(before, tree, changed, report, group)
    }

    /// As `advance_group`, with the first step of each root that changed.
    pub fn advance_from(
        &mut self,
        before: &PartTree,
        tree: PartTree,
        changed: supports::Changed,
        report: &mut Replayed,
        group: Option<&super::Members>,
    ) -> Result<PartTree, Error> {
        let source = tree.clone();
        self.propagate(before, tree, &source, changed, &BTreeMap::new(), report, group)
    }

    /// After the changed parts ran their own steps as far as `ran` says, every affected segment in order, each
    /// when what it reads is complete: the rest of each changed part, and the readers. A built-in follower whose
    /// placement an ordered edit fixes follows by that placement; any other reader runs its segments again on
    /// its real input. `source` holds the full recipe of each part in `ran`; `before` is the character before
    /// the change.
    #[expect(clippy::too_many_arguments, reason = "the replay state and the plan")]
    pub fn propagate(
        &mut self,
        before: &PartTree,
        mut tree: PartTree,
        source: &PartTree,
        changed: supports::Changed,
        ran: &BTreeMap<SemanticPath, usize>,
        report: &mut Replayed,
        group: Option<&super::Members>,
    ) -> Result<PartTree, Error> {
        let mut planned = tree.clone();
        for path in ran.keys() {
            if let (Some(mesh), Some(full)) = (planned.parts.get_mut(path), source.parts.get(path)) {
                mesh.recipe.clone_from(&full.recipe);
            }
        }
        let mut previous = std::mem::take(&mut self.0);
        let mut started = BTreeSet::new();
        let mut carried = BTreeSet::new();
        for (path, from, until) in supports::following(&planned, changed, ran, group)? {
            if carried.contains(&path) || (report.held.contains(&path) && !ran.contains_key(&path)) {
                continue;
            }
            let steps = &planned.parts[&path].recipe;
            if !ran.contains_key(&path)
                && started.insert(path.clone())
                && let Some(moved) = self.carry_one(before, &tree, &path, from, &mut previous, report)?
            {
                tree = moved;
                carried.insert(path);
                continue;
            }
            tree = rebuild(&tree, &path, from, &steps[from..until], report)?;
        }
        Ok(tree)
    }

    /// The reader moved by the change of its placement on both sides of this change, when an ordered edit or a
    /// layout fixes that placement; None when it runs its steps again instead.
    fn carry_one(
        &mut self,
        before: &PartTree,
        tree: &PartTree,
        path: &SemanticPath,
        index: usize,
        previous: &mut BTreeMap<(SemanticPath, usize), Mesh>,
        report: &mut Replayed,
    ) -> Result<Option<PartTree>, Error> {
        let mesh = &before.parts[path];
        let index = if crate::core::connections::is_link(&mesh.recipe[index]) {
            crate::core::connections::origin(&mesh.recipe, index)
        } else {
            index
        };
        let steps = &mesh.recipe[index..];
        let (head, peers) = placement(steps);
        // A caller's step computes its result from its input: run it and the edits after it again on the new
        // input, as recorded, rather than carry a placement offset onto the part.
        let computed = steps.iter().any(|s| s.op == crate::recipe::FREEFORM);
        // A step another part reads needs its own output on the new input, which a carried offset does not give.
        let read = tree
            .parts
            .iter()
            .filter(|(other, _)| *other != path)
            .flat_map(|(_, other)| other.recipe.iter().flat_map(|s| super::pinned(s)))
            .any(|(part, name)| part == *path && super::find(mesh, path.as_str(), &name).is_ok_and(|at| at >= index));
        if computed
            || read
            || (head.len() == steps.len() && !mesh.recipe[..index].iter().any(|s| members::is_layout(s)))
        {
            return Ok(None);
        }
        let mut scratch = Replayed::scratch();
        let mut start = rewind(before, path, index, &mut scratch)?;
        // Earlier layout parameters are already reflected in both shapes.
        start.recipe.retain(|s| !members::is_layout(s));
        let mut prefix = head.to_vec();
        for (i, later) in peers {
            let mut peer = later.clone();
            Arc::make_mut(&mut peer).id = Some(later.name(index + i));
            prefix.push(peer);
        }
        let placement = |state: &PartTree, notes: &mut Replayed| {
            let mut work = state.clone();
            work.parts.insert(path.clone(), start.clone());
            extend(work, path, &prefix, notes)
        };
        let key = (path.clone(), index);
        let a = if let Some(last) = previous.remove(&key) {
            last
        } else {
            placement(before, &mut scratch)?.parts[path].bare()
        };
        let new = placement(tree, report)?;
        let b = &new.parts[path];
        if a.point_keys() != b.point_keys() || b.point_keys() != mesh.point_keys() {
            // A generator resampled. Let the recipe transfer local edits by ID.
            return Ok(None);
        }
        self.0.insert(key, b.bare());
        let mut moved = carry(mesh, &a, b)?.unwrap_or_else(|| tree.parts[path].clone());
        let ran = &b.recipe[b.recipe.len() - prefix.len()..][..head.len()];
        keep_requests(&mut moved, index, ran);
        // What the steps after the changed one found is no longer what they would find: a query runs them again
        // on the new input, as a reopened file does.
        for step in &mut moved.recipe[index + 1..] {
            if step.before.is_some() {
                Arc::make_mut(step).before = None;
            }
        }
        let mut tree = tree.clone();
        tree.parts.insert(path.clone(), moved);
        Ok(Some(tree))
    }
}

/// Steps a placement ran again keep what they asked of the caller, such as a pending sample, and a built-in
/// step keeps what it read when it ran, though only the motion of their result is carried.
fn keep_requests(mesh: &mut Mesh, index: usize, ran: &[Arc<Step>]) {
    for (step, again) in mesh.recipe[index..].iter_mut().zip(ran) {
        if step.op != crate::recipe::FREEFORM && step.inputs != again.inputs {
            Arc::make_mut(step).inputs.clone_from(&again.inputs);
        }
        for key in ["pending", "changed", "why"] {
            if step.stash.get(key) != again.stash.get(key) {
                let stash = &mut Arc::make_mut(step).stash;
                match again.stash.get(key) {
                    Some(value) => stash[key] = value.clone(),
                    None => {
                        if let Some(map) = stash.as_object_mut() {
                            map.remove(key);
                        }
                    }
                }
            }
        }
    }
}

/// The two placements describe a change of frame. Carry the visible
/// offset in that frame as well as the motion at each placement point.
/// When separate patches disagree, there is no common frame. Preserve
/// each site's measured motion, including zero at a held point.
fn carry(mesh: &Mesh, from: &Mesh, to: &Mesh) -> Result<Option<Mesh>, Error> {
    use glam::Vec3;
    use kata_kernel::field::{Similarity, displace_mesh};
    if from.positions == to.positions || from.positions.is_empty() {
        return Ok(None);
    }
    let samples: Vec<_> = from
        .positions
        .iter()
        .zip(to.positions.iter())
        .map(|(&a, &b)| {
            let p = Vec3::from(a);
            (p, Vec3::from(b) - p)
        })
        .collect();
    let motion = Similarity::fit(&samples)?;
    let common = samples.iter().all(|&(p, d)| {
        let tolerance = 4. * f32::EPSILON * p.length().max(d.length()).max(1.);
        motion.shift(p).abs_diff_eq(d, tolerance)
    });
    let delta = |i: usize, p: Vec3| {
        let (point, shift) = samples[i];
        if common {
            shift + (motion.shift(p) - motion.shift(point))
        } else {
            shift
        }
    };
    Ok(displace_mesh(mesh, &delta))
}

/// A hand edit made between two fields also has a place in their history.
/// Keep it separate from a preceding layer if another part changed in between.
pub fn hand(tree: &PartTree, old: &kata_model::Mesh, mesh: &mut kata_model::Mesh) {
    use crate::recipe::edit;
    if crate::recipe::layer::active(old).is_some()
        || old.positions == mesh.positions
        || old.indices != mesh.indices
        || old.point_keys() != mesh.point_keys()
        || first(tree).is_none()
    {
        return;
    }
    if mesh.recipe == old.recipe {
        edit::record(old, mesh, &["positions"]);
    } else if mesh.recipe.len() == old.recipe.len() && mesh.top().is_some_and(|s| s.op == edit::EDIT) {
        // Part.replace can combine consecutive local edits. A field on a
        // different part may have read the first edit in the meantime.
        let mut base = old.clone();
        if let Some(top) = base.recipe.last_mut() {
            Arc::make_mut(top).before = None;
        }
        edit::record(&base, mesh, &["positions"]);
    }
    if let Some(layer) = mesh
        .recipe
        .iter_mut()
        .skip(old.recipe.len())
        .find(|s| s.op == edit::EDIT)
    {
        Arc::make_mut(layer).order = Some(next(tree));
    }
}

/// Keep the current shape when a placement stops driving a part. Only
/// the difference from replay with the remaining inputs belongs to it.
pub fn hold(rest: &Mesh, current: &mut Mesh, at: Option<u64>) {
    use crate::recipe::edit;
    if rest.positions == current.positions || rest.point_keys() != current.point_keys() {
        current.recipe.clone_from(&rest.recipe);
        return;
    }
    edit::record(rest, current, &["positions"]);
    if let Some(time) = at
        && let Some(top) = current.recipe.last_mut().filter(|s| s.op == edit::EDIT)
    {
        Arc::make_mut(top).order = Some(time);
    }
}

/// An existing policy or binding belongs at its original position. Rebuild the
/// initial bindings there, then replay every subsequent edit in order.
pub fn bindings(tree: &PartTree, affected: &BTreeSet<SemanticPath>, report: &mut Replayed) -> Result<PartTree, Error> {
    let start = first(tree).unwrap_or_else(|| next(tree));
    let (base, stages) = Stages::split(tree, start, affected, false, report)?;
    stages.replay(base, report)
}

/// Every part from its first step, in the order continuous editing installed them. The tree's geometry is not read.
pub fn from_empty(tree: &PartTree, report: &mut Replayed) -> Result<PartTree, Error> {
    let start = first(tree).unwrap_or_else(|| next(tree));
    let (base, stages) = Stages::split(tree, start, &BTreeSet::new(), true, report)?;
    stages.replay(base, report)
}

pub fn rebind(
    tree: &PartTree,
    path: &SemanticPath,
    index: usize,
    steps: &[Arc<Step>],
    report: &mut Replayed,
) -> Result<PartTree, Error> {
    let mut work = tree.clone();
    let recipe = &mut work.parts.get_mut(path).expect("part").recipe;
    let previous = super::reads(&recipe[index]);
    let before: BTreeSet<_> = members::paused(&tree.parts[path].recipe[index]).collect();
    let after: BTreeSet<_> = members::paused(&steps[0]).collect();
    recipe.truncate(index);
    recipe.extend_from_slice(steps);
    let roots = BTreeSet::from([path.clone()]);
    let key = |id: &str| Release::Paused {
        path: path.clone(),
        op: steps[0].op.clone(),
        id: id.to_owned(),
    };
    for (id, _) in before.difference(&after) {
        let resumed = serde_json::json!(key(id));
        for mesh in work.parts.values_mut() {
            mesh.recipe
                .retain(|s| s.op != crate::recipe::edit::EDIT || s.stash["released"] != resumed);
        }
    }
    let current = super::reads(&steps[0]);
    for support in current.iter().filter(|p| !previous.contains(p)) {
        // A removal can also shift a field whose pivot followed the missing
        // support. Undo the whole cut except branches still waiting to resume.
        let mut waiting: BTreeSet<_> = work
            .parts
            .iter()
            .filter(|(p, mesh)| {
                *p != path
                    && mesh
                        .recipe
                        .iter()
                        .filter(|s| crate::core::connections::is_link(s))
                        .flat_map(|s| members::paused(s))
                        .any(|(_, name)| name == support.as_str())
            })
            .map(|(p, _)| p.clone())
            .collect();
        let readers = supports::motion(&work, supports::whole_parts(waiting.clone()), None)?;
        waiting.extend(readers.into_iter().map(|(p, _)| p));
        for (p, mesh) in &mut work.parts {
            if !waiting.contains(p) {
                mesh.recipe
                    .retain(|s| s.op != crate::recipe::edit::EDIT || s.stash["released"] != support.as_str());
            }
        }
    }
    let replayed = bindings(&work, &roots, report)?;
    // A pause, like removal, can change the winning route at an earlier
    // step. Keep the visible placement until this support resumes.
    if let Some((id, _)) = after.difference(&before).next() {
        preserve(&mut work, &replayed, &roots, Some(&key(id)));
        return Ok(work);
    }
    Ok(replayed)
}

pub fn release(
    tree: &mut PartTree,
    affected: &BTreeSet<SemanticPath>,
    removed: Option<&SemanticPath>,
) -> Result<(), Error> {
    if affected.is_empty()
        || (first(tree).is_none()
            && !affected.iter().any(|p| {
                tree.parts[p]
                    .recipe
                    .iter()
                    .filter(|s| crate::core::connections::is_link(s))
                    .nth(1)
                    .is_some()
            }))
    {
        return Ok(());
    }
    let replayed = bindings(tree, affected, &mut Replayed::scratch())?;
    preserve(
        tree,
        &replayed,
        affected,
        removed.cloned().map(Release::Removed).as_ref(),
    );
    Ok(())
}

fn preserve(tree: &mut PartTree, replayed: &PartTree, affected: &BTreeSet<SemanticPath>, release: Option<&Release>) {
    let at = next(tree);
    for (path, mesh) in &mut tree.parts {
        let rest = &replayed.parts[path];
        if affected.contains(path) || rest.positions != mesh.positions {
            hold(rest, mesh, Some(at));
            if let Some(reason) = release
                && let Some(layer) = mesh
                    .recipe
                    .last_mut()
                    .filter(|s| s.order == Some(at) && s.op == crate::recipe::edit::EDIT)
            {
                Arc::make_mut(layer).stash["released"] = serde_json::json!(reason);
            }
        }
    }
}
