//! Follow live inputs in dependency order. A shared field's owner stores
//! parameters, but its final geometry is not an input to the other members.
//! A read of one step of a part is an edge to that step: it waits for that step
//! only, and only a change at or before that step reaches the reader.
use super::{Members, available, pinned, whole};
use crate::{Error, input};
use kata_model::{PartTree, SemanticPath, Step};
use std::collections::{BTreeMap, BTreeSet};

/// Each changed part and the first of its steps that changed.
pub type Changed = BTreeMap<SemanticPath, usize>;

/// Changed from their first step.
#[must_use]
pub fn whole_parts(parts: impl IntoIterator<Item = SemanticPath>) -> Changed {
    parts.into_iter().map(|path| (path, 0)).collect()
}

fn ordered_transform(step: &Step) -> bool {
    super::timeline::is_transform(step) && super::timeline::order(step).is_some()
}

/// The parts a step reads as they are.
pub(super) fn inputs(step: &Step) -> Vec<SemanticPath> {
    if ordered_transform(step) {
        Vec::new()
    } else {
        whole(step)
    }
}

/// The steps of other parts a step reads, by part and step index.
fn edges(tree: &PartTree, step: &Step) -> Vec<(SemanticPath, usize)> {
    if ordered_transform(step) {
        return Vec::new();
    }
    pinned(step)
        .into_iter()
        .filter_map(|(part, name)| {
            let mesh = tree.parts.get(&part)?;
            // A step the part lacks, still to come in a later stage or named wrongly, waits for the whole part.
            let last = mesh.recipe.len().saturating_sub(1);
            let at = super::find(mesh, part.as_str(), &name).map_or(last, |at| at.min(last));
            Some((part, at))
        })
        .collect()
}

/// Every part a step depends on, whole or through one of its steps.
pub(super) fn all_inputs(step: &Step) -> Vec<SemanticPath> {
    let mut reads = inputs(step);
    if !ordered_transform(step) {
        reads.extend(pinned(step).into_iter().map(|(part, _)| part));
    }
    reads
}

/// Steps `from..until` of one part, run together.
pub type Segment = (SemanticPath, usize, usize);

/// The parts' steps in an order where every step runs after what it reads: a part read as it is after all its
/// steps, a read of one step after that step. A part is split after each step another part reads, so a part
/// may read a step of one that later reads it back.
pub fn segments(tree: &PartTree, parts: &BTreeSet<SemanticPath>) -> Result<Vec<Segment>, Error> {
    let mut cuts: BTreeMap<&SemanticPath, BTreeSet<usize>> = BTreeMap::new();
    for path in parts {
        for step in &tree.parts[path].recipe {
            for (part, at) in edges(tree, step) {
                if parts.contains(&part) && part != *path && at + 1 < tree.parts[&part].recipe.len() {
                    cuts.entry(parts.get(&part).expect("a selected part"))
                        .or_default()
                        .insert(at + 1);
                }
            }
        }
    }
    let mut pending: Vec<Segment> = Vec::new();
    for path in parts {
        let len = tree.parts[path].recipe.len();
        let mut from = 0;
        for until in cuts.get(path).into_iter().flatten().copied().chain([len]) {
            if from < until {
                pending.push((path.clone(), from, until));
            }
            from = until;
        }
    }
    let mut done: BTreeMap<SemanticPath, usize> = BTreeMap::new();
    let ran = |done: &BTreeMap<SemanticPath, usize>, part: &SemanticPath, until: usize| {
        done.get(part).is_some_and(|&reached| reached >= until)
    };
    let mut order = Vec::new();
    while !pending.is_empty() {
        let ready = pending.iter().position(|(path, from, until)| {
            (*from == 0 || ran(&done, path, *from))
                && waits_on(tree, parts, path, &tree.parts[path].recipe[*from..*until], &done)
        });
        let Some(i) = ready else {
            let stuck: BTreeSet<_> = pending.iter().map(|(path, _, _)| path.as_str()).collect();
            return Err(input(format!("parts read each other in a cycle: {stuck:?}")));
        };
        let segment = pending.remove(i);
        done.insert(segment.0.clone(), segment.2);
        order.push(segment);
    }
    Ok(order)
}

/// Whether everything these steps of `path` read has run: parts read as they are, completely.
fn waits_on(
    tree: &PartTree,
    parts: &BTreeSet<SemanticPath>,
    path: &SemanticPath,
    steps: &[std::sync::Arc<Step>],
    done: &BTreeMap<SemanticPath, usize>,
) -> bool {
    steps
        .iter()
        // The layout settings are available before any geometry
        // is read, even if their owner follows another member.
        .filter(|step| !super::members::is_layout(step))
        .all(|step| {
            inputs(step).iter().all(|read| {
                read == path
                    || !parts.contains(read)
                    || done
                        .get(read)
                        .is_some_and(|&until| until >= tree.parts[read].recipe.len())
            }) && edges(tree, step).iter().all(|(part, at)| {
                part == path || !parts.contains(part) || done.get(part).is_some_and(|&until| until > *at)
            })
        })
}

/// The first step of each part that runs again, in order. Use `steps` to run a part in pieces.
pub fn schedule(
    tree: &PartTree,
    changed: Changed,
    members: Option<&Members>,
) -> Result<Vec<(SemanticPath, usize)>, Error> {
    steps(tree, changed, members).map(firsts)
}

/// The segments of the parts that read the changed ones, in order, from the first step of each that runs again.
pub fn steps(tree: &PartTree, changed: Changed, members: Option<&Members>) -> Result<Vec<Segment>, Error> {
    steps_after(tree, changed, &BTreeMap::new(), members)
}

/// As `steps`, with the later segments of a changed part past how far `ran` says it has run.
pub fn steps_after(
    tree: &PartTree,
    changed: Changed,
    ran: &BTreeMap<SemanticPath, usize>,
    members: Option<&Members>,
) -> Result<Vec<Segment>, Error> {
    let roots: BTreeSet<_> = changed.keys().cloned().collect();
    let settled = if crate::recipe::pending::caller_editing() {
        settled(tree, &roots)
    } else {
        BTreeSet::new()
    };
    plan(tree, changed, ran, members, |s| {
        (!super::members::is_layout(s) || s.reads.first().is_some_and(|driver| roots.contains(driver)))
            && !unmoved(tree, &settled, s)
    })
}

/// The end of the segment of `path` that holds step `index`: how far `path` runs before parts that read one of
/// its steps, as `segments` cuts it.
#[must_use]
pub fn segment_end(tree: &PartTree, path: &SemanticPath, index: usize) -> usize {
    let len = tree.parts[path].recipe.len();
    tree.parts
        .iter()
        .filter(|(other, _)| *other != path)
        .flat_map(|(_, mesh)| mesh.recipe.iter().flat_map(|step| edges(tree, step)))
        .filter(|(part, at)| part == path && *at >= index && at + 1 < len)
        .map(|(_, at)| at + 1)
        .min()
        .unwrap_or(len)
}

/// Layout members read the driver's parameters. Moving its geometry
/// does not change those parameters.
pub(super) fn motion(
    tree: &PartTree,
    changed: Changed,
    group: Option<&Members>,
) -> Result<Vec<(SemanticPath, usize)>, Error> {
    plan(tree, changed, &BTreeMap::new(), group, |s| {
        !super::members::is_layout(s)
    })
    .map(firsts)
}

/// As `motion`, every segment in order: the readers' segments and, past how far `ran` says, the changed parts'.
pub(super) fn following(
    tree: &PartTree,
    changed: Changed,
    ran: &BTreeMap<SemanticPath, usize>,
    group: Option<&Members>,
) -> Result<Vec<Segment>, Error> {
    let roots: BTreeSet<_> = changed.keys().cloned().collect();
    let settled = if crate::recipe::pending::caller_editing() {
        settled(tree, &roots)
    } else {
        BTreeSet::new()
    };
    plan(tree, changed, ran, group, |s| {
        !super::members::is_layout(s) && !unmoved(tree, &settled, s)
    })
}

/// The parts already as they will end: the changed ones, which have run, and every part that reads none of them,
/// directly or through another part.
fn settled(tree: &PartTree, roots: &BTreeSet<SemanticPath>) -> BTreeSet<SemanticPath> {
    let mut moving = roots.clone();
    loop {
        let more: Vec<SemanticPath> = tree
            .parts
            .iter()
            .filter(|(path, mesh)| {
                !moving.contains(*path)
                    && mesh
                        .recipe
                        .iter()
                        .any(|s| super::reads(s).iter().any(|read| moving.contains(read)))
            })
            .map(|(path, _)| path.clone())
            .collect();
        if more.is_empty() {
            break;
        }
        moving.extend(more);
    }
    tree.parts
        .keys()
        .filter(|path| roots.contains(*path) || !moving.contains(*path))
        .cloned()
        .collect()
}

/// A connection or layer binding that follows only settled parts and finds what it follows as it was. A part
/// still to run may yet change, so a step that reads one counts as moved.
fn unmoved(tree: &PartTree, settled: &BTreeSet<SemanticPath>, step: &Step) -> bool {
    super::reads(step).iter().all(|read| settled.contains(read))
        && crate::recipe::pending::follows_unchanged(tree, step)
}

fn firsts(segments: Vec<Segment>) -> Vec<(SemanticPath, usize)> {
    let mut seen = BTreeSet::new();
    segments
        .into_iter()
        .filter(|(path, _, _)| seen.insert(path.clone()))
        .map(|(path, from, _)| (path, from))
        .collect()
}

fn plan(
    tree: &PartTree,
    changed: Changed,
    ran: &BTreeMap<SemanticPath, usize>,
    members: Option<&Members>,
    include: impl Fn(&Step) -> bool,
) -> Result<Vec<Segment>, Error> {
    let roots: BTreeSet<_> = changed.keys().cloned().collect();
    let scoped = members.map(|group| (group, roots.clone()));
    let affected = |path: &SemanticPath, step: &Step, read: &SemanticPath| {
        let Some((group, _)) = scoped.as_ref().filter(|(_, roots)| roots.contains(read)) else {
            return true;
        };
        if step.op == group.op {
            return !group.unchanged.contains(path);
        }
        !group.unchanged.contains(read) || !available(step).is_some_and(|op| op.geometry_reads)
    };
    let reads_changed = |path: &SemanticPath, step: &Step, changed: &Changed| {
        include(step)
            && (inputs(step)
                .iter()
                .any(|read| changed.contains_key(read) && affected(path, step, read))
                || edges(tree, step)
                    .iter()
                    .any(|(part, at)| changed.get(part).is_some_and(|from| from <= at)))
    };
    let first = |path: &SemanticPath, changed: &Changed| {
        tree.parts[path]
            .recipe
            .iter()
            .position(|step| reads_changed(path, step, changed))
    };
    let mut reached = changed.clone();
    loop {
        let more: Vec<_> = tree
            .parts
            .keys()
            .filter(|path| !reached.contains_key(*path))
            .filter_map(|path| Some((path.clone(), first(path, &reached)?)))
            .collect();
        if more.is_empty() {
            break;
        }
        reached.extend(more);
    }
    // Keep the edited roots in the order so a path back to one is a cycle.
    let mut done = changed;
    let mut order = Vec::new();
    for (path, from, until) in segments(tree, &reached.into_keys().collect())? {
        if roots.contains(&path) {
            // A changed part has run its own steps as far as `ran` says; the rest runs in its turn.
            if let Some(&reached) = ran.get(&path)
                && until > reached
            {
                order.push((path, from.max(reached), until));
            }
            continue;
        }
        let start = match done.get(&path) {
            Some(&started) => Some(started.max(from)),
            None => tree.parts[&path].recipe[from..until]
                .iter()
                .position(|step| reads_changed(&path, step, &done))
                .map(|i| from + i),
        };
        if let Some(start) = start.filter(|&start| start < until) {
            done.entry(path.clone()).or_insert(start);
            order.push((path, start, until));
        }
    }
    Ok(order)
}

/// The parts in an order where each runs after the steps it reads.
pub fn ordered(tree: &PartTree, pending: &BTreeSet<SemanticPath>) -> Result<Vec<SemanticPath>, Error> {
    Ok(firsts(segments(tree, pending)?)
        .into_iter()
        .map(|(path, _)| path)
        .collect())
}
