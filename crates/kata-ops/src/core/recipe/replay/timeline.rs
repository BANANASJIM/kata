//! A shared field reads a snapshot. Replay its members together, then let
//! other readers see the result before resolving the next field's anchors.
use super::{Replayed, extend, members, ordered, rebuild, rewind, supports};
use crate::{Error, typed};
use kata_model::{Mesh, PartTree, SemanticPath, Step};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

type Parts = BTreeMap<SemanticPath, Vec<Arc<Step>>>;
#[derive(Default)]
pub struct Stages(BTreeMap<u64, Parts>);

pub(super) fn order(step: &Step) -> Option<u64> {
    if step.op != crate::recipe::DEFORM && step.op != crate::recipe::edit::EDIT {
        return None;
    }
    step.stash["order"]
        .as_u64()
        .or_else(|| step.stash["transform"].as_u64())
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

pub fn first(tree: &PartTree) -> Option<u64> {
    tree.parts
        .values()
        .flat_map(|m| &m.recipe)
        .filter_map(|s| order(s))
        .min()
}

pub fn after_layout(tree: &PartTree, driver: &SemanticPath, index: usize) -> Option<u64> {
    tree.parts[driver].recipe[index + 1..]
        .iter()
        .filter_map(|s| order(s))
        .min()
}

impl Stages {
    pub fn take(tree: &PartTree, start: u64) -> Result<(PartTree, Self), Error> {
        Self::split(tree, start, &BTreeSet::new())
    }
    fn split(tree: &PartTree, start: u64, recapture: &BTreeSet<SemanticPath>) -> Result<(PartTree, Self), Error> {
        let mut base = tree.clone();
        let mut stages = Self::default();
        let mut changed = BTreeSet::new();
        let mut discarded = Replayed::default();
        for path in ordered(tree, tree.parts.keys().cloned().collect())? {
            let mesh = &tree.parts[&path];
            let cut = mesh
                .recipe
                .iter()
                .position(|s| order(s).is_some_and(|i| i >= start))
                .unwrap_or(mesh.recipe.len());
            let mut key = start;
            for (index, s) in mesh.recipe.iter().enumerate().skip(cut) {
                if let Some(id) = order(s) {
                    key = id;
                }
                let mut kept = s.clone();
                Arc::make_mut(&mut kept).id = Some(s.name(index));
                stages
                    .0
                    .entry(key)
                    .or_default()
                    .entry(path.clone())
                    .or_default()
                    .push(kept);
            }
            let from = mesh.recipe[..cut].iter().position(|s| {
                (recapture.contains(&path) && crate::core::connections::is_link(s))
                    || (s.op != crate::recipe::FREEFORM && supports::inputs(s).iter().any(|p| changed.contains(p)))
            });
            if let Some(from) = from {
                base = rebuild(&base, &path, from, &mesh.recipe[from..cut], &mut discarded)?;
            } else if cut < mesh.recipe.len() {
                let prior = rewind(&base, &path, cut, &mut discarded)?;
                base.parts.insert(path.clone(), prior);
            } else {
                continue;
            }
            changed.insert(path);
        }
        Ok((base, stages))
    }

    pub fn replay(self, mut tree: PartTree, report: &mut Replayed) -> Result<PartTree, Error> {
        let mut placements = Placements::default();
        for (_, mut parts) in self.0 {
            for steps in parts.values_mut() {
                if let Some(s) = steps
                    .first_mut()
                    .filter(|s| s.op == crate::recipe::DEFORM && !s.params["field"].is_null())
                {
                    resolve(&tree, Arc::make_mut(s))?;
                }
            }
            let before = tree.clone();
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
            // with_part edits a local layer. At a cut these layers already
            // include each reader's own difference from the surviving graph.
            if parts.values().any(|s| s[0].op != crate::recipe::edit::EDIT) {
                tree = placements.advance(&before, tree, roots, report)?;
            } else {
                placements.0.clear();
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
    let (base, stages) = Stages::take(&original, start)?;
    stages.replay(base, report)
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
        mut tree: PartTree,
        roots: BTreeSet<SemanticPath>,
        report: &mut Replayed,
    ) -> Result<PartTree, Error> {
        let mut previous = std::mem::take(&mut self.0);
        for (path, index) in supports::motion(&tree, roots)? {
            let mesh = &before.parts[&path];
            let index = if crate::core::connections::is_link(&mesh.recipe[index]) {
                crate::core::connections::origin(&mesh.recipe, index)
            } else {
                index
            };
            let steps = &mesh.recipe[index..];
            let cut = steps.iter().position(|s| order(s).is_some() || members::is_layout(s));
            if cut.is_none() && !mesh.recipe[..index].iter().any(|s| members::is_layout(s)) {
                tree = rebuild(&tree, &path, index, steps, report)?;
                continue;
            }
            let mut scratch = Replayed::default();
            let mut start = rewind(before, &path, index, &mut scratch)?;
            // Earlier layout parameters are already reflected in both shapes.
            start.recipe.retain(|s| !members::is_layout(s));
            let prefix = &steps[..cut.unwrap_or(steps.len())];
            let placement = |state: &PartTree, notes: &mut Replayed| {
                let mut work = state.clone();
                work.parts.insert(path.clone(), start.clone());
                extend(work, &path, prefix, notes)
            };
            let key = (path.clone(), index);
            let a = if let Some(last) = previous.remove(&key) {
                last
            } else {
                placement(before, &mut scratch)?.parts[&path].bare()
            };
            let new = placement(&tree, report)?;
            let b = &new.parts[&path];
            if a.point_keys() != b.point_keys() || b.point_keys() != mesh.point_keys() {
                // A generator resampled. Let the recipe transfer local edits by ID.
                tree = rebuild(&tree, &path, index, steps, report)?;
                continue;
            }
            self.0.insert(key, b.bare());
            if let Some(moved) = carry(mesh, &a, b)? {
                tree.parts.insert(path, moved);
            }
        }
        Ok(tree)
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
    if old.positions == mesh.positions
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
        Arc::make_mut(layer).stash["order"] = serde_json::json!(next(tree));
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
        Arc::make_mut(top).stash["order"] = serde_json::json!(time);
    }
}

pub fn release(tree: &mut PartTree, affected: &BTreeSet<SemanticPath>) -> Result<(), Error> {
    let Some(start) = first(tree).filter(|_| !affected.is_empty()) else {
        return Ok(());
    };
    let (base, stages) = Stages::split(tree, start, affected)?;
    let replayed = stages.replay(base, &mut Replayed::default())?;
    let at = next(tree);
    for (path, mesh) in &mut tree.parts {
        let rest = &replayed.parts[path];
        if affected.contains(path) || rest.positions != mesh.positions {
            hold(rest, mesh, Some(at));
        }
    }
    Ok(())
}
