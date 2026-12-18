//! Pending samples belong to the character. A receipt must also include work left by earlier calls.
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use kata_model::{PartTree, SemanticPath, Step};
use serde_json::{Value, json};

use super::{FREEFORM, replay};
use crate::core::diff::part_signature;

/// Why Kata does not rerun a caller's step itself here, though it may have the code.
pub const UNSUPPORTED: &str = "automatic rerun with connections or timed edits is not supported yet; hand the \
                               result in with freeform(..., step=)";

thread_local! {
    static REWINDING: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
    /// For each op running on this thread, the parts of the character it was given that take part in a
    /// built-in connection: a replay sees a part only as far as it has run, the op its whole recipe.
    static GIVEN: std::cell::RefCell<Vec<BTreeSet<SemanticPath>>> = const { std::cell::RefCell::new(Vec::new()) };
    /// Steps that read only their own part and waited for a rewind to finish, by part and position.
    static DEFERRED: std::cell::RefCell<Vec<(SemanticPath, usize)>> = const { std::cell::RefCell::new(Vec::new()) };
}

/// Notes that the step at `index` of `path` waited for the rewind to finish: it runs once on its final input.
pub fn defer(path: &SemanticPath, index: usize) {
    DEFERRED.with(|d| d.borrow_mut().push((path.clone(), index)));
}

/// When the outermost rewind is about to end, the steps that waited for it, earliest first per part.
#[must_use]
pub fn finishing() -> Option<BTreeMap<SemanticPath, usize>> {
    (REWINDING.with(std::cell::Cell::get) == 1).then(|| {
        let mut first = BTreeMap::new();
        for (path, index) in DEFERRED.with(|d| std::mem::take(&mut *d.borrow_mut())) {
            first
                .entry(path)
                .and_modify(|at: &mut usize| *at = (*at).min(index))
                .or_insert(index);
        }
        first
    })
}

/// While it exists, the op that made it is running on the character it was given.
pub struct Scope(());

impl Scope {
    #[must_use]
    pub fn enter(given: &PartTree) -> Self {
        let linked = given
            .parts
            .keys()
            .filter(|path| connected_in(given, path))
            .cloned()
            .collect();
        GIVEN.with(|g| g.borrow_mut().push(linked));
        Self(())
    }
}

impl Drop for Scope {
    fn drop(&mut self) {
        GIVEN.with(|g| g.borrow_mut().pop());
    }
}

/// While it exists, a caller's code runs: an op it calls on another character starts from no rewind and no
/// scope of the op that called the code.
pub struct Isolated {
    rewinding: usize,
    given: Vec<BTreeSet<SemanticPath>>,
    deferred: Vec<(SemanticPath, usize)>,
}

impl Isolated {
    #[must_use]
    pub fn new() -> Self {
        Self {
            rewinding: REWINDING.with(|n| n.replace(0)),
            given: GIVEN.with(|g| std::mem::take(&mut *g.borrow_mut())),
            deferred: DEFERRED.with(|d| std::mem::take(&mut *d.borrow_mut())),
        }
    }
}

impl Default for Isolated {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for Isolated {
    fn drop(&mut self) {
        REWINDING.with(|n| n.set(self.rewinding));
        GIVEN.with(|g| *g.borrow_mut() = std::mem::take(&mut self.given));
        DEFERRED.with(|d| *d.borrow_mut() = std::mem::take(&mut self.deferred));
    }
}

/// While one exists on this thread, a replay rewinds timed edits and re-applies them: a caller's step that
/// reads another part does not rerun in it. The timeline's stages hold one.
pub struct Rewinding(());

impl Rewinding {
    #[must_use]
    pub fn new() -> Self {
        REWINDING.with(|n| n.set(n.get() + 1));
        Self(())
    }
}

impl Default for Rewinding {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for Rewinding {
    fn drop(&mut self) {
        if REWINDING.with(|n| n.replace(n.get() - 1)) == 1 {
            DEFERRED.with(|d| d.borrow_mut().clear());
        }
    }
}

/// A step that ties a part to another by a built-in rule: a connection, a layer binding or a layout.
fn built_in_link(step: &Step) -> bool {
    crate::core::connections::is_link(step)
        || step.op == super::LAYER_BIND
        || replay::members::is_layout(step)
        || replay::members::grouped(step)
}

/// Whether `path` takes part in a built-in connection, following one or as the support of one, anywhere in the
/// recipes of the character the op was given or of `tree`.
fn connected(tree: &PartTree, path: &SemanticPath) -> bool {
    connected_in(tree, path) || GIVEN.with(|g| g.borrow().iter().any(|linked| linked.contains(path)))
}

fn connected_in(tree: &PartTree, path: &SemanticPath) -> bool {
    tree.parts.iter().any(|(other, mesh)| {
        mesh.recipe.iter().any(|step| {
            built_in_link(step) && (other == path || step.reads.contains(path) || replay::reads(step).contains(path))
        })
    })
}

/// A step that reads only its own part, while a rewind of timed edits replays the connection the part follows
/// before it: its input passes through temporary placements, so it waits and runs once the rewind is over.
#[must_use]
pub fn defers(tree: &PartTree, path: &SemanticPath, step: &Step) -> bool {
    step.op == FREEFORM
        && replay::reads(step).is_empty()
        && REWINDING.with(std::cell::Cell::get) > 0
        && tree
            .parts
            .get(path)
            .is_some_and(|mesh| mesh.recipe.iter().any(|s| built_in_link(s)))
}

/// The one boundary of automatic reruns: why Kata does not rerun this caller's step of `path` itself. A step
/// that reads another part stops when either part takes part in a built-in connection anywhere in its recipe, or
/// while the replay rewinds timed edits. A step that reads only its own part stops while the replay rewinds
/// timed edits, when the part follows a built-in connection before it: its input then passes through temporary
/// placements. None when Kata may rerun it.
#[must_use]
pub fn unsupported(tree: &PartTree, path: &SemanticPath, step: &Step) -> Option<&'static str> {
    if step.op != FREEFORM {
        return None;
    }
    let rewinding = REWINDING.with(std::cell::Cell::get) > 0;
    let reads = replay::reads(step);
    let stops = if reads.is_empty() {
        defers(tree, path, step)
    } else {
        rewinding || connected(tree, path) || reads.iter().any(|read| connected(tree, read))
    };
    stops.then_some(UNSUPPORTED)
}

/// What Kata asks the caller for step `index` of `path`: the step, its algorithm and inputs, what changed and,
/// when Kata could not run the algorithm itself, why.
pub fn request(path: &SemanticPath, index: usize, step: &Step) -> Option<Value> {
    asks(step).then(|| {
        let p = &step.params;
        let (params, reads) = super::inputs::effective(step);
        let mut job = json!({"path": path, "step": step.name(index), "reads": reads, "params": params});
        for key in ["name", "asset", "version", "writes"] {
            if !p[key].is_null() {
                job[key] = p[key].clone();
            }
        }
        for key in ["changed", "why"] {
            if !step.stash[key].is_null() {
                job[key] = step.stash[key].clone();
            }
        }
        job
    })
}

/// A caller's step Kata decides on: a current freeform step that is not frozen. One without a name or asset
/// holds a result handed in by hand.
pub fn asks(step: &Step) -> bool {
    step.op == FREEFORM && step.freeze.is_off() && replay::available(step).is_some()
}

/// Records what differs for a caller's step, from `inputs::changed`: waiting when anything does, else current.
pub fn settle(step: &mut Step, changed: &Value) {
    if changed.is_null() {
        if let Some(stash) = step.stash.as_object_mut() {
            stash.shift_remove("pending");
            stash.shift_remove("changed");
            stash.shift_remove("why");
        }
    } else {
        step.stash["pending"] = json!(true);
        step.stash["changed"] = changed.clone();
    }
}

/// A caller's step Kata waits on. A step an earlier freeform version recorded hands on its sample instead.
pub fn waiting(step: &Step) -> bool {
    asks(step) && step.stash["pending"] == true
}

/// The parts with a step that waits for the caller.
pub fn paths(tree: &PartTree) -> Vec<&SemanticPath> {
    tree.parts
        .iter()
        .filter_map(|(path, mesh)| mesh.recipe.iter().any(|step| waiting(step)).then_some(path))
        .collect()
}

pub fn warnings(paths: &[&SemanticPath]) -> Vec<String> {
    paths
        .iter()
        .map(|path| format!("{path}: pending freeform sample. Using prior geometry. See recipe(character)['requests']"))
        .collect()
}

pub fn status(tree: &PartTree) -> (Vec<SemanticPath>, Vec<String>) {
    let names = paths(tree);
    (names.iter().copied().cloned().collect(), warnings(&names))
}

pub fn report(tree: &PartTree, report: &mut Value) {
    let names = paths(tree);
    if !names.is_empty() {
        report["pending"] = json!(names);
        let mut said = warnings(&names);
        said.extend(
            report["warnings"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|w| w.as_str().map(str::to_owned)),
        );
        report["warnings"] = json!(said);
    }
}

/// Marks a caller's sample as waiting, without replaying, because these parts or its own parameters change.
pub fn requests(tree: &PartTree, paths: &[&SemanticPath]) -> Vec<Value> {
    // Include intermediate built-in readers when ordering the pending sources.
    let mut selected: BTreeSet<_> = paths.iter().copied().cloned().collect();
    let mut todo = Vec::from_iter(selected.iter().cloned());
    while let Some(path) = todo.pop() {
        for input in tree.parts[&path].recipe.iter().flat_map(|s| replay::reads(s)) {
            if tree.parts.contains_key(&input) && selected.insert(input.clone()) {
                todo.push(input);
            }
        }
    }
    // In segment order: a step that reads one step of another part comes after it, even within one part.
    let order = replay::segments(tree, &selected).unwrap_or_else(|_| {
        paths
            .iter()
            .map(|p| ((*p).clone(), 0, tree.parts[*p].recipe.len()))
            .collect()
    });
    order
        .into_iter()
        .filter(|(p, _, _)| paths.contains(&p))
        .flat_map(|(p, from, until)| {
            let steps = &tree.parts[&p].recipe;
            (from..until)
                .filter(|&index| waiting(&steps[index]))
                .filter_map(|index| request(&p, index, &steps[index]))
                .collect::<Vec<_>>()
        })
        .collect()
}

/// Decides a caller's step at `index` of `path` by the rule a replay uses.
pub fn check(
    tree: &mut PartTree,
    path: &SemanticPath,
    index: usize,
    stale: &super::stale::Stale,
) -> Result<(), crate::Error> {
    let changed = super::inputs::changed(tree, path, index, &tree.parts[path].recipe[index], stale, true)?;
    let beyond = unsupported(tree, path, &tree.parts[path].recipe[index]);
    let step = Arc::make_mut(&mut tree.parts.get_mut(path).expect("part").recipe[index]);
    settle(step, &changed);
    if waiting(step) {
        let old = step.stash["why"].as_str().map(str::to_owned);
        // Where the boundary applies, its guidance comes first; an earlier reason may follow.
        // Where the boundary applies, its guidance replaces an earlier reason, which is about running code.
        let why = match (beyond, old) {
            (Some(beyond), _) => beyond.to_owned(),
            (None, Some(old)) => old,
            (None, None) => super::algorithms::why_waiting(step),
        };
        step.stash["why"] = json!(why);
    }
    Ok(())
}

/// Brings a replay note on the step named `key` (`path:step`) in line with the finished character: a waiting
/// caller's step carries its final request, a current one drops the request and the block. Gives whether the
/// step still waits, or None when the note is not a caller's request.
pub fn settle_note(tree: &PartTree, key: &str, note: &mut Value) -> Option<bool> {
    note.get("request")?;
    let (path, name) = key.rsplit_once(':')?;
    let path = crate::parse(path).ok()?;
    let mesh = tree.parts.get(&path)?;
    let index = replay::find(mesh, path.as_str(), name).ok()?;
    let step = &mesh.recipe[index];
    let still = waiting(step);
    if let Some(job) = request(&path, index, step).filter(|_| still) {
        note["request"] = job;
    } else if let Some(map) = note.as_object_mut() {
        map.shift_remove("request");
        map.shift_remove("blocked");
    }
    Some(still)
}

/// Whether the character has caller's steps that Kata may ask to recompute.
fn has_callers(tree: &PartTree) -> bool {
    tree.parts.values().any(|m| m.recipe.iter().any(|s| s.op == FREEFORM))
}

/// A built-in step that reads other parts, whose `inputs` keep what it read when it last ran.
fn follows(step: &Step) -> bool {
    step.op != FREEFORM && !replay::reads(step).is_empty()
}

/// What a built-in step reads as the tree holds it now: `{reads: {part: signature}}`.
pub fn read_signatures(tree: &PartTree, step: &Step) -> Value {
    let reads: serde_json::Map<String, Value> = replay::reads(step)
        .into_iter()
        .filter_map(|read| Some((read.to_string(), json!(part_signature(tree.parts.get(&read)?)))))
        .collect();
    json!({"reads": reads})
}

/// Records what each built-in step that has no record yet reads as the tree holds it now. The op that made
/// the step has just run it on these inputs.
pub fn stamp(tree: &mut PartTree) {
    let stamps: Vec<(SemanticPath, usize, Value)> = tree
        .parts
        .iter()
        .flat_map(|(path, mesh)| {
            mesh.recipe
                .iter()
                .enumerate()
                .filter(|(_, step)| step.inputs.is_null() && follows(step))
                .map(|(index, step)| (path.clone(), index, read_signatures(tree, step)))
                .collect::<Vec<_>>()
        })
        .collect();
    for (path, index, signatures) in stamps {
        Arc::make_mut(&mut tree.parts.get_mut(&path).expect("part").recipe[index]).inputs = signatures;
    }
}

/// Decides every caller's step on the finished character, each after the parts it reads. A replay decides on
/// the character as it stands midway; this is the decision that holds.
pub fn recheck(tree: &mut PartTree) -> Result<(), crate::Error> {
    if !has_callers(tree) {
        return Ok(());
    }
    let stale = super::stale::Stale::new(BTreeMap::new());
    for (path, from, until) in replay::segments(tree, &tree.parts.keys().cloned().collect())? {
        for index in from..until {
            if asks(&tree.parts[&path].recipe[index]) {
                check(tree, &path, index, &stale)?;
            }
        }
    }
    Ok(())
}

/// Warnings for caller's steps whose reads the character cannot give: a part it does not have, or a step of a
/// part that the part does not have.
pub fn dangling(tree: &PartTree) -> Vec<String> {
    let mut said = Vec::new();
    for (path, mesh) in &tree.parts {
        for (index, step) in mesh.recipe.iter().enumerate().filter(|(_, s)| waiting(s)) {
            for (part, name) in super::inputs::missing(tree, step) {
                let at = step.name(index);
                said.push(name.map_or_else(
                    || {
                        format!(
                            "{path}:{at} reads {part}, which the character does not have. Put {part} back with \
                             with_part, or point the read at another part with revise"
                        )
                    },
                    |name| crate::core::recipe_file::check::missing_read(path, &at, part.as_str(), &name),
                ));
            }
        }
    }
    said
}

/// The step from which a part that reads changed parts at `index` changes its own output, if it does.
/// A caller's sample or a step that hands on a fixed output stops the change; a later step reading a changed
/// part restarts it.
pub fn moves(tree: &PartTree, path: &SemanticPath, index: usize, changed: &BTreeSet<SemanticPath>) -> Option<usize> {
    let steps = &tree.parts[path].recipe;
    if !asks(&steps[index]) && !replay::passes(&steps[index]) {
        return Some(index);
    }
    (index + 1..steps.len()).find(|&i| replay::reads(&steps[i]).iter().any(|read| changed.contains(read)))
}

/// A low-level replacement does not run recipes, so the built-in steps that follow the replaced part keep what
/// they last ran on and count as out of date. Decide every caller's step.
pub fn invalidate(tree: &mut PartTree) -> Result<(), crate::Error> {
    recheck(tree)
}
