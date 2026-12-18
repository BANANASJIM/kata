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
}

/// While it exists, the op that made it is running on the character it was given.
pub struct Scope(());

impl Scope {
    #[must_use]
    pub fn enter(given: &PartTree) -> Self {
        Self::of(linked(given))
    }

    /// The op connects these parts itself.
    #[must_use]
    pub fn of(parts: BTreeSet<SemanticPath>) -> Self {
        GIVEN.with(|g| g.borrow_mut().push(parts));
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
}

impl Isolated {
    #[must_use]
    pub fn new() -> Self {
        Self {
            rewinding: REWINDING.with(|n| n.replace(0)),
            given: GIVEN.with(|g| std::mem::take(&mut *g.borrow_mut())),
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
        REWINDING.with(|n| n.set(n.get() - 1));
    }
}

/// A step that ties a part to another by a built-in rule: a connection, a layer binding or a layout.
pub fn built_in_link(step: &Step) -> bool {
    crate::core::connections::is_link(step)
        || step.op == super::LAYER_BIND
        || replay::members::is_layout(step)
        || replay::members::grouped(step)
}

/// The parts that take part in a built-in connection, following one or as the support of one: one pass over
/// the steps.
fn linked(tree: &PartTree) -> BTreeSet<SemanticPath> {
    let mut parts = BTreeSet::new();
    for (path, mesh) in &tree.parts {
        for step in mesh.recipe.iter().filter(|s| built_in_link(s)) {
            parts.insert(path.clone());
            parts.extend(step.reads.iter().cloned());
            parts.extend(replay::reads(step));
        }
    }
    parts
}

/// Whether `step`, at `index` of its recipe, names an algorithm or an asset: a caller's step Kata may run.
pub fn names(step: &Step) -> bool {
    step.op == FREEFORM && (step.params["name"].is_string() || step.params["asset"].is_string())
}

/// Whether a step is of a kind main's recipes do not have: a freeform step given with `step=`, any freeform step
/// after the part's first, named or not, or an asset step. Main's generator, the unnamed first step that makes
/// the part, keeps main's rules with connections.
fn added(index: usize, step: &Step) -> bool {
    step.op == FREEFORM && (index > 0 || step.id.is_some() || step.params["asset"].is_string())
}

/// The first step of `mesh` of the added kinds.
fn added_step(mesh: &kata_model::Mesh) -> Option<String> {
    mesh.recipe
        .iter()
        .enumerate()
        .find(|(i, s)| added(*i, s))
        .map(|(i, s)| s.name(i))
}

/// The one check every entry runs on the character it would return: an op's result, an exact preview, a part
/// put in with `with_part` or `with_skeleton`, a loaded file, a file about to be written. `given` is the
/// character the entry started from, if any.
///
/// On a part that takes part in a built-in connection, cover, layer binding, layout or grouped edit, as
/// follower or as support, a clean result `with_part` handed in becomes main's frozen agent step, keeping its
/// name when `given` already had it. Any other step of the added kinds is refused, since Kata cannot replay it
/// together with the link, and so is a hand-in that waits, keeps a sample or was revised, which freezing would
/// lose.
pub fn admit(tree: &mut PartTree, given: Option<&PartTree>) -> Result<(), crate::Error> {
    const LEAD: &str = "steps after the first and built-in connections on the same part are not supported yet";
    let linked = linked(tree);
    for path in &linked {
        let before = given.and_then(|g| g.parts.get(path));
        let existed = |i: usize, step: &Step| {
            before.is_none_or(|mesh| mesh.recipe.get(i).is_some_and(|s| s.id == step.id && s.op == step.op))
        };
        let Some(mesh) = tree.parts.get_mut(path) else {
            continue;
        };
        if let Err(step) = super::edit::as_main_agent(&mut mesh.recipe, existed) {
            return Err(crate::input(format!(
                "{path}: {LEAD}: {path}:{step} is a result with_part handed in that waits, keeps a sample of its \
                 own or was revised, and {path} takes part in a connection, cover, layer binding or layout, which \
                 would freeze it and lose that. Answer or revise it while {path} has no links, or take {path} out \
                 of them first"
            )));
        }
    }
    let mixed = linked
        .iter()
        .find_map(|path| Some((path, added_step(tree.parts.get(path)?)?)));
    if let Some((path, step)) = mixed {
        return Err(crate::input(format!(
            "{path}: {LEAD}: {path}:{step} is a freeform step given with step=, a freeform step after the part's \
             first, or an asset step, and {path} takes part in a connection, cover, layer binding or layout. Take \
             {path} out of them first (edit_connection with detach, or the part without layer_bind), or make the \
             result in the part's first step: freeform without step="
        )));
    }
    Ok(())
}

/// Generators an earlier Kata recorded (freeform before `FREEFORM_VERSION`, with a source name), by step name, with what a load says of
/// each: Kata keeps their result and never updates it, whichever way the file is read.
#[must_use]
pub fn retired(tree: &PartTree) -> Vec<(String, String)> {
    let mut said = Vec::new();
    for (path, mesh) in &tree.parts {
        for (i, step) in mesh.recipe.iter().enumerate() {
            if step.op != FREEFORM || step.version >= super::FREEFORM_VERSION || !step.params["name"].is_string() {
                continue;
            }
            let name = format!("{path}:{}", step.name(i));
            let waiting = if step.stash["pending"] == true {
                " It was waiting for a new result when the file was saved."
            } else {
                ""
            };
            said.push((
                name.clone(),
                format!(
                    "{name}: an earlier Kata recorded this freeform step (version {}). Its result is kept and no \
                     longer updates when what it reads changes.{waiting} Call freeform again with source.name and \
                     source.version to make it update",
                    step.version
                ),
            ));
        }
    }
    said
}

/// The character an exact preview returns, `given`, once the result it computed passes `admit`: a preview
/// succeeds only where the real op would.
pub fn previewed(proposed: &PartTree, given: &PartTree) -> Result<PartTree, crate::Error> {
    admit(&mut proposed.clone(), Some(given))?;
    Ok(given.clone())
}

/// Whether `part` takes part in a built-in connection in the character the op was given.
fn given(part: &SemanticPath) -> bool {
    GIVEN.with(|g| g.borrow().iter().any(|given| given.contains(part)))
}

/// Whether `path` takes part in a built-in connection, cover, layer binding or layout, in `tree` or in the
/// character the op was given. A caller's step there keeps main's path: Kata neither reruns nor recomputes it.
#[must_use]
pub fn connected(tree: &PartTree, path: &SemanticPath) -> bool {
    linked(tree).contains(path) || given(path)
}

/// The one boundary of automatic reruns: why Kata does not rerun this caller's step itself. A named or later
/// step never sits on a part that takes part in a built-in connection (`refuse_mixed`); main's generator there
/// keeps main's path and waits, as does a step that reads such a part, or that reads another part while the
/// replay rewinds timed edits. Parts are judged on the whole recipes
/// of the character the op was given as well as on `tree`. None when Kata may rerun it.
#[must_use]
pub fn unsupported(tree: &PartTree, path: &SemanticPath, step: &Step) -> Option<&'static str> {
    if step.op != FREEFORM {
        return None;
    }
    let here = linked(tree);
    let connected = |part: &SemanticPath| here.contains(part) || given(part);
    let reads = replay::reads(step);
    let rewinding = REWINDING.with(std::cell::Cell::get) > 0;
    // Main's generator on a part with a connection keeps main's path: Kata never runs it again itself.
    let stops = (names(step) && connected(path)) || (!reads.is_empty() && (rewinding || reads.iter().any(connected)));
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
    let step = &tree.parts[path].recipe[index];
    let beyond = unsupported(tree, path, step)
        .map(str::to_owned)
        .or_else(|| super::inputs::awaited(tree, path, index, step));
    let step = Arc::make_mut(&mut tree.parts.get_mut(path).expect("part").recipe[index]);
    settle(step, &changed);
    if waiting(step) {
        let old = step.stash["why"].as_str().map(str::to_owned);
        // Where the boundary applies, its guidance comes first; an earlier reason may follow.
        // Where the boundary applies, its guidance replaces an earlier reason, which is about running code.
        let why = match (beyond, old) {
            (Some(beyond), _) => beyond,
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
