//! Replaying a part's steps from one of them onward, and the parts that read it after.
pub(crate) mod articulation;
pub(crate) mod bound;
mod generator;
pub(crate) mod members;
pub(crate) mod shared;
mod status;
mod supports;
pub(crate) use supports::{Changed, ordered, schedule, segments, whole_parts};
pub(crate) mod timeline;
pub(crate) use generator::hold as generator_hold;
pub use generator::{live, local_edits, reapply};
pub use status::lineage;
pub(crate) use status::{Origin, available, origin, reason, restart, retention};
pub use timeline::append_step;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use kata_model::{Anchor, Freeze, Mesh, PartTree, Read, SemanticPath, Step, Ty};
use serde::Serialize;
use serde_json::{Value, json};

use super::picked::Describe;
use super::{edit, stations};
use crate::{Error, input, parse, part};

/// What one step made when it ran again.
pub struct Ran {
    pub mesh: Mesh,
    /// What the step has to say about the run, such as an edit layer's orphans.
    pub notes: Value,
    /// The parameters as the run resolved them, such as a sculpt stack's rest rows or a generator's defaults.
    pub params: Option<Value>,
}

impl From<Mesh> for Ran {
    fn from(mesh: Mesh) -> Self {
        Self {
            mesh,
            notes: Value::Null,
            params: None,
        }
    }
}

/// Synchronize tree state such as skeletons and bindings with replayed geometry. The last argument is what the
/// step handed on before this run, when it keeps its output.
pub type Apply = fn(&mut PartTree, &SemanticPath, &Step, Option<&Mesh>) -> Result<Option<String>, Error>;
/// Check a revision before merge patch removes explicit nulls.
pub type ValidatePatch = fn(&Value) -> Result<(), Error>;
/// Refresh the input snapshot after a previous instance updated the tree during this replay.
pub type Recapture = fn(&PartTree) -> Value;
/// Runs a step again on the tree, which holds the part as the step finds it.
pub type Run = fn(&PartTree, &SemanticPath, &Step) -> Result<Ran, Error>;
/// The other parts a step reads, from its parameters.
pub type Reads = fn(&Step) -> Vec<SemanticPath>;
/// The capture a binding step keeps, from the tree as the step finds it and the parameters it was bound with.
pub type Bind = fn(&PartTree, &SemanticPath, &Step) -> Result<Value, Error>;
/// The part as a step found it, from what the step left.
pub type Undo = fn(&Mesh, &Step) -> Result<Mesh, Error>;

/// A continuous coordinate in this step's resolved parameters, as a JSON pointer.
pub struct Parameter {
    pub pointer: String,
    pub unit: &'static str,
}

#[must_use]
pub fn escape(name: &str) -> String {
    name.replace('~', "~0").replace('/', "~1")
}

/// Find the design variables near a hit using stable control IDs and region names.
pub type Parameters = fn(&Step, &[(u64, f64)], &[&str]) -> Result<Vec<Parameter>, Error>;

/// A shared parameter edit can leave individual members' geometry untouched.
pub struct Members {
    pub op: &'static str,
    pub unchanged: BTreeSet<SemanticPath>,
    pub notes: Value,
}

/// Add what a generator must hold or measure to the points its freeze names.
pub type Freezes = fn(&Step, edit::Frozen) -> Result<edit::Frozen, Error>;
/// Anchors along a named seam of the mesh this step made, at fractions of its length.
pub type Seams = fn(&Mesh, &Step, &SemanticPath, &[f32]) -> Result<Vec<Anchor>, Error>;
/// Check a revision against the step before it, and drop what a new freeze replaces.
pub type Revised = fn(&Step, &mut Step, Option<&Freeze>) -> Result<(), Error>;

/// Update dependents of an explicit parameter change once the edited mesh is complete.
type AfterRevision = fn(&mut PartTree, &SemanticPath, &Step, &Value, &mut Replayed);

type Membership = fn(&PartTree, &SemanticPath, &Step, &Step) -> Result<Members, Error>;

/// Scope of implicit point and polygon IDs when replaying hand edits.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum RowIds {
    Part,
    Topology,
}

/// How an op's steps run again.
#[derive(Clone, Copy)]
pub struct Replay {
    pub op: &'static str,
    /// Steps recorded at another version keep their saved output and do not run.
    pub version: u32,
    pub run: Run,
    /// Compute geometry while postponing expensive measurements.
    pub(crate) unmeasured: Option<Run>,
    pub apply: Option<Apply>,
    pub validate_patch: Option<ValidatePatch>,
    pub row_ids: RowIds,
    pub recapture: Option<Recapture>,
    /// Rebuilds the capture of a binding step that a recipe file stores without it.
    pub bind: Option<Bind>,
    pub parameters: Option<Parameters>,
    pub charts: Option<stations::Charts>,
    pub describe: Option<Describe>,
    /// JSON pointer to the panels, by name, that a lining repeats.
    pub lined: Option<&'static str>,
    pub freezes: Option<Freezes>,
    pub seams: Option<Seams>,
    pub revised: Option<Revised>,
    pub after_revision: Option<AfterRevision>,
    /// The parameter that marks a skin set by hand, for a step that keeps it through its own edits.
    pub hand_skin: Option<&'static str>,
    /// The handler applies the partial freeze before measuring the final mesh.
    pub handles_freeze: bool,
    /// Coupled steps that cannot safely keep one member's output explain how to constrain the whole edit.
    pub freeze_error: Option<&'static str>,
    pub membership: Option<Membership>,
    pub(crate) connections: Option<crate::core::connections::Adapter>,
    /// The op reads geometry only, never its supports' recipes.
    pub geometry_reads: bool,
    /// The step makes the part whatever it found, so nothing below it needs to run.
    pub start: bool,
    /// For an op whose steps make the part only in some cases: whether this one does, at this position.
    pub starts: Option<fn(&Step, usize) -> bool>,
    pub undo: Option<Undo>,
    pub reads: Option<Reads>,
    /// JSON pointer to the surface this step attaches its output to, or clears when absent.
    pub surface: Option<&'static str>,
    /// What a revision can change, where the step records other parameters than its op's contract.
    pub takes: Option<&'static [&'static str]>,
    pub rest: Rest,
    /// The parameters a keep request may solve, as JSON pointers into the step's parameters.
    pub keeps: Option<fn(&str) -> bool>,
}

/// What a step does to a soft part's rest shape.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Rest {
    /// Posing, following and other steps leave it.
    Kept,
    /// A shape edit moves it with the surface.
    Moves,
}

impl Replay {
    #[must_use]
    pub const fn new(op: &'static str, run: Run) -> Self {
        Self {
            op,
            version: 1,
            run,
            unmeasured: None,
            apply: None,
            validate_patch: None,
            row_ids: RowIds::Part,
            recapture: None,
            bind: None,
            parameters: None,
            charts: None,
            describe: None,
            lined: None,
            freezes: None,
            seams: None,
            revised: None,
            after_revision: None,
            hand_skin: None,
            handles_freeze: false,
            freeze_error: None,
            membership: None,
            connections: None,
            geometry_reads: false,
            start: false,
            starts: None,
            undo: None,
            reads: None,
            surface: None,
            takes: None,
            rest: Rest::Kept,
            keeps: None,
        }
    }

    #[must_use]
    pub const fn keeps(self, solvable: fn(&str) -> bool) -> Self {
        Self {
            keeps: Some(solvable),
            ..self
        }
    }

    #[must_use]
    pub const fn handles_freeze(self) -> Self {
        Self {
            handles_freeze: true,
            ..self
        }
    }

    #[must_use]
    pub const fn reshapes_rest(self) -> Self {
        Self {
            rest: Rest::Moves,
            ..self
        }
    }

    #[must_use]
    pub const fn apply(self, apply: Apply) -> Self {
        Self {
            apply: Some(apply),
            ..self
        }
    }

    #[must_use]
    pub const fn recapture(self, recapture: Recapture) -> Self {
        Self {
            recapture: Some(recapture),
            ..self
        }
    }

    #[must_use]
    pub const fn binds(self, bind: Bind) -> Self {
        Self {
            bind: Some(bind),
            ..self
        }
    }

    #[must_use]
    pub const fn parameters(self, parameters: Parameters) -> Self {
        Self {
            parameters: Some(parameters),
            ..self
        }
    }

    #[must_use]
    pub const fn unmeasured(self, run: Run) -> Self {
        Self {
            unmeasured: Some(run),
            ..self
        }
    }

    #[must_use]
    pub const fn reads(self, reads: Reads) -> Self {
        Self {
            reads: Some(reads),
            ..self
        }
    }

    #[must_use]
    pub const fn geometry_reads(self) -> Self {
        Self {
            geometry_reads: true,
            ..self
        }
    }

    #[must_use]
    pub const fn attaches(self, pointer: &'static str) -> Self {
        Self {
            surface: Some(pointer),
            ..self
        }
    }

    #[must_use]
    pub const fn start(self) -> Self {
        Self { start: true, ..self }
    }

    #[must_use]
    pub const fn starts_when(self, starts: fn(&Step, usize) -> bool) -> Self {
        Self {
            starts: Some(starts),
            ..self
        }
    }

    /// Whether this step, at position `index`, makes the part whatever it found.
    #[must_use]
    pub fn makes(&self, step: &Step, index: usize) -> bool {
        self.start || self.starts.is_some_and(|starts| starts(step, index))
    }

    #[must_use]
    pub const fn takes(self, takes: &'static [&'static str]) -> Self {
        Self {
            takes: Some(takes),
            ..self
        }
    }

    #[must_use]
    pub const fn undo(self, undo: Undo) -> Self {
        Self {
            undo: Some(undo),
            ..self
        }
    }
}

/// The replay of an op's steps.
#[must_use]
pub fn of(op: &str) -> Option<&'static Replay> {
    crate::spec::domains()
        .flat_map(|domain| domain.replays)
        .chain(super::CORE)
        .find(|replay| replay.op == op)
}

/// Runs a step by calling its op again with the step's parameters as arguments.
pub fn call(tree: &PartTree, _: &SemanticPath, step: &Step) -> Result<Ran, Error> {
    let op = crate::lookup(&step.op)?;
    let mut args = crate::Args::default();
    for param in op.spec.params {
        let value = &step.params[param.name];
        let arg = match (param.name, value) {
            ("character", _) => crate::Arg::Character(tree),
            (_, Value::Null) => crate::Arg::None,
            (_, Value::String(text)) => crate::Arg::Str(text.clone()),
            (_, value) => crate::Arg::Json(value.to_string()),
        };
        args.push(param.name, arg);
    }
    let crate::Out::Edit(edit) = op.call(&args)? else {
        return Err(input(format!("{} does not return a character", step.op)));
    };
    let path = parse(step.params["path"].as_str().unwrap_or_default())?;
    let mesh = edit
        .value
        .parts
        .get(&path)
        .cloned()
        .ok_or_else(|| input(format!("{} made no part {path}", step.op)))?;
    Ok(Ran {
        params: mesh.top().map(|step| step.params.clone()),
        notes: edit.receipt.replay_notes(Value::Null),
        mesh,
    })
}

/// The part named at this JSON pointer of a step's parameters.
#[must_use]
pub fn named(step: &Step, pointer: &str) -> Vec<SemanticPath> {
    step.params
        .pointer(pointer)
        .and_then(Value::as_str)
        .and_then(|path| parse(path).ok())
        .into_iter()
        .collect()
}

/// The parts a step read as they are: those it names, and those its op reads from its parameters.
#[must_use]
pub fn whole(step: &Step) -> Vec<SemanticPath> {
    let mut reads = step.reads.clone();
    let Some(replay) = available(step) else {
        return reads;
    };
    let surface = replay.surface.into_iter().flat_map(|pointer| named(step, pointer));
    let other = replay.reads.into_iter().flat_map(|f| f(step));
    for read in surface.chain(other) {
        if !reads.contains(&read) {
            reads.push(read);
        }
    }
    reads
}

/// Every part a step read, as it is or through one of its steps.
#[must_use]
pub fn reads(step: &Step) -> Vec<SemanticPath> {
    let mut reads = whole(step);
    for (part, _) in pinned(step) {
        if !reads.contains(&part) {
            reads.push(part);
        }
    }
    reads
}

/// The reads a step declares of one step of another part, as `{part, step}` in its `reads` parameter.
/// Any op may declare them. Such a read waits for that step only, not for the part's later steps.
#[must_use]
pub fn pinned(step: &Step) -> Vec<(SemanticPath, String)> {
    let reads: Vec<Read> = serde_json::from_value(step.params["reads"].clone()).unwrap_or_default();
    reads
        .into_iter()
        .filter_map(|read| match read {
            Read::Step { part, step } => Some((part, step)),
            Read::Part(_) => None,
        })
        .collect()
}

/// What a replay did, part by part.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Replayed {
    #[serde(skip)]
    pub(crate) measurements: crate::core::connections::Measurements,
    #[serde(skip)]
    pub warnings: Vec<String>,
    #[serde(skip)]
    pub losses: Vec<String>,
    #[serde(skip)]
    pub constraints: BTreeMap<String, Value>,
    /// When present, the capture each binding step would make on its inputs as they stand, by `path:step`.
    #[serde(skip)]
    pub captures: Option<BTreeMap<String, Value>>,
    /// The step whose parameters a revision changed, as `path:step`; replays may start earlier.
    #[serde(skip)]
    pub revised: Option<String>,
    /// What that step did to each point before the revision (its output less its input), by
    /// stable ID, when the part kept both.
    #[serde(skip)]
    pub revised_effect: Option<BTreeMap<u64, [f32; 3]>>,
    /// Steps that ran again, as `path:step`.
    pub rebuilt: Vec<String>,
    /// Steps that passed their kept output on instead, because they are frozen or cannot run.
    pub kept: Vec<String>,
    /// Per step, what it reported, such as an edit layer's applied, transported and orphaned points or where a
    /// sculpt stack could not carry morphs.
    pub notes: BTreeMap<String, Value>,
    /// Earlier writes a frozen step hides, as `path:step` of the frozen step and the steps it hides.
    pub masked: BTreeMap<String, Vec<String>>,
    /// A part as it was before a replay runs it a segment at a time: its last segment keeps skin from outside
    /// the recipe, which no earlier segment may take.
    #[serde(skip)]
    pub(crate) outside: BTreeMap<SemanticPath, Mesh>,
}

impl Replayed {
    pub(crate) fn scratch() -> Self {
        Self {
            measurements: crate::core::connections::Measurements::Skip,
            ..Self::default()
        }
    }

    fn record(&mut self, name: &str, step: &mut Step, ran: Ran) -> Mesh {
        if let Some(params) = ran.params {
            step.params = params;
        }
        let changed = ran
            .notes
            .get("request")
            .map_or(Value::Null, |request| request["changed"].clone());
        super::pending::settle(step, &changed);
        if let Some(why) = ran.notes.get("request").and_then(|request| request.get("why")) {
            step.stash["why"] = why.clone();
        }
        if changed.is_null() {
            // An earlier pass of this replay may have asked before the step's inputs were final.
            self.kept.retain(|kept| kept != name);
            if let Some(Value::Object(notes)) = self.notes.get_mut(name) {
                notes.shift_remove("request");
                notes.shift_remove("blocked");
                if notes.is_empty() {
                    self.notes.remove(name);
                }
            }
            self.rebuilt.push(name.to_owned());
        } else {
            self.kept.push(name.to_owned());
        }
        if !ran.notes.is_null() {
            self.notes.insert(name.to_owned(), ran.notes);
        }
        ran.mesh
    }

    /// Notes how a step's output was completed, and warns when a keep request missed its volume.
    fn completed(&mut self, name: &str, (turned, seam): (Option<kata_anatomy::objects::Turned>, Option<Value>)) {
        if let Some(turned) = turned {
            crate::core::rest::note(self.notes.entry(name.to_owned()).or_insert_with(|| json!({})), &turned);
        }
        if let Some(seam) = seam {
            self.notes.entry(name.to_owned()).or_insert_with(|| json!({}))["frozen"] = seam;
        }
        if let Some(keep) = self.notes.get(name).and_then(|n| n.get("keep"))
            && keep["reached"] == json!(false)
        {
            let warning = format!(
                "{name}: keep stopped {} m^3 from its target volume. Narrow the range or check the shape",
                keep["error_m3"]
            );
            self.warnings.push(warning);
        }
    }

    /// Brings the caller's requests in the notes in line with the finished character.
    pub fn settle(&mut self, tree: &PartTree) {
        let mut current = Vec::new();
        for (key, note) in &mut self.notes {
            if super::pending::settle_note(tree, key, note) == Some(false) {
                current.push(key.clone());
            }
        }
        for key in current {
            self.kept.retain(|kept| *kept != key);
            if !self.rebuilt.contains(&key) {
                self.rebuilt.push(key.clone());
            }
            if self.notes[&key].as_object().is_some_and(serde_json::Map::is_empty) {
                self.notes.remove(&key);
            }
        }
    }

    /// Adds the steps that ran to rebuild an input. Their constraints are of a shape that later steps changed.
    fn absorb(&mut self, earlier: Self) {
        for (list, more) in [
            (&mut self.rebuilt, earlier.rebuilt),
            (&mut self.kept, earlier.kept),
            (&mut self.warnings, earlier.warnings),
            (&mut self.losses, earlier.losses),
        ] {
            for name in more {
                if !list.contains(&name) {
                    list.push(name);
                }
            }
        }
        for (name, notes) in earlier.notes {
            self.notes.entry(name).or_insert(notes);
        }
    }

    pub fn annotate(&self, receipt: &mut crate::Receipt) {
        receipt.extras.entry("requests").or_insert_with(|| json!([]));
        crate::core::rest::turned(receipt, self.notes.iter().map(|(name, n)| (name.clone(), n)));
        receipt.warnings.extend_from_slice(&self.warnings);
        receipt.losses.extend_from_slice(&self.losses);
        receipt.scope.rebuilt.clone_from(&self.rebuilt);
        receipt.scope.kept.clone_from(&self.kept);
        receipt.scope.masked.clone_from(&self.masked);
        let orphans = self.orphans();
        if orphans > 0 {
            receipt.warnings.push(format!(
                "{orphans} edited points are orphans. No reliable point or polygon match. Layers retain them (see replay.notes)"
            ));
        }
        self.report_steps(receipt);
        for (frozen, hidden) in &self.masked {
            let state = if self.kept.contains(frozen) && self.notes.contains_key(frozen) {
                "kept output"
            } else {
                "frozen step"
            };
            receipt
                .warnings
                .push(format!("{frozen} ({state}) hides {}", hidden.join(", ")));
        }
        self.report_constraints(receipt);
        receipt.extras.insert("constraints".into(), json!(self.constraints));
        receipt.extras.insert("orphans".into(), json!(orphans));
        let mut replay = json!(self);
        if let Some(stale) = receipt.extras.get("stale_samples").and_then(Value::as_object) {
            for (name, details) in stale {
                replay["notes"][name]["stale_samples"] = details.clone();
            }
        }
        receipt.extras.insert("replay".into(), replay);
    }

    fn report_steps(&self, receipt: &mut crate::Receipt) {
        for (key, notes) in &self.notes {
            if let Some(rows) = notes.get("readings") {
                receipt
                    .readings
                    .include(key, serde_json::from_value(rows.clone()).expect("step readings"));
            }
            if let Some(warnings) = notes["warnings"].as_array() {
                receipt
                    .warnings
                    .extend(warnings.iter().filter_map(Value::as_str).map(|w| format!("{key}: {w}")));
            }
            if let Some(frozen) = notes.get("frozen") {
                let mut rows = crate::receipt::Readings::default();
                rows.check(
                    "frozen points",
                    crate::receipt::Status::tested(frozen["held"] == frozen["requested"]),
                    &frozen["requested"],
                    &frozen["held"],
                    "points",
                );
                let jump = frozen["seam_m"].as_f64().expect("seam jump") * f64::from(kata_model::MM_PER_M);
                rows.effect("freeze boundary jump", Value::Null, jump, "mm");
                receipt.readings.include(key, rows);
            }
            if let Some(rows) = notes["orphans"].as_array().filter(|rows| !rows.is_empty()) {
                receipt
                    .scope
                    .invalidated
                    .insert(key.clone(), rows.iter().filter_map(|row| row["id"].as_u64()).collect());
            }
            if let Some(how) = notes["transfer"]["recovery"].as_str() {
                let count = notes["orphans"].as_array().map_or(0, Vec::len);
                receipt.warnings.push(format!("{key}: {count} orphaned offsets. {how}"));
            }
            if let Some(reason) = notes["unfilled"].as_str() {
                receipt.warnings.push(format!("{key}: {reason}"));
            }
            if let Some(reason) = notes["blocked"].as_str() {
                receipt.scope.blocked.insert(key.clone(), reason.into());
                if notes.get("request").is_none() {
                    receipt.warnings.push(format!("{key}: {reason}"));
                }
            }
        }
    }

    fn report_constraints(&self, receipt: &mut crate::Receipt) {
        use crate::receipt::Status;
        for (label, check) in &self.constraints {
            if let Some(reason) = check["unknown"].as_str() {
                receipt
                    .readings
                    .check(label, Status::Unknown, Value::Null, Value::Null, "mm");
                receipt.warnings.push(format!("{label}: {reason}"));
            }
            for (name, group) in check["groups"].as_object().expect("constraint groups") {
                let status = if let Some(reason) = group["unknown"].as_str() {
                    receipt.warnings.push(format!("{label} {name}: {reason}"));
                    Status::Unknown
                } else if group["violated"] != 0 || group["missing_ids"] != json!([]) {
                    receipt.warnings.push(format!(
                        "{label} {name}: {} violated, {} missing, max {} mm",
                        group["violated"],
                        group["missing_ids"].as_array().expect("IDs").len(),
                        group["max_mm"]
                    ));
                    Status::Fail
                } else {
                    Status::Pass
                };
                let tolerance = group["tolerance_m"].as_f64().unwrap_or_default() * f64::from(kata_model::MM_PER_M);
                receipt
                    .readings
                    .check(&format!("{label}/{name}"), status, tolerance, &group["max_mm"], "mm");
            }
        }
    }

    #[must_use]
    pub fn orphans(&self) -> usize {
        self.notes
            .values()
            .filter_map(|notes| notes["orphans"].as_array())
            .map(Vec::len)
            .sum()
    }
}

fn label(path: &SemanticPath, steps: &[Arc<Step>], index: usize) -> String {
    format!("{path}:{}", steps[index].name(index))
}

/// The index of the step with this name.
pub fn find(mesh: &Mesh, path: &str, name: &str) -> Result<usize, Error> {
    mesh.recipe
        .iter()
        .enumerate()
        .position(|(index, step)| step.name(index) == name)
        .ok_or_else(|| {
            let known: Vec<String> = mesh
                .recipe
                .iter()
                .enumerate()
                .map(|(index, step)| step.name(index))
                .collect();
            let message = format!("{path} has no step {name}; steps: {}", known.join(", "));
            Error::unknown("unknown_name", name, known, message)
                .suggest(format!("kata.recipe(character, {})", json!(path)))
        })
}

fn with_steps(mesh: &Mesh, steps: &[Arc<Step>]) -> Mesh {
    Mesh {
        recipe: steps.to_vec(),
        ..mesh.clone()
    }
}

/// The part as step `index` found it, with the steps before it. The report gains those that had to run again.
pub fn rewind(tree: &PartTree, path: &SemanticPath, index: usize, report: &mut Replayed) -> Result<Mesh, Error> {
    let mesh = &tree.parts[path];
    let steps = &mesh.recipe;
    if index >= steps.len() {
        return Ok(mesh.clone());
    }
    let from = match origin(mesh, index).map_err(|e| input(format!("{path}:{e}")))? {
        Origin::Input(before) => return Ok(with_steps(before, &steps[..index])),
        Origin::Undo(output, stack) => {
            let mut input = output.bare();
            for (undo, step) in stack.into_iter().rev() {
                input = undo(&input, step)?;
            }
            return Ok(with_steps(&input, &steps[..index]));
        }
        Origin::Earlier(from) => from,
    };
    let mut earlier = Replayed::default();
    let start = if let Some(output) = &steps[from].output {
        let mut tree = tree.clone();
        let state = with_steps(output, &steps[..=from]);
        tree.parts.insert(path.clone(), state);
        tree
    } else {
        let mut tree = tree.clone();
        tree.parts
            .insert(path.clone(), rewind(&tree, path, from, &mut earlier)?);
        run(tree, path, &steps[from..=from], &mut earlier, steps)?
    };
    let tree = run(start, path, &steps[from + 1..index], &mut earlier, steps)?;
    report.absorb(earlier);
    Ok(tree.parts[path].clone())
}

pub const KEPT: &str = "kept but not replayable. Unfreezing cannot regenerate this output. Restore the recipe before this step and reapply the local edit with Part.replace";

/// The step hands on the output it keeps rather than running.
pub(crate) fn passes(step: &Step) -> bool {
    step.output.is_some() && (step.freeze == Freeze::Whole(true) || available(step).is_none())
}

fn check_freeze(step: &Step) -> Result<(), Error> {
    if !step.freeze.is_off()
        && let Some(reason) = available(step).and_then(|rule| rule.freeze_error)
    {
        return Err(input(reason));
    }
    Ok(())
}

fn at_step(name: &str, mut error: Error) -> Error {
    let message = match &mut error {
        Error::Problem(problem) => &mut problem.message,
        Error::Input(message) => message,
        _ => return error,
    };
    *message = format!("{name}: {message}");
    error
}

/// Completes a step's output as every replay does: a shape step moves the rest shape, and frozen points
/// go back to the kept output in both coordinate sets. Returns whether the rest shape turned back from
/// a pose, and the freeze seam.
fn complete(
    state: &Mesh,
    mesh: &mut Mesh,
    step: &Step,
    replay: &Replay,
) -> Result<(Option<kata_anatomy::objects::Turned>, Option<Value>), Error> {
    let turned = (replay.rest == Rest::Moves)
        .then(|| kata_anatomy::objects::reshape_rest(state, mesh))
        .flatten();
    let seam = step
        .output
        .as_ref()
        .filter(|_| !step.freeze.is_off() && !replay.handles_freeze)
        .map(|output| generator::hold(mesh, output, step))
        .transpose()?;
    Ok((turned, seam))
}

/// A binding's capture on the part and its supports as the tree holds them, with the parameters it was bound with.
fn capture(tree: &PartTree, path: &SemanticPath, step: &Step, bind: Bind) -> Result<Value, Error> {
    let mut made = step.clone();
    if let Some(params) = step.bound.get("params") {
        made.params = params.clone();
    }
    bind(tree, path, &made)
}

/// Fills a binding's missing capture. With `report.captures`, records the capture it would make now.
fn bind_step(
    tree: &PartTree,
    path: &SemanticPath,
    step: &mut Step,
    bind: Bind,
    name: &str,
    report: &mut Replayed,
) -> Result<(), Error> {
    if step.stash.is_null() {
        step.stash = capture(tree, path, step, bind).map_err(|error| at_step(name, error))?;
    } else if let Some(captures) = &mut report.captures
        && let Ok(made) = capture(tree, path, step, bind)
    {
        captures.insert(name.to_owned(), made);
    }
    Ok(())
}

/// What a step that just ran read: a built-in step's reads, or everything a caller's algorithm that Kata ran
/// itself was computed from.
fn record_inputs(view: &PartTree, path: &SemanticPath, index: usize, step: &mut Step, ran: &Ran) -> Result<(), Error> {
    if step.op != super::FREEFORM && !reads(step).is_empty() {
        step.inputs = super::pending::read_signatures(view, step);
    }
    if ran.notes.get("ran").is_some() {
        step.inputs = super::inputs::signatures(view, path, index, step)?;
    }
    Ok(())
}

/// A step that keeps its output stores what it handed on. A caller's step that could not take its sample onto the
/// part it found keeps that sample apart, to take once it fits again.
/// `keeps` is None for a step that handed on what it kept rather than running.
fn keep_output(step: &mut Step, mesh: &Mesh, keeps: Option<bool>) {
    let Some(keeps) = keeps else {
        return;
    };
    if step.op == super::FREEFORM {
        if !keeps {
            step.sample = None;
        } else if step.sample.is_none() {
            step.sample.clone_from(&step.output);
        }
    }
    if step.output.is_some() {
        step.output = Some(Arc::new(mesh.bare()));
    }
}

/// Runs these steps over the part in the tree, appending each to its recipe.
fn run(
    mut tree: PartTree,
    path: &SemanticPath,
    steps: &[Arc<Step>],
    report: &mut Replayed,
    context: &[Arc<Step>],
) -> Result<PartTree, Error> {
    if let Some(reason) = crate::core::connections::freeform_conflict(tree.parts[path].recipe.iter().chain(steps)) {
        return Err(input(format!("{path}: {reason}")));
    }
    let mut captured = BTreeSet::new();
    for step in steps {
        check_freeze(step)?;
        let state = tree.parts[path].clone();
        let index = state.recipe.len();
        let earlier = step.output.clone();
        let mut step = step.as_ref().clone();
        edit::remember_identity(&mut step, &state);
        step.before = Some(Arc::new(state.bare()));
        let replay = available(&step);
        let name = format!("{path}:{}", step.name(index));
        // A caller's step that could not take its sample hands on what it found and keeps the sample.
        let mut keeps = None;
        let mut mesh = match (&step.output, replay) {
            (Some(output), _) if passes(&step) => {
                if replay.is_none() && step.op != edit::BASE {
                    report.notes.insert(name.clone(), json!({"blocked": reason(&step)}));
                }
                report.kept.push(name.clone());
                output.as_ref().clone()
            }
            (_, Some(replay)) => {
                if let Some(bind) = replay.bind {
                    bind_step(&tree, path, &mut step, bind, &name, report)?;
                }
                // The first snapshot restores state that mesh rewind does not cover.
                if let Some(capture) = replay.recapture
                    && !step.stash.is_null()
                    && !captured.insert(replay.op)
                {
                    step.stash = capture(&tree);
                }
                let view = if timeline::is_transform(&step) || members::is_layout(&step) {
                    std::borrow::Cow::Borrowed(&tree)
                } else {
                    let mut supports = reads(&step);
                    if crate::core::connections::is_link(&step) {
                        supports.extend(
                            context
                                .iter()
                                .skip(index + 1)
                                .filter(|s| crate::core::connections::is_link(s))
                                .flat_map(|s| reads(s)),
                        );
                    }
                    shared::inputs(&tree, path, context, index, supports, report)?
                };
                let ran = if crate::core::connections::is_link(&step) {
                    crate::core::connections::run_link(&view, path, &step, replay, context, report)
                } else if step.params["keep"].is_null() {
                    (replay.run)(&view, path, &step)
                } else if let Some(solvable) = replay.keeps {
                    let finish = |m: &mut Mesh| complete(&state, m, &step, replay).map(|_| ());
                    crate::core::rest::solve(&view, path, &step, replay.run, solvable, &finish)
                } else {
                    Err(input(format!("{} takes no keep request", step.op)))
                }
                .map_err(|error| at_step(&name, error))?;
                record_inputs(&view, path, index, &mut step, &ran)?;
                keeps = Some(ran.notes["kept"] == true);
                let mut mesh = report.record(&name, &mut step, ran);
                let done = complete(&state, &mut mesh, &step, replay).map_err(|e| input(format!("{name}: {e}")))?;
                report.completed(&name, done);
                mesh
            }
            (_, None) => {
                return Err(input(format!("{name} cannot run again. {}", reason(&step))));
            }
        };
        keep_output(&mut step, &mesh, keeps);
        let step = Arc::new(step);
        mesh.recipe = state.recipe.iter().cloned().chain([step.clone()]).collect();
        tree.parts.insert(path.clone(), mesh);
        if !passes(&step)
            && let Some(apply) = replay.and_then(|r| r.apply)
            && let Some(reason) = apply(&mut tree, path, &step, earlier.as_deref())?
        {
            report.notes.entry(name).or_insert_with(|| json!({}))["blocked"] = json!(reason);
        }
    }
    let mesh = &tree.parts[path];
    for (i, step) in mesh.recipe.iter().enumerate() {
        if let Some(check) = crate::core::subdivision::check(mesh, step)? {
            report.constraints.insert(label(path, &mesh.recipe, i), check);
        }
    }
    masked(mesh, path, report);
    // A frozen fit masks the attachment of an earlier generator as well as its geometry.
    let attachment = steps
        .iter()
        .rev()
        .find_map(|step| Some((step, available(step)?.surface?)));
    if let Some((step, pointer)) = attachment
        && !passes(step)
    {
        tree = super::attached(tree, path, named(step, pointer).first());
    }
    Ok(tree)
}

/// Runs these steps over the part as the tree holds it, appending each, without replaying readers.
pub fn extend(
    tree: PartTree,
    path: &SemanticPath,
    steps: &[Arc<Step>],
    report: &mut Replayed,
) -> Result<PartTree, Error> {
    let context = [tree.parts[path].recipe.as_slice(), steps].concat();
    run(tree, path, steps, report, &context)
}

// A native file can carry skin added outside the recipe. Keep it across
// both a rebuild and a timeline cut, but never over an explicit field edit
// or a caller's step that wrote the skin.
fn retain_skin(prior: &Mesh, mesh: &mut Mesh) -> bool {
    let written = |s: &Arc<Step>| {
        s.stash.get("skin").is_some()
            || (s.op == super::FREEFORM && s.output.as_ref().is_some_and(|kept| kept.joints.is_some()))
    };
    if mesh.joints.is_none() && prior.joints.is_some() && !prior.recipe.iter().any(written) {
        if mesh.indices != prior.indices || mesh.point_keys() != prior.point_keys() {
            return false;
        }
        mesh.joints.clone_from(&prior.joints);
        mesh.weights.clone_from(&prior.weights);
    }
    true
}

fn painted(mesh: &Mesh, steps: &[Arc<Step>]) -> bool {
    steps.iter().any(|step| {
        step.params["paint_slot"]
            .as_str()
            .is_some_and(|slot| Some(slot) == mesh.material.as_deref())
    })
}

fn changed(old: &Step, new: &Step, field: &str) -> bool {
    (field != "layer" && old.params[field] != new.params[field])
        || old.params.as_object().is_some_and(|map| {
            map.iter()
                .any(|(key, value)| value.get(field) != new.params[key].get(field))
        })
}

fn material_changed(old: &Step, new: &Step) -> bool {
    changed(old, new, "material") || changed(old, new, "materials")
}

/// Appearance lives on the part, independently of its recipe. Only explicit changes to
/// generator inputs supersede the part's material and draw order.
pub(crate) fn rebuild(
    tree: &PartTree,
    path: &SemanticPath,
    index: usize,
    steps: &[Arc<Step>],
    report: &mut Replayed,
) -> Result<PartTree, Error> {
    let prior = &tree.parts[path];
    let mut work = tree.clone();
    let context = [&prior.recipe[..index], steps].concat();
    // Coverage and an explicit attachment solve one placement together.
    let index = if steps.first().is_some_and(|s| crate::core::connections::is_link(s)) {
        crate::core::connections::origin(&prior.recipe, index)
    } else {
        index
    };
    let steps = &context[index..];
    // A segment that stops before the part's last step hands on an intermediate result: skin from outside the
    // recipe belongs to the part as a whole, which the last segment makes.
    let full = report
        .outside
        .get(path)
        .map_or(prior.recipe.len(), |before| before.recipe.len());
    let whole = context.len() >= full;
    let outside = if whole {
        report.outside.remove(path)
    } else {
        report.outside.entry(path.clone()).or_insert_with(|| prior.clone());
        None
    };
    work.parts.insert(path.clone(), rewind(tree, path, index, report)?);
    let mut work = run(work, path, steps, report, &context)?;
    let mesh = work.parts.get_mut(path).expect("replayed part");
    if let (Some(old), Some(new)) = (prior.recipe.get(index), steps.first()) {
        if !material_changed(old, new) && (!painted(prior, steps) || mesh.material.is_none()) {
            mesh.material.clone_from(&prior.material);
        }
        if !changed(old, new, "layer") {
            mesh.layer = prior.layer;
        }
    }
    if whole && !retain_skin(outside.as_ref().unwrap_or(prior), mesh) {
        report
            .notes
            .entry(label(path, &context, index))
            .or_insert_with(|| json!({}))["warnings"] = json!([format!(
            "{path} lost its skin because sampling changed. Supply weights for the new points."
        )]);
    }
    mesh.smooth_grazing = prior.smooth_grazing;
    Ok(work)
}

/// Runs the part's steps from `index` with `steps` in place of the ones there, then every part that reads it.
pub fn replay(
    tree: &PartTree,
    path: &SemanticPath,
    index: usize,
    steps: &[Arc<Step>],
    report: &mut Replayed,
) -> Result<PartTree, Error> {
    if timeline::first(tree).is_some() && crate::core::connections::is_link(&steps[0]) {
        return timeline::rebind(tree, path, index, steps, report);
    }
    let work = rebuild(tree, path, index, steps, report)?;
    propagate(work, Changed::from([(path.clone(), index)]), report, None)
}

/// Replays every part that reads a changed part, drivers first, from the first step that reads one.
pub fn downstream(tree: PartTree, changed: BTreeSet<SemanticPath>, report: &mut Replayed) -> Result<PartTree, Error> {
    propagate(tree, whole_parts(changed), report, None)
}

pub(crate) fn propagate(
    tree: PartTree,
    changed: Changed,
    report: &mut Replayed,
    members: Option<&Members>,
) -> Result<PartTree, Error> {
    let original = tree.clone();
    propagate_after(tree, &original, changed, &BTreeMap::new(), report, members)
}

/// After the changed parts ran their own steps as far as `ran` says, the parts that read them and the rest of
/// each changed part, in segment order. `source` holds the full recipe of each part in `ran`.
pub(crate) fn propagate_after(
    mut tree: PartTree,
    source: &PartTree,
    changed: Changed,
    ran: &BTreeMap<SemanticPath, usize>,
    report: &mut Replayed,
    members: Option<&Members>,
) -> Result<PartTree, Error> {
    // Plan on the parts as the replay left them, with the steps a changed part has still to run.
    let mut planned = tree.clone();
    for path in ran.keys() {
        if let (Some(mesh), Some(full)) = (planned.parts.get_mut(path), source.parts.get(path)) {
            mesh.recipe.clone_from(&full.recipe);
        }
    }
    for (next, from, until) in supports::steps_after(&planned, changed, ran, members)? {
        let steps = planned.parts[&next].recipe[from..until].to_vec();
        tree = rebuild(&tree, &next, from, &steps, report)?;
    }
    Ok(tree)
}

/// After step `changed` of `path` changed, runs `steps`, which follow the steps the tree's part has: as far as
/// the end of the segment of `changed`, then the parts that read what changed and the rest of `path`, in
/// segment order.
pub(crate) fn run_from(
    tree: PartTree,
    path: &SemanticPath,
    changed: usize,
    steps: &[Arc<Step>],
    report: &mut Replayed,
) -> Result<PartTree, Error> {
    let have = tree.parts[path].recipe.len();
    let mut source = tree.clone();
    source
        .parts
        .get_mut(path)
        .expect("the part runs")
        .recipe
        .extend(steps.iter().cloned());
    let end = supports::segment_end(&source, path, changed).max(have);
    let work = extend(tree, path, &steps[..end - have], report)?;
    propagate_after(
        work,
        &source,
        Changed::from([(path.clone(), changed)]),
        &BTreeMap::from([(path.clone(), end)]),
        report,
        None,
    )
}

/// After the first step of `path` changed on the current inputs, runs `steps`, which follow it, as `run_from`
/// does: every affected segment in order, each when what it reads is complete. A built-in follower whose
/// placement an ordered edit fixes follows by that placement. `tree` is the character before the change.
pub(crate) fn follow(
    tree: &PartTree,
    value: PartTree,
    path: &SemanticPath,
    steps: &[Arc<Step>],
    report: &mut Replayed,
) -> Result<PartTree, Error> {
    let have = value.parts[path].recipe.len();
    let mut source = value.clone();
    source
        .parts
        .get_mut(path)
        .expect("the part runs")
        .recipe
        .extend(steps.iter().cloned());
    let end = supports::segment_end(&source, path, 0).max(have);
    let work = extend(value, path, &steps[..end - have], report)?;
    timeline::Placements::default().propagate(
        tree,
        work,
        &source,
        Changed::from([(path.clone(), 0)]),
        &BTreeMap::from([(path.clone(), end)]),
        report,
        None,
    )
}

/// Where step `index` of `path` finds a placement that an ordered edit carried when a support moved after it,
/// which running the part's steps again from its connection would not give: that timed step's name.
pub(crate) fn carried(tree: &PartTree, path: &SemanticPath, index: usize) -> Result<Option<String>, Error> {
    let mesh = &tree.parts[path];
    let index = index.min(mesh.recipe.len());
    let Some(link) = mesh.recipe[..index]
        .iter()
        .position(|s| crate::core::connections::is_link(s) || s.op == super::LAYER_BIND)
    else {
        return Ok(None);
    };
    let Some(timed) = (link + 1..index).find(|&i| {
        let step = &mesh.recipe[i];
        timeline::order(step).is_some() && timeline::is_transform(step) && step.freeze.is_off()
    }) else {
        return Ok(None);
    };
    let found = rewind(tree, path, index, &mut Replayed::scratch())?;
    let again = rebuild(tree, path, link, &mesh.recipe[link..index], &mut Replayed::scratch())?;
    let moved = found.positions.len() != again.parts[path].positions.len()
        || found
            .positions
            .iter()
            .zip(again.parts[path].positions.iter())
            .any(|(a, b)| glam::Vec3::from(*a).distance(glam::Vec3::from(*b)) > 1e-6);
    Ok(moved.then(|| mesh.recipe[timed].name(timed)))
}

/// Frozen steps hide what came before them from what comes after.
fn masked(mesh: &Mesh, path: &SemanticPath, report: &mut Replayed) {
    let steps = &mesh.recipe;
    for (at, step) in steps.iter().enumerate() {
        if step.freeze.is_off() && !passes(step) {
            continue;
        }
        let hidden: Vec<_> = report
            .rebuilt
            .iter()
            .filter(|name| (0..at).any(|below| **name == label(path, steps, below)))
            .cloned()
            .collect();
        if !hidden.is_empty() {
            report.masked.insert(label(path, steps, at), hidden);
        }
    }
}

pub(crate) fn membership(
    tree: &PartTree,
    path: &SemanticPath,
    prior: &Step,
    proposed: &Step,
) -> Result<Option<Members>, Error> {
    available(prior)
        .and_then(|rule| rule.membership)
        .filter(|_| prior.reads.is_empty())
        .map(|resolve| resolve(tree, path, prior, proposed))
        .transpose()
}

/// Change the parameters of one step and replay from it.
pub fn revise(
    tree: &PartTree,
    path: &str,
    name: &str,
    changes: &Value,
    freeze: Option<Freeze>,
) -> Result<(PartTree, Replayed, Value), Error> {
    let key = parse(path)?;
    let index = find(part(tree, path)?, path, name)?;
    let prior = &tree.parts[&key].recipe[index];
    let mut params = prior.params.clone();
    merge(&mut params, changes);
    let marked = if params == prior.params {
        std::borrow::Cow::Borrowed(tree)
    } else {
        std::borrow::Cow::Owned(bound::remember(tree, &key, index))
    };
    let (mut value, mut report, prior) = revise_steps(&marked, path, name, changes, freeze)?;
    if changes["samples"].is_array() {
        let index = find(&value.parts[&key], path, name)?;
        super::samples::refresh(&mut value, &key, index);
    }
    crate::core::connections::measure(&mut report)?;
    Ok((value, report, prior))
}

// What step `index` of a part did to each point the last time it ran: the next step's input (the
// part as it stands, for the last) less its own input.
fn effect(mesh: &Mesh, index: usize) -> Option<BTreeMap<u64, [f32; 3]>> {
    let before = mesh.recipe[index].before.as_deref()?;
    let after = mesh
        .recipe
        .get(index + 1)
        .map_or(Some(mesh), |next| next.before.as_deref())?;
    let at = |m: &Mesh| -> BTreeMap<u64, glam::Vec3> {
        m.point_keys()
            .iter()
            .zip(m.positions.iter())
            .map(|(&id, &p)| (id, glam::Vec3::from(p)))
            .collect()
    };
    let (a, b) = (at(before), at(after));
    Some(
        a.iter()
            .filter_map(|(id, p)| Some((*id, (*b.get(id)? - *p).to_array())))
            .collect(),
    )
}

fn revise_steps(
    tree: &PartTree,
    path: &str,
    name: &str,
    changes: &Value,
    freeze: Option<Freeze>,
) -> Result<(PartTree, Replayed, Value), Error> {
    let key = parse(path)?;
    let mesh = part(tree, path)?;
    let index = find(mesh, path, name)?;
    let prior = &mesh.recipe[index];
    let mut step = prepare(prior, changes, freeze.clone()).map_err(|e| input(format!("{path}:{name}: {e}")))?;
    if available(prior).is_none() && (step.params != prior.params || (step.output.is_none() && step.freeze.is_off())) {
        return Err(input(format!("{path}:{name} cannot run again. {}", reason(prior))));
    }
    let mut report = Replayed {
        measurements: crate::core::connections::Measurements::Later(BTreeMap::new()),
        revised: (step.params != prior.params).then(|| format!("{key}:{name}")),
        revised_effect: (step.params != prior.params).then(|| effect(mesh, index)).flatten(),
        ..Replayed::default()
    };
    if !step.freeze.is_off() && step.output.is_none() {
        step.output = Some(Arc::new(rewind(tree, &key, index + 1, &mut report)?.bare()));
    }
    if step.op == crate::core::structure::BIND && prior.params["divisions"] != step.params["divisions"] {
        crate::core::structure::reserve(&mut step, &mesh.recipe[index..])?;
    }
    if let Some(start) = timeline::first(tree) {
        if index >= timeline::cut(mesh, start) {
            membership(tree, &key, prior, &step)?;
            let value = timeline::revise(tree, &key, index, step, start, &mut report)?;
            return Ok((value, report, prior.params.clone()));
        }
        let (mut base, mut stages) = timeline::Stages::take(tree, start)?;
        stages.revise_material(&key, prior, &step);
        // A freeze holds the visible output at the time of the request, not what the rewound part would make.
        if !step.freeze.is_off() {
            Arc::make_mut(&mut base.parts.get_mut(&key).expect("part").recipe[index])
                .output
                .clone_from(&step.output);
        }
        let (value, mut earlier, was) = revise_steps(&base, path, name, changes, freeze)?;
        let value = stages.replay(value, &mut earlier)?;
        return Ok((value, earlier, was));
    }
    let group = membership(tree, &key, prior, &step)?;
    // The part runs as far as the end of its segment; the parts that read one of its steps come in between.
    let mut source = tree.clone();
    let mut ran = BTreeMap::new();
    let mut work = if let Some(group) = group.as_ref().filter(|g| g.unchanged.contains(&key)) {
        let mut work = tree.clone();
        report
            .notes
            .insert(label(&key, &mesh.recipe, index), group.notes.clone());
        work.parts.get_mut(&key).expect("existing driver").recipe[index] = Arc::new(step);
        work
    } else {
        let mut steps = vec![Arc::new(step)];
        steps.extend(mesh.recipe[index + 1..].iter().cloned());
        source.parts.get_mut(&key).expect("revised part").recipe =
            mesh.recipe[..index].iter().chain(&steps).cloned().collect();
        let end = supports::segment_end(&source, &key, index);
        ran.insert(key.clone(), end);
        rebuild(tree, &key, index, &steps[..end - index], &mut report)?
    };
    if let Some(update) = available(prior).and_then(|op| op.after_revision)
        && !passes(&work.parts[&key].recipe[index])
    {
        update(&mut work, &key, prior, changes, &mut report);
    }
    if let Some(group) = &group
        && work.skeleton.is_some()
    {
        let from = articulation::layout::settings(prior)?.solve()?.joints;
        let to = crate::typed("layout positions", &group.notes["joints_m"])?;
        articulation::layout::carry(&mut work, &from, &to, prior);
    }
    let value = propagate_after(
        work,
        &source,
        Changed::from([(key, index)]),
        &ran,
        &mut report,
        group.as_ref(),
    )?;
    Ok((value, report, prior.params.clone()))
}

/// Refuses a change to a parameter the step neither takes nor holds. Nested objects are typed by each op.
fn check_names(step: &Step, changes: &Value) -> Result<(), Error> {
    let (Some(replay), Value::Object(changes), Value::Object(held)) = (available(step), changes, &step.params) else {
        return Ok(());
    };
    let takes: Vec<&str> = if let Some(takes) = replay.takes {
        takes.to_vec()
    } else {
        let params = crate::lookup(replay.op).map_or(&[][..], |op| op.spec.params);
        let recorded = params.iter().filter(|param| !matches!(param.ty, Ty::Value(_)));
        let names: Vec<_> = recorded
            .map(|param| param.name)
            .filter(|name| *name != "path")
            .collect();
        // Only the op can check a step that records more than its contract.
        if held
            .keys()
            .any(|name| name != "path" && !names.contains(&name.as_str()))
        {
            return Ok(());
        }
        names
    };
    let unknown = |name: &&String| !takes.contains(&name.as_str()) && !held.contains_key(*name);
    changes.keys().find(unknown).map_or(Ok(()), |name| {
        Err(input(format!(
            "unknown {} parameter {name}; give changes under {}",
            step.op,
            takes.join(", ")
        )))
    })
}

pub(crate) fn prepare(prior: &Step, changes: &Value, freeze: Option<Freeze>) -> Result<Step, Error> {
    if let Some(validate) = available(prior).and_then(|op| op.validate_patch) {
        validate(changes)?;
    }
    let mut step = prior.clone();
    merge(&mut step.params, changes);
    if let Some(revised) = of(&prior.op).and_then(|replay| replay.revised) {
        revised(prior, &mut step, freeze.as_ref())?;
    }
    check_names(prior, changes)?;
    if let Some(freeze) = freeze {
        if freeze.is_off()
            && available(&step).is_some()
            && !matches!(step.op.as_str(), super::FREEFORM | super::JOINT_POSE)
        {
            step.output = None;
        }
        step.freeze = freeze;
    }
    check_freeze(&step)?;
    Ok(step)
}

/// RFC 7386 merge patch: objects merge by key, null removes, anything else replaces.
pub fn merge(target: &mut Value, patch: &Value) {
    let Value::Object(changes) = patch else {
        target.clone_from(patch);
        return;
    };
    if !target.is_object() {
        *target = json!({});
    }
    let map = target.as_object_mut().expect("an object");
    for (key, value) in changes {
        if value.is_null() {
            map.remove(key);
        } else {
            merge(map.entry(key.clone()).or_insert(Value::Null), value);
        }
    }
}
