use std::sync::Arc;

use crate::recipe::{
    edit::rows_by_id,
    replay::{self, Ran, Replay, Replayed, shared},
};
use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Args, Error, Mode, Out, Receipt, input, parse, part};
use kata_connections::{Connections, Resolve, Rows};
use kata_model::{EDIT_TY, Mesh, OpSpec, PartTree, SemanticPath, Step, Ty};
use serde_json::{Value, json};

pub mod cover;
pub mod drivers;
pub mod expressions;
mod frozen;
mod placement;
pub use placement::{Measurements, measure, origin, run_link};
pub mod follow;
pub mod meet;
pub mod paused;
mod query;
mod trace;
pub use query::{QUERY, run_query};

pub const COVER: &str = "body_cover";
pub fn is_link(step: &Step) -> bool {
    step.op == COVER || replay::available(step).is_some_and(|r| r.connections.is_some())
}

pub const PREVIEW: crate::Param = param(
    "dry_run",
    "Use 'exact' or True to return the input with the full replay receipt.",
)
.of(Ty::Union(&[Ty::Bool, Ty::Choice(&["exact"])]))
.keyword()
.or("False");
pub fn preview(value: &Value) -> Result<bool, Error> {
    match value {
        Value::Bool(v) => Ok(*v),
        Value::String(s) if s == "exact" => Ok(true),
        _ => Err(input("dry_run expects a bool or 'exact'")),
    }
}

pub const EDIT: OpSpec = op(
    "edit_connection",
    "Connect points on a part to a support surface or edit an existing connection by id. \
     When replacing a mesh, preserve point identities and support triangles. Default point IDs assume matching rows. \
     A driven freeform part needs empty source.reads. To follow inputs in the generator, detach all its connections first. \
     Only the driven part and its dependents replay. Later hand edits stay in the recipe. \
     Inspect receipt['was'], receipt['now'] and receipt['replay']. Keep the input to undo.",
    &[
        CHARACTER,
        PATH,
        param(
            "change",
            "To add a connection give {id: unique name, support: part path, point_ids: stable IDs on the driven part}. \
             Use connections to find existing ids. Reuse an id to change the support or selection. \
             Omit point_ids to keep its selection. By default nearest triangles follow with the current offset. \
             To place points on triangles supply support_ids (one oriented triple of stable support point IDs per \
             driven point) and bary (matching weights, sum one). With explicit triangles, keep_offset: true leaves \
             the points in place. Alternatively supply positions_m (one model-space XYZ in metres per point, before \
             later edits) to leave a gap. The offset rotates with the support. {id, split: new_id, point_ids} splits \
             off a subset without moving it. {id, paused: true} stops following until paused: false. \
             {id, detach: true} releases one, {detach: true} releases all. For template selections use \
             {id, restore: true} to restore the original binding. For a cover, {cover: support path, paused: bool} holds or resumes its sites, or {cover: old path, support: new path} reuses the captured triangles on a verified replacement. \
             weight (0 to 1, one number or one per point) follows that share of the support's motion. \
             morphs: true, a list of support morph names, or names with weights rebuilds those support morphs on \
             the driven part and binds them to the support's expressions; false stops. {id, weight, morphs} changes \
             either on an existing connection. kind: stick (default) follows the support's triangles; pivot keeps \
             the points on their place on the support without its turning; slide keeps their distance from the \
             support surface and lets them move along it, walking across neighbouring triangles. {id, kind} \
             changes it. Each replay's notes list in slide_cancelled, per sliding connection, how far it now \
             holds its points along the support normal from where the part's other connections and earlier \
             steps alone would put them under the current follow (max_m, with point_ids and normals); it is \
             measured afresh each time, not motion since some earlier state. {id, meet: {a, b, at, gap_m, fade_m, morph}} makes two lines of \
             stable IDs on this part meet at fraction at (default 0.5) between a and b, pairing points by arc-length \
             fraction, leaving gap_m along a to b and fading over fade_m of surface. It recomputes on every replay \
             from the part as its connections leave it, in the rest shape or in the named morph. \
             {id, detach: true} removes a meet.",
        ).of(Ty::Object("ConnectionEdit")),
        PREVIEW,
    ],
    &["{path}/positions", "{path}/normals", "{path}/morphs/*", "{path}/recipe", "mapping/expressions", "<dependent layers>/*"],
)
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part"])
.examples(&[
    "ids = ch.part(path).point_ids[rows].tolist()\nlinked = kata.edit_connection(ch, path, {'id': 'rim', 'support': support, 'point_ids': ids})",
    "moved = kata.edit_connection(linked, path, {'id': 'rim', 'support': other, 'support_ids': triangles, 'bary': weights, 'positions_m': xyz})",
]);

type Release = fn(&mut Connections, &Value, &Mesh, &Mesh, &Rows, &Resolve<'_>) -> Result<(), String>;

/// An existing recipe can retain its own deformation rule and expose its captures for editing.
#[derive(Clone, Copy)]
pub struct Adapter {
    pub load: fn(&Value) -> Result<Connections, String>,
    pub release: Release,
}

const PLAIN: Adapter = Adapter {
    load: Connections::load,
    release: |saved, _, input, output, rows, resolve| saved.release(input, output, rows, resolve),
};

pub const REPLAY: Replay = Replay {
    connections: Some(PLAIN),
    ..Replay::new(EDIT.name, rebuild).reads(reads).geometry_reads()
};

pub fn binding(mesh: &Mesh) -> Option<(usize, &Step, Adapter)> {
    mesh.recipe
        .iter()
        .enumerate()
        .rev()
        .find_map(|(index, step)| Some((index, step.as_ref(), replay::available(step)?.connections?)))
}

fn store(step: &mut Step, saved: &Connections) {
    step.params["connections"] = Value::Array(saved.list(false));
    if let Some(params) = step.params.as_object_mut() {
        if saved.meets().is_empty() {
            params.remove("meets");
        } else {
            params.insert("meets".into(), json!(saved.meets()));
        }
    }
    step.stash = json!(saved);
}

// Record the last pose before removing a support. Each paused group remains editable,
// even after reopening a part with later hand edits and several missing supports.
pub fn before_removal(tree: &PartTree, removed: &SemanticPath, result: &mut PartTree) -> Result<(), Error> {
    for (path, mesh) in &tree.parts {
        for (i, _) in mesh
            .recipe
            .iter()
            .enumerate()
            .filter(|(_, s)| s.op == COVER && replay::reads(s).contains(removed))
        {
            let steps = &mut result.parts.get_mut(path).expect("reader").recipe;
            let step = Arc::make_mut(&mut steps[i]);
            if step.before.is_none()
                && mesh.recipe[..i]
                    .iter()
                    .any(|s| replay::available(s).is_none() && !replay::passes(s))
            {
                // An obsolete generator can leave only its final mesh. Keep it
                // intact and break the stale read even without a rest surface.
                step.stash["held"][removed.as_str()] = json!({});
            } else {
                cover::hold(tree, path, i, step, removed)?;
            }
        }
        if let Some((index, step, adapter)) = binding(mesh)
            && replay::reads(step).contains(removed)
        {
            let mut saved = (adapter.load)(&step.stash).map_err(input)?;
            let view = shared::inputs(
                tree,
                path,
                &mesh.recipe,
                index,
                [removed.clone()],
                &mut Replayed::default(),
            )?;
            let current = &tree.parts[path];
            saved
                .pause_support(
                    removed.as_str(),
                    &view.parts[removed],
                    Some((current, &rows_by_id(current))),
                )
                .map_err(input)?;
            let steps = &mut result.parts.get_mut(path).expect("existing reader").recipe;
            store(Arc::make_mut(&mut steps[index]), &saved);
        }
    }
    Ok(())
}

pub fn after_removal(old: &PartTree, removed: &SemanticPath, result: &mut PartTree) -> Result<(), Error> {
    let affected = old
        .parts
        .iter()
        .filter(|(_, mesh)| {
            mesh.recipe
                .iter()
                .any(|s| is_link(s) && replay::reads(s).contains(removed))
        })
        .map(|(p, _)| p.clone())
        .collect();
    replay::timeline::release(result, &affected, Some(removed))
}

/// Check the proposed recipe in either construction order. Pausing or
/// freezing a connection retains its attachment. Detaching removes it.
pub fn freeform_conflict<'a>(mut steps: impl Iterator<Item = &'a Arc<Step>>) -> Option<&'static str> {
    let source = steps.next()?;
    (source.op == crate::recipe::FREEFORM
        && source.params["reads"].as_array().is_some_and(|reads| !reads.is_empty())
        && steps.any(|s| s.op == EDIT.name && s.params["connections"].as_array().is_some_and(|rows| !rows.is_empty())))
        .then_some("freeform source.reads and edit_connection would both drive this part. Use reads=[] with a sample independent of its support, or detach all connections and read the support in the generator.")
}

pub fn clear_detached_placement(steps: &mut [Arc<Step>]) -> Result<bool, Error> {
    if let Some(link) = steps.iter_mut().find(|s| s.op == EDIT.name)
        && let Some(mut saved) = resolved(link)?
        && saved.clear_detached_placement()
    {
        store(Arc::make_mut(link), &saved);
        return Ok(true);
    }
    Ok(false)
}

pub fn reads(step: &Step) -> Vec<SemanticPath> {
    step.params["connections"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|row| row["paused"] != true)
        .filter_map(|row| parse(row["support"].as_str()?).ok())
        .collect()
}

pub fn support<'a>(tree: &'a PartTree, path: &SemanticPath, name: &str) -> Result<&'a Mesh, String> {
    if name == path.as_str() {
        return Err("a part cannot attach to itself".into());
    }
    part(tree, name).map_err(|e| e.to_string())
}

pub fn resolved(step: &Step) -> Result<Option<Connections>, Error> {
    let saved = step
        .stash
        .is_object()
        .then(|| Connections::load(&step.stash))
        .transpose()
        .map_err(input)?;
    if step.params.get("connections") != saved.as_ref().map(|c| json!(c.list(false))).as_ref() {
        return Err(input(
            "Use kata.edit_connection to change connections and their captures together",
        ));
    }
    Ok(saved)
}

fn rebuild(tree: &PartTree, path: &SemanticPath, step: &Step) -> Result<Ran, Error> {
    let saved = resolved(step)?.ok_or_else(|| input("missing connection captures"))?;
    let expected = if saved.meets().is_empty() { 1 } else { 2 };
    if step.params.as_object().is_none_or(|p| p.len() != expected)
        || (expected == 2 && step.params["meets"] != json!(saved.meets()))
    {
        return Err(input("Use kata.edit_connection to change the saved connections"));
    }
    let source = &tree.parts[path];
    let rows = rows_by_id(source);
    let resolve = |s: &str| support(tree, path, s);
    let (mut mesh, mut notes) = saved.follow(source, &rows, resolve).map_err(input)?;
    let morphs = saved.inherit_morphs(source, &rows, resolve, &mut mesh).map_err(input)?;
    if !morphs.is_empty() {
        notes["morphs"] = json!(morphs);
    }
    Ok(Ran {
        mesh,
        notes,
        params: None,
    })
}

/// Closes the meets of an `edit_connection` step on the part as its supports, covers and
/// placement have left it, so nothing later in the same placement undoes them.
pub fn relate(link: &Step, ran: &mut Ran) -> Result<(), Error> {
    if link.op != EDIT.name {
        return Ok(());
    }
    let Some(saved) = resolved(link)? else {
        return Ok(());
    };
    if saved.meets().is_empty() {
        return Ok(());
    }
    let mut warnings = Vec::new();
    let (met, report) = meet::apply(&saved, std::mem::take(&mut ran.mesh), &mut warnings)?;
    ran.mesh = met;
    if !ran.notes.is_object() {
        ran.notes = json!({});
    }
    ran.notes["meets"] = report;
    if !warnings.is_empty() {
        let list = ran
            .notes
            .as_object_mut()
            .expect("notes")
            .entry("warnings")
            .or_insert_with(|| json!([]));
        list.as_array_mut().expect("warnings").extend(warnings);
    }
    Ok(())
}

fn update(tree: &PartTree, path: &SemanticPath, change: &Value) -> Result<(PartTree, Receipt), Error> {
    let mesh = &tree.parts[path];
    let existing = binding(mesh);
    let (index, mut step, mut saved, adapter) = if let Some((index, step, adapter)) = existing {
        if replay::passes(step) {
            return Err(input(format!(
                "{path}:{} is frozen. Use kata.revise with freeze=False first.",
                step.name(index)
            )));
        }
        (
            index,
            step.clone(),
            (adapter.load)(&step.stash).map_err(input)?,
            adapter,
        )
    } else {
        (
            mesh.recipe.len(),
            Step::new(EDIT.name, json!({})),
            Connections::default(),
            PLAIN,
        )
    };
    let was = saved.list(false);
    let mut seen = Replayed::default();
    let start = origin(&mesh.recipe, index);
    let rest = replay::rewind(tree, path, start, &mut seen)?;
    let current = replay::rewind(tree, path, start + 1, &mut seen)?;
    let rows = rows_by_id(&rest);
    let target = change["support"].as_str().map(parse).transpose()?;
    let supports = replay::reads(&step).into_iter().chain(target.iter().cloned());
    let view = shared::inputs(tree, path, &mesh.recipe, start, supports, &mut seen)?;
    let visible = target
        .as_ref()
        .filter(|_| shared::group(&mesh.recipe[..index]).is_some())
        .and_then(|name| tree.parts.get(name));
    let resolve = |s: &str| support(&view, path, s);
    let release = |saved: &mut Connections| {
        (adapter.release)(saved, &step.params, &rest, &current, &rows, &resolve).map_err(input)
    };
    let own = ["meet", "weight", "morphs", "kind"];
    if step.op != EDIT.name && own.iter().any(|key| change.get(key).is_some()) {
        return Err(input(format!(
            "{path}:{} keeps its own binding, which does not take {}. Use them on an edit_connection step",
            step.name(index),
            own.join(", ")
        )));
    }
    let meeting = meet::change(&mut saved, change)?;
    let retain = !meeting && {
        if saved.prepare_rebind(change, &rest, &rows).map_err(input)? {
            release(&mut saved)?;
        }
        let retain = saved
            .change(change, &rest, &current, &rows, visible, resolve)
            .map_err(input)?;
        if retain {
            release(&mut saved)?;
        }
        retain
    };
    store(&mut step, &saved);
    // The part and its supports are connected from this edit on, also for the caller steps it replays.
    let mut linked: std::collections::BTreeSet<SemanticPath> = replay::reads(&step).into_iter().collect();
    linked.extend(step.reads.iter().cloned());
    linked.insert(path.clone());
    let _scope = crate::recipe::pending::Scope::of(linked);
    if existing.is_none() && step.params["connections"] == json!([]) && saved.meets().is_empty() {
        let mut receipt = Receipt::new(EDIT.name, tree, tree)
            .with("was", &was)
            .with("now", was)
            .with("detached", saved.detached());
        Replayed::default().annotate(&mut receipt);
        return Ok((tree.clone(), receipt));
    }
    let (value, report, index) = if existing.is_some() {
        let mut steps = mesh.recipe[index..].to_vec();
        steps[0] = Arc::new(step);
        let mut report = Replayed::default();
        let value = replay::replay(tree, path, index, &steps, &mut report)?;
        (value, report, index)
    } else {
        let (value, report) = replay::append_step(tree, path, step)?;
        let index = value.parts[path].recipe.len() - 1;
        (value, report, index)
    };
    // Binding with a kept gap changes the graph, preserving the shape at
    // this cut just as when a support goes away or a layout releases it.
    let mut value = value;
    if retain && replay::timeline::first(tree).is_some() {
        let updated = value.parts[path].recipe.clone();
        value = tree.clone();
        value.parts.get_mut(path).expect("part").recipe = updated;
        replay::timeline::release(&mut value, &std::collections::BTreeSet::from([path.clone()]), None)?;
    }
    let changed = change.get("meet").and_then(|_| change["id"].as_str());
    finish(tree, value, path, index, &report, (&saved, was, changed))
}

/// Refuses a meet that could not apply, binds inherited morphs and writes the receipt.
fn finish(
    tree: &PartTree,
    value: PartTree,
    path: &SemanticPath,
    index: usize,
    report: &Replayed,
    (saved, was, meeting): (&Connections, Vec<Value>, Option<&str>),
) -> Result<(PartTree, Receipt), Error> {
    let label = format!("{path}:{}", value.parts[path].recipe[index].name(index));
    if let Some(lost) = meeting.and_then(|id| meet::lost(report.notes.get(&label)?, id)) {
        return Err(input(lost));
    }
    let step = &value.parts[path].recipe[index];
    let meets = step.params.get("meets").cloned().unwrap_or_else(|| json!([]));
    let mut receipt = Receipt::new(EDIT.name, tree, &value)
        .with("meets", meets)
        .with("step", step.name(index))
        .with("was", was)
        .with("now", &step.params["connections"])
        .with("detached", saved.detached());
    report.annotate(&mut receipt);
    receipt.warnings.extend(drivers::stacked(&value, path, None));
    Ok((value, receipt))
}

pub fn run_edit(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let path = args.str("path")?;
    let key = parse(path)?;
    part(tree, path)?;
    let change: Value = args.json("change")?;
    let dry_run: Value = args.json("dry_run")?;
    let preview = preview(&dry_run)?;
    if let Some(target) = change["support"].as_str() {
        part(tree, target)?;
    }
    let (mut value, mut receipt) = if change.get("cover").is_some() {
        cover::update(tree, &key, &change)?
    } else {
        update(tree, &key, &change)?
    };
    let added = expressions::reconcile(&mut value);
    let before = expressions::conflicts(tree);
    let after = expressions::conflicts(&value);
    let new: Vec<String> = after.difference(&before).map(ToString::to_string).collect();
    if !new.is_empty() {
        return Err(input(new.join("; ")));
    }
    if preview {
        // The applied edit lists the clashes still present when it returns; a preview says the same.
        receipt.warnings.extend(after.iter().map(ToString::to_string));
    }
    if !added.is_empty() {
        receipt.extras.insert("expressions".into(), json!(added));
    }
    receipt.repeat_with(json!({"path":path,"change":change,"dry_run":dry_run}));
    if preview {
        receipt.mode = Mode::Exact;
        receipt.preview = Value::Null;
        receipt.next = receipt.repeat.clone();
        receipt.next["args"]["dry_run"] = json!(false);
    }
    let value = if preview {
        crate::recipe::pending::previewed(&value, tree)?
    } else {
        value
    };
    Ok(Out::edit(receipt.into_edit(value)))
}
