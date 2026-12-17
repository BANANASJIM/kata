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
mod placement;
pub use placement::run_link;
pub mod follow;
mod query;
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
             {id, restore: true} to restore the original binding. For a cover, {cover: support path, paused: bool} holds or resumes its sites, or {cover: old path, support: new path} reuses the captured triangles on a verified replacement.",
        ).of(Ty::Object("ConnectionEdit")),
        PREVIEW,
    ],
    &["{path}/positions", "{path}/normals", "{path}/recipe", "<dependent layers>/*"],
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
            saved
                .pause_support(removed.as_str(), &view.parts[removed])
                .map_err(input)?;
            let steps = &mut result.parts.get_mut(path).expect("existing reader").recipe;
            store(Arc::make_mut(&mut steps[index]), &saved);
        }
    }
    Ok(())
}

/// A held intermediate support keeps its whole motion. A descendant
/// sharing a group with the deleted part may already own some of that
/// motion. Keep only the difference as a local edit at the cut.
pub fn after_removal(old: &PartTree, removed: &SemanticPath, result: &mut PartTree) -> Result<(), Error> {
    let groups: std::collections::BTreeSet<_> = old.parts[removed]
        .recipe
        .iter()
        .filter_map(|s| s.stash["transform"].as_u64())
        .collect();
    if groups.is_empty() {
        return Ok(());
    }
    for (path, _) in replay::schedule(old, std::collections::BTreeSet::from([removed.clone()]), None)? {
        let mesh = &result.parts[&path];
        let Some(index) = mesh.recipe.iter().position(|s| is_link(s)) else {
            continue;
        };
        if !mesh
            .recipe
            .iter()
            .any(|s| s.stash["transform"].as_u64().is_some_and(|i| groups.contains(&i)))
        {
            continue;
        }
        let replayed = replay::rebuild(result, &path, index, &mesh.recipe[index..], &mut Replayed::default())?;
        let rest = &replayed.parts[&path];
        if rest.positions != mesh.positions && rest.positions.len() == mesh.positions.len() {
            crate::recipe::edit::record(rest, result.parts.get_mut(&path).expect("member"), &["positions"]);
        }
    }
    Ok(())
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
    if step.params.as_object().is_none_or(|p| p.len() != 1) {
        return Err(input("Use kata.edit_connection to change the saved connections"));
    }
    let saved = resolved(step)?.ok_or_else(|| input("missing connection captures"))?;
    let source = &tree.parts[path];
    let (mesh, notes) = saved
        .follow(source, &rows_by_id(source), |s| support(tree, path, s))
        .map_err(input)?;
    Ok(Ran {
        mesh,
        notes,
        params: None,
    })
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
    let rest = replay::rewind(tree, path, index, &mut seen)?;
    let current = replay::rewind(tree, path, index + 1, &mut seen)?;
    let rows = rows_by_id(&rest);
    let target = change["support"].as_str().map(parse).transpose()?;
    let supports = replay::reads(&step).into_iter().chain(target.iter().cloned());
    let view = shared::inputs(tree, path, &mesh.recipe, index, supports, &mut seen)?;
    let visible = target
        .as_ref()
        .filter(|_| shared::group(&mesh.recipe[..index]).is_some())
        .and_then(|name| tree.parts.get(name));
    let resolve = |s: &str| support(&view, path, s);
    let release = |saved: &mut Connections| {
        (adapter.release)(saved, &step.params, &rest, &current, &rows, &resolve).map_err(input)
    };
    if saved.prepare_rebind(change, &rest, &rows).map_err(input)? {
        release(&mut saved)?;
    }
    if saved
        .change(change, &rest, &current, &rows, visible, resolve)
        .map_err(input)?
    {
        release(&mut saved)?;
    }
    store(&mut step, &saved);
    if existing.is_none() && step.params["connections"] == json!([]) {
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
    let step = &value.parts[path].recipe[index];
    let mut receipt = Receipt::new(EDIT.name, tree, &value)
        .with("step", step.name(index))
        .with("was", was)
        .with("now", &step.params["connections"])
        .with("detached", saved.detached());
    report.annotate(&mut receipt);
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
    let (value, mut receipt) = if change.get("cover").is_some() {
        cover::update(tree, &key, &change)?
    } else {
        update(tree, &key, &change)?
    };
    receipt.repeat_with(json!({"path":path,"change":change,"dry_run":dry_run}));
    if preview {
        receipt.mode = Mode::Exact;
        receipt.preview = Value::Null;
        receipt.next = receipt.repeat.clone();
        receipt.next["args"]["dry_run"] = json!(false);
    }
    Ok(Out::edit(receipt.into_edit(if preview { tree.clone() } else { value })))
}
