use std::sync::Arc;

use crate::recipe::{
    edit::rows_by_id,
    replay::{self, Replayed},
};
use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Args, Error, Mode, Out, Receipt, input, parse, part};
use kata_anatomy::muscle::connections::Connections;
use kata_model::{EDIT_TY, Mesh, OpSpec, PartTree, SemanticPath, Step, Ty};
use serde_json::{Value, json};

mod query;
pub use query::{QUERY, run_query};

pub const EDIT: OpSpec = op(
    "muscle_connection",
    "Edit one connection on an existing muscle_shape or muscle_attach step. Find ids with muscle_connections. \
     The original ends still define the belly controls. Active connections drive motion. Later edits and \
     dependent parts replay. Check receipt['was'], receipt['now'] and receipt['replay']. Keep the input to undo.",
    &[
        CHARACTER,
        PATH,
        param(
            "change",
            "Use the driven part's path and a connection id. {id, split: new_id, point_ids} moves a subset \
             into its own connection without changing the shape. {id, detach: true} releases one connection, \
             {detach: true} releases all. {id, paused: true} keeps the connection but stops following. \
             Use paused: false to resume. {id, restore: true} restores the original binding for that subset. \
             {id, support: path} changes its support. Supply point_ids to add a new id or replace the selection. \
             IDs are stable point IDs on the muscle. By default the nearest triangle follows with the current \
             offset. To place points on specific triangles supply support_ids (one oriented triple of stable \
             support point IDs per muscle point) and bary (matching weights, sum one). With explicit triangles, \
             keep_offset: true leaves the points in place. Alternatively supply positions_m (one model-space XYZ \
             in metres per point, before later edits) to leave a gap. The offset rotates with the support.",
        ).of(Ty::Object("MuscleConnection")),
        param("dry_run", "Use 'exact' or True to return the input with the full replay receipt.")
            .of(Ty::Union(&[Ty::Bool, Ty::Choice(&["exact"])]))
            .keyword()
            .or("False"),
    ],
    &["{path}/positions", "{path}/normals", "{path}/recipe", "<dependent layers>/*"],
)
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part"])
.examples(&[
    "split = kata.muscle_connection(ch, path, {'id': 'origin', 'split': 'lower', 'point_ids': ids})\nfree = kata.muscle_connection(split, path, {'id': 'lower', 'detach': True})",
    "moved = kata.muscle_connection(free, path, {'id': 'lower', 'support': bone, 'support_ids': triangles, 'bary': weights, 'positions_m': xyz})",
]);

fn binding(mesh: &Mesh) -> Option<(usize, &Step)> {
    mesh.recipe
        .iter()
        .enumerate()
        .find(|(_, step)| step.op == super::SPEC.name || step.op == super::ATTACH.name)
        .map(|(index, step)| (index, step.as_ref()))
}

pub(super) fn reads(step: &Step) -> Vec<SemanticPath> {
    supports(step, false)
}

fn supports(step: &Step, include_paused: bool) -> Vec<SemanticPath> {
    let patches = if step.stash.is_object() {
        &step.params["connections"]
    } else if step.op == super::SPEC.name {
        let mut paths = replay::named(step, "/shape/origin/bone");
        paths.extend(replay::named(step, "/shape/insertion/bone"));
        return paths;
    } else {
        &step.params["settings"]["patches"]
    };
    patches
        .as_array()
        .into_iter()
        .flatten()
        .filter(|p| include_paused || p["paused"] != true)
        .filter_map(|p| parse(p["support"].as_str()?).ok())
        .collect()
}

pub(super) fn support<'a>(tree: &'a PartTree, path: &SemanticPath, name: &str) -> Result<&'a Mesh, String> {
    if name == path.as_str() {
        return Err("a muscle cannot attach to itself".into());
    }
    part(tree, name).map_err(|e| e.to_string())
}

pub(super) fn resolved(step: &Step) -> Result<Option<Connections>, Error> {
    let saved = step
        .stash
        .is_object()
        .then(|| Connections::load(&step.stash))
        .transpose()
        .map_err(input)?;
    if step.params.get("connections") != saved.as_ref().map(|c| json!(c.list(false))).as_ref() {
        return Err(input(
            "Use kata.muscle_connection to change connections and their captures together",
        ));
    }
    Ok(saved)
}

pub fn run_edit(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let path = args.str("path")?;
    let key = parse(path)?;
    let change: Value = args.json("change")?;
    let dry_run: Value = args.json("dry_run")?;
    let preview = match &dry_run {
        Value::Bool(value) => *value,
        Value::String(s) if s == "exact" => true,
        _ => return Err(input("dry_run expects a bool or 'exact'")),
    };
    let mesh = part(tree, path)?;
    let (index, prior) = binding(mesh).ok_or_else(|| {
        input(format!(
            "{path} has no binding. Use kata.muscle_attach or kata.muscle_shape first."
        ))
    })?;
    let name = prior.name(index);
    if replay::passes(prior) {
        return Err(input(format!(
            "{path}:{name} is frozen. Use kata.revise with freeze=False first."
        )));
    }
    if let Some(target) = change["support"].as_str() {
        part(tree, target)?;
    }
    let rest = replay::rewind(tree, &key, index)?;
    let current = replay::rewind(tree, &key, index + 1)?;
    let mut connections = Connections::load(&prior.stash).map_err(input)?;
    let was = connections.list(false);
    connections
        .change(
            &change,
            &rest,
            &current,
            &rows_by_id(&rest),
            &prior.params["shape"],
            |s| support(tree, &key, s),
        )
        .map_err(input)?;
    let now = connections.list(false);
    let mut steps = mesh.recipe[index..].to_vec();
    let step = Arc::make_mut(&mut steps[0]);
    step.params["connections"] = json!(now);
    step.stash = json!(connections);
    let mut report = Replayed::default();
    let value = replay::replay(tree, &key, index, &steps, &mut report)?;
    let mut receipt = Receipt::new(EDIT.name, tree, &value)
        .with("step", name)
        .with("was", was)
        .with("now", now)
        .with("detached", connections.detached());
    report.annotate(&mut receipt);
    receipt.repeat_with(json!({"path":path,"change":change,"dry_run":dry_run}));
    if preview {
        receipt.mode = Mode::Exact;
        receipt.preview = Value::Null;
        receipt.next = receipt.repeat.clone();
        receipt.next["args"]["dry_run"] = json!(false);
    }
    Ok(Out::edit(receipt.into_edit(if preview { tree.clone() } else { value })))
}
