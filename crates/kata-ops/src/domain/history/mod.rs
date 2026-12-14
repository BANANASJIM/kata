//! Reading a part's recipe, and revising, freezing and replaying its steps.
mod impact;

use kata_model::{EDIT_TY, Freeze, JSON_TY, Mesh, OpSpec, PartTree, Step, Ty};
use serde_json::{Map, Value, json};

use crate::recipe::replay::{self, revise};
use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Args, Edit, Error, Out, Receipt, parse, part};

const STEP: kata_model::Param =
    param("step", "the step's name, as recipe lists it, like sculpt#2 or edit#4").of(Ty::Str);

pub const RECIPE: OpSpec = op(
    "recipe",
    "The steps that made the character's parts. With path, {steps, read_by}: one row per step of that part (step \
     name, op@version, its full parameters, the other parts it reads, freeze, kept, replayable, blocked with recovery instructions when unavailable and a \
     summary of the arrays it keeps, like an edit layer's points) and the parts whose steps read it. Without path, \
     {parts: each part's steps in brief, reads: [reader, read] pairs}. revise changes a step and replays what follows",
    &[CHARACTER, PATH.optional()],
    &[],
)
.returns(JSON_TY)
.errors(&["invalid_input", "unknown_part"])
.examples(&[
    "for row in kata.recipe(character, 'head.face')['steps']:\n    print(row['step'], row['op'], row['reads'])",
]);

pub const REVISE: OpSpec = op(
    "revise",
    "Change one step of a part's recipe and replay from it: the part's later steps run again in order, then every \
     part that reads it. A step that cannot run again passes its kept output on. Edit layers find their points by stable ID and move them in each point's local frame; a \
     point that is gone moves with its polygon when that remains, otherwise it stays in the layer as an orphan and \
     is reported. For garments and hair, impact.transfers and replay.notes[step].transfer identify the panel or lock, \
     wall, rail segment and normalized stations. On refined panels, new samples inside fully edited edges or quads \
     inherit bilinear displacements on that wall. Isolated edits stay on their exact points. Check impact.invalidated for predicted orphans. Local fields \
     replay on matching topology. replay.notes[step].blocked gives recovery instructions for skipped fields, \
     paint or kept outputs without replay. A frozen step passes its kept output on unchanged, and earlier steps it hides are reported \
     under masked. Dry runs return the original character. Follow receipt.next with the same character to preview, apply or inspect a blocked step. Only exact dry runs measure what \
     the replay would do. constraints rechecks saved pins, slides and clearance on final bind points, in mm.",
    &[
        CHARACTER,
        PATH,
        STEP,
        param(
            "params",
            "a JSON merge patch on the step's parameters: objects merge by key, null removes a key, anything else \
             replaces; None keeps them",
        )
        .of(Ty::Object("JSON"))
        .optional(),
        param(
            "freeze",
            "True keeps the step's current output whatever comes before it, False reruns replayable steps from their inputs, \
             {ids: [point IDs]} or {region: NAME} keeps only those points; None leaves freeze as it is",
        )
        .of(Ty::Union(&[Ty::Bool, Ty::Object("Freeze")]))
        .keyword()
        .optional(),
        param("dry_run", "True plans affected steps, conflicts and invalidated edits without replay. {stride: n} also evaluates isolated curve patches at reduced density. Use 'exact' for the full replay receipt without applying it.")
            .of(Ty::Union(&[Ty::Bool,Ty::Choice(&["exact"]),Ty::Object("CoarsePreview")]))
            .keyword()
            .or("False"),
    ],
    &["<path>/*", "<parts reading path>/*"],
)
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part", "unknown_name"])
.examples(&[
    "preview = kata.revise(character, 'head.face', 'sculpt#1', {'layers': layers}, dry_run=True)\nprint(preview.receipt['impact'])",
]);

fn summary(step: &Step) -> Value {
    if step.op == crate::core::structure::BIND {
        return step.stash.clone();
    }
    match &step.stash {
        Value::Object(map) if map.contains_key("ids") => json!({"points": map["ids"].as_array().map_or(0, Vec::len)}),
        Value::Object(map) => map.keys().cloned().collect(),
        _ => Value::Null,
    }
}

fn rows(mesh: &Mesh) -> Vec<Value> {
    mesh.recipe
        .iter()
        .enumerate()
        .map(|(index, step)| {
            let mut row = replay::lineage(mesh, index);
            row["params"] = step.params.clone();
            row["stash"] = summary(step);
            row
        })
        .collect()
}

pub fn recipe(tree: &PartTree, path: Option<&str>) -> Result<Value, Error> {
    if let Some(path) = path {
        let key = parse(path)?;
        let readers: Vec<_> = tree
            .parts
            .iter()
            .filter(|(_, mesh)| mesh.recipe.iter().any(|step| replay::reads(step).contains(&key)))
            .map(|(reader, _)| reader)
            .collect();
        return Ok(json!({"steps": rows(part(tree, path)?), "read_by": readers}));
    }
    let mut parts = Map::new();
    let mut reads = Vec::new();
    for (path, mesh) in &tree.parts {
        let steps: Vec<Value> = mesh
            .recipe
            .iter()
            .enumerate()
            .map(|(index, step)| {
                let frozen = if step.freeze.is_off() { "" } else { " frozen" };
                json!(format!("{} {}@{}{frozen}", step.name(index), step.op, step.version))
            })
            .collect();
        for read in mesh.recipe.iter().flat_map(|step| replay::reads(step)) {
            let edge = json!([path, read]);
            if !reads.contains(&edge) {
                reads.push(edge);
            }
        }
        parts.insert(path.to_string(), json!(steps));
    }
    Ok(json!({"parts": parts, "reads": reads}))
}

fn revision(path: &str, step: &str, changes: &Value, freeze: Option<&Freeze>, dry_run: impl serde::Serialize) -> Value {
    json!({"op": REVISE.name, "args": {
        "path":path, "step":step, "params":changes, "freeze":freeze, "dry_run":dry_run
    }})
}

pub fn revise_edit(
    tree: &PartTree,
    path: &str,
    step: &str,
    changes: &Value,
    freeze: Option<Freeze>,
    exact_preview: bool,
) -> Result<Edit, Error> {
    let apply = exact_preview.then(|| revision(path, step, changes, freeze.as_ref(), false));
    let (value, report, was) = revise(tree, path, step, changes, freeze)?;
    let index = replay::find(&value.parts[&parse(path)?], path, step)?;
    let now = value.parts[&parse(path)?].recipe[index].params.clone();
    let mut receipt = Receipt::new(REVISE.name, tree, &value);
    report.annotate(&mut receipt);
    receipt = receipt
        .with("step", step)
        .with("was", was)
        .with("now", now)
        .with("dry_run", exact_preview);
    if !receipt.warnings.is_empty() {
        receipt = receipt.with("next", json!({"op": RECIPE.name, "args": {"path":path}}));
    } else if let Some(next) = apply {
        receipt = receipt.with("next", next);
    }
    Ok(receipt.into_edit(if exact_preview { tree.clone() } else { value }))
}

fn run_recipe(args: &Args<'_>) -> Result<Out, Error> {
    recipe(args.character("character")?, args.str_opt("path")?).map(|value| Out::json(&value))
}

fn run_revise(args: &Args<'_>) -> Result<Out, Error> {
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Coarse {
        stride: usize,
    }

    let tree = args.character("character")?;
    let path = args.str("path")?;
    let step = args.str("step")?;
    let changes = args.json_opt("params")?.unwrap_or_else(|| json!({}));
    let freeze = args.json_opt("freeze")?;
    match args.json::<Value>("dry_run")? {
        Value::Bool(false) => revise_edit(tree, path, step, &changes, freeze, false),
        Value::Bool(true) => impact::preview(tree, path, step, &changes, freeze, None),
        Value::String(s) if s == "exact" => revise_edit(tree, path, step, &changes, freeze, true),
        raw @ Value::Object(_) => {
            let coarse: Coarse = crate::typed("coarse preview", &raw)?;
            impact::preview(tree, path, step, &changes, freeze, Some(coarse.stride))
        }
        _ => Err(crate::input("dry_run expects a bool, 'exact', or {stride: n}")),
    }
    .map(Out::edit)
}

pub const DOMAIN: crate::Domain = crate::Domain {
    name: "history",
    summary: "the recorded steps of each part: inspect, revise, freeze and replay",
    replays: &[],
    ops: &[crate::Op::new(RECIPE, run_recipe), crate::Op::new(REVISE, run_revise)],
};
