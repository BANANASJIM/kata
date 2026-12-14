//! Reading a part's recipe, and revising, freezing and replaying its steps.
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
     name, op@version, its full parameters, the other parts it reads, freeze, whether it keeps its output and a \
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
     is reported. A frozen step passes its kept output on unchanged, and the earlier steps it hides are reported \
     under masked. Returns the replayed character, or with dry_run the character unchanged and the receipt of what \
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
            "True keeps the step's current output whatever comes before it, False runs it again from its inputs, \
             {ids: [point IDs]} or {region: NAME} keeps only those points; None leaves freeze as it is",
        )
        .of(Ty::Union(&[Ty::Bool, Ty::Object("Freeze")]))
        .keyword()
        .optional(),
        param("dry_run", "report what the replay would do and return the character unchanged")
            .of(Ty::Bool)
            .keyword()
            .or("False"),
    ],
    &["<path>/*", "<parts reading path>/*"],
)
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part", "unknown_name"])
.examples(&[
    "preview = kata.revise(character, 'head.face', 'sculpt#1', {'layers': layers}, dry_run=True)\nprint(preview.receipt['replay']['rebuilt'], preview.receipt['orphans'])",
]);

fn summary(step: &Step) -> Value {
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
            let mut row = replay::lineage(index, step);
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

pub fn revise_edit(
    tree: &PartTree,
    path: &str,
    step: &str,
    changes: &Value,
    freeze: Option<Freeze>,
    dry_run: bool,
) -> Result<Edit, Error> {
    let (value, report, was) = revise(tree, path, step, changes, freeze)?;
    let index = replay::find(&value.parts[&parse(path)?], path, step)?;
    let now = value.parts[&parse(path)?].recipe[index].params.clone();
    let mut receipt = Receipt::new(REVISE.name, tree, &value);
    let orphans = report.orphans();
    if orphans > 0 {
        receipt.warnings.push(format!(
            "{orphans} edited points are orphans, their point and polygon gone; their layers keep them (see \
             replay.notes)"
        ));
    }
    for (frozen, hidden) in &report.masked {
        receipt
            .warnings
            .push(format!("{frozen} is frozen and hides {}", hidden.join(", ")));
    }
    if !report.upgraded.is_empty() {
        receipt
            .warnings
            .push(format!("ran on newer op versions: {}", report.upgraded.join(", ")));
    }
    for (label, check) in &report.constraints {
        if let Some(reason) = check["unknown"].as_str() {
            receipt.warnings.push(format!("{label}: {reason}"));
        }
        for (name, group) in check["groups"].as_object().expect("constraint groups") {
            if let Some(reason) = group["unknown"].as_str() {
                receipt.warnings.push(format!("{label} {name}: {reason}"));
            } else if group["violated"] != 0 || group["missing_ids"] != json!([]) {
                receipt.warnings.push(format!(
                    "{label} {name}: {} violated, {} missing, max {} mm",
                    group["violated"],
                    group["missing_ids"].as_array().expect("IDs").len(),
                    group["max_mm"]
                ));
            }
        }
    }
    let receipt = receipt
        .with("constraints", &report.constraints)
        .with("step", step)
        .with("was", was)
        .with("now", now)
        .with("orphans", orphans)
        .with("dry_run", dry_run)
        .with("replay", &report);
    Ok(receipt.into_edit(if dry_run { tree.clone() } else { value }))
}

fn run_recipe(args: &Args<'_>) -> Result<Out, Error> {
    recipe(args.character("character")?, args.str_opt("path")?).map(|value| Out::json(&value))
}

fn run_revise(args: &Args<'_>) -> Result<Out, Error> {
    revise_edit(
        args.character("character")?,
        args.str("path")?,
        args.str("step")?,
        &args.json_opt("params")?.unwrap_or_else(|| json!({})),
        args.json_opt("freeze")?,
        args.json("dry_run")?,
    )
    .map(Out::edit)
}

pub const DOMAIN: crate::Domain = crate::Domain {
    name: "history",
    summary: "the recorded steps of each part: inspect, revise, freeze and replay",
    replays: &[],
    ops: &[crate::Op::new(RECIPE, run_recipe), crate::Op::new(REVISE, run_revise)],
};
