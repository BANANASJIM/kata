//! Reading a part's recipe, and revising, freezing and replaying its steps.
mod freeform;
mod impact;
mod stage;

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
     summary of the arrays it keeps, like an edit layer's points, and pending (with changed when true) for freeform samples) and the parts whose steps read it. Without path, \
     {parts: each part's steps in brief, reads: [reader, read] pairs, pending: paths awaiting samples, requests: all outstanding jobs in dependency order, each with changed: {algorithm: whether its name, params or reads changed, reads: the read parts or part:step whose data changed or still wait for a sample}}. revise changes a step and replays what follows. stale_samples lists frozen targets whose inputs changed.",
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
     is reported. Where the generator samples named grids (sheets among them), impact.transfers and replay.notes[step].transfer \
     identify the grid, wall, rail segment and normalized stations. On refined grids without rail segments, new samples inside fully edited edges or quads \
     inherit bilinear displacements on that wall. Isolated edits stay on their exact points. Check impact.invalidated for predicted orphans. Local fields \
     replay on matching topology. replay.notes[step].fixed_morph_offsets lists authored morphs whose offsets \
     were copied onto changed base positions when the original base fingerprint is known. \
     replay.notes[step].blocked gives recovery instructions for skipped fields, \
     paint or kept outputs without replay. A frozen step passes its kept output on unchanged, and earlier steps it hides are reported \
     under masked. For caller-built parts, the requests list gives required freeform samples in dependency order. Dry runs return the original character. receipt['next'] lists positional inputs (original or candidate) and keyword args to inspect, continue or review. Only exact dry runs measure what \
     the replay would do. constraints rechecks saved pins, slides and clearance on final bind points, in mm.",
    &[
        CHARACTER,
        PATH,
        STEP,
        param(
            "params",
            "a JSON merge patch on the step's parameters: objects merge by key, null removes a key, anything else \
             replaces; None keeps them. A name the step does not take is refused",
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
    &["<path>/*", "<parts reading path>/*", "skeleton/*"],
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
            if step.op == freeform::SPEC.name {
                row["pending"] = json!(crate::recipe::pending::waiting(step));
                if crate::recipe::pending::waiting(step) {
                    row["changed"] = step.stash["changed"].clone();
                }
                if step.stash["params_unverified"] == true {
                    row["params_unverified"] = json!(true);
                }
            }
            if let Some(turns) = step.stash["solution"].get("turns") {
                row["turns"] = turns.clone();
            }
            row["params"] = step.params.clone();
            row["stash"] = summary(step);
            row
        })
        .collect()
}

pub fn recipe(tree: &PartTree, path: Option<&str>) -> Result<Value, Error> {
    let stale = crate::recipe::samples::stale(tree);
    let annotate = |mut report: Value| {
        if !stale.is_empty() {
            report["stale_samples"] = Value::Object(stale);
        }
        report
    };
    if let Some(path) = path {
        let key = parse(path)?;
        let readers: Vec<_> = tree
            .parts
            .iter()
            .filter(|(_, mesh)| mesh.recipe.iter().any(|step| replay::reads(step).contains(&key)))
            .map(|(reader, _)| reader)
            .collect();
        return Ok(annotate(json!({"steps": rows(part(tree, path)?), "read_by": readers})));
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
                let status = if crate::recipe::pending::waiting(step) {
                    " pending"
                } else {
                    frozen
                };
                json!(format!("{} {}@{}{status}", step.name(index), step.op, step.version))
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
    let mut report = json!({"parts": parts, "reads": reads});
    let pending = crate::recipe::pending::paths(tree);
    report["pending"] = json!(pending);
    report["requests"] = json!(crate::recipe::pending::requests(tree, &pending));
    Ok(annotate(report))
}

fn revision(path: &str, step: &str, changes: &Value, freeze: Option<&Freeze>, dry_run: impl serde::Serialize) -> Value {
    json!({"op": REVISE.name, "inputs":["original"], "args": {
        "path":path, "step":step, "params":changes, "freeze":freeze, "dry_run":dry_run
    }})
}

// Return only the requested leaves of a resolved recipe, which may contain entire meshes.
fn selected(patch: &Value, resolved: &Value, notes: &Value) -> Value {
    match patch {
        Value::Object(map) => Value::Object(
            map.iter()
                .map(|(k, v)| {
                    (
                        k.clone(),
                        selected(v, resolved.get(k).unwrap_or_else(|| &notes[k]), &Value::Null),
                    )
                })
                .collect(),
        ),
        _ => resolved.clone(),
    }
}

fn inspect(receipt: &mut Receipt, path: &str) {
    let role = if receipt.mode == crate::receipt::Mode::Candidate {
        "candidate"
    } else {
        "original"
    };
    receipt.next = json!({"op": RECIPE.name, "inputs":[role], "args":{"path":path}});
}

fn describe(receipt: &mut Receipt, path: &str, name: &str, changes: &Value, resolved: Option<&Step>) {
    let freeze = &receipt.repeat["args"]["freeze"];
    if !freeze.is_null() {
        receipt
            .readings
            .effect("freeze", freeze, resolved.map(|s| &s.freeze), "selection");
    }
    if changes != &json!({}) {
        let key = format!("{path}:{name}");
        let kept = receipt.scope.kept.contains(&key);
        if kept && !receipt.scope.blocked.contains_key(&key) {
            let reason = "kept output prevents evaluating the new parameters. Inspect the recipe and use freeze=False to rerun a frozen step";
            receipt.scope.blocked.insert(key.clone(), reason.into());
            receipt.warnings.push(format!("{key}: {reason}"));
            inspect(receipt, path);
        }
        let actual = resolved.filter(|_| !receipt.scope.blocked.contains_key(&key)).map(|s| {
            let notes = &receipt.extras["replay"]["notes"][&key];
            selected(changes, &s.params, notes)
        });
        receipt.readings.effect(name, changes, actual, "parameters");
    }
}

pub fn revise_edit(
    tree: &PartTree,
    path: &str,
    step: &str,
    changes: &Value,
    freeze: Option<Freeze>,
    exact_preview: bool,
) -> Result<Edit, Error> {
    let mut repeat = revision(path, step, changes, freeze.as_ref(), false);
    if exact_preview {
        repeat["args"]["dry_run"] = json!("exact");
    }
    let (mut value, mut report, was) = revise(tree, path, step, changes, freeze)?;
    // Decide samples on the finished character before the receipt explains the replay.
    crate::recipe::pending::stamp(&mut value);
    crate::recipe::pending::recheck(&mut value)?;
    report.settle(&value);
    let index = replay::find(&value.parts[&parse(path)?], path, step)?;
    let resolved = &value.parts[&parse(path)?].recipe[index];
    let now = &resolved.params;
    let mut receipt = Receipt::new(REVISE.name, tree, &value);
    if let Some(selection) = replay::members::describe(tree, &value, path, resolved, index)? {
        receipt = receipt.with("selection", selection);
    }
    report.annotate(&mut receipt);
    receipt.repeat = repeat;
    if exact_preview {
        receipt.mode = crate::receipt::Mode::Exact;
        receipt.preview = Value::Null;
        receipt.next = receipt.repeat.clone();
        receipt.next["args"]["dry_run"] = json!(false);
    }
    describe(&mut receipt, path, step, changes, Some(resolved));
    receipt = receipt
        .with("step", step)
        .with("was", was)
        .with("now", now)
        .with("dry_run", exact_preview);
    if !receipt.warnings.is_empty() {
        inspect(&mut receipt, path);
    }
    let value = if exact_preview {
        crate::recipe::pending::previewed(&value, tree)?
    } else {
        value
    };
    Ok(receipt.into_edit(value))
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
    replays: &[freeform::REPLAY],
    ops: &[
        crate::Op::new(freeform::SPEC, freeform::run),
        crate::Op::new(stage::SPEC, stage::run),
        crate::Op::new(RECIPE, run_recipe),
        crate::Op::new(REVISE, run_revise),
    ],
    data: &[],
};
