//! A native detail stack is a recipe step over the steps it modifies. Only changed rows need a rest copy.
mod spec;

use kata_kernel::field::sculpt::Layer;
pub use kata_kernel::field::sculpt::{Brush, Selection};
use kata_kernel::fold::Folds;
use serde_json::{Value, json};

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::recipe::replay::{Replayed, timeline};
use crate::recipe::sculpt::{bound, peel, read, replay_edit};
use kata_model::{Mesh, PartTree, Step};

use crate::reshape;
use crate::{Edit, Error, input, parse, part};
pub use spec::{LAYERS, SCULPT, SELECT};

pub fn soft_select(tree: &PartTree, path: &str, selection: &Selection) -> Result<Vec<f32>, Error> {
    let mesh = part(tree, path)?;
    let mut free = vec![1.; mesh.positions.len()];
    for layer in read(mesh)? {
        layer.protect(&mut free);
    }
    let mut weights = vec![0.; free.len()];
    for (v, w, _) in selection.select(tree, &parse(path)?, reshape::TOOLS)? {
        weights[v] = w * free[v];
    }
    Ok(weights)
}

fn read_step(step: &Step, mesh: &Mesh) -> Result<Vec<Layer>, Error> {
    crate::recipe::sculpt::layers(step, mesh.positions.len())
}

pub fn layers(tree: &PartTree, path: &str) -> Result<Vec<Value>, Error> {
    Ok(read(part(tree, path)?)?
        .iter()
        .map(|l| {
            json!({
                "name":l.name, "brush":l.brush, "selection":l.selection,
                "scale":l.scale, "enabled":l.enabled, "vertices":l.mask.len()
            })
        })
        .collect())
}

#[derive(Default)]
pub struct Change {
    pub brush: Option<Brush>,
    pub selection: Option<Selection>,
    pub scale: Option<f32>,
    pub enabled: Option<bool>,
    pub remove: bool,
}

/// Writes the stack into its step, adding the step over the others when there is none and dropping it when empty.
fn put(steps: &mut Vec<Arc<Step>>, at: Option<usize>, stack: &[Layer]) {
    let params = json!({"layers": stack});
    match at {
        Some(at) if stack.is_empty() => {
            steps.remove(at);
        }
        Some(at) => Arc::make_mut(&mut steps[at]).params = params,
        None => steps.push(Arc::new(Step {
            version: crate::recipe::SCULPT_VERSION,
            ..Step::new(crate::recipe::SCULPT, params)
        })),
    }
}

// A new brush works on the visible shape. Changing an existing brush edits
// its original input, even across a later field on a different part.
fn input_for_layer(
    tree: &PartTree,
    mesh: &Mesh,
    name: &str,
    report: &mut Replayed,
) -> Result<(PartTree, timeline::Stages), Error> {
    if bound(mesh) {
        return Ok((tree.clone(), timeline::Stages::default()));
    }
    for step in mesh.recipe.iter().filter(|s| s.op == crate::recipe::SCULPT) {
        if let Some(n) = step.order
            && n + 1 < timeline::next(tree)
            && read_step(step, mesh)?.iter().any(|l| l.name == name)
        {
            return timeline::Stages::before_edit(tree, n + 1, report);
        }
    }
    Ok((tree.clone(), timeline::Stages::default()))
}

pub fn sculpt(tree: &PartTree, path: &str, name: &str, change: Change) -> Result<Edit, Error> {
    let mesh = part(tree, path)?;
    let key = parse(path)?;
    if let Some(old) = mesh.recipe.iter().find(|s| {
        s.op == crate::recipe::SCULPT
            && !crate::recipe::sculpt::current(s)
            && s.params["layers"]
                .as_array()
                .is_some_and(|ls| ls.iter().any(|l| l["name"] == name))
    }) {
        return Err(input(format!(
            "{path}: layer {name} belongs to a sculpt stack recorded by version {} and kept as output. \
             It cannot be revised. Add a layer under another name",
            old.version
        )));
    }
    let mut replayed = Replayed::default();
    let (earlier, stages) = input_for_layer(tree, mesh, name, &mut replayed)?;
    let new_stack = !bound(mesh)
        && earlier.parts[&key]
            .step(crate::recipe::SCULPT)
            .is_some_and(|s| s.order.is_some_and(|n| n + 1 < timeline::next(&earlier)));
    let (base, mut stacks) = if new_stack {
        (std::borrow::Cow::Borrowed(&earlier), BTreeMap::new())
    } else {
        let all = bound(mesh);
        peel(&earlier, &mut replayed, |p| all || p == &key)?
    };
    let steps = stacks.entry(key.clone()).or_default();
    let at = steps.iter().rposition(|step| crate::recipe::sculpt::current(step));
    let mut stack = at.map_or_else(|| Ok(Vec::new()), |at| read_step(&steps[at], mesh))?;
    let slot = stack.iter().position(|l| l.name == name);
    let previous = slot.map(|i| &stack[i]);
    if previous.is_none() && (change.remove || change.brush.is_none() || change.selection.is_none()) {
        return Err(Error::unknown(
            "unknown_name",
            name,
            stack.iter().map(|l| &l.name),
            format!("no layer {name} on {path}; give brush and selection to add it"),
        ));
    }
    if change.remove {
        if change.brush.is_some() || change.selection.is_some() || change.enabled.is_some() || change.scale.is_some() {
            return Err(input("remove a layer or revise it in separate calls"));
        }
        stack.remove(slot.expect("known layer"));
    } else {
        let (selection, mask) = if let Some(selection) = change.selection {
            let mask = selection.select(tree, &key, reshape::TOOLS)?;
            (selection, mask)
        } else {
            let old = previous.expect("known layer");
            (old.selection.clone(), old.mask.clone())
        };
        let layer = Layer {
            name: name.into(),
            selection,
            mask,
            brush: change
                .brush
                .unwrap_or_else(|| previous.expect("known layer").brush.clone()),
            enabled: change.enabled.unwrap_or_else(|| previous.is_none_or(|l| l.enabled)),
            scale: change.scale.unwrap_or_else(|| previous.map_or(1., |l| l.scale)),
        };
        if !layer.scale.is_finite() {
            return Err(input("give a finite sculpt scale"));
        }
        if let Some(i) = slot {
            stack[i] = layer;
        } else {
            stack.push(layer);
        }
    }
    put(steps, at, &stack);
    if at.is_none() {
        Arc::make_mut(&mut steps[0]).order = Some(timeline::next(&earlier));
    }
    if steps.is_empty() {
        stacks.remove(&key);
    }
    let mut value = base.into_owned();
    let transport = replay_edit(&earlier, &mut value, &stacks, &mut replayed, false)?;
    let value = stages.replay(value, &mut replayed)?;
    let set = reshape::control_set(None)?;
    let mut receipt = reshape::receipt(tree, &value, &set, &tree.mapping.bones, None)?;
    receipt.op = SCULPT.name;
    replayed.annotate(&mut receipt);
    receipt.folded(&Folds::find(tree, &value, set.folds, &BTreeMap::new())?);
    if let Some(layer) = read(part(&value, path)?)?.into_iter().find(|l| l.name == name)
        && layer.mask.is_empty()
    {
        receipt.warnings.push(format!(
            "{path}: {name} selected no vertices; increase extent or use faces from pick"
        ));
    }
    let layers = layers(&value, path)?;
    Ok(receipt
        .with("layers", layers)
        .with("transport", transport)
        .into_edit(value))
}

fn run_select(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    soft_select(
        args.character("character")?,
        args.str("path")?,
        &args.json("selection")?,
    )
    .map(crate::Out::vector)
}

fn run_layers(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    layers(args.character("character")?, args.str("path")?).map(|layers| crate::Out::json(&layers))
}

fn run_sculpt(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let change = Change {
        brush: args.json_opt("brush")?,
        selection: args.json_opt("selection")?,
        scale: args.json_opt("scale")?,
        enabled: args.json_opt("enabled")?,
        remove: args.json("remove")?,
    };
    sculpt(
        args.character("character")?,
        args.str("path")?,
        args.str("name")?,
        change,
    )
    .map(crate::Out::edit)
}

pub const DOMAIN: crate::Domain = crate::Domain {
    name: "sculpt",
    summary: "named detail layers over soft selections",
    replays: &[crate::recipe::replay::Replay {
        version: crate::recipe::SCULPT_VERSION,
        ..crate::recipe::replay::Replay::new(crate::recipe::SCULPT, crate::recipe::sculpt::run)
    }
    .takes(&["layers"])
    .handles_freeze()
    .reshapes_rest()
    .undo(crate::recipe::sculpt::undo)],
    ops: &[
        crate::Op::new(SELECT, run_select),
        crate::Op::new(LAYERS, run_layers),
        crate::Op::new(SCULPT, run_sculpt),
    ],
    data: &[],
};
