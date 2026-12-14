//! A native detail stack lives above the source it modifies. Only changed rows need a rest copy.
mod spec;

use kata_kernel::field::sculpt::Layer;
pub use kata_kernel::field::sculpt::{Brush, Selection};
use serde_json::{Value, json};

use crate::source::sculpt::{peel, read, replay};
use kata_model::PartTree;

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

pub fn sculpt(tree: &PartTree, path: &str, name: &str, change: Change) -> Result<Edit, Error> {
    part(tree, path)?;
    let key = parse(path)?;
    let (base, mut stacks) = peel(tree)?;
    let stack = stacks.entry(key.clone()).or_default();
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
        if stack.is_empty() {
            stacks.remove(&key);
        }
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
    let mut value = base.into_owned();
    let transport = replay(&mut value, &stacks)?;
    let set = reshape::control_set(None)?;
    let mut receipt = reshape::receipt(tree, &value, &set, &tree.mapping.bones, None)?;
    receipt.op = SCULPT.name;
    let mut folds = kata_kernel::fold::Samples::default();
    folds.displacement(key.clone());
    folds.inspect(tree, &value, set.folds)?;
    if folds.inverted + folds.collapsed > 0 {
        receipt.warnings.push(format!(
            "{path}: {} inverted, {} collapsed triangles; inspect folds",
            folds.inverted, folds.collapsed
        ));
    }
    if let Some(layer) = stacks.get(&key).and_then(|s| s.iter().find(|l| l.name == name))
        && layer.mask.is_empty()
    {
        receipt.warnings.push(format!(
            "{path}: {name} selected no vertices; increase extent or use faces from pick"
        ));
    }
    let layers = layers(&value, path)?;
    Ok(receipt
        .with("layers", layers)
        .with("folds", folds)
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
    ops: &[
        crate::Op::new(SELECT, run_select),
        crate::Op::new(LAYERS, run_layers),
        crate::Op::new(SCULPT, run_sculpt),
    ],
};
