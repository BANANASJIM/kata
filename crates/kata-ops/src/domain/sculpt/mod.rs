//! A native detail stack lives above the source it modifies. Only changed rows need a rest copy.
mod spec;

use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::Arc;

pub use kata_kernel::field::sculpt::{Brush, Selection};
use kata_kernel::field::sculpt::{Layer, offsets};
use kata_lib::mesh::position_remap;
use kata_model::{Column, Field, Mesh, PartTree, SemanticPath};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::{Edit, Error, deform, expression, input, modeling::stamp, parse, part};
pub use spec::{LAYERS, SCULPT, SELECT};

type Rest = BTreeMap<String, Vec<(usize, [f32; 3])>>;
pub(crate) type Stacks = BTreeMap<SemanticPath, Vec<Layer>>;

fn rest(before: &Mesh, after: &Mesh) -> Rest {
    before
        .fields()
        .into_iter()
        .zip(after.fields())
        .filter_map(|((key, old), (_, new))| {
            let (Field::Points(a), Field::Points(b)) = (old, new) else {
                return None;
            };
            let rows: Vec<_> = a
                .iter()
                .copied()
                .enumerate()
                .filter(|(v, row)| row.map(f32::to_bits) != b[*v].map(f32::to_bits))
                .collect();
            (!rows.is_empty()).then_some((key, rows))
        })
        .collect()
}

fn restore(mesh: &mut Mesh, mut rest: Rest) -> Result<(), Error> {
    let mut put = |key: &str, rows: &mut Column<[f32; 3]>| -> Result<(), Error> {
        if let Some(patch) = rest.remove(key) {
            let rows = Arc::make_mut(rows);
            for (v, p) in patch {
                *rows
                    .get_mut(v)
                    .ok_or_else(|| input(format!("sculpt: missing {key} vertex {v}")))? = p;
            }
        }
        Ok(())
    };
    put("positions", &mut mesh.positions)?;
    if let Some(n) = &mut mesh.normals {
        put("normals", n)?;
    }
    for (name, target) in &mut mesh.morphs {
        put(&format!("morphs.{name}.positions"), &mut target.positions)?;
        if let Some(n) = &mut target.normals {
            put(&format!("morphs.{name}.normals"), n)?;
        }
    }
    if !rest.is_empty() {
        return Err(input(format!("sculpt: missing columns {:?}", rest.keys())));
    }
    Ok(())
}

// A subsequent expression_bind or attach can wrap the stack in another source.
fn saved(mesh: &Mesh) -> Option<&Value> {
    let source = mesh.source.as_ref()?;
    let (mut op, mut params) = (source.op.as_str(), &source.params);
    while op != SCULPT.name {
        let on = params.get("on")?;
        op = on.get("op")?.as_str()?;
        params = on.get("params")?;
    }
    Some(params)
}

pub(crate) fn has_layers(mesh: &Mesh) -> bool {
    saved(mesh).is_some()
}

fn read(mesh: &Mesh) -> Result<Vec<Layer>, Error> {
    let Some(params) = saved(mesh) else {
        return Ok(Vec::new());
    };
    let layers = Vec::<Layer>::deserialize(&params["layers"]).map_err(input)?;
    for layer in &layers {
        if layer.mask.iter().any(|&(v, _, _)| v >= mesh.positions.len()) {
            return Err(input(format!(
                "sculpt layer {} needs its original topology",
                layer.name
            )));
        }
    }
    Ok(layers)
}

pub(crate) fn peel(tree: &PartTree) -> Result<(Cow<'_, PartTree>, Stacks), Error> {
    let mut base = Cow::Borrowed(tree);
    let mut stacks = Stacks::new();
    for (path, mesh) in &tree.parts {
        let Some(params) = saved(mesh) else { continue };
        stacks.insert(path.clone(), read(mesh)?);
        let mut source = json!(mesh.source);
        let mut at = &mut source;
        while at["op"] != SCULPT.name {
            at = &mut at["params"]["on"];
        }
        *at = at["params"]["on"].take();
        let clean = base.to_mut().parts.get_mut(path).expect("existing part");
        clean.source = serde_json::from_value(source).map_err(input)?;
        restore(clean, Rest::deserialize(&params["rest"]).map_err(input)?)?;
    }
    if !stacks.is_empty() {
        expression::refresh(base.to_mut())?;
    }
    Ok((base, stacks))
}

// A bound part needs its driver's finished surface before its own details.
// Let layer_bind do the actual rebuilding, once between successive depths.
fn depth<'a>(tree: &'a PartTree, mut mesh: &'a Mesh) -> Result<usize, Error> {
    let mut depth = 0;
    while let Some(source) = mesh.source.as_ref().filter(|s| s.op == crate::layer::BIND.name) {
        let driver = source.params["layer"]["driver"]
            .as_str()
            .ok_or_else(|| input("missing layer driver"))?;
        mesh = part(tree, driver)?;
        depth += 1;
        if depth > tree.parts.len() {
            return Err(input("cycle in layer drivers"));
        }
    }
    Ok(depth)
}

pub(crate) fn replay(tree: &mut PartTree, stacks: &Stacks) -> Result<Value, Error> {
    let mut by_depth = BTreeMap::new();
    for path in stacks.keys() {
        by_depth
            .entry(depth(tree, &tree.parts[path])?)
            .or_insert_with(Vec::new)
            .push(path);
    }
    let mut transport = json!({});
    for (depth, paths) in by_depth {
        if depth > 0 {
            expression::refresh(tree)?;
        }
        for path in paths {
            let original = tree.parts[path].clone();
            let rows = offsets(&original, &position_remap(&original.positions), &stacks[path])?;
            if rows.iter().flatten().any(|&d| d != 0.) {
                let arrays = deform::Displacements::from([(path.to_string(), rows)]);
                transport[path.as_str()] = deform::displace_parts(tree, &arrays, deform::Transport::Surface, 1.)?;
            }
            let mesh = tree.parts.get_mut(path).expect("existing part");
            let params = json!({"layers": stacks[path], "rest":rest(&original, mesh), "on": original.source});
            stamp(mesh, SCULPT.name, params);
        }
    }
    expression::refresh(tree)?;
    Ok(transport)
}

pub fn soft_select(tree: &PartTree, path: &str, selection: &Selection) -> Result<Vec<f32>, Error> {
    let mesh = part(tree, path)?;
    let mut free = vec![1.; mesh.positions.len()];
    for layer in read(mesh)? {
        layer.protect(&mut free);
    }
    let mut weights = vec![0.; free.len()];
    for (v, w, _) in selection.select(tree, &parse(path)?, deform::TOOLS)? {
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
            let mask = selection.select(tree, &key, deform::TOOLS)?;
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
    let set = deform::control_set(None)?;
    let mut receipt = deform::receipt(tree, &value, &set, &tree.mapping.bones, None)?;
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
