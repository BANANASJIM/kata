//! A sculpt stack lives above the source it modifies. Only changed rows need a rest copy.
use std::borrow::Cow;
use std::collections::BTreeMap;
use std::sync::Arc;

use kata_kernel::field::sculpt::{Layer, offsets};
use kata_lib::mesh::position_remap;
use kata_model::{Column, Field, Mesh, PartTree, SemanticPath};
use serde::Deserialize;
use serde_json::{Value, json};

use super::stamp;
use crate::{Error, input, part};

type Rest = BTreeMap<String, Vec<(usize, [f32; 3])>>;
pub type Stacks = BTreeMap<SemanticPath, Vec<Layer>>;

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
    while op != super::SCULPT {
        let on = params.get("on")?;
        op = on.get("op")?.as_str()?;
        params = on.get("params")?;
    }
    Some(params)
}

#[must_use]
pub fn has_layers(mesh: &Mesh) -> bool {
    saved(mesh).is_some()
}

pub fn read(mesh: &Mesh) -> Result<Vec<Layer>, Error> {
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

pub fn peel(tree: &PartTree) -> Result<(Cow<'_, PartTree>, Stacks), Error> {
    let mut base = Cow::Borrowed(tree);
    let mut stacks = Stacks::new();
    for (path, mesh) in &tree.parts {
        let Some(params) = saved(mesh) else { continue };
        stacks.insert(path.clone(), read(mesh)?);
        let mut source = json!(mesh.source);
        let mut at = &mut source;
        while at["op"] != super::SCULPT {
            at = &mut at["params"]["on"];
        }
        *at = at["params"]["on"].take();
        let clean = base.to_mut().parts.get_mut(path).expect("existing part");
        clean.source = serde_json::from_value(source).map_err(input)?;
        restore(clean, Rest::deserialize(&params["rest"]).map_err(input)?)?;
    }
    if !stacks.is_empty() {
        super::expression::refresh(base.to_mut())?;
    }
    Ok((base, stacks))
}

// A bound part needs its driver's finished surface before its own details.
// Let layer_bind do the actual rebuilding, once between successive depths.
fn depth<'a>(tree: &'a PartTree, mut mesh: &'a Mesh) -> Result<usize, Error> {
    let mut depth = 0;
    while let Some(source) = mesh.source.as_ref().filter(|s| s.op == super::LAYER_BIND) {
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

pub fn replay(tree: &mut PartTree, stacks: &Stacks) -> Result<Value, Error> {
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
            super::expression::refresh(tree)?;
        }
        for path in paths {
            let original = tree.parts[path].clone();
            let rows = offsets(&original, &position_remap(&original.positions), &stacks[path])?;
            if rows.iter().flatten().any(|&d| d != 0.) {
                let arrays = crate::reshape::Displacements::from([(path.to_string(), rows)]);
                transport[path.as_str()] =
                    crate::reshape::displace_parts(tree, &arrays, crate::reshape::Transport::Surface, 1.)?;
            }
            let mesh = tree.parts.get_mut(path).expect("existing part");
            let params = json!({"layers": stacks[path], "rest":rest(&original, mesh), "on": original.source});
            stamp(mesh, super::SCULPT, params);
        }
    }
    super::expression::refresh(tree)?;
    Ok(transport)
}
