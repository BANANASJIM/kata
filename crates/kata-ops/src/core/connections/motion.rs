//! Compare two surfaces at the same shared inputs. The generator supplies the
//! common motion. The connection transfers the difference from the support
//! with its original settings, including edits above the generating step.
use crate::recipe::{FREEFORM, pending, replay};
use crate::{Error, input, typed};
use kata_connections::Connections;
use kata_model::{Mesh, PartTree, SemanticPath, Step};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

type Routes = BTreeMap<SemanticPath, BTreeSet<SemanticPath>>;

fn owner<'a>(tree: &'a PartTree, path: &SemanticPath) -> Option<(&'a Mesh, &'a Step)> {
    tree.parts.values().find_map(|mesh| {
        let (_, step, _) = super::binding(mesh)?;
        step.stash["references"].get(path.as_str())?;
        Some((mesh, step))
    })
}

fn bound<'a>(tree: &'a PartTree, path: &SemanticPath) -> Option<&'a Value> {
    let (_, step) = owner(tree, path)?;
    Some(&step.stash["references"][path.as_str()])
}

fn ambiguous(path: &SemanticPath) -> Error {
    input(format!(
        "{path}: cannot isolate shared motion through this recipe. Read the support directly in the generator or detach the connection"
    ))
}

fn record(
    tree: &PartTree,
    path: &SemanticPath,
    inputs: &BTreeSet<SemanticPath>,
    saved: &mut Value,
) -> Result<(), Error> {
    if inputs.contains(path) || saved.get(path.as_str()).is_some() {
        return Ok(());
    }
    let mut steps = crate::part(tree, path.as_str())?
        .recipe
        .iter()
        .enumerate()
        .filter(|(_, s)| !replay::reads(s).is_empty());
    let Some((index, step)) = steps.next() else {
        return Err(ambiguous(path));
    };
    if steps.next().is_some() {
        return Err(ambiguous(path));
    }
    let parents = replay::reads(step);
    let name = path.as_str();
    // The caller cannot see a hypothetical version of another input.
    if step.op == FREEFORM && pending::waiting(step) && bound(tree, path).is_none() {
        return Err(input(format!(
            "{path}: answer the pending support request before binding a shared connection"
        )));
    }
    if step.op == FREEFORM && parents.iter().any(|p| !inputs.contains(p)) {
        return Err(ambiguous(path));
    }
    saved[name] = bound(tree, path).cloned().unwrap_or_else(|| {
        let mut capture = json!({"index":index,"op":step.op,"params":step.params});
        if step.op != FREEFORM {
            capture["stash"] = step.stash.clone();
        }
        capture
    });
    for parent in parents {
        record(tree, &parent, inputs, saved)?;
    }
    Ok(())
}

pub(super) fn capture(tree: &PartTree, routes: &Routes, step: &mut Step) -> Result<(), Error> {
    let mut saved = Value::Null;
    for (path, inputs) in routes {
        record(tree, path, inputs, &mut saved)?;
    }
    if !saved.is_null() || step.stash.get("references").is_some() {
        step.stash["references"] = saved;
    }
    Ok(())
}

fn reference(
    tree: &PartTree,
    path: &SemanticPath,
    inputs: &BTreeSet<SemanticPath>,
    saved: &Value,
) -> Result<Mesh, Error> {
    let mesh = crate::part(tree, path.as_str())?;
    if inputs.contains(path) {
        return Ok(mesh.clone());
    }
    let spec = &saved[path.as_str()];
    let index: usize = typed("shared support step", &spec["index"]).map_err(|_| ambiguous(path))?;
    let step = mesh
        .recipe
        .get(index)
        .filter(|s| s.op == spec["op"])
        .ok_or_else(|| ambiguous(path))?;
    if step.op == FREEFORM || replay::passes(step) {
        return matched(step);
    }
    let mut view = tree.clone();
    let mut changed = step.params != spec["params"] || step.stash != spec["stash"];
    for parent in replay::reads(step) {
        let rest = reference(tree, &parent, inputs, saved)?;
        changed |= rest.positions != tree.parts[&parent].positions;
        view.parts.insert(parent, rest);
    }
    if !changed {
        return replay::rewind(tree, path, index + 1);
    }
    let mut original = step.as_ref().clone();
    original.params = spec["params"].clone();
    original.stash = spec["stash"].clone();
    view.parts.insert(path.clone(), replay::rewind(tree, path, index)?);
    let rule = replay::available(step).ok_or_else(|| ambiguous(path))?;
    Ok((rule.run)(&view, path, &original)?.mesh)
}

pub(super) fn measure(
    tree: &PartTree,
    saved: &mut Connections,
    routes: &Routes,
    captures: &Value,
    binding: Option<&str>,
) -> Result<(), Error> {
    for (path, inputs) in routes {
        let rest = reference(tree, path, inputs, captures)?;
        saved.rebase_support(path.as_str(), &rest, binding).map_err(input)?;
    }
    Ok(())
}

/// Retain both sides of the comparison while the inputs keep changing.
pub fn freeze(tree: &PartTree, path: &SemanticPath, index: usize, step: &mut Step) -> Result<(), Error> {
    if step.op == FREEFORM {
        return Ok(());
    }
    if step.freeze.is_off() {
        if let Some(stash) = step.stash.as_object_mut() {
            stash.remove("reference_positions");
        }
    } else if let Some((mesh, reader)) = owner(tree, path) {
        let saved = &reader.stash["references"];
        if saved[path.as_str()]["index"] == index {
            let inputs = super::generated_inputs(tree, mesh);
            let rest = reference(tree, path, &inputs, saved)?;
            if !step.stash.is_null() && !step.stash.is_object() {
                return Err(ambiguous(path));
            }
            step.stash["reference_positions"] = json!(rest.positions);
        }
    }
    Ok(())
}

fn matched(step: &Step) -> Result<Mesh, Error> {
    let mut reference = step
        .output
        .as_deref()
        .ok_or_else(|| input("missing support sample"))?
        .clone();
    if let Some(positions) = step.stash.get("reference_positions") {
        let rows: Vec<[f32; 3]> = typed("reference positions", positions)?;
        if rows.len() != reference.positions.len() {
            return Err(input("reference positions do not match the sample"));
        }
        reference.positions = rows.into();
    } else if let Some(offsets) = step.stash.get("sample_offsets") {
        let rows: Vec<[f32; 3]> = typed("support offsets", offsets)?;
        if rows.len() != reference.positions.len() {
            return Err(input("local offsets do not match the sample"));
        }
        for (p, d) in std::sync::Arc::make_mut(&mut reference.positions).iter_mut().zip(rows) {
            *p = std::array::from_fn(|i| p[i] - d[i]);
        }
    }
    Ok(reference)
}

fn check_pair(a: &Mesh, b: &Mesh) -> Result<(), Error> {
    if a.indices != b.indices || a.point_keys() != b.point_keys() {
        return Err(input(
            "Shared support samples need matching topology. Detach and rebind before resampling",
        ));
    }
    Ok(())
}

pub fn sample(tree: &PartTree, path: &SemanticPath, old: &Step, step: &mut Step, mesh: &mut Mesh) -> Result<(), Error> {
    if old.stash.get("reference_request").is_some() {
        let current = old.output.as_deref().ok_or_else(|| input("missing support sample"))?;
        check_pair(current, mesh)?;
        *step = old.clone();
        let stash = step.stash.as_object_mut().expect("pending sample");
        stash.remove("reference_request");
        stash.remove("pending");
        stash.insert("reference_positions".into(), json!(mesh.positions));
        *mesh = current.clone();
        return Ok(());
    }
    let Some(spec) = bound(tree, path) else { return Ok(()) };
    let params = &spec["params"];
    if step.params["name"] != params["name"] || step.params["reads"] != params["reads"] {
        return Err(ambiguous(path));
    }
    if step.params["params"] != params["params"] {
        step.stash["reference_request"] = params["params"].clone();
        step.stash["pending"] = json!(true);
    } else if !pending::waiting(old) && old.params["params"] == params["params"] {
        // An explicit replacement on unchanged inputs edits the support itself.
        let baseline = matched(old)?;
        check_pair(mesh, &baseline)?;
        let offsets: Vec<[f32; 3]> = mesh
            .positions
            .iter()
            .zip(baseline.positions.iter())
            .map(|(p, q)| std::array::from_fn(|i| p[i] - q[i]))
            .collect();
        step.stash["sample_offsets"] = json!(offsets);
    } else if let Some(offsets) = old.stash.get("sample_offsets") {
        step.stash["sample_offsets"] = offsets.clone();
    }
    Ok(())
}
