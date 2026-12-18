//! A sculpt stack is one step of named detail layers. Only changed rows need a rest copy.
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use kata_kernel::field::sculpt::{Layer, offsets};
use kata_lib::mesh::position_remap;
use kata_model::{Attribute, Column, Field, Level, Mesh, PartTree, SemanticPath, Step, Values};
use serde::Deserialize;
use serde_json::{Value, json};

use super::replay::{Ran, Replayed, timeline};
use crate::{Error, input, part};

type Rest = BTreeMap<String, Vec<(usize, [f32; 3])>>;
/// The detail steps taken off each part, to put back after reshaping what lies under them.
pub type Stacks = BTreeMap<SemanticPath, Vec<Arc<Step>>>;

fn rest(before: &Mesh, after: &Mesh) -> Rest {
    before
        .fields()
        .into_iter()
        .zip(after.fields())
        .filter_map(|((key, old), (_, new))| {
            let (a, b) = match (old, new) {
                (Field::Points(a), Field::Points(b)) => (a, b),
                (Field::Attribute(a), Field::Attribute(b)) => (points(a)?, points(b)?),
                _ => return None,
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

// Point attributes of three floats move with the surface, like a soft part's rest shape.
fn points(attribute: &Attribute) -> Option<&[[f32; 3]]> {
    let values = attribute.as_floats()?;
    (attribute.level == Level::Point && attribute.width == 3).then_some(values.as_chunks::<3>().0)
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
    for (name, attribute) in &mut mesh.attributes {
        if let Some(patch) = rest.remove(&format!("attributes.{name}"))
            && let Values::F32(values) = &mut attribute.values
        {
            let values = Arc::make_mut(values);
            for (v, p) in patch {
                values
                    .get_mut(3 * v..3 * v + 3)
                    .ok_or_else(|| input(format!("sculpt: missing {name} vertex {v}")))?
                    .copy_from_slice(&p);
            }
        }
    }
    if !rest.is_empty() {
        return Err(input(format!("sculpt: missing columns {:?}", rest.keys())));
    }
    Ok(())
}

#[must_use]
pub fn has_layers(mesh: &Mesh) -> bool {
    mesh.step(super::SCULPT).is_some()
}

pub fn layers(step: &Step, rows: usize) -> Result<Vec<Layer>, Error> {
    let layers = Vec::<Layer>::deserialize(&step.params["layers"]).map_err(input)?;
    if let Some(layer) = layers.iter().find(|l| l.mask.iter().any(|&(v, _, _)| v >= rows)) {
        return Err(input(format!(
            "sculpt layer {} needs its original topology",
            layer.name
        )));
    }
    Ok(layers)
}

pub fn read(mesh: &Mesh) -> Result<Vec<Layer>, Error> {
    let mut all = Vec::new();
    for step in mesh.recipe.iter().filter(|s| s.op == super::SCULPT) {
        all.extend(layers(step, mesh.positions.len())?);
    }
    Ok(all)
}

/// A sculpt stack this version can run again. Older stacks keep their output like any other step.
#[must_use]
pub fn current(step: &Step) -> bool {
    step.op == super::SCULPT && step.version == super::SCULPT_VERSION
}

/// Where the detail steps at the top of a part begin: a sculpt stack and the edit layers over it.
fn details(mesh: &Mesh) -> usize {
    let steps = &mesh.recipe;
    let top = steps
        .iter()
        .rposition(|step| !current(step) && step.op != super::edit::EDIT)
        .map_or(0, |below| below + 1);
    steps[top..]
        .iter()
        .rposition(|step| current(step))
        .map_or(steps.len(), |first| top + first)
}

/// A sculpt and its local edits can move together only while they are
/// consecutive at the end of the timeline. A gap can be a support motion
/// received without any new step in the follower's recipe.
pub(crate) fn current_details(tree: &PartTree, mesh: &Mesh) -> bool {
    let mut next = timeline::next(tree);
    for n in mesh.recipe[details(mesh)..].iter().rev().filter_map(|s| s.order) {
        if n + 1 != next {
            return false;
        }
        next = n;
    }
    true
}

/// A layer remains bound under its own details.
pub(crate) fn bound(mesh: &Mesh) -> bool {
    super::layer::active_before(mesh, details(mesh)).is_some()
}

/// Remove detail on the selected parts and any layers bound to their drivers.
pub fn peel<'a>(
    tree: &'a PartTree,
    report: &mut Replayed,
    selected: impl Fn(&SemanticPath) -> bool,
) -> Result<(Cow<'a, PartTree>, Stacks), Error> {
    let mut base = Cow::Borrowed(tree);
    let mut stacks = Stacks::new();
    for (path, mesh) in &tree.parts {
        if !selected(path) && !bound(mesh) {
            continue;
        }
        let from = details(mesh);
        if from == mesh.recipe.len() {
            continue;
        }
        stacks.insert(path.clone(), mesh.recipe[from..].to_vec());
        let clean = super::replay::rewind(tree, path, from, report)?;
        base.to_mut().parts.insert(path.clone(), clean);
    }
    if !stacks.is_empty() {
        super::expression::refresh(base.to_mut())?;
    }
    Ok((base, stacks))
}

/// Runs a sculpt stack over the part the tree holds and carries morphs by surface.
pub fn run(tree: &PartTree, path: &SemanticPath, step: &Step) -> Result<Ran, Error> {
    let original = &tree.parts[path];
    let stack = layers(step, original.positions.len())?;
    let rows = offsets(original, &position_remap(&original.positions), &stack)?;
    let mut work = tree.clone();
    let transport = if rows.iter().flatten().any(|&d| d != 0.) {
        let arrays = crate::reshape::Displacements::from([(path.to_string(), rows)]);
        crate::reshape::displace_parts(&mut work, &arrays, crate::reshape::Transport::Surface)?
    } else {
        Value::Null
    };
    let mut mesh = work.parts.remove(path).expect("existing part");
    // Finish the rows here, rest shape and frozen points included, so the undo rows match what is written.
    let mut notes = json!({"transport": transport});
    if let Some(turned) = kata_anatomy::objects::reshape_rest(original, &mut mesh) {
        crate::core::rest::note(&mut notes, &turned);
    }
    if let Some(output) = step.output.as_ref().filter(|_| !step.freeze.is_off()) {
        notes["frozen"] = super::replay::generator_hold(&mut mesh, output, step)?;
    }
    let params = json!({"layers": stack, "rest": rest(original, &mesh)});
    Ok(Ran {
        notes,
        params: Some(params),
        mesh,
    })
}

/// The part as a sculpt stack found it: its rest rows put back.
pub fn undo(output: &Mesh, step: &Step) -> Result<Mesh, Error> {
    let mut mesh = output.clone();
    restore(&mut mesh, Rest::deserialize(&step.params["rest"]).map_err(input)?)?;
    Ok(mesh)
}

// A bound part needs its driver's finished surface before its own details.
// Let layer_bind do the actual rebuilding, once between successive depths.
fn depth<'a>(tree: &'a PartTree, mut mesh: &'a Mesh) -> Result<usize, Error> {
    let mut depth = 0;
    while let Some(at) = super::layer::active(mesh) {
        let step = &mesh.recipe[at];
        let driver = step.params["layer"]["driver"]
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

/// Restore detail on a direct edit, then update readers of the resulting geometry.
pub(crate) fn replay_edit(
    tree: &PartTree,
    edited: &mut PartTree,
    stacks: &Stacks,
    report: &mut Replayed,
    reshaped: bool,
) -> Result<Value, Error> {
    let transport = replay(edited, stacks, reshaped, report)?;
    // Bound layers are already refreshed. Include their writes among the roots
    // so downstream replay does not rebuild the layers a second time.
    let changed = edited
        .parts
        .iter()
        .filter_map(|(path, mesh)| {
            let old = &tree.parts[path];
            ((reshaped && stacks.contains_key(path) && bound(mesh))
                || mesh.positions != old.positions
                || mesh.morphs != old.morphs
                || mesh
                    .recipe
                    .iter()
                    .skip(old.recipe.len())
                    .any(|s| s.stash.get("transform").is_some()))
            .then(|| path.clone())
        })
        .collect::<BTreeSet<_>>();
    if !changed.is_empty() {
        *edited = timeline::Placements::default().advance(tree, std::mem::take(edited), changed, report)?;
    }
    Ok(transport)
}

/// Puts each part's detail steps back on, drivers before the layers bound to them.
fn replay(tree: &mut PartTree, stacks: &Stacks, reshaped: bool, outer: &mut Replayed) -> Result<Value, Error> {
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
            let mut report = super::replay::Replayed::default();
            let mut stack = stacks[path].clone();
            // Controls and displacement edits reshape the input of a detail stack.
            if reshaped {
                let next = timeline::next(tree);
                for (i, step) in stack.iter_mut().enumerate() {
                    Arc::make_mut(step).order = Some(next + i as u64);
                }
            }
            *tree = super::replay::extend(std::mem::take(tree), path, &stack, &mut report)?;
            for (name, notes) in &report.notes {
                if !notes["transport"].is_null() {
                    transport[path.as_str()] = notes["transport"].clone();
                }
                for key in ["rest_turned_from_pose", "rest_unsure_rows"] {
                    if let Some(value) = notes.get(key) {
                        outer.notes.entry(name.clone()).or_insert_with(|| json!({}))[key] = value.clone();
                    }
                }
            }
        }
    }
    super::expression::refresh(tree)?;
    Ok(transport)
}
