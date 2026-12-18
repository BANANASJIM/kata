//! What a recipe file stores, and the proof that it rebuilds the character: the recipe without the geometry
//! and captures a rebuild makes again, rebuilt from nothing and compared column by column.
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use kata_model::{Mesh, MorphBind, PartTree, SemanticPath, Step};
use serde_json::Value;

use crate::recipe::replay::{self, Replayed, available, bound, passes, timeline};
use crate::recipe::{AGENT, FREEFORM, edit, fields};
use crate::{Error, input};

/// Per step, why the file keeps data a rebuild cannot recompute.
pub type Reasons = BTreeMap<(SemanticPath, String), Vec<&'static str>>;

fn binds(step: &Step) -> bool {
    available(step).is_some_and(|replay| replay.bind.is_some())
}

/// A step's output the recipe needs: what it cannot compute, a freeze, or a caller's sample.
fn needs_output(step: &Step) -> bool {
    passes(step) || !step.freeze.is_off() || step.op == FREEFORM || step.op == crate::recipe::LAYER_BIND
}

fn raw_starts(tree: &PartTree) -> Result<(), Error> {
    let raw: Vec<_> = tree
        .parts
        .iter()
        .filter(|(_, mesh)| mesh.recipe.first().is_none_or(|s| s.op == AGENT || s.op == edit::BASE))
        .map(|(path, _)| path.as_str())
        .collect();
    if raw.is_empty() {
        return Ok(());
    }
    Err(input(format!(
        "{} parts start from geometry no step makes: {}. Install their originals with kata.asset \
         (replace=True keeps their later steps), or save GLB",
        raw.len(),
        raw.iter().take(8).copied().collect::<Vec<_>>().join(", ")
    )))
}

/// A read of one step that its part does not have, and how to fix it.
pub fn missing_read(path: &SemanticPath, step: &str, part: &str, name: &str) -> String {
    format!(
        "{path}:{step} reads step {name} of {part}, which {part} does not have. Point the read at one of its steps with revise"
    )
}

/// Every read of one step names a step its part has.
pub fn dangling(tree: &PartTree) -> Result<(), Error> {
    for (path, mesh) in &tree.parts {
        for (i, step) in mesh.recipe.iter().enumerate() {
            for (part, name) in replay::pinned(step) {
                if tree
                    .parts
                    .get(&part)
                    .is_none_or(|read| replay::find(read, part.as_str(), &name).is_err())
                {
                    return Err(input(missing_read(path, &step.name(i), part.as_str(), &name)));
                }
            }
        }
    }
    Ok(())
}

/// The character without its geometry, kept inputs or the outputs its steps compute.
fn bare(tree: &PartTree) -> PartTree {
    let mut stripped = tree.clone();
    for mesh in stripped.parts.values_mut() {
        *mesh = Mesh {
            material: mesh.material.clone(),
            layer: mesh.layer,
            smooth_grazing: mesh.smooth_grazing,
            recipe: mesh.recipe.clone(),
            ..Mesh::default()
        };
        for step in &mut mesh.recipe {
            let step = Arc::make_mut(step);
            step.before = None;
            if !needs_output(step) {
                step.output = None;
            }
        }
    }
    stripped
}

fn without(tree: &PartTree, steps: &BTreeSet<(SemanticPath, usize)>) -> PartTree {
    let mut stripped = tree.clone();
    for (path, i) in steps {
        Arc::make_mut(&mut stripped.parts.get_mut(path).expect("part").recipe[*i]).stash = Value::Null;
    }
    stripped
}

/// The binding steps whose capture a rebuild makes again exactly.
fn regenerated(tree: &PartTree) -> Result<BTreeSet<(SemanticPath, usize)>, Error> {
    let mut report = Replayed {
        captures: Some(BTreeMap::new()),
        ..Replayed::scratch()
    };
    timeline::from_empty(tree, &mut report)?;
    let made = report.captures.unwrap_or_default();
    let mut same = BTreeSet::new();
    let mut earlier = BTreeSet::new();
    for (path, mesh) in &tree.parts {
        for (i, step) in mesh.recipe.iter().enumerate().filter(|(_, s)| binds(s)) {
            if step.bound.get("earlier").is_some() {
                earlier.insert((path.clone(), i));
            } else if made.get(&format!("{path}:{}", step.name(i))) == Some(&step.stash) {
                same.insert((path.clone(), i));
            }
        }
    }
    // A capture taken before a later revision comes from the character rebuilt as it was then.
    if let Ok(restored) = bound::restore(&without(tree, &earlier)) {
        same.extend(
            earlier
                .into_iter()
                .filter(|(path, i)| restored.parts[path].recipe[*i].stash == tree.parts[path].recipe[*i].stash),
        );
    }
    Ok(same)
}

/// The character computed from its recipe alone.
pub fn rebuild(tree: &PartTree, report: &mut Replayed) -> Result<PartTree, Error> {
    let mut made = timeline::from_empty(&bound::restore(tree)?, report)?;
    // Independent layers can rebuild in path order. Recover the author's interleaving
    // only if every part regenerated exactly its own ordered sequence of targets.
    for (name, binds) in &mut made.mapping.expressions {
        if let Some(saved) = tree.mapping.expressions.get(name)
            && binds != saved
            && by_part(binds) == by_part(saved)
        {
            binds.clone_from(saved);
        }
    }
    Ok(made)
}

fn by_part(binds: &[MorphBind]) -> Vec<&MorphBind> {
    let mut ordered: Vec<_> = binds.iter().collect();
    ordered.sort_by(|a, b| a.part.cmp(&b.part));
    ordered
}

fn peak(a: &Mesh, b: &Mesh) -> String {
    if a.positions.len() != b.positions.len() {
        return format!("{} points instead of {}", a.positions.len(), b.positions.len());
    }
    let peak = a
        .positions
        .iter()
        .zip(b.positions.iter())
        .map(|(p, q)| glam::Vec3::from(*p).distance(glam::Vec3::from(*q)))
        .fold(0., f32::max);
    format!("up to {peak:e} m")
}

fn refuse(what: &str, wrong: &[String]) -> Error {
    input(format!(
        "{what} {} parts as they are: {}. Save GLB to keep this character",
        wrong.len(),
        wrong.iter().take(5).cloned().collect::<Vec<_>>().join("; ")
    ))
}

/// The recipe the file keeps: the steps from the assets, without the captures a rebuild makes again,
/// with an explicit step for the local columns a rebuild does not make. Refuses other differences.
pub fn recipe(tree: &PartTree) -> Result<(PartTree, Reasons), Error> {
    raw_starts(tree)?;
    dangling(tree)?;
    let kept_inputs = bare(tree);
    let dropped = regenerated(&kept_inputs)?;
    let mut stripped = without(&kept_inputs, &dropped);
    let rebuilt = rebuild(&stripped, &mut Replayed::scratch())?;
    let mut reasons = Reasons::new();
    let mut wrong = Vec::new();
    for (path, mesh) in &tree.parts {
        for (i, step) in mesh.recipe.iter().enumerate() {
            let mut why = Vec::new();
            if binds(step) && !dropped.contains(&(path.clone(), i)) {
                why.push("capture");
            }
            if needs_output(step) && step.output.is_some() {
                why.push("output");
            }
            if step.op == fields::FIELDS {
                why.push("columns set outside the recipe");
            }
            if !why.is_empty() {
                reasons.insert((path.clone(), step.name(i)), why);
            }
        }
        let made = &rebuilt.parts[path];
        let differ = fields::differing(made, mesh);
        let (local, shape): (Vec<_>, Vec<_>) = differ.into_iter().partition(|c| fields::LOCAL.contains(c));
        if !shape.is_empty() {
            wrong.push(format!("{path}: {} ({})", shape.join(", "), peak(made, mesh)));
        } else if !local.is_empty() {
            let steps = &mut stripped.parts.get_mut(path).expect("part").recipe;
            let step = fields::record(made, mesh, &local);
            reasons.insert(
                (path.clone(), step.name(steps.len())),
                vec!["columns set outside the recipe"],
            );
            steps.push(Arc::new(step));
        }
    }
    if !wrong.is_empty() {
        return Err(refuse("the recipe does not rebuild", &wrong));
    }
    Ok((stripped, reasons))
}

/// Where the character read back from the file differs from the one saved: every column of every part,
/// the part settings and the character-level data, and against `written`, the recipe as the file holds it, the
/// steps and each caller's step.
pub fn compare(read: &PartTree, saved: &PartTree, written: &PartTree) -> Result<(), Error> {
    let mut wrong = Vec::new();
    let paths = |t: &PartTree| t.parts.keys().cloned().collect::<Vec<_>>();
    if paths(read) != paths(saved) {
        wrong.push("the part list".to_owned());
    }
    for (path, mesh) in &saved.parts {
        let Some(made) = read.parts.get(path) else { continue };
        let mut differ = fields::differing(made, mesh);
        for (name, same) in [
            ("material", made.material == mesh.material),
            ("layer", made.layer == mesh.layer),
            ("smooth_grazing", made.smooth_grazing == mesh.smooth_grazing),
        ] {
            if !same {
                differ.push(name);
            }
        }
        if !differ.is_empty() {
            wrong.push(format!("{path}: {}", differ.join(", ")));
        }
        // The same steps; a caller's step keeps what it handed on, its parameters and its whole request.
        let Some(mesh) = written.parts.get(path) else { continue };
        let names = |m: &Mesh| {
            m.recipe
                .iter()
                .enumerate()
                .map(|(i, s)| (s.op.clone(), s.name(i)))
                .collect::<Vec<_>>()
        };
        if names(made) != names(mesh) {
            wrong.push(format!("{path}: the steps"));
            continue;
        }
        for (i, (made, kept)) in made.recipe.iter().zip(&mesh.recipe).enumerate() {
            if kept.op != FREEFORM {
                continue;
            }
            let asked = |s: &Step| ["pending", "changed", "why"].map(|key| s.stash.get(key).cloned());
            let same = made.params == kept.params
                && made.output.as_deref() == kept.output.as_deref()
                && asked(made) == asked(kept);
            if !same {
                wrong.push(format!("{path}:{} (output, parameters or request)", kept.name(i)));
            }
        }
    }
    for (name, same) in [
        ("skeleton", read.skeleton == saved.skeleton),
        ("materials", read.materials == saved.materials),
        ("images", read.images == saved.images),
        ("relations", read.relations == saved.relations),
        ("mapping", read.mapping == saved.mapping),
        ("standard", read.standard == saved.standard),
    ] {
        if !same {
            wrong.push(format!("the character's {name}"));
        }
    }
    if wrong.is_empty() {
        Ok(())
    } else {
        Err(refuse("the written recipe file does not read back", &wrong))
    }
}
