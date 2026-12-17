//! Replacing a generator preserves its frozen samples before replaying the local edits above it.
use std::sync::Arc;

use glam::Vec3;
use kata_model::{Freeze, Mesh, PartTree, SemanticPath, Step};
use serde_json::{Value, json};

use super::{Replayed, extend};
use crate::recipe::edit;
use crate::{Error, Receipt, input};

/// The generator at the bottom of a part while nothing but hand edits follows it.
#[must_use]
pub fn live(mesh: &Mesh) -> Option<(&Step, &[Arc<Step>])> {
    let (first, rest) = mesh.recipe.split_first()?;
    rest.iter()
        .all(|s| matches!(s.op.as_str(), edit::EDIT | crate::recipe::fields::FIELDS))
        .then_some((first, rest))
}

/// A generator-specific edit must not cache already displaced points and then displace them again.
#[must_use]
pub fn local_edits<'a>(mesh: &'a Mesh, generator: &str) -> &'a [Arc<Step>] {
    live(mesh)
        .filter(|(first, _)| first.op == generator)
        .map_or(&[], |(_, edits)| edits)
}

pub(super) fn hold(mesh: &mut Mesh, output: &Mesh, step: &Step) -> Result<Value, Error> {
    let edit::Frozen { ids, all, joins } = edit::frozen(output, step)?;
    let mut seam = edit::hold(mesh, output, &ids, step)?;
    if all && seam["held"] != ids.len() {
        return Err(input(format!(
            "only {} of {} frozen samples remain. Restore their sampling or use revise(..., freeze=False) before changing topology",
            seam["held"],
            ids.len()
        )));
    }
    if !joins.is_empty() {
        let rows = edit::rows_by_id(mesh);
        let at = |id| Vec3::from(mesh.positions[rows[&id][0]]);
        let gap = joins.iter().map(|&[a, b]| at(a).distance(at(b))).fold(0., f32::max);
        if seam["seam_m"].as_f64().is_some_and(|jump| f64::from(gap) > jump) {
            seam["seam_m"] = json!(gap);
        }
    }
    Ok(seam)
}

pub fn reapply(
    mut tree: PartTree,
    path: &SemanticPath,
    previous: &Mesh,
    edits: &[Arc<Step>],
    receipt: &mut Receipt,
) -> Result<PartTree, Error> {
    let mut report = Replayed::default();
    let mesh = tree.parts.get_mut(path).expect("new generator");
    let mut source = mesh.recipe[0].as_ref().clone();
    if let Some(old) = previous.recipe.first().filter(|old| old.op == source.op) {
        source.id.clone_from(&old.id);
        source.freeze.clone_from(&old.freeze);
        if let Some(output) = &old.output
            && !source.freeze.is_off()
        {
            let name = format!("{path}:{}", source.name(0));
            if source.freeze == Freeze::Whole(true) {
                *mesh = output.as_ref().clone();
                report.kept.push(name.clone());
                receipt.warnings.push(format!(
                    "{name} is frozen. Use revise(..., freeze=False) to apply its updated controls"
                ));
            } else {
                let seam = hold(mesh, output, &source).map_err(|e| input(format!("{name}: {e}")))?;
                report.notes.insert(name, json!({"frozen":seam}));
            }
            source.output = Some(Arc::new(mesh.bare()));
        }
        mesh.recipe = vec![Arc::new(source)];
    }
    if edits.is_empty() && report.notes.is_empty() && report.kept.is_empty() {
        return Ok(tree);
    }
    let tree = extend(tree, path, edits, &mut report)?;
    report.annotate(receipt);
    Ok(tree)
}
