//! Attachments and coverage are two proposals for the same placement. Both
//! solvers must start at the same input, including on a partial selection.
use super::{COVER, cover, follow, is_link};
use crate::recipe::replay::{self, Ran, Replay, Replayed};
use crate::{Error, input};
use kata_model::{PartTree, SemanticPath, Step};
use serde_json::json;
use std::{collections::BTreeSet, sync::Arc};

/// Both solvers measure from the input of the first live attachment.
pub fn origin(steps: &[Arc<Step>], index: usize) -> usize {
    steps[..index]
        .iter()
        .position(|s| is_link(s) && !replay::passes(s))
        .unwrap_or(index)
}

pub fn run_link(
    tree: &PartTree,
    path: &SemanticPath,
    step: &Step,
    rule: &Replay,
    context: &[Arc<Step>],
    report: &mut Replayed,
) -> Result<Ran, Error> {
    let mesh = &tree.parts[path];
    let i = mesh.recipe.len();
    if mesh.recipe.iter().any(|s| is_link(s) && !replay::passes(s)) {
        return Ok(Ran::from(mesh.clone()));
    }
    let Some((j, peer)) = context
        .iter()
        .enumerate()
        .skip(i + 1)
        .find(|(_, s)| is_link(s) && !replay::passes(s))
    else {
        let mut ran = (rule.run)(tree, path, step)?;
        follow::constrain(tree, path, step, rule, &mut ran, None)?;
        return Ok(ran);
    };
    let peer_rule = replay::available(peer).ok_or_else(|| input("unavailable attachment"))?;
    let (link, lr, surface, sr) = if step.op == COVER {
        (peer.as_ref(), peer_rule, step, rule)
    } else {
        (step, rule, peer.as_ref(), peer_rule)
    };
    let mut attachment = (lr.run)(tree, path, link)?;
    let mut covered = (sr.run)(tree, path, surface)?;
    let adapter = lr.connections.ok_or_else(|| input("expected one explicit binding"))?;
    let saved = (adapter.load)(&link.stash).map_err(input)?;
    let explicit: BTreeSet<_> = saved
        .list(true)
        .iter()
        .filter(|r| r["paused"] == false)
        .flat_map(|r| {
            r["point_ids"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(serde_json::Value::as_u64)
        })
        .collect();
    let sites = cover::ids(surface);
    let remaining: BTreeSet<_> = sites.difference(&explicit).copied().collect();
    let keys = mesh.point_keys();
    let at = |i: usize| glam::Vec3::from(covered.mesh.positions[i]);
    let extra = follow::coverage(mesh, &covered.mesh, &remaining);
    let delta = |i: usize, p: glam::Vec3| {
        if remaining.contains(&keys[i]) {
            at(i) - p
        } else {
            glam::Vec3::ZERO
        }
    };
    if let Some(m) = kata_kernel::field::displace_mesh(&attachment.mesh, &delta) {
        attachment.mesh = m;
    }
    follow::constrain(tree, path, link, lr, &mut attachment, Some(extra))?;
    let miss = keys
        .iter()
        .enumerate()
        .filter(|(_, id)| sites.contains(id))
        .map(|(i, _)| at(i).distance(glam::Vec3::from(attachment.mesh.positions[i])))
        .fold(0f32, f32::max);
    let skipped = sites.len() - remaining.len();
    covered.notes["suppressed"] = json!(skipped);
    covered.notes["miss_m"] = json!({COVER:miss});
    if let Some(warnings) = covered.notes["warnings"].as_array_mut() {
        if skipped > 0 {
            warnings.push(json!(format!(
                "Combined cover and explicit attachment once. Explicit targets win at {skipped} shared points."
            )));
        }
        if surface.stash.get("origin").is_none() {
            warnings.push(json!("Check for a placement change when updating older files."));
        }
        if miss > 4. * f32::EPSILON {
            warnings.push(json!(format!(
                "Final placement misses cover targets by up to {miss} m."
            )));
        }
    }
    let (own, other) = if step.op == COVER {
        (covered.notes, attachment.notes)
    } else {
        (attachment.notes, covered.notes)
    };
    report.notes.insert(format!("{path}:{}", peer.name(j)), other);
    attachment.notes = own;
    Ok(attachment)
}
