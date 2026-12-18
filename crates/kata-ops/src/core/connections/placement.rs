//! Attachments and coverage are two proposals for the same placement. Both
//! solvers must start at the same input, including on a partial selection.
use super::{COVER, cover, follow, is_link};
use crate::recipe::edit;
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

/// Only the last solve for each reader contributes diagnostics to a revision.
/// Prefix and support meshes share their immutable arrays with the replay.
#[derive(Clone, Debug, Default)]
pub enum Measurements {
    #[default]
    Now,
    Skip,
    Later(std::collections::BTreeMap<SemanticPath, (PartTree, Vec<Arc<Step>>)>),
}

impl Measurements {
    fn schedule(&mut self, tree: &PartTree, path: &SemanticPath, context: &[Arc<Step>]) {
        let mesh = &tree.parts[path];
        let i = mesh.recipe.len();
        if let Self::Later(pending) = self
            && context[i..].iter().any(|s| s.op == COVER)
            && !mesh.recipe.iter().any(|s| is_link(s) && !replay::passes(s))
        {
            pending.insert(path.clone(), (tree.clone(), context.to_vec()));
        }
    }
}

pub fn measure(report: &mut Replayed) -> Result<(), Error> {
    let Measurements::Later(pending) = std::mem::take(&mut report.measurements) else {
        return Ok(());
    };
    for (path, (input, context)) in pending {
        let i = input.parts[&path].recipe.len();
        let step = &context[i];
        let rule = replay::available(step).expect("replayed binding");
        let name = format!("{path}:{}", step.name(i));
        report.notes.remove(&name);
        let ran = run_link(&input, &path, step, rule, &context, report)?;
        report.notes.insert(name, ran.notes);
    }
    Ok(())
}

pub fn run_link(
    tree: &PartTree,
    path: &SemanticPath,
    step: &Step,
    rule: &Replay,
    context: &[Arc<Step>],
    report: &mut Replayed,
) -> Result<Ran, Error> {
    let mut ran = place_link(tree, path, step, rule, context, report)?;
    held(tree, path, (step, rule), context, report, &mut ran)?;
    Ok(ran)
}

/// Writes `slide_cancelled` for the part's explicit link: for each sliding connection the
/// placement uses, how far it holds its points, along the support normal, from where the same
/// part without it is placed now (the same steps, other connections, cover and meets; a fit
/// without a primary when it was the primary). Measured by placing that part, nothing stored.
fn held(
    tree: &PartTree,
    path: &SemanticPath,
    (step, rule): (&Step, &Replay),
    context: &[Arc<Step>],
    report: &mut Replayed,
    ran: &mut Ran,
) -> Result<(), Error> {
    let mesh = &tree.parts[path];
    let i = mesh.recipe.len();
    // Where each sliding point landed in this placement, for this measure only.
    let own = ran.notes.as_object_mut().and_then(|n| n.remove("slide_landings"));
    if mesh.recipe.iter().any(|s| is_link(s) && !replay::passes(s)) {
        return Ok(());
    }
    // The explicit link is this step, or, when this step is the cover, the link after it.
    let (at, link) = if step.op == COVER {
        let Some((j, peer)) = context
            .iter()
            .enumerate()
            .skip(i + 1)
            .find(|(_, s)| is_link(s) && s.op != COVER)
        else {
            return Ok(());
        };
        (j, peer.as_ref())
    } else {
        (i, step)
    };
    let Some(adapter) = replay::available(link).and_then(|r| r.connections) else {
        return Ok(());
    };
    let saved = (adapter.load)(&link.stash).map_err(input)?;
    let slides = follow::used_slides(mesh, saved.slide_connections())?;
    let lookup = edit::rows_by_id(mesh);
    let resolve = |s: &str| super::support(tree, path, s);
    let landings = if step.op == COVER {
        report
            .notes
            .get_mut(&format!("{path}:{}", link.name(at)))
            .and_then(|n| n.as_object_mut())
            .and_then(|n| n.remove("slide_landings"))
    } else {
        own
    }
    .unwrap_or_else(|| json!({}));
    let mut rows = Vec::new();
    for id in slides {
        let mut twin = link.clone();
        super::store(&mut twin, &saved.without(&id).map_err(input)?);
        let twin = Arc::new(twin);
        let mut steps = context.to_vec();
        steps[at] = twin.clone();
        let refit = follow::without_primary(tree, path, &id)?;
        let view = refit.as_ref().unwrap_or(tree);
        let mut scratch = report.clone();
        let this = if step.op == COVER { step } else { twin.as_ref() };
        let unslid = place_link(view, path, this, rule, &steps, &mut scratch)?;
        if let Some(row) = saved
            .held(&id, (mesh, &ran.mesh, &unslid.mesh), (&lookup, &landings), resolve)
            .map_err(input)?
        {
            rows.push(row);
        }
    }
    let write = |notes: &mut serde_json::Value, report: &Replayed| {
        if !notes.is_object() {
            *notes = json!({});
        }
        notes["slide_cancelled"] = json!(rows);
        super::drivers::name_earlier_steps(mesh, path, notes, report);
    };
    if step.op == COVER {
        let name = format!("{path}:{}", link.name(at));
        let mut notes = report.notes.remove(&name).unwrap_or_else(|| json!({}));
        write(&mut notes, report);
        report.notes.insert(name, notes);
    } else {
        write(&mut ran.notes, report);
    }
    Ok(())
}

fn place_link(
    tree: &PartTree,
    path: &SemanticPath,
    step: &Step,
    rule: &Replay,
    context: &[Arc<Step>],
    report: &mut Replayed,
) -> Result<Ran, Error> {
    let mesh = &tree.parts[path];
    let i = mesh.recipe.len();
    let quick = !matches!(report.measurements, Measurements::Now);
    let solve = |rule: &Replay| {
        if quick {
            rule.unmeasured.unwrap_or(rule.run)
        } else {
            rule.run
        }
    };
    report.measurements.schedule(tree, path, context);
    if mesh.recipe.iter().any(|s| is_link(s) && !replay::passes(s)) {
        // A second attachment can be installed after the first has
        // already moved the part. Its capture describes this visible pose.
        if !report.notes.contains_key(&format!("{path}:{}", step.name(i))) {
            let mut captured = (rule.run)(tree, path, step)?;
            captured.mesh = mesh.clone();
            super::relate(step, &mut captured)?;
            return Ok(captured);
        }
        return Ok(Ran::from(mesh.clone()));
    }
    let Some((j, peer)) = context
        .iter()
        .enumerate()
        .skip(i + 1)
        .find(|(_, s)| is_link(s) && !replay::passes(s))
    else {
        let mut ran = solve(rule)(tree, path, step)?;
        let followed = ran.mesh.clone();
        follow::constrain(tree, path, step, rule, &mut ran, None)?;
        super::relate(step, &mut ran)?;
        follow::measure(tree, path, (step, rule), &mut ran, &followed, None)?;
        return Ok(ran);
    };
    combine(tree, path, (step, rule), (j, peer), report)
}

/// An explicit attachment and a cover on one part solve one placement together.
fn combine(
    tree: &PartTree,
    path: &SemanticPath,
    (step, rule): (&Step, &Replay),
    (j, peer): (usize, &Arc<Step>),
    report: &mut Replayed,
) -> Result<Ran, Error> {
    let mesh = &tree.parts[path];
    let quick = !matches!(report.measurements, Measurements::Now);
    let solve = |rule: &Replay| {
        if quick {
            rule.unmeasured.unwrap_or(rule.run)
        } else {
            rule.run
        }
    };
    let peer_rule = replay::available(peer).ok_or_else(|| input("unavailable attachment"))?;
    let (link, lr, surface, sr) = if step.op == COVER {
        (peer.as_ref(), peer_rule, step, rule)
    } else {
        (step, rule, peer.as_ref(), peer_rule)
    };
    let mut attachment = (lr.run)(tree, path, link)?;
    let mut covered = solve(sr)(tree, path, surface)?;
    let adapter = lr.connections.ok_or_else(|| input("expected one explicit binding"))?;
    let saved = (adapter.load)(&link.stash).map_err(input)?;
    let explicit = saved.active_ids();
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
    let placed = keys
        .iter()
        .enumerate()
        .filter(|(_, id)| sites.contains(id))
        .map(|(i, _)| at(i).distance(glam::Vec3::from(attachment.mesh.positions[i])))
        .fold(0f32, f32::max);
    super::relate(link, &mut attachment)?;
    let extra = follow::coverage(mesh, &covered.mesh, &remaining);
    follow::measure(tree, path, (link, lr), &mut attachment, &covered.mesh, Some(extra))?;
    let miss = keys
        .iter()
        .enumerate()
        .filter(|(_, id)| sites.contains(id))
        .map(|(i, _)| at(i).distance(glam::Vec3::from(attachment.mesh.positions[i])))
        .fold(0f32, f32::max);
    let skipped = sites.len() - remaining.len();
    covered.notes["suppressed"] = json!(skipped);
    covered.notes["miss_m"] = json!({COVER:miss});
    covered.notes["placed_miss_m"] = json!({COVER:placed});
    if miss > 4. * f32::EPSILON && !covered.notes["warnings"].is_array() {
        covered.notes["warnings"] = json!([]);
    }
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
