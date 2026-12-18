//! The other systems that touch a part besides surface connections and covers, listed in one
//! query: a bound layer, anchors recorded on an attached surface, rigid attachments to a joint,
//! and the joint poses that move it directly. A layer and a connection or cover on one part both
//! move its points and the motions add; Kata keeps that and says so.
use crate::recipe::replay::Replayed;
use crate::recipe::{JOINT_POSE, LAYER_BIND};
use kata_connections::rewrite_cancelled;
use kata_model::{Mesh, PartTree, SemanticPath};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

/// Each row names its system. `path` is the part it concerns and `driver` the part it reads:
/// the layer's driver or the attached surface. Joint rows name the joint and the part hosting the
/// pose step in `host`. `latest` marks the most recent joint pose.
pub fn rows(tree: &PartTree, path: &SemanticPath) -> Vec<Value> {
    let mut rows: Vec<Value> = tree
        .parts
        .iter()
        .flat_map(|(driven, mesh)| systems(tree, driven, mesh))
        .filter(|row| row["path"] == path.as_str() || row["driver"] == path.as_str())
        .collect();
    rows.extend(
        tree.relations
            .rigid_attachments
            .iter()
            .filter(|a| a.part == *path)
            .map(|a| json!({"system": "rigid", "path": a.part, "joint": a.joint, "region": a.region})),
    );
    rows.extend(joint_rows(tree).into_iter().filter(|row| row["path"] == path.as_str()));
    rows
}

fn layer(mesh: &Mesh) -> Option<(String, Value)> {
    let (i, step) = mesh.recipe.iter().enumerate().rfind(|(_, s)| s.op == LAYER_BIND)?;
    Some((step.name(i), step.params["layer"]["driver"].clone()))
}

fn systems(tree: &PartTree, driven: &SemanticPath, mesh: &Mesh) -> Vec<Value> {
    let mut rows = Vec::new();
    if let Some((step, driver)) = layer(mesh) {
        rows.push(
            json!({"system": "layer", "path": driven, "step": step, "driver": driver,
            "count": mesh.point_keys().len()}),
        );
    }
    if let Some(anchors) = kata_kernel::surface::anchors(mesh) {
        let surface = tree
            .relations
            .attachments
            .iter()
            .find(|a| a.part == *driven)
            .map(|a| a.surface.as_str());
        // Recorded for settling and offsets; a deform of the surface does not move the part.
        rows.push(
            json!({"system": "surface", "path": driven, "driver": surface, "count": anchors.len(),
            "recorded": true}),
        );
    }
    rows
}

// Every joint pose step that moves parts directly, in recipe order.
fn joint_rows(tree: &PartTree) -> Vec<Value> {
    let mut poses: Vec<_> = tree
        .parts
        .iter()
        .flat_map(|(host, mesh)| {
            mesh.recipe
                .iter()
                .enumerate()
                .filter(|(_, s)| s.op == JOINT_POSE && s.reads.is_empty())
                .map(move |(i, s)| (s.order, host, s.name(i), s))
        })
        .collect();
    poses.sort_by_key(|(order, ..)| *order);
    let latest = poses.len().saturating_sub(1);
    let mut rows = Vec::new();
    for (n, (_, host, step, s)) in poses.into_iter().enumerate() {
        let base = json!({"host": host, "step": step, "latest": n == latest});
        for (joint, paths) in s.params["objects"].as_object().into_iter().flatten() {
            for path in paths.as_array().into_iter().flatten() {
                let mut row = base.clone();
                row["system"] = json!("joint");
                row["path"] = path.clone();
                row["joint"] = json!(joint);
                rows.push(row);
            }
        }
        for path in s.params["skin"].as_array().into_iter().flatten() {
            let mut row = base.clone();
            row["system"] = json!("skin");
            row["path"] = path.clone();
            rows.push(row);
        }
    }
    rows
}

/// One driver of a part's points: what it is, its supports, and per channel the points it moves.
/// The position channel is `None`; an expression channel is its morph name.
struct Driver {
    what: String,
    channels: Vec<(Option<String>, BTreeSet<u64>)>,
}

// The layer moves every point at rest and in each driver morph it inherits.
fn layer_driver(tree: &PartTree, mesh: &Mesh) -> Option<Driver> {
    let (i, step) = mesh.recipe.iter().enumerate().rfind(|(_, s)| s.op == LAYER_BIND)?;
    let driver = step.params["layer"]["driver"].as_str()?;
    let all: BTreeSet<u64> = mesh.point_keys().iter().copied().collect();
    let listed: Option<Vec<String>> = serde_json::from_value(step.params["layer"]["morphs"].clone()).ok();
    let mut channels = vec![(None, all.clone())];
    for (name, _) in &tree.parts.get(&crate::parse(driver).ok()?)?.morphs {
        if listed.as_ref().is_none_or(|names| names.contains(name)) {
            channels.push((Some(name.clone()), all.clone()));
        }
    }
    Some(Driver {
        what: format!("layer_bind from {driver} ({})", step.name(i)),
        channels,
    })
}

fn connection_drivers(tree: &PartTree, path: &SemanticPath, mesh: &Mesh) -> Vec<Driver> {
    let mut drivers = Vec::new();
    if let Some((_, step, _)) = super::binding(mesh)
        && let Ok(Some(saved)) = super::resolved(step)
    {
        for c in saved.contributions(|s| super::support(tree, path, s)) {
            let mut channels = vec![(None, c.rest.into_iter().collect())];
            channels.extend(
                c.morphs
                    .into_iter()
                    .map(|(name, ids)| (Some(name), ids.into_iter().collect())),
            );
            drivers.push(Driver {
                what: format!("connection {} on {}", c.id, c.support),
                channels,
            });
        }
    }
    for (i, step) in mesh.recipe.iter().enumerate().filter(|(_, s)| s.op == super::COVER) {
        let Ok(moving) = super::cover::moving(tree, mesh, step) else {
            continue;
        };
        let supports: Vec<String> = moving
            .iter()
            .map(|(s, ids)| format!("{s} ({} points)", ids.len()))
            .collect();
        if !supports.is_empty() {
            drivers.push(Driver {
                what: format!("the cover ({}) on {}", step.name(i), supports.join(", ")),
                channels: vec![(None, moving.into_values().flatten().collect())],
            });
        }
    }
    drivers
}

/// Warnings for a part moved by a layer and by its own active connections or cover on the same
/// points in the same channel: the motions add. Support-only, paused and empty relations do not count.
/// With `selection`, only the selected points count.
pub fn stacked(tree: &PartTree, path: &SemanticPath, selection: Option<&BTreeSet<u64>>) -> Vec<String> {
    let Some(mesh) = tree.parts.get(path) else {
        return Vec::new();
    };
    let Some(layer) = layer_driver(tree, mesh) else {
        return Vec::new();
    };
    let mut warnings = Vec::new();
    for other in connection_drivers(tree, path, mesh) {
        for (channel, points) in &other.channels {
            let Some((_, layered)) = layer.channels.iter().find(|(c, _)| c == channel) else {
                continue;
            };
            let shared = points
                .intersection(layered)
                .filter(|id| selection.is_none_or(|ids| ids.contains(id)))
                .count();
            if shared == 0 {
                continue;
            }
            let channel = channel
                .as_ref()
                .map_or_else(|| "position".to_owned(), |m| format!("expression {m}"));
            warnings.push(format!(
                "{path}: {} and {} both move {shared} {} in {channel}; the motions add. Keep both, or stop one: \
                 pause the connection or cover with edit_connection, or make {path} again from its own geometry \
                 (for example with freeform) and bind only what it should follow. To follow only part of a \
                 support's motion, give the connection a weight.",
                layer.what,
                other.what,
                if shared == 1 { "point" } else { "points" }
            ));
        }
    }
    warnings
}

/// A slide's warning that it removes motion along its support's normal names the part's earlier
/// steps only generically. Here the earlier steps of the part that ran again in this replay and
/// move a row's sliding points (`point_ids`) along the support's normal there (`normals`) are its
/// `earlier_candidates`. Steps keep no record of what they did when the slide's reference was
/// taken, so the size of their motion names nothing. A candidate is named, in `earlier_steps` and
/// as described in `earlier_drivers`, only when its change is known: the step this replay's
/// revision changed, or a layer that ran again with no revision elsewhere than in its driver.
/// Otherwise the warning keeps the generic wording. The warnings are written again from the rows.
pub fn name_earlier_steps(mesh: &Mesh, path: &SemanticPath, notes: &mut Value, report: &Replayed) {
    let Some(rows) = notes.get_mut("slide_cancelled").and_then(Value::as_array_mut) else {
        return;
    };
    // While replaying, the part's recipe holds only the steps before the connection step.
    let bound = super::binding(mesh).map_or(mesh.recipe.len(), |(i, _, _)| i);
    let recipe = &mesh.recipe[..bound];
    for row in rows.iter_mut().filter(|r| r["from_earlier_steps"] == true) {
        let normals: BTreeMap<u64, glam::DVec3> = row["point_ids"]
            .as_array()
            .into_iter()
            .flatten()
            .zip(row["normals"].as_array().into_iter().flatten())
            .filter_map(|(id, n)| {
                Some((
                    id.as_u64()?,
                    glam::DVec3::from(serde_json::from_value::<[f64; 3]>(n.clone()).ok()?),
                ))
            })
            .collect();
        let rebuilt = &report.rebuilt;
        let (mut candidates, mut steps, mut drivers) = (Vec::new(), Vec::new(), Vec::new());
        for (i, step) in recipe.iter().enumerate() {
            let name = step.name(i);
            let key = format!("{path}:{name}");
            if !rebuilt.contains(&key) {
                continue;
            }
            // What the step does to the points along the normal: its input against the next
            // step's input (the part as it stands, for the last).
            let after = recipe.get(i + 1).map_or(Some(mesh), |next| next.before.as_deref());
            let along = step
                .before
                .as_deref()
                .zip(after)
                .map_or(0., |(a, b)| along_normal(a, b, &normals));
            if along <= 1e-6 {
                continue;
            }
            candidates.push(name.clone());
            let layer = step.params["layer"]["driver"]
                .as_str()
                .filter(|_| step.op == LAYER_BIND);
            // Known to have changed: the revised step, or a layer that ran again when no step of
            // another part than its driver was revised (its driver moved).
            let changed = report.revised.as_deref() == Some(key.as_str())
                || layer.is_some_and(|driver| {
                    report
                        .revised
                        .as_deref()
                        .is_none_or(|r| r.starts_with(&format!("{driver}:")))
                });
            if changed {
                drivers.push(layer.map_or_else(|| name.clone(), |driver| format!("layer_bind from {driver} ({name})")));
                steps.push(name);
            }
        }
        if !candidates.is_empty() {
            row["earlier_candidates"] = json!(candidates);
        }
        if !steps.is_empty() {
            row["earlier_steps"] = json!(steps);
            row["earlier_drivers"] = json!(drivers);
        }
    }
    rewrite_cancelled(notes);
}

// The most any of the points moved along its normal between two states of a part.
fn along_normal(before: &Mesh, after: &Mesh, normals: &BTreeMap<u64, glam::DVec3>) -> f64 {
    let at = |mesh: &Mesh| -> BTreeMap<u64, glam::DVec3> {
        mesh.point_keys()
            .iter()
            .zip(mesh.positions.iter())
            .filter(|(id, _)| normals.contains_key(id))
            .map(|(&id, &p)| (id, glam::Vec3::from(p).as_dvec3()))
            .collect()
    };
    let (a, b) = (at(before), at(after));
    normals
        .iter()
        .filter_map(|(id, n)| a.get(id).zip(b.get(id)).map(|(a, b)| (*b - *a).dot(*n).abs()))
        .fold(0., f64::max)
}
