//! Named sample grids carry hand edits, freezes and picks to another density of the same generator.
use std::collections::{BTreeSet, HashSet};
use std::sync::Arc;

use kata_lib::panels::station::{Grid, Station, locate};
use kata_model::{Mesh, Step};
use serde_json::{Value, json};

use super::replay;
use crate::{Error, typed};

/// How a generator's points lie on named grids.
#[derive(Clone, Copy)]
pub struct Charts {
    /// What names a point, or None for a step that recorded no grids.
    pub basis: fn(&Step) -> Option<&'static str>,
    /// The grids in vertex order, or None when the step alone does not settle them, so plans
    /// need no replay.
    pub grids: fn(&Step) -> Result<Option<Vec<Grid>>, Error>,
}

fn basis_of(step: &Step) -> Option<&'static str> {
    replay::of(&step.op)?.charts.and_then(|charts| (charts.basis)(step))
}

/// The step whose grids the part's points lie on.
pub fn source(steps: &[Arc<Step>]) -> Option<&Step> {
    steps
        .iter()
        .rev()
        .map(AsRef::as_ref)
        .find(|step| basis_of(step).is_some())
}

pub fn grids(step: &Step) -> Result<Option<Vec<Grid>>, Error> {
    match replay::of(&step.op).and_then(|replay| replay.charts) {
        Some(charts) if (charts.basis)(step).is_some() => (charts.grids)(step),
        _ => Ok(None),
    }
}

fn stations(grids: &[Grid]) -> Vec<u64> {
    grids.iter().flat_map(Grid::samples).map(|s| s.id()).collect()
}

/// Whether a part lists its samples in grid order. A generator may merge coincident ones, such as a ring's seam, which
/// then share the first one's ID. A caller may have reordered, welded or cut the part since.
fn ordered(made: &[u64], stations: &[u64]) -> bool {
    let mut seen = HashSet::new();
    made.len() == stations.len()
        && made.iter().zip(stations).all(|(id, station)| {
            seen.insert(station);
            id == station || seen.contains(id)
        })
}

fn made(step: &Step) -> Option<&[u64]> {
    step.output.as_ref()?.point_ids.as_deref()
}

/// Point IDs in grid order.
#[must_use]
pub fn ids(step: &Step, grids: &[Grid]) -> Vec<u64> {
    let stations = stations(grids);
    match made(step) {
        Some(made) if ordered(made, &stations) => made.to_vec(),
        _ => stations,
    }
}

/// The samples a triangle's corners are, in grid order, for a part nothing but hand edits followed.
#[must_use]
pub fn corners(step: &Step, grids: &[Grid], mesh: &Mesh, face: u32) -> Option<[usize; 3]> {
    let vertices = mesh.indices[face as usize].map(|v| v as usize);
    let stations = stations(grids);
    if made(step).is_some_and(|made| ordered(made, &stations)) {
        return Some(vertices);
    }
    let keys = mesh.point_keys();
    let [a, b, c] = vertices.map(|v| stations.iter().position(|id| *id == keys[v]));
    Some([a?, b?, c?])
}

/// The grid a triangle of one of its cells lies in, with the fractional row and column of a point on it.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn place(grids: &[Grid], corners: [usize; 3], weights: [f32; 3]) -> Option<(&Grid, [f32; 2])> {
    let [a, b, c] = corners.map(|corner| locate(grids, corner));
    let found = [a?, b?, c?];
    let grid = found[0].0;
    let one = |k: usize| {
        let at = found.map(|(_, at)| at[k]);
        at.iter()
            .max()
            .zip(at.iter().min())
            .is_some_and(|(high, low)| high - low <= 1)
    };
    if !found.iter().all(|(other, _)| std::ptr::eq(*other, grid)) || !one(0) || !one(1) {
        return None;
    }
    let mean = |k: usize| {
        let pairs = found.iter().zip(weights);
        pairs.fold(0., |sum, ((_, at), weight)| (at[k] as f32).mul_add(weight, sum))
    };
    Some((grid, [mean(0), mean(1)]))
}

pub fn survivors(grids: &[Grid], step: &Step) -> Result<Option<BTreeSet<u64>>, Error> {
    let Some(points) = step.stash["transfer"]["points"].as_array() else {
        // Match by ID alone. Older layouts used row IDs, which no named sample has.
        return Ok((step.op == super::edit::EDIT).then(|| stations(grids).into_iter().collect()));
    };
    if points.len() != step.stash["ids"].as_array().map_or(0, Vec::len) {
        return Ok(None);
    }
    let mut keys = BTreeSet::new();
    for point in points {
        let station: Station = typed("station", &point["station"])?;
        if grids.iter().any(|grid| grid.contains(&station)) {
            keys.insert(station.id());
        }
    }
    Ok(Some(keys))
}

pub fn transfer(step: &Step, sampled: bool) -> Option<Value> {
    let mut transfer = step
        .stash
        .get("transfer")
        .cloned()
        .or_else(|| sampled.then(|| json!({"basis":"point and polygon IDs only, no material station recorded"})))?;
    let ids = step.stash["ids"].as_array()?;
    // A layer that knows its topology still finds its points by ID.
    if step.op == super::edit::EDIT
        && step.stash.get("identity").is_none()
        && transfer["points"].as_array().map_or(0, Vec::len) < ids.len()
    {
        transfer["recovery"] = json!(
            "Missing material stations. Rebuild from the original generator, then reapply orphaned offsets at the intended named samples with Part.replace(positions=...) and Character.with_part. See orphans for old IDs, positions and world offsets in meters."
        );
    } else if transfer.get("panel_resolution").is_none()
        && transfer["points"]
            .as_array()
            .is_some_and(|rows| rows.first().is_some_and(|row| row["station"].get("segment").is_none()))
    {
        transfer["recovery"] = json!(
            "This layer has panel stations but no source resolution. Only matching points move. For a continuous stroke on a denser panel, rebuild the original part and reapply the stroke with Part.replace before refining."
        );
    }
    Some(transfer)
}

#[must_use]
pub fn basis(step: &Step, ids: &[u64]) -> Value {
    let Some(by) = basis_of(step) else {
        return Value::Null;
    };
    let selected = ids.iter().copied().collect::<BTreeSet<_>>();
    let mut transfer = json!({"basis":by});
    let mut points = Vec::new();
    if let Ok(Some(grids)) = grids(step) {
        for grid in grids.iter().filter(|grid| grid.segments.is_none()) {
            transfer["panel_resolution"][grid.name.as_str()] = json!([grid.steps + 1, grid.columns]);
        }
        for station in grids.iter().flat_map(Grid::samples) {
            let id = station.id();
            if selected.contains(&id) {
                points.push(json!({"id":id,"station":station}));
            }
        }
    }
    transfer["points"] = Value::Array(points);
    transfer
}
