//! Named sample grids carry hand edits, freezes and picks to another density of the same generator.
use std::collections::BTreeSet;
use std::sync::Arc;

use kata_lib::panels::station::{Grid, Station, locate};
use kata_model::Step;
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

/// Point IDs in grid order. A generator may merge coincident samples, such as a ring's seam.
pub fn ids(step: &Step, grids: &[Grid]) -> Vec<u64> {
    let ids: Vec<_> = grids.iter().flat_map(Grid::samples).map(|s| s.id()).collect();
    step.output
        .as_ref()
        .and_then(|output| output.point_ids.as_ref())
        .filter(|made| made.len() == ids.len())
        .map_or(ids, |made| made.to_vec())
}

/// The grid all three corners of a picked triangle lie in, with the fractional row and column of the point on it.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn place(grids: &[Grid], corners: [usize; 3], weights: [f32; 3]) -> Option<(&Grid, [f32; 2])> {
    let mut found: Option<&Grid> = None;
    let mut rc = [0., 0.];
    for (vertex, weight) in corners.into_iter().zip(weights) {
        let (grid, at) = locate(grids, vertex)?;
        if found.replace(grid).is_some_and(|other| !std::ptr::eq(other, grid)) {
            return None;
        }
        for (sum, i) in rc.iter_mut().zip(at) {
            *sum = (i as f32).mul_add(weight, *sum);
        }
    }
    Some((found?, rc))
}

pub fn survivors(grids: &[Grid], step: &Step) -> Result<Option<BTreeSet<u64>>, Error> {
    let Some(points) = step.stash["transfer"]["points"].as_array() else {
        // Match by ID alone. Older layouts used row IDs, which no named sample has.
        return Ok((step.op == super::edit::EDIT)
            .then(|| grids.iter().flat_map(Grid::samples).map(|sample| sample.id()).collect()));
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
