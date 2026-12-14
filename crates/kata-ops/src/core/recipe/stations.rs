//! The same sampling metadata drives edit receipts and revision plans, without draping or baking hair.
use std::collections::BTreeSet;

use kata_garment::drape::Draft;
use kata_hair::sheet::Style;
use kata_lib::panels::station::{Grid, Station};
use kata_model::Step;
use serde_json::{Value, json};

use super::{GARMENT_DRAPE, HAIR_LAYOUT};
use crate::{Error, input, typed};

pub fn grids(step: &Step) -> Result<Option<Vec<Grid>>, Error> {
    match step.op.as_str() {
        HAIR_LAYOUT => {
            let mut style: Style = typed("style", &step.params["style"])?;
            style.resolve().map_err(input)?;
            Ok(Some(style.grids().collect()))
        }
        GARMENT_DRAPE => typed::<Draft>("pattern", &step.params["pattern"])?
            .grids()
            .map_err(input),
        _ => Ok(None),
    }
}

pub fn survivors(grids: &[Grid], step: &Step) -> Result<Option<BTreeSet<u64>>, Error> {
    let Some(points) = step.stash["transfer"]["points"].as_array() else {
        // Older layouts used row IDs, which match neither named samples nor their polygons.
        return Ok((step.op == super::edit::EDIT).then(BTreeSet::new));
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
    if step.op == super::edit::EDIT && transfer["points"].as_array().map_or(0, Vec::len) < ids.len() {
        transfer["recovery"] = json!(
            "Missing material stations. Rebuild from the original panel or hair recipe, then reapply orphaned offsets at the intended named samples with Part.replace(positions=...) and Character.with_part. See orphans for old IDs, positions and world offsets in meters."
        );
    } else if transfer.get("panel_resolution").is_none()
        && transfer["points"]
            .as_array()
            .is_some_and(|rows| rows.first().is_some_and(|row| row["station"].get("segment").is_none()))
    {
        transfer["recovery"] = json!(
            "This layer has panel stations but no source resolution. Only matching points move. For a continuous stroke on a denser panel, rebuild the original drape and reapply the stroke with Part.replace before refining."
        );
    }
    Some(transfer)
}

#[must_use]
pub fn basis(step: &Step, ids: &[u64]) -> Value {
    let by = match step.op.as_str() {
        HAIR_LAYOUT => "lock name, wall, rail segment, normalized u across and v within segment",
        GARMENT_DRAPE => "panel name, wall, normalized material u and v",
        _ => return Value::Null,
    };
    let selected = ids.iter().copied().collect::<BTreeSet<_>>();
    let mut transfer = json!({"basis":by});
    let mut points = Vec::new();
    if let Ok(Some(grids)) = grids(step) {
        if step.op == GARMENT_DRAPE {
            for grid in &grids {
                transfer["panel_resolution"][grid.name.as_str()] = json!([grid.steps + 1, grid.columns]);
            }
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
