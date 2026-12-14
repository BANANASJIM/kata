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

pub(crate) fn legacy() -> Value {
    json!({"basis":"point and polygon IDs only, no material station recorded. Reapply orphaned edits on the named chart"})
}

#[must_use]
pub fn basis(step: &Step, ids: &[u64]) -> Value {
    let by = match step.op.as_str() {
        HAIR_LAYOUT => "lock name, wall, rail segment, normalized u across and v within segment",
        GARMENT_DRAPE => "panel name, wall, normalized material u and v",
        _ => return Value::Null,
    };
    let selected = ids.iter().copied().collect::<BTreeSet<_>>();
    let mut points = Vec::new();
    if let Ok(Some(grids)) = grids(step) {
        for station in grids.iter().flat_map(Grid::samples) {
            let id = station.id();
            if selected.contains(&id) {
                points.push(json!({"id":id,"station":station}));
            }
        }
    }
    json!({"basis":by,"points":points})
}
