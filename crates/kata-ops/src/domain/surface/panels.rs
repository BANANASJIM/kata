//! Where a picked point lies on sewn panels.
use kata_lib::panels::{Chart, exterior};
use kata_model::Step;
use serde_json::{Value, json};

use crate::recipe::picked::Picked;
use crate::recipe::stations::place;

fn array(value: &Value) -> &[Value] {
    value.as_array().map_or(&[], Vec::as_slice)
}

pub(super) fn describe(picked: &Picked, step: &Step, _: &mut Value) -> Option<Value> {
    let mesh = &picked.tree.parts[picked.path];
    let pattern = &step.params["pattern"];
    let mut panels: Vec<_> = pattern["panels"].as_object()?.iter().collect();
    panels.sort_by_key(|&(name, _)| name);
    let mut start = 0;
    let mut grids = Vec::new();
    for (name, panel) in panels {
        let rows = array(&panel["rows"]);
        let columns = rows.first().map_or(2, |row| array(row).len());
        let chart = Chart {
            start,
            rows: rows.len().max(array(&panel["band"]["points"]).len()),
            columns: panel["columns"]
                .as_u64()
                .map_or(Some(columns), |n| usize::try_from(n).ok())?,
        };
        start += chart.rows * chart.columns;
        grids.push(chart.grid(name.parse().ok()?).ok()?);
    }
    // A pattern another version laid out differently says nothing about these points.
    if exterior(mesh, u32::try_from(mesh.positions.len() - 1).ok()?) + 1 != start {
        return None;
    }
    let corners = mesh.indices[picked.anchor.face as usize].map(|v| exterior(mesh, v));
    let (grid, rc) = place(&grids, corners, picked.anchor.barycentric)?;
    let name = grid.name.as_str();
    if picked.region() != name {
        return None;
    }
    let panel = &pattern["panels"][name];
    let seams = array(&pattern["seams"]).iter().enumerate();
    let seams: Vec<_> = seams
        .filter_map(|(i, pair)| array(pair).iter().any(|edge| edge["panel"] == name).then_some(i))
        .collect();
    let field = if array(&panel["rows"]).is_empty() {
        "band.points"
    } else {
        "rows"
    };
    Some(json!({"panel":name,"grid_rc":rc,"seams":seams,"field":field,"resampled":!panel["columns"].is_null()}))
}
