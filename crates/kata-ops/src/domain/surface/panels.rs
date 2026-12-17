//! Where a picked point lies on sewn panels.
use kata_lib::panels::station::Grid;
use kata_lib::panels::{Chart, exterior};
use kata_model::Step;
use serde_json::{Value, json};

use super::Pattern;
use crate::recipe::picked::Picked;
use crate::recipe::stations::place;

pub(super) fn describe(picked: &Picked, step: &Step, _: &mut Value) -> Option<Value> {
    let mesh = &picked.tree.parts[picked.path];
    let pattern: Pattern = crate::typed("pattern", &step.params["pattern"]).ok()?;
    let grids: Vec<Grid> = pattern
        .panels
        .iter()
        .map(|(name, panel)| {
            let rows = panel.rows.as_deref().unwrap_or_default();
            let chart = Chart {
                start: 0,
                rows: panel.band.as_ref().map_or(rows.len(), |band| band.points.len()),
                columns: panel
                    .columns
                    .map_or_else(|| rows.first().map_or(2, Vec::len), usize::from),
            };
            chart.grid(name.clone()).ok()
        })
        .collect::<Option<_>>()?;
    let corners = mesh.indices[picked.anchor.face as usize].map(|v| exterior(mesh, v));
    let (grid, rc) = place(&grids, corners, picked.anchor.barycentric)?;
    let name = &grid.name;
    if picked.region() != name.as_str() {
        return None;
    }
    let panel = &pattern.panels[name];
    let seams = pattern.seams.iter().enumerate();
    let seams: Vec<_> = seams
        .filter_map(|(i, pair)| pair.iter().any(|edge| edge.panel == *name).then_some(i))
        .collect();
    let field = if panel.band.is_some() { "band.points" } else { "rows" };
    Some(json!({"panel":name,"grid_rc":rc,"seams":seams,"field":field,"resampled":panel.columns.is_some()}))
}
