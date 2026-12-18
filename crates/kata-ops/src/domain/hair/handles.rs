//! Hair controls near a picked point, and the samples a frozen lock keeps.
use glam::{Mat4, Vec3};
use kata_hair::sheet::Style;
use kata_kernel::spec::point;
use kata_lib::panels::station::Grid;
use kata_model::{Freeze, Step};
use serde_json::{Value, json};

use crate::recipe::edit::Frozen;
use crate::recipe::picked::Picked;
use crate::recipe::replay;
use crate::recipe::stations::{Charts, place};
use crate::{Error, input, typed};

pub(super) const CHARTS: Charts = Charts {
    basis: |_| Some("lock name, wall, rail segment, normalized u across and v within segment"),
    grids: |step| Ok(Some(style(step)?.grids().collect())),
};

fn style(step: &Step) -> Result<Style, Error> {
    let mut style: Style = typed("style", &step.params["style"])?;
    style.resolve().map_err(input)?;
    Ok(style)
}

pub(super) fn freezes(step: &Step, mut frozen: Frozen) -> Result<Frozen, Error> {
    let style = style(step)?;
    // At a collapsed tip, some rail samples have no incident face in the region.
    if let Freeze::Region { region } = &step.freeze {
        let mut lock = style.grids().filter(|grid| grid.name.as_str() == region).peekable();
        if lock.peek().is_none() {
            return Err(input(format!(
                "frozen lock {region} is missing. Restore it or use revise(..., freeze=False) before removing it"
            )));
        }
        for grid in lock {
            frozen.ids.extend(grid.samples().map(|s| s.id()));
        }
    }
    Ok(Frozen {
        all: true,
        joins: style.joins(),
        ..frozen
    })
}

pub(super) fn card(picked: &Picked, step: &Step) -> Value {
    let name = picked.region();
    let guide = &step.params["group"]["guides"][name];
    json!({"guide":name,"points":guide["points"],"width":guide["width"]})
}

pub(super) fn describe(picked: &Picked, step: &Step, out: &mut Value) -> Value {
    let live = replay::live(&picked.tree.parts[picked.path]).is_some();
    out["layout_live"] = json!(live);
    out["skin_override"] = json!(step.params["skin_override"] == true);
    let grab = picked.grab.filter(|_| live);
    let handles = style(step).and_then(|style| {
        let grids: Vec<Grid> = style.grids().collect();
        lock(picked, &grids, &step.params["style"], grab, out)
    });
    handles.unwrap_or_else(|reason| json!({"unknown":reason.to_string()}))
}

fn array(value: &Value) -> &[Value] {
    value.as_array().map_or(&[], Vec::as_slice)
}

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation
)]
/// The lock under the pick, or null where the pick is on no lock of its regions.
fn lock(picked: &Picked, grids: &[Grid], style: &Value, grab: Option<Vec3>, out: &mut Value) -> Result<Value, Error> {
    let Picked { tree, anchor, .. } = *picked;
    let corners = tree.parts[picked.path].indices[anchor.face as usize].map(|v| v as usize);
    let Some((grid, [row, col])) = place(grids, corners, anchor.barycentric) else {
        return Ok(Value::Null);
    };
    let id = grid.name.as_str();
    if !picked.regions.contains(&id) {
        return Ok(Value::Null);
    }
    let rail = &style["locks"][id];
    let n = array(&rail["left"]).len();
    let t = row / f32::from(grid.steps);
    let u = col / f32::from(grid.columns - 1);
    let index = (t.round() as usize).min(n);
    let edge = if index == n {
        "tip"
    } else if u < 0.5 {
        "left"
    } else {
        "right"
    };
    let forks: Vec<_> = array(&style["forks"])
        .iter()
        .filter(|f| f[0] == id || f[1] == id)
        .collect();
    let value = if index == n { &rail["tip"] } else { &rail[edge][index] };
    if let Some(grab) = grab {
        let bind = if let Some(name) = style["head"].as_str() {
            let rig = tree
                .skeleton
                .as_ref()
                .ok_or_else(|| input("the hair names a head joint but the character has no skeleton"))?;
            let joint = rig
                .index(name)
                .ok_or_else(|| input(format!("no head joint {name}, name a joint in the skeleton")))?;
            kata_kernel::matrix(&rig.inverse_binds[joint])
        } else {
            Mat4::IDENTITY
        };
        let mut local = bind.transform_vector3(grab);
        if index == 0 {
            let radii: [f32; 3] = typed("scalp radii", &style["scalp"]["radii"])?;
            local /= Vec3::from(radii);
        }
        if local.is_finite() {
            let mut edit = json!({"id":id,"delta":{(edge):local.to_array()}});
            if index != n {
                edit["range"] = json!([index, index]);
            }
            propose(picked, &json!({"edits":[edit]}), out);
        }
    }
    Ok(json!({"lock":id, "wall":grid.wall,
                "thickness":rail["thickness"].as_f64().unwrap_or(0.),
                "tip_span":rail.get("tip_span").cloned().unwrap_or_else(|| json!([0.,0.,0.])),
                "across":u,"control":t,"interval":[t.floor(),t.ceil().min(n as f32)],
                "edge":edge,"index":index,"value":value,"tip_index":n,"forks":forks,"head":style["head"],"frozen":rail["frozen"]}))
}

// Replaying the proposal accounts for forks and for hand offsets rotating with their local frames.
fn propose(picked: &Picked, batch: &Value, out: &mut Value) {
    let Picked { tree, path, anchor, .. } = *picked;
    let mesh = &tree.parts[path];
    let response = super::edit(tree, path.as_str(), batch).and_then(|edit| {
        let built = &edit.value.parts[path];
        if built.point_keys() != mesh.point_keys() {
            return Err(input(
                "hair_edit would replace the point IDs. Use kata.sculpt(character, name='lift', **hit['sculpt']) to preserve hand edits",
            ));
        }
        Ok(point(mesh, &built.positions, anchor) - point(mesh, &mesh.positions, anchor))
    });
    out["hair_response"] = match response {
        Ok(delta) => {
            out["hair_edit"] = json!({"path":path,"batch":batch});
            json!({"bind_delta_m":delta.to_array(),"distance_m":delta.length()})
        }
        Err(reason) => json!({"unknown":reason.to_string()}),
    };
}
