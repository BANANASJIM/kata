//! Source-specific coordinates and callable edit arguments. Geometry remains editable without provenance.
use super::super::Element;
use crate::recipe::{HAIR_LAYOUT, replay};
use glam::{Mat4, Vec3};
use kata_model::{Anchor, Mesh, PartTree, Step};
use serde::Deserialize;
use serde_json::{Value, json};

fn array(value: &Value) -> &[Value] {
    value.as_array().map_or(&[], Vec::as_slice)
}

fn entries(value: &Value) -> impl Iterator<Item = (&str, &Value)> {
    value.as_object().into_iter().flatten().map(|(k, v)| (k.as_str(), v))
}

fn eye(params: &Value, region: &str) -> Value {
    let role = region.rsplit('.').next().unwrap_or_default();
    let (group, keys): (&str, &[&str]) = match role {
        "iris" => (
            "optics",
            &[
                "iris_width",
                "iris_height",
                "iris_depth",
                "iris_out",
                "iris_up",
                "iris_wrap",
                "concavity",
            ],
        ),
        "pupil" => (
            "optics",
            &[
                "pupil_width",
                "pupil_height",
                "pupil_taper",
                "iris_out",
                "iris_up",
                "iris_depth",
            ],
        ),
        "highlight" => ("optics", &["glints", "glint_lift", "iris_out", "iris_up", "iris_depth"]),
        "lashes" => ("ink", &["liner", "lower_liner", "wing", "lash_reveal"]),
        "line" => ("ink", &["fold_gap", "fold_width", "liner"]),
        _ => (
            "socket",
            &["sclera_depth", "sclera_bulge", "lid_depth", "lid_inset", "lid_shadow"],
        ),
    };
    let design: serde_json::Map<_, _> = keys
        .iter()
        .filter_map(|&k| Some((k.to_owned(), params["design"].get(k)?.clone())))
        .collect();
    json!({"layer":region, "group":group, "design":design,"shared":"both eyes"})
}

fn garment(pattern: &Value, name: &str, uv: Option<[f32; 2]>) -> Value {
    let panel = &pattern["panels"][name];
    let interfaces: Vec<_> = entries(&pattern["interfaces"])
        .filter_map(|(id, v)| {
            (v["perimeter"]["panel"] == name || array(&v["edges"]).iter().any(|e| e["panel"] == name)).then_some(id)
        })
        .collect();
    let seams: Vec<_> = entries(&pattern["seams"])
        .filter_map(|(id, pair)| {
            array(pair)
                .iter()
                .any(|side| interfaces.iter().any(|&i| side == i))
                .then_some(id)
        })
        .collect();
    let folds: Vec<_> = entries(&pattern["folds"])
        .filter_map(|(id, f)| (f["panel"] == name).then_some(id))
        .collect();
    let pins: Vec<_> = array(&pattern["pins"])
        .iter()
        .filter(|id| interfaces.iter().any(|&i| *id == i))
        .collect();
    let [u0, v0, u1, v1] = serde_json::from_value::<[f32; 4]>(panel["uv"].clone()).unwrap_or([0., 0., 1., 1.]);
    let local = uv.and_then(|[u, v]| {
        let p = [(u - u0) / (u1 - u0), (v - v0) / (v1 - v0)];
        p.into_iter().all(f32::is_finite).then_some(p)
    });
    let mut active = serde_json::Map::new();
    if let Some(at) = local {
        for &id in &folds {
            if let Ok(fold) = kata_garment::drape::Fold::deserialize(&pattern["folds"][id]) {
                let weight = fold.weight(at);
                if weight > 0. {
                    active.insert(
                        id.to_owned(),
                        json!({"weight":weight,"depth":fold.depth,"post":fold.post,"angle":fold.angle}),
                    );
                }
            }
        }
    }
    json!({"panel":name, "panel_uv":local, "active_folds":active, "interfaces":interfaces,"seams":seams,"folds":folds,"pins":pins,
        "panel_pins":panel["pins"], "fabric":panel["fabric"], "local":{"panel":name}})
}

// Use the generator's chart order. A collapsed tip can drop faces; interpolating face numbers or
// assuming the first used vertex is the start of the chart gives the wrong rail.
#[allow(clippy::cast_precision_loss)]
fn grid(mesh: &Mesh, anchor: Anchor, start: usize, columns: usize) -> Option<[f32; 2]> {
    if columns < 2 {
        return None;
    }
    let mut rc = [0., 0.];
    for (v, w) in mesh.indices[anchor.face as usize].into_iter().zip(anchor.barycentric) {
        let vertex = if mesh.regions.contains_key("lining") && mesh.regions.contains_key("rim") {
            v as usize % (mesh.positions.len() / 2).max(1)
        } else {
            v as usize
        };
        let index = vertex.checked_sub(start)?;
        rc[0] = ((index / columns) as f32).mul_add(w, rc[0]);
        rc[1] = ((index % columns) as f32).mul_add(w, rc[1]);
    }
    Some(rc)
}

fn surface(mesh: &Mesh, anchor: Anchor, pattern: &Value, name: &str) -> Option<Value> {
    let mut panels: Vec<_> = entries(&pattern["panels"]).collect();
    panels.sort_by_key(|&(id, _)| id);
    let mut start = 0;
    for (id, panel) in panels {
        let rows = array(&panel["rows"]);
        let cols = panel["columns"].as_u64().map_or_else(
            || rows.first().map_or(2, |row| array(row).len()),
            |n| usize::try_from(n).unwrap_or_default(),
        ) + usize::from(panel["closed"] == true);
        let count = if rows.is_empty() {
            array(&panel["band"]["points"]).len()
        } else {
            rows.len()
        };
        if id == name {
            let seams: Vec<_> = array(&pattern["seams"])
                .iter()
                .enumerate()
                .filter_map(|(i, pair)| array(pair).iter().any(|edge| edge["panel"] == id).then_some(i))
                .collect();
            return Some(
                json!({"panel":name,"grid_rc":grid(mesh,anchor,start,cols)?,"seams":seams,
                "field":if rows.is_empty() {"band.points"}else{"rows"}, "resampled":!panel["columns"].is_null()}),
            );
        }
        start = start.checked_add(count.checked_mul(cols)?)?;
    }
    None
}

pub(super) fn live_layout(mesh: &Mesh) -> Option<&Step> {
    let edits = replay::local_edits(mesh, HAIR_LAYOUT);
    mesh.recipe
        .iter()
        .rev()
        .nth(edits.len())
        .map(AsRef::as_ref)
        .filter(|s| s.op == HAIR_LAYOUT)
}

pub(super) struct Chart<'a> {
    pub id: &'a str,
    outer: usize,
    inner: Option<usize>,
    len: usize,
    pub columns: usize,
    pub steps: usize,
}

impl Chart<'_> {
    pub fn origin(&self, vertex: usize) -> Option<usize> {
        [Some(self.outer), self.inner]
            .into_iter()
            .flatten()
            .find(|&start| vertex.checked_sub(start).is_some_and(|i| i < self.len))
    }
}

pub(super) fn chart<'a>(element: Element, style: &'a Value) -> Option<Chart<'a>> {
    let columns = usize::try_from(style["columns"].as_u64()?).ok()?;
    let steps = usize::try_from(style["steps"].as_u64()?).ok()?;
    if steps == 0 || columns < 2 {
        return None;
    }
    let mut locks: Vec<_> = entries(&style["locks"]).collect();
    locks.sort_by_key(|&(id, _)| id);
    // The generator appends inner charts after all outer charts, skipping flat locks.
    let mut outer = 0usize;
    let mut inner = 0usize;
    let mut selected = None;
    for (id, rail) in locks {
        let n = array(&rail["left"]).len();
        let len = n.checked_mul(steps)?.checked_add(1)?.checked_mul(columns)?;
        let wall = rail["thickness"].as_f64().is_some_and(|t| t > 0.);
        if element.regions.contains(&id) {
            selected = Some(Chart {
                id,
                outer,
                inner: wall.then_some(inner),
                len,
                columns,
                steps,
            });
        }
        outer = outer.checked_add(len)?;
        if wall {
            inner = inner.checked_add(len)?;
        }
    }
    let mut chart = selected?;
    if let Some(start) = &mut chart.inner {
        *start = outer.checked_add(*start)?;
    }
    Some(chart)
}

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::cast_possible_truncation
)]
fn lock(
    tree: &PartTree,
    element: Element,
    anchor: Anchor,
    style: &Value,
    grab: Option<Vec3>,
    out: &mut Value,
) -> Option<Value> {
    let chart = chart(element, style)?;
    let Chart { id, columns, steps, .. } = chart;
    let rail = &style["locks"][id];
    let n = array(&rail["left"]).len();
    let mesh = &tree.parts[element.path];
    let vertices = mesh.indices[anchor.face as usize];
    let start = chart.origin(vertices[0] as usize)?;
    if vertices.iter().any(|&v| chart.origin(v as usize) != Some(start)) {
        return None;
    }
    let [row, col] = grid(mesh, anchor, start, columns)?;
    let t = row / steps as f32;
    let u = col / (columns - 1) as f32;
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
            let rig = tree.skeleton.as_ref()?;
            kata_kernel::matrix(&rig.inverse_binds[rig.index(name)?])
        } else {
            Mat4::IDENTITY
        };
        let mut local = bind.transform_vector3(grab);
        if index == 0 {
            let radii: [f32; 3] = serde_json::from_value(style["scalp"]["radii"].clone()).ok()?;
            local /= Vec3::from(radii);
        }
        if local.is_finite() {
            let mut edit = json!({"id":id,"delta":{(edge):local.to_array()}});
            if index != n {
                edit["range"] = json!([index, index]);
            }
            out["hair_edit"] = json!({"path":element.path,"batch":{"edits":[edit]}});
        }
    }
    Some(
        json!({"lock":id, "wall":if start == chart.outer {"outer"} else {"inner"},
                "thickness":rail["thickness"].as_f64().unwrap_or(0.),
                "tip_span":rail.get("tip_span").cloned().unwrap_or_else(|| json!([0.,0.,0.])),
                "across":u,"control":t,"interval":[t.floor(),t.ceil().min(n as f32)],
                "edge":edge,"index":index,"value":value,"tip_index":n,"forks":forks,"head":style["head"],"frozen":rail["frozen"]}),
    )
}

pub(super) fn describe(
    tree: &PartTree,
    element: Element,
    anchor: Anchor,
    uv: Option<[f32; 2]>,
    grab: Option<Vec3>,
    out: &mut Value,
) {
    let mesh = &tree.parts[element.path];
    let mut stack = Vec::new();
    let mut handles = Value::Null;
    let mut edits = Vec::new();
    for (index, step) in mesh.recipe.iter().enumerate().rev() {
        let (op, params) = (step.op.as_str(), &step.params);
        stack.push(op);
        let name = element.regions.first().copied().unwrap_or_default();
        match op {
            "agent" if params.get("was").is_some() => {
                out["replaced"] = json!({"op":params["was"],"changed":params["changed"]});
            }
            "edit" => edits.push(step.name(index)),
            HAIR_LAYOUT => {
                let live = live_layout(mesh).is_some();
                out["layout_live"] = json!(live);
                out["skin_override"] = json!(params["skin_override"] == true);
                let delta = if live { grab } else { None };
                handles = lock(tree, element, anchor, &params["style"], delta, out).unwrap_or_default();
            }
            "hair_cards" => {
                let guide = &params["group"]["guides"][name];
                handles = json!({"guide":name,"points":guide["points"],"width":guide["width"]});
            }
            "eyes.build" => handles = eye(params, name),
            "surface_panels" => handles = surface(mesh, anchor, &params["pattern"], name).unwrap_or_default(),
            "garment_drape" if !params["pattern"]["panels"][name].is_null() => {
                handles = garment(&params["pattern"], name, uv);
            }
            "layer_bind" => {
                let layer = &params["layer"];
                let anchors = mesh.indices[anchor.face as usize].map(|v| &layer["anchors"][v as usize]);
                out["driver"] = json!({"path":layer["driver"],"seam":layer["seam"],"anchors":anchors});
            }
            "param_generate" | "param_fit" | "param_tune" => {
                handles = json!({"template":params["template"],"params":params["params"]});
            }
            "sculpt" => out["layers"] = json!(array(&params["layers"]).iter().map(|l| &l["name"]).collect::<Vec<_>>()),
            _ => {}
        }
    }
    out["recipe"] = json!(stack);
    if !edits.is_empty() {
        out["edits"] = json!(edits);
    }
    out["handles"] = handles;
    out["attachments"] = json!(
        tree.relations
            .attachments
            .iter()
            .filter(|a| a.surface == *element.path || a.part == *element.path)
            .collect::<Vec<_>>()
    );
}
