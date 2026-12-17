//! What a saved pattern tells later steps: its grids, seams and the handles near a picked point.
use kata_garment::drape::{Draft, Fold};
use kata_lib::panels::station::Grid;
use kata_model::{Anchor, Mesh, SemanticPath, Step};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::recipe::picked::Picked;
use crate::recipe::stations::Charts;
use crate::{Error, input, typed};

/// The pattern a draped part was made from, through any later steps.
pub(super) fn pattern(mesh: &Mesh) -> Result<&Value, Error> {
    mesh.params(super::DRAPE.name)
        .map(|params| &params["pattern"])
        .ok_or_else(|| input("give a garment_drape part with its saved pattern"))
}

pub(super) const CHARTS: Charts = Charts {
    basis: |_| Some("panel name, wall, normalized material u and v"),
    grids,
};

fn grids(step: &Step) -> Result<Option<Vec<Grid>>, Error> {
    typed::<Draft>("pattern", &step.params["pattern"])?
        .grids()
        .map_err(input)
}

pub(super) fn anchors(mesh: &Mesh, step: &Step, seam: &SemanticPath, at: &[f32]) -> Result<Vec<Anchor>, Error> {
    let draft: Draft = typed("driver.pattern", &step.params["pattern"])?;
    draft
        .assemble()
        .and_then(|assembly| assembly.anchors(&draft, mesh, seam, at))
        .map_err(input)
}

fn array(value: &Value) -> &[Value] {
    value.as_array().map_or(&[], Vec::as_slice)
}

fn entries(value: &Value) -> impl Iterator<Item = (&str, &Value)> {
    value.as_object().into_iter().flatten().map(|(k, v)| (k.as_str(), v))
}

pub(super) fn describe(picked: &Picked, step: &Step, _: &mut Value) -> Option<Value> {
    let pattern = &step.params["pattern"];
    let name = picked.region();
    let panel = pattern["panels"].get(name).filter(|panel| !panel.is_null())?;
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
    let local = picked.uv.and_then(|[u, v]| {
        let p = [(u - u0) / (u1 - u0), (v - v0) / (v1 - v0)];
        p.into_iter().all(f32::is_finite).then_some(p)
    });
    let mut active = serde_json::Map::new();
    if let Some(at) = local {
        for &id in &folds {
            if let Ok(fold) = Fold::deserialize(&pattern["folds"][id]) {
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
    Some(
        json!({"panel":name, "panel_uv":local, "active_folds":active, "interfaces":interfaces,"seams":seams,"folds":folds,"pins":pins,
        "panel_pins":panel["pins"], "fabric":panel["fabric"], "local":{"panel":name}}),
    )
}
