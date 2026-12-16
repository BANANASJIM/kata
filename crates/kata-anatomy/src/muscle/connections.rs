//! Legacy endpoints define the taper. Connection groups can change independently.
use super::{Binding, REBIND, Shape, check_rest, follow::Settings};
use kata_connections::{Connections, Patch, Resolve, Rows};
use kata_model::Mesh;
use serde::Deserialize;
use serde_json::{Value, json};

pub fn load(stash: &Value) -> Result<Connections, String> {
    if stash.is_object() {
        return Connections::load(stash);
    }
    if stash[0].get("region").is_none() {
        return Connections::from_links(Vec::deserialize(stash).map_err(|e| e.to_string())?);
    }
    let ends = <[Binding; 2]>::deserialize(stash).map_err(|e| e.to_string())?;
    Connections::from_pins(["origin", "insertion"].into_iter().zip(ends).map(|(name, binding)| {
        let patch = Patch {
            support: binding.region.bone,
            point_ids: binding.region.point_ids,
            support_ids: None,
            bary: None,
        };
        (name.to_string(), patch, binding.pins)
    }))
}

pub fn release(
    saved: &mut Connections,
    params: &Value,
    input: &Mesh,
    output: &Mesh,
    lookup: &Rows,
    resolve: &Resolve<'_>,
) -> Result<(), String> {
    let (replayed, _) = if let Some(raw) = params.get("shape") {
        let controls = Shape::deserialize(raw).map_err(|e| e.to_string())?;
        shape(saved, &controls, input, lookup, resolve)?
    } else {
        let settings = Settings::deserialize(&params["settings"]).map_err(|e| e.to_string())?;
        attach(saved, &settings, input, lookup, resolve)?
    };
    saved.keep_shape(output, &replayed, lookup)
}

pub fn shape<'a>(
    saved: &Connections,
    shape: &Shape,
    mesh: &Mesh,
    lookup: &Rows,
    resolve: impl Fn(&str) -> Result<&'a Mesh, String>,
) -> Result<(Mesh, Value), String> {
    if saved
        .template()
        .iter()
        .map(|p| (&p.support, &p.point_ids))
        .ne([&shape.origin, &shape.insertion].map(|r| (&r.bone, &r.point_ids)))
    {
        return Err(REBIND.into());
    }
    let (out, mut notes) = shape.deform(mesh, lookup, saved.placements(resolve)?, Some(saved))?;
    for key in ["origin", "insertion"] {
        notes[key]["template_bone"] = notes[key]
            .as_object_mut()
            .expect("end report")
            .remove("bone")
            .expect("template bone");
    }
    notes["connections"] = json!(saved.list(false));
    Ok((out, notes))
}

pub fn attach<'a>(
    saved: &Connections,
    settings: &Settings,
    mesh: &Mesh,
    lookup: &Rows,
    resolve: impl Fn(&str) -> Result<&'a Mesh, String>,
) -> Result<(Mesh, Value), String> {
    if saved.template() != settings.patches {
        return Err(REBIND.into());
    }
    check_rest(mesh, 1., 1.)?;
    saved.follow_fixed(mesh, lookup, &settings.fixed, resolve)
}

#[cfg(test)]
mod tests;
