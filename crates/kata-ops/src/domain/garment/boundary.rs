//! A local solve chooses a new frozen exterior, before any hand layers are replayed.
use std::{borrow::Cow, sync::Arc};

use kata_garment::drape::{Offsets, Region};
use kata_model::{Freeze, Mesh, PartTree, SemanticPath, Step};
use serde_json::json;

use crate::recipe::replay;
use crate::{Error, input};

pub(super) fn prior<'a>(
    old: &'a Mesh,
    new: &mut Mesh,
    region: Option<&Region>,
    active: &[bool],
    offsets: &Offsets,
) -> Result<Cow<'a, Mesh>, Error> {
    if let Some(Region::Replay { .. }) = region {
        let generated = Arc::make_mut(&mut new.recipe[0]);
        generated.params["local"] = old.recipe[0].params["local"].clone();
        generated.stash.clone_from(&old.recipe[0].stash);
        return Ok(Cow::Borrowed(old));
    }
    if region.is_none() && old.recipe[0].params.get("local").is_none() {
        return Ok(Cow::Borrowed(old));
    }
    let mut prior = old.clone();
    let source = Arc::make_mut(&mut prior.recipe[0]);
    source.freeze = Freeze::default();
    source.output = None;
    if let Some(Region::Local { mesh, local, .. }) = region {
        let keys = mesh.point_keys();
        if keys != new.point_keys() {
            return Err(input("layout changed point IDs, omit local for a full drape"));
        }
        let ids: Vec<_> = keys
            .iter()
            .zip(active.iter().cycle())
            .filter_map(|(&id, &free)| (!free).then_some(id))
            .collect();
        if !ids.is_empty() || !offsets.is_empty() {
            source.freeze = Freeze::Ids { ids };
            source.output = Some(Arc::new(mesh.bare()));
            let generated = Arc::make_mut(&mut new.recipe[0]);
            generated.params["local"] = json!(local);
            generated.stash = json!({"offsets":offsets});
        }
    }
    Ok(Cow::Owned(prior))
}

pub(super) fn saved(step: &Step) -> Result<Option<Region<'_>>, Error> {
    let (Freeze::Ids { ids }, Some(output), Some(_)) = (&step.freeze, &step.output, step.params.get("local")) else {
        return Ok(None);
    };
    Ok(Some(Region::Replay {
        mesh: output,
        ids,
        offsets: crate::typed("local offsets", &step.stash["offsets"])?,
    }))
}

pub(super) fn revised(prior: &Step, step: &mut Step, freeze: Option<&Freeze>) -> Result<(), Error> {
    if step.params["local"] != prior.params["local"] {
        return Err(input(
            "Use kata.garment_edit(character, path, {'local': selector}) to choose a new boundary or revise(..., freeze=False) to release it",
        ));
    }
    if freeze.is_some()
        && let Some(params) = step.params.as_object_mut()
    {
        params.remove("local");
        step.stash = serde_json::Value::Null;
    }
    Ok(())
}

pub(super) fn replay(tree: &PartTree, path: &SemanticPath, step: &Step) -> Result<replay::Ran, Error> {
    let Some(region) = saved(step)? else {
        return replay::call(tree, path, step);
    };
    let edit = super::build(
        tree,
        path.as_str(),
        &step.params["pattern"],
        &super::DRAPE,
        Some(&region),
    )?;
    let mesh = edit.value.parts[path].clone();
    let mut params = mesh.recipe[0].params.clone();
    let local = &step.params["local"];
    params["local"] = local.clone();
    Ok(replay::Ran {
        mesh,
        params: Some(params),
        notes: edit
            .receipt
            .replay_notes(json!({"local":local,"selected":edit.receipt.extras["selected"]})),
    })
}
