//! A replacement explicitly vouches for correspondence. Equal paths, row
//! counts and nearby triangles alone cannot establish that identity.
use crate::core::connections;
use crate::recipe::replay::{self, Replayed};
use crate::{Error, input};
use kata_model::{Mesh, PartTree, SemanticPath, Step};
use serde_json::json;
use std::sync::Arc;

fn map(old: &Mesh, new: &mut Mesh, mut ids: Vec<u64>) -> Result<(), Error> {
    let previous = old.point_keys();
    if ids.len() != new.positions.len()
        || new.indices.len() != old.indices.len()
        || old
            .indices
            .iter()
            .zip(new.indices.iter())
            .any(|(a, b)| a.map(|i| previous[i as usize]) != b.map(|i| ids[i as usize]))
    {
        return Err(input(
            "mapping must give the old point ID for every new vertex, preserving the oriented triangles in face order. Omit mapping to pause unverified links.",
        ));
    }
    new.point_ids = Some(ids.clone().into());
    ids.sort_unstable();
    let mut expected = previous.to_vec();
    expected.sort_unstable();
    if ids != expected {
        return Err(input("mapping must preserve the multiset of old point IDs"));
    }
    Ok(())
}

pub(super) fn prepare(
    work: &mut PartTree,
    path: &SemanticPath,
    sample: &mut Mesh,
    step: &mut Step,
    ids: Option<Vec<u64>>,
    report: &mut Replayed,
) -> Result<Vec<Arc<Step>>, Error> {
    let old = &work.parts[path];
    let tail = old.recipe.get(1..).unwrap_or_default();
    if let Some(ids) = ids {
        let base = replay::rewind(work, path, 1, report)?;
        map(&base, sample, ids)?;
        return Ok(tail.to_vec());
    }
    let mut kept = Vec::new();
    let mut suspended = Vec::new();
    for (index, s) in tail.iter().enumerate() {
        let mut s = s.as_ref().clone();
        s.id = Some(s.name(index + 1));
        if s.op == connections::follow::SPEC.name
            || s.stash.get("transform").is_some()
            || replay::members::is_layout(&s)
        {
            kept.push(Arc::new(s));
        } else {
            suspended.push(s.file(None, None));
        }
    }
    step.stash["suspended"] = json!(suspended);
    let prior = work.clone();
    connections::before_removal(&prior, path, work)?;
    Ok(kept)
}
