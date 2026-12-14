//! Resolve the part and feature dependencies of the bundled review rig.
use std::collections::BTreeSet;

use kata_face::Rig;
use kata_model::{Mesh, PartTree, SemanticPath};
use serde_json::{Value, json};

use crate::measure::face_rig;
use crate::{Error, input};

pub(super) fn has_iris(path: &SemanticPath, mesh: &Mesh, iris: &SemanticPath) -> bool {
    path.is_within(iris) || mesh.regions.get(iris.as_str()).is_some_and(|faces| !faces.is_empty())
}

pub(super) fn available(tree: &PartTree, explicit: Option<Rig>) -> Result<(Rig, Value), Error> {
    if let Some(rig) = explicit {
        return Ok((
            rig,
            json!({"missing_features": [], "missing_parts": [], "missing_irises": []}),
        ));
    }
    let mut rig = face_rig(None)?;
    let face = rig.part(tree).map_err(input)?;
    let missing_parts: BTreeSet<_> = rig
        .features
        .values()
        .flat_map(|f| &f.regions)
        .filter(|(path, _)| !tree.parts.contains_key(path))
        .map(|(path, _)| path.clone())
        .collect();
    rig.features.retain(|_, f| {
        f.marks
            .iter()
            .all(|m| !kata_kernel::spec::landmarks(face, m).is_empty())
            && f.regions.iter().all(|(path, region)| {
                tree.parts
                    .get(path)
                    .and_then(|p| p.regions.get(region))
                    .is_some_and(|faces| !faces.is_empty())
            })
    });
    let frames: Vec<_> = rig.features.keys().cloned().collect();
    rig.features
        .retain(|_, f| f.frame.as_ref().is_none_or(|k| frames.contains(k)));
    let missing: Vec<_> = rig
        .measured
        .iter()
        .filter(|k| !rig.features.contains_key(*k))
        .cloned()
        .collect();
    rig.measured.retain(|k| rig.features.contains_key(k));
    if rig.measured.is_empty() {
        return Err(input(
            "face has none of the bundled rig's marks or regions; give a rig for its landmarks",
        ));
    }
    rig.framing.retain(|k| rig.features.contains_key(k));
    rig.spans
        .retain(|_, pair| pair.iter().all(|k| rig.features.contains_key(k)));
    for features in rig.closures.values_mut() {
        features.retain(|k| rig.features.contains_key(k));
    }
    let missing_irises: Vec<_> = rig
        .features
        .values_mut()
        .filter_map(|f| {
            f.iris
                .take_if(|key| !tree.parts.iter().any(|(path, mesh)| has_iris(path, mesh, key)))
        })
        .collect();
    Ok((
        rig,
        json!({"missing_features": missing, "missing_parts": missing_parts, "missing_irises": missing_irises}),
    ))
}
