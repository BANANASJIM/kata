use crate::{Error, Expression, Measures, Rig, input};
use kata_kernel::Pose;
use kata_model::{Mesh, PartTree, SemanticPath};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};
fn has_iris(path: &SemanticPath, mesh: &Mesh, iris: &SemanticPath) -> bool {
    path.is_within(iris) || mesh.regions.get(iris.as_str()).is_some_and(|faces| !faces.is_empty())
}

pub fn available(tree: &PartTree, mut rig: Rig, strict: bool) -> Result<(Rig, Value), Error> {
    if strict {
        return Ok((
            rig,
            json!({"missing_features":[],"missing_parts":[],"missing_irises":[]}),
        ));
    }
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
pub fn expression_pose(tree: &PartTree, name: &str, weights: &Expression) -> Result<Pose, Error> {
    let mut expressions = BTreeMap::new();
    let mut morphs = Vec::new();
    for (morph, &weight) in weights {
        if tree.mapping.expressions.contains_key(morph) {
            expressions.insert(morph.clone(), weight);
            continue;
        }
        let before = morphs.len();
        morphs.extend(
            tree.parts
                .iter()
                .filter(|(_, mesh)| mesh.morphs.iter().any(|(known, _)| known == morph))
                .map(|(path, _)| kata_model::MorphBind {
                    part: path.clone(),
                    morph: morph.clone(),
                    weight,
                }),
        );
        if morphs.len() == before {
            return Err(input(format!("expression {name}: no part has morph {morph}")));
        }
    }
    Ok(Pose {
        name: name.to_owned(),
        expressions,
        morphs,
        ..Pose::default()
    })
}

fn measured(tree: &PartTree, rig: &Rig, pose: &Pose) -> Result<Measures, Error> {
    let posed = kata_kernel::pose(tree, pose, Some(&tree.mapping)).map_err(input)?;
    crate::measure(rig, &posed, &kata_kernel::evaluate(&posed).map_err(input)?).map_err(input)
}

pub fn samples(
    tree: &PartTree,
    rig: &Rig,
    mut report: Value,
    expressions: Option<&BTreeMap<String, Expression>>,
    pitch: Option<f64>,
) -> Result<Value, Error> {
    let expressions = expressions.unwrap_or(&rig.expressions);
    let mut out = serde_json::Map::new();
    let mut unclosed = Vec::new();
    let mut missing = Vec::new();
    let neutral = measured(tree, rig, &Pose::default())?;
    for (name, weights) in expressions {
        let Ok(pose) = expression_pose(tree, name, weights) else {
            missing.push(name);
            continue;
        };
        let measures = measured(tree, rig, &pose)?;
        for feature in rig.closures.get(name).into_iter().flatten() {
            let opening = measures.features.get(feature).and_then(|m| m.opening);
            let open = neutral.features.get(feature).and_then(|m| m.opening);
            let ratio = opening.zip(open).map(|(closed, open)| closed / open);
            if ratio.is_none_or(|ratio| ratio > rig.closure) {
                unclosed.push(json!({"expression": name, "feature": feature, "opening": opening, "ratio": ratio}));
            }
        }
        out.insert(name.clone(), json!(measures));
    }
    report["expressions"] = Value::Object(out);
    report["unclosed"] = Value::Array(unclosed);
    report["missing"] = json!(missing);
    report["closure"] = json!(rig.closure);
    crate::eyes::measure::append(&mut report, tree, rig, pitch)?;
    Ok(report)
}

#[derive(serde::Deserialize)]
pub struct Review {
    rig: Rig,
    samples: Option<BTreeMap<String, Expression>>,
    strict: bool,
    pitch: Option<f64>,
}
pub fn read(
    parts: BTreeMap<SemanticPath, Mesh>,
    skeleton: Option<kata_model::Skeleton>,
    mapping: kata_model::Mapping,
    review: Review,
) -> Result<Value, Error> {
    let tree = PartTree {
        parts,
        skeleton,
        mapping,
        ..PartTree::default()
    };
    let (rig, report) = available(&tree, review.rig, review.strict)?;
    samples(&tree, &rig, report, review.samples.as_ref(), review.pitch)
}
