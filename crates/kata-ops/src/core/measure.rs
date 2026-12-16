//! Measurements of a character that ranges and several domains share, with the bundled data they read.
use kata_anatomy::{Hints, Report, Standard};
use kata_conform::Report as ConformReport;
use kata_face::Rig;
use kata_model::{Mapping, PartTree, SemanticPath};
use serde_json::Value;

use crate::{Error, input, parse};

pub const RIG: &str = include_str!("../../../../assets/face.json");

#[derive(serde::Deserialize)]
struct Bundle {
    anatomy: Value,
}

pub fn bundled_anatomy() -> Result<Value, Error> {
    Ok(crate::bundled::<Bundle>("bundled standard", crate::STANDARD)?.anatomy)
}

pub fn anatomy_standard(standard: Option<Value>) -> Result<Standard, Error> {
    let mut value = standard.map_or_else(bundled_anatomy, Ok)?;
    if let Some(section) = value.get_mut("anatomy") {
        value = section.take();
    }
    serde_json::from_value(value).map_err(|error| Error::Input(format!("anatomy standard: {error}")))
}

pub fn extract(
    tree: &PartTree,
    target: &str,
    parts: Option<Vec<String>>,
    hints: &Hints,
    standard: &Standard,
) -> Result<Report, Error> {
    let parts = parts
        .map(|parts| {
            parts
                .iter()
                .map(|path| parse(path))
                .collect::<Result<Vec<SemanticPath>, _>>()
        })
        .transpose()?;
    let parts = kata_anatomy::parts(tree, standard, target, parts.as_deref()).map_err(input)?;
    let positions = tree
        .parts
        .iter()
        .map(|(path, mesh)| (path.clone(), mesh.positions.clone()))
        .collect();
    kata_anatomy::extract(tree, &positions, standard, target, &parts, hints).map_err(input)
}

pub fn conform(tree: &PartTree, profile: &str, mapping: Option<&Mapping>) -> Result<ConformReport, Error> {
    let mut report = kata_conform::conform(
        tree,
        kata_model::standard::standard(),
        profile,
        Some(mapping.unwrap_or(&tree.mapping)),
    )
    .map_err(input)?;
    (report.pending, report.warnings) = crate::recipe::pending::status(tree);
    Ok(report)
}

pub fn face_rig(rig: Option<Rig>) -> Result<Rig, Error> {
    rig.map_or_else(|| crate::bundled("bundled face rig", RIG), Ok)
}
