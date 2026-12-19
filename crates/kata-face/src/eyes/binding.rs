use super::data::Data;
use kata_model::{MorphBind, SemanticPath};
#[must_use]
pub fn target(path: &SemanticPath, morph: &str, weight: f32) -> MorphBind {
    MorphBind {
        part: path.clone(),
        morph: morph.to_owned(),
        weight,
    }
}

#[must_use]
pub fn paired(path: &SemanticPath, key: &str, weight: f32) -> Vec<MorphBind> {
    super::opening::SIDES
        .map(|(side, _)| target(path, &format!("{key}.{side}"), weight))
        .into()
}

#[must_use]
pub fn eye(path: &SemanticPath, key: &str, weight: f32, data: &Data) -> Vec<MorphBind> {
    match key {
        "eye.smile" => paired(path, key, weight),
        "eye.half" => vec![
            target(path, "eye.blink", weight * data.motion.half),
            target(path, "eye.blink_arc", weight),
        ],
        _ => vec![target(path, key, weight)],
    }
}
