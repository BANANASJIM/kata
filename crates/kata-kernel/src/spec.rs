use crate::field::FieldError;
use glam::Vec3;
use kata_model::{Anchor, Mesh};

#[must_use]
pub fn landmarks<'a>(mesh: &'a Mesh, name: &str) -> Vec<(&'a str, Anchor)> {
    if let Some((key, anchor)) = mesh.landmarks.get_key_value(name) {
        return vec![(key, *anchor)];
    }
    let prefix = format!("{name}.");
    mesh.landmarks
        .range(prefix.clone()..)
        .take_while(|(key, _)| key.starts_with(&prefix))
        .filter(|(key, _)| !key[prefix.len()..].contains('.'))
        .map(|(key, anchor)| (key.as_str(), *anchor))
        .collect()
}

#[must_use]
pub fn point(mesh: &Mesh, positions: &[[f32; 3]], anchor: Anchor) -> Vec3 {
    mesh.indices[anchor.face as usize]
        .iter()
        .zip(anchor.barycentric)
        .map(|(&vertex, weight)| Vec3::from(positions[vertex as usize]) * weight)
        .sum()
}

pub fn mark_points(mesh: &Mesh, positions: &[[f32; 3]], name: &str) -> Result<Vec<Vec3>, FieldError> {
    let found = landmarks(mesh, name);
    if found.is_empty() {
        return Err(FieldError(format!(
            "no landmark or correspondence {name}; give a landmark name or the prefix of numbered ones"
        )));
    }
    Ok(found
        .into_iter()
        .map(|(_, anchor)| point(mesh, positions, anchor))
        .collect())
}
