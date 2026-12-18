use kata_model::{Mesh, PartTree, SemanticPath, Skeleton};

use crate::Error;

/// A part a character can hold: a valid mesh, skin on the character's joints, a material it has.
pub fn check_part(tree: &PartTree, path: &SemanticPath, mesh: &Mesh) -> Result<(), Error> {
    mesh.validate().map_err(crate::input)?;
    check_skin(path, mesh, tree.skeleton.as_ref())?;
    check_material(tree, path, mesh)
}

pub fn check_material(tree: &PartTree, path: &SemanticPath, mesh: &Mesh) -> Result<(), Error> {
    let Some(name) = mesh
        .material
        .as_ref()
        .filter(|name| !tree.materials.contains_key(*name))
    else {
        return Ok(());
    };
    let known: Vec<_> = tree.materials.keys().map(String::as_str).collect();
    Err(Error::Input(format!(
        "part {path} uses material {name}; materials: {} (add it with with_material)",
        known.join(", ")
    )))
}

pub fn check_faces(name: &str, positions: &[[f32; 3]], faces: &[[u32; 3]]) -> Result<(), Error> {
    faces
        .iter()
        .flatten()
        .find(|&&vertex| vertex as usize >= positions.len())
        .map_or(Ok(()), |vertex| {
            Err(Error::Input(format!(
                "{name} reference vertex {vertex}; valid vertices are 0..{}",
                positions.len()
            )))
        })
}

pub fn check_skin(path: &SemanticPath, mesh: &Mesh, skeleton: Option<&Skeleton>) -> Result<(), Error> {
    let (Some(joints), Some(weights)) = (&mesh.joints, &mesh.weights) else {
        return Ok(());
    };
    let count = skeleton.map_or(0, |skeleton| skeleton.names.len());
    let slots = joints
        .iter()
        .zip(weights.iter())
        .enumerate()
        .flat_map(|(vertex, (joints, weights))| {
            joints
                .iter()
                .zip(weights)
                .enumerate()
                .map(move |(slot, pair)| (vertex, slot, pair))
        });
    for (vertex, slot, (&joint, &weight)) in slots {
        if usize::from(joint) >= count {
            return Err(Error::Input(format!(
                "part {path} vertex {vertex} slot {slot} names joint {joint} (weight {weight}); the skeleton has \
                 {count} joints (set it with with_skeleton, parts and all, to change both at once). glTF needs a \
                 valid joint even in a slot of weight 0, so pad unused slots with joint 0"
            )));
        }
    }
    Ok(())
}
