use super::data::{Data, Design};
use crate::{Error, input, parse, part, recipe::replay};
use kata_face::eyes::surfaces::{self, Surfaces};
use kata_model::PartTree;
pub(super) fn gather(tree: &PartTree, face: &str, d: &Design, data: &Data) -> Result<Option<Surfaces>, Error> {
    if let Some(own) = &d.support {
        let face_key = parse(face)?;
        for path in &own.parts {
            let mesh = part(tree, path)?;
            if mesh.recipe.iter().any(|step| replay::reads(step).contains(&face_key)) {
                return Err(input(format!(
                    "support part {path} is built from {face}. Name parts made independently of the face"
                )));
            }
        }
    }
    Ok(surfaces::gather(tree, face, d, data)?)
}
