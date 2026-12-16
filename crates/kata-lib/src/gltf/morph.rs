use std::collections::BTreeSet;

use gltf::accessor::{DataType, Dimensions, Iter};
use gltf::json::validation::{Error as Issue, Validate};
use gltf::{Accessor, Gltf, json};
use kata_model::Column;

use super::Error;

// glTF 2.0 §5.1.1 allows all-zero accessors. gltf-json 1.4 requires a view
// unless sparse overrides exist. Exempt only the morph columns we decode below.
pub(super) fn parse(bytes: &[u8]) -> Result<Gltf, gltf::Error> {
    let file = Gltf::from_slice_without_validation(bytes)?;
    let root = file.document.as_json();
    let mut errors = Vec::new();
    root.validate(root, json::Path::new, &mut |path, issue| errors.push((path(), issue)));
    if errors.is_empty() {
        return Ok(file);
    }
    let targets = root
        .meshes
        .iter()
        .flat_map(|m| &m.primitives)
        .flat_map(|p| p.targets.iter().flatten());
    let mut implicit = BTreeSet::new();
    for id in targets.flat_map(|t| [t.positions, t.normals, t.tangents]).flatten() {
        if let Some(a) = root.get(id)
            && a.buffer_view.is_none()
            && a.sparse.is_none()
            && a.byte_offset.is_none()
        {
            let path = json::Path::new().field("accessors").index(id.value());
            implicit.insert(path.field("bufferView").0);
        }
    }
    errors.retain(|(path, issue)| *issue != Issue::Missing || !implicit.contains(&path.0));
    if errors.is_empty() {
        Ok(file)
    } else {
        Err(gltf::Error::Validation(errors))
    }
}

pub(super) fn deltas<'s>(
    accessor: Accessor,
    count: usize,
    data: impl Clone + Fn(gltf::Buffer) -> Option<&'s [u8]>,
) -> Result<Column<[f32; 3]>, Error> {
    let index = accessor.index();
    let invalid = || Error::Unsupported(format!("expected {count} VEC3 float deltas in morph accessor {index}"));
    if accessor.count() != count || accessor.data_type() != DataType::F32 || accessor.dimensions() != Dimensions::Vec3 {
        return Err(invalid());
    }
    if accessor.view().is_none() && accessor.sparse().is_none() {
        return Ok(vec![[0.; 3]; count].into());
    }
    Ok(Iter::new(accessor, data).ok_or_else(invalid)?.collect())
}
