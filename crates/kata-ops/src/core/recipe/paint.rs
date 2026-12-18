//! Planar paint can live on a feature step or a bound layer.
use kata_face::paint::{self, Paint};
use kata_model::{Material, Mesh, PartTree, SemanticPath, Step, TextureRef, registry};

use crate::{Error, Receipt, input, part, typed, with_material};

// Leave other users of the old material and texture untouched, including on a second edit.
fn slot(tree: &PartTree, path: &SemanticPath) -> String {
    let mut name = format!("feature.{path}");
    let mut index = 0;
    while tree
        .parts
        .iter()
        .any(|(p, m)| p != path && m.material.as_ref() == Some(&name))
        || tree
            .materials
            .iter()
            .any(|(key, m)| key != &name && m.textures().any(|t| t.image == name))
        || (tree.parts[path].material.as_ref() != Some(&name)
            && (tree.images.contains_key(&name) || tree.materials.contains_key(&name)))
    {
        index += 1;
        name = format!("feature.{path}.{index}");
    }
    name
}

pub fn bake(
    tree: &mut PartTree,
    path: &SemanticPath,
    material: Option<&Material>,
    paint: Option<&Paint>,
    receipt: &mut Receipt,
) -> Result<(), Error> {
    let mut mesh = part(tree, path.as_str())?.clone();
    let name = slot(tree, path);
    let mut material = material
        .or_else(|| tree.materials.get(mesh.material.as_ref()?))
        .cloned()
        .unwrap_or_default();
    if let Some(paint) = paint {
        let (uvs, image) = paint::bake(&mesh, paint).map_err(|e| input(format!("{path}: {e}")))?;
        if mesh.uvs.as_ref().is_some_and(|old| old != &uvs) {
            receipt
                .losses
                .push(format!("{path}: replaced UVs with rest XY projection"));
        }
        mesh.uvs = Some(uvs);
        tree.images.insert(name.clone(), image);
        let pbr = material.pbr_metallic_roughness.get_or_insert_default();
        if let Some(old) = pbr.base_color_texture.replace(TextureRef::new(name.clone()))
            && old.image != name
        {
            receipt
                .losses
                .push(format!("{path}: replaced base texture {}", old.image));
        }
    }
    if let Some(toon) = &material.toon {
        receipt.warnings.extend(registry().outside(&name, toon));
    }
    *tree = with_material(tree, &name, material)?;
    mesh.material = Some(name);
    tree.parts.insert(path.clone(), mesh);
    Ok(())
}

pub fn replay(
    tree: &mut PartTree,
    path: &SemanticPath,
    step: &Step,
    _: Option<&Mesh>,
) -> Result<Option<String>, Error> {
    let paint: Option<Paint> = typed("paint", &step.params["paint"])?;
    let Some(name) = step.params["paint_slot"]
        .as_str()
        .map(str::to_owned)
        .or_else(|| paint.as_ref().map(|_| format!("feature.{path}")))
    else {
        return Ok(None);
    };
    let mut work = tree.clone();
    work.parts.get_mut(path).expect("replayed part").material = Some(name);
    if let Some(paint) = paint
        && let Err(e) = bake(&mut work, path, None, Some(&paint), &mut Receipt::default())
    {
        return Ok(Some(format!(
            "paint failed ({e}). Restore the referenced regions and landmarks or revise this step's paint"
        )));
    }
    *tree = work;
    Ok(None)
}
