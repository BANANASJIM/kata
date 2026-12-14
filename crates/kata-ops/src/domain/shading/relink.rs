//! Resolve only the external images and material slots named by the import manifest.
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use kata_model::{EDIT_TY, IMAGE_MIME_TYPES, Image, OpSpec, PartTree, TextureManifest, Ty};
use serde_json::json;

use crate::spec::{CHARACTER, op, param};
use crate::{Args, Edit, Error, Out, Receipt, input, relink_step};

pub(super) const SPEC: OpSpec = op(
    "relink_textures",
    "Embed relative glTF images and restore their material slots. Overwrites only the named images and slots. \
     For missing or unsafe paths, receipt['missing'] lists reasons and receipt['next'] retries only the affected images.",
    &[
        CHARACTER,
        param("manifest", "load report.texture_manifest: {images: {name: URI}, bindings: {material: {slot: texture reference}}}. Edit URIs to redirect missing files.").of(Ty::Object("TextureManifest")),
        param("root", "directory containing the glTF or a relocated texture tree. Only local PNG and JPEG files under this directory are read.").of(Ty::File),
    ],
    &["images.*", "materials.*"],
)
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_name", "io"])
.examples(&["c, report = kata.load('scene.gltf')\nedit = kata.relink_textures(c, **report.next['args'])\nprint(edit.receipt['missing'])"]);

fn local_image(root: &Path, uri: &str) -> Result<Image, String> {
    let raw = uri.split(['?', '#']).next().unwrap_or_default();
    let relative = urlencoding::decode(raw).map_err(|error| error.to_string())?;
    let file = Path::new(relative.as_ref());
    if !file.is_relative() || relative.contains([':', '\\']) {
        return Err("use a relative local URI under root".to_owned());
    }
    let path = root.join(file).canonicalize().map_err(|error| error.to_string())?;
    if !path.starts_with(root) || !path.is_file() {
        return Err("expected a regular file under root".to_owned());
    }
    let data = std::fs::read(path).map_err(|error| error.to_string())?;
    let mime_type = image::guess_format(&data)
        .map_err(|error| error.to_string())?
        .to_mime_type();
    if !IMAGE_MIME_TYPES.contains(&mime_type) {
        return Err(format!("expected {}", IMAGE_MIME_TYPES.join(" or ")));
    }
    Ok(Image {
        mime_type: mime_type.to_owned(),
        data: data.into(),
    })
}

pub fn relink_textures(tree: &PartTree, mut manifest: TextureManifest, root: &Path) -> Result<Edit, Error> {
    let root = root.canonicalize().map_err(|source| Error::Io {
        file: root.display().to_string(),
        source,
    })?;
    let mut value = tree.clone();
    let mut linked = BTreeSet::new();
    let mut missing = Vec::new();
    for (name, uri) in &manifest.images {
        match local_image(&root, uri) {
            Ok(image) => {
                value.images.insert(name.clone(), image);
                linked.insert(name.clone());
            }
            Err(reason) => missing.push(json!({"image":name, "uri":uri, "reason":reason})),
        }
    }
    for (name, bindings) in &mut manifest.bindings {
        let material = value.materials.get_mut(name).ok_or_else(|| {
            Error::unknown(
                "unknown_name",
                name,
                tree.materials.keys(),
                format!("manifest.bindings: unknown material {name:?}"),
            )
        })?;
        let mut slots: BTreeMap<_, _> = material.texture_slots_mut().collect();
        for (key, texture) in std::mem::take(bindings) {
            let slot = slots
                .remove(&key)
                .ok_or_else(|| input(format!("manifest.bindings.{name}: unknown texture slot {key:?}")))?;
            if linked.contains(&texture.image) {
                *slot = Some(texture);
            } else if manifest.images.contains_key(&texture.image) {
                bindings.insert(key, texture);
            } else {
                return Err(input(format!(
                    "manifest.bindings.{name}.{key}.image: add {:?} to manifest.images",
                    texture.image
                )));
            }
        }
    }
    let mut receipt = Receipt::new(SPEC.name, tree, &value)
        .with("linked", &linked)
        .with("missing", &missing);
    if !missing.is_empty() {
        manifest.images.retain(|name, _| !linked.contains(name));
        manifest.bindings.retain(|_, slots| !slots.is_empty());
        receipt.warnings.push(format!(
            "{} missing images: correct the URIs or root in receipt['next']['args'] and retry",
            missing.len()
        ));
        receipt.next = relink_step(&manifest, &root);
        receipt.next["inputs"] = serde_json::json!(["candidate"]);
    }
    Ok(receipt.into_edit(value))
}

pub(super) fn run(args: &Args<'_>) -> Result<Out, Error> {
    relink_textures(args.character("character")?, args.json("manifest")?, args.file("root")?).map(Out::edit)
}
