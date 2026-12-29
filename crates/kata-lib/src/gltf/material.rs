use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use data_url::DataUrl;
use gltf::Document;
use gltf::image::Source;
use kata_model::{Image, MTOON_SPEC_VERSION, MagFilter, Material, MinFilter, Report, Sampler, Wrap};
use serde_json::{Value, json};

use crate::import::{Names, image_from};
use crate::vrm;

use super::{Error, MTOON};

pub(super) const SPEC_GLOSS: &str = "KHR_materials_pbrSpecularGlossiness";
pub(super) const ANISOTROPY: &str = "KHR_materials_anisotropy";
pub(super) const EMISSIVE_STRENGTH: &str = "KHR_materials_emissive_strength";

pub(super) struct Library {
    pub(super) materials: BTreeMap<String, Material>,
    pub(super) images: BTreeMap<String, Image>,
    pub(super) names: Vec<String>,
    pub(super) image_names: Vec<String>,
    pub(super) kept_extensions: BTreeSet<String>,
}

type Texture = (String, Option<Sampler>);
pub type TextureLookup<'a> = dyn Fn(&str, Option<Sampler>) -> Result<usize, Error> + 'a;

/// Turns each `{index}` texture reference into the image and sampler it names.
fn name_textures(
    value: &mut Value,
    texture: &dyn Fn(usize) -> Result<(String, Option<Sampler>), Error>,
) -> Result<(), Error> {
    match value {
        Value::Object(map) => {
            if let Some(index) = map.remove("index") {
                let (image, sampler) = texture(serde_json::from_value(index)?)?;
                map.insert("image".into(), json!(image));
                if let Some(sampler) = sampler {
                    map.insert("sampler".into(), json!(sampler));
                }
            }
            map.iter_mut()
                .filter(|(key, _)| *key != "extensions")
                .try_for_each(|(_, item)| name_textures(item, texture))
        }
        Value::Array(items) => items.iter_mut().try_for_each(|item| name_textures(item, texture)),
        _ => Ok(()),
    }
}

/// Turns each `{image, sampler}` reference into the index of the texture that pairs them.
pub fn index_textures(value: &mut Value, texture: &TextureLookup) -> Result<(), Error> {
    match value {
        Value::Object(map) => {
            if let Some(image) = map.remove("image") {
                let sampler = map.remove("sampler").map(serde_json::from_value).transpose()?;
                let image: String = serde_json::from_value(image)?;
                map.insert("index".into(), json!(texture(&image, sampler)?));
            }
            map.iter_mut()
                .filter(|(key, _)| *key != "extensions")
                .try_for_each(|(_, item)| index_textures(item, texture))
        }
        Value::Array(items) => items.iter_mut().try_for_each(|item| index_textures(item, texture)),
        _ => Ok(()),
    }
}

fn read_sampler(root: &Value, texture: usize) -> Option<Sampler> {
    let index = root.pointer(&format!("/textures/{texture}/sampler"))?.as_u64()?;
    let sampler = root.pointer(&format!("/samplers/{index}"))?;
    let code = |key: &str| sampler.get(key)?.as_u64().and_then(|code| u32::try_from(code).ok());
    Some(Sampler {
        mag_filter: code("magFilter").and_then(MagFilter::from_gl),
        min_filter: code("minFilter").and_then(MinFilter::from_gl),
        wrap_s: code("wrapS").and_then(Wrap::from_gl),
        wrap_t: code("wrapT").and_then(Wrap::from_gl),
    })
}

pub(super) fn sampler_json(sampler: Sampler) -> Value {
    let mut json = serde_json::Map::new();
    for (key, code) in [
        ("magFilter", sampler.mag_filter.map(MagFilter::gl)),
        ("minFilter", sampler.min_filter.map(MinFilter::gl)),
        ("wrapS", sampler.wrap_s.map(Wrap::gl)),
        ("wrapT", sampler.wrap_t.map(Wrap::gl)),
    ] {
        if let Some(code) = code {
            json.insert(key.into(), json!(code));
        }
    }
    Value::Object(json)
}

fn clean(value: &mut Value, lost: &mut BTreeSet<&'static str>) {
    match value {
        Value::Object(map) => {
            let is_texture = map.contains_key("index");
            if map.remove("extras").is_some() {
                lost.insert("extras");
            }
            if !is_texture && map.remove("extensions").is_some() {
                lost.insert("extensions");
            }
            map.iter_mut()
                .filter(|(key, _)| *key != "extensions")
                .for_each(|(_, item)| clean(item, lost));
        }
        Value::Array(items) => items.iter_mut().for_each(|item| clean(item, lost)),
        _ => {}
    }
}

fn material_roughness(mut extras: Value, lost: &mut BTreeSet<&'static str>) -> Option<[f64; 2]> {
    let pair = extras.as_object_mut().and_then(|obj| obj.remove("kataRoughness"));
    if pair.is_none() || !extras.as_object().is_some_and(serde_json::Map::is_empty) {
        lost.insert("extras");
    }
    match serde_json::from_value::<[f64; 2]>(pair?) {
        Ok(values) if values.iter().all(|v| (0.0..=1.0).contains(v)) => Some(values),
        _ => {
            lost.insert("invalid extras.kataRoughness (expected two numbers in [0, 1])");
            None
        }
    }
}

fn read_textures(document: &Document, root: &Value, image_names: &[String]) -> Vec<Texture> {
    document
        .textures()
        .map(|texture| {
            let image = image_names[texture.source().index()].clone();
            (image, read_sampler(root, texture.index()))
        })
        .collect()
}

pub(super) fn read_library(
    root: &Value,
    edge: Option<&vrm::Edge>,
    document: &Document,
    buffers: &[gltf::buffer::Data],
    base: Option<&Path>,
    report: &mut Report,
) -> Result<Library, Error> {
    let (images, image_names) = read_images(document, buffers, base, report);
    let textures = read_textures(document, root, &image_names);
    let mut materials = BTreeMap::new();
    let mut names = Vec::new();
    let mut taken = Names::default();
    let mut kept_extensions = BTreeSet::new();
    let migration = edge.and_then(vrm::Edge::materials);
    let mut migrated = Vec::new();
    for (index, mut value) in root
        .get("materials")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .cloned()
        .enumerate()
    {
        let map = value.as_object_mut().expect("glTF materials are objects");
        let name = taken.unique(
            map.remove("name").as_ref().and_then(Value::as_str).unwrap_or_default(),
            "material",
            index,
            report,
        );
        lift_extensions(map, &name, report);
        let mut lost = BTreeSet::new();
        let roughness = map
            .remove("extras")
            .and_then(|extras| material_roughness(extras, &mut lost));
        clean(&mut value, &mut lost);
        if let Some(pair) = roughness {
            value["extras"] = json!({"kataRoughness": pair});
        }
        report.losses.extend(
            lost.into_iter()
                .map(|what| format!("dropped {what} inside material {name:?}")),
        );
        name_textures(&mut value, &|index| {
            textures.get(index).cloned().ok_or_else(|| {
                Error::Unsupported(format!(
                    "material {name:?} uses texture {index}; the file has {} textures",
                    textures.len()
                ))
            })
        })?;
        let mut material: Material =
            serde_json::from_value(value).map_err(|error| Error::Unsupported(format!("material {name:?}: {error}")))?;
        if let Some(migration) = &migration {
            migrate(migration, index, &mut material, &textures, report).then(|| migrated.push(name.clone()));
        }
        for (slot, texture) in material.texture_slots_mut() {
            if let Some(texture) = texture.take_if(|texture| !images.contains_key(&texture.image)) {
                report.losses.push(format!(
                    "material {name:?}: dropped {slot}, as image {:?} was not read",
                    texture.image
                ));
            }
        }
        kept_extensions.extend(extension_names(&material));
        materials.insert(name.clone(), material);
        names.push(name);
    }
    if !migrated.is_empty() {
        report.defaults.push(format!(
            "VRM 0.x material properties of {} converted to MToon 1.0 as three-vrm's V0 compat plugin does",
            migrated.join(", ")
        ));
    }
    Ok(Library {
        materials,
        images,
        names,
        image_names,
        kept_extensions,
    })
}

fn lift_extensions(map: &mut serde_json::Map<String, Value>, name: &str, report: &mut Report) {
    let mut extensions = map.remove("extensions");
    if let Some(Value::Object(mut body)) = extensions.as_mut().and_then(|e| e.get_mut(SPEC_GLOSS).map(Value::take)) {
        lift_spec_gloss(map, &mut body, name, report);
    }
    if let Some(Value::Object(body)) = extensions.as_mut().and_then(|e| e.get_mut(ANISOTROPY).map(Value::take)) {
        map.insert("anisotropy".into(), body.into());
    }
    if let Some(Value::Object(body)) = extensions
        .as_mut()
        .and_then(|e| e.get_mut(EMISSIVE_STRENGTH).map(Value::take))
    {
        map.insert("emissiveStrength".into(), body.into());
    }
    if let Some(Value::Object(mut body)) = extensions.as_mut().and_then(|e| e.get_mut(MTOON).map(Value::take)) {
        let version = body.remove("specVersion");
        if version.as_ref().and_then(Value::as_str) != Some(MTOON_SPEC_VERSION) {
            report.losses.push(format!(
                "material {name:?}: {MTOON} specVersion {} is written as {MTOON_SPEC_VERSION}",
                version.map_or_else(|| "(absent)".into(), |version| version.to_string())
            ));
        }
        map.insert("mtoon".into(), body.into());
    }
}

/// Specular-glossiness has no metallic-roughness equivalent, so only the diffuse colour carries over as the base colour.
fn lift_spec_gloss(
    map: &mut serde_json::Map<String, Value>,
    body: &mut serde_json::Map<String, Value>,
    name: &str,
    report: &mut Report,
) {
    let pbr = map
        .entry("pbrMetallicRoughness")
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .expect("glTF pbrMetallicRoughness is an object");
    pbr.clear();
    for (from, to) in [
        ("diffuseFactor", "baseColorFactor"),
        ("diffuseTexture", "baseColorTexture"),
    ] {
        if let Some(value) = body.remove(from) {
            pbr.insert(to.into(), value);
        }
    }
    let lost: Vec<_> = body.keys().collect();
    if !lost.is_empty() {
        report.losses.push(format!(
            "material {name:?}: {SPEC_GLOSS} {lost:?} dropped; only diffuse is kept, as the base colour"
        ));
    }
}

/// The image a URI gives: inline data, or a file named relative to the glTF's directory.
fn read_uri(uri: &str, base: Option<&Path>) -> Result<(Image, Option<&'static str>), String> {
    if uri.starts_with("data:") {
        let url = DataUrl::process(uri).map_err(|error| format!("{error:?}"))?;
        let (data, _) = url.decode_to_vec().map_err(|error| format!("{error:?}"))?;
        return image_from(&data);
    }
    let path = urlencoding::decode(uri).map_err(|error| error.to_string())?;
    let path = path.strip_prefix("file://").unwrap_or(&path);
    let base = base.ok_or("no directory to look in")?;
    image_from(&std::fs::read(base.join(path)).map_err(|error| error.to_string())?)
}

type Images = (BTreeMap<String, Image>, Vec<String>);

fn read_images(
    document: &Document,
    buffers: &[gltf::buffer::Data],
    base: Option<&Path>,
    report: &mut Report,
) -> Images {
    let mut images = BTreeMap::new();
    let mut taken = Names::default();
    let mut image_names = Vec::new();
    for image in document.images() {
        let name = taken.unique(image.name().unwrap_or_default(), "image", image.index(), report);
        let (view, mime_type) = match image.source() {
            Source::View { view, mime_type } => (view, mime_type),
            Source::Uri { uri, .. } => {
                match read_uri(uri, base) {
                    Ok((image, converted)) => {
                        if let Some(format) = converted {
                            report
                                .defaults
                                .push(format!("image {name:?} converted from {format} to PNG"));
                        }
                        images.insert(name.clone(), image);
                    }
                    Err(reason) => {
                        let uri = if uri.starts_with("data:") { "inline data" } else { uri };
                        report
                            .losses
                            .push(format!("image {name:?} not read from {uri}: {reason}"));
                    }
                }
                image_names.push(name);
                continue;
            }
        };
        let start = view.offset();
        let data = &buffers[view.buffer().index()][start..start + view.length()];
        images.insert(
            name.clone(),
            Image {
                mime_type: mime_type.into(),
                data: data.into(),
            },
        );
        image_names.push(name);
    }
    (images, image_names)
}

fn migrate(
    migration: &vrm::Migration,
    index: usize,
    material: &mut Material,
    textures: &[Texture],
    report: &mut Report,
) -> bool {
    let image = |texture: u64| {
        let (image, _) = textures.get(usize::try_from(texture).ok()?)?;
        Some(image.clone())
    };
    match migration.material(index, material, &image) {
        Some(Ok(converted)) => {
            *material = converted;
            true
        }
        Some(Err(reason)) => {
            report.losses.push(reason);
            false
        }
        None => false,
    }
}

pub(super) fn extension_names(material: &Material) -> impl Iterator<Item = String> {
    let own = [
        material.anisotropy.is_some().then(|| ANISOTROPY.to_owned()),
        material
            .emissive_strength
            .is_some()
            .then(|| EMISSIVE_STRENGTH.to_owned()),
    ]
    .into_iter()
    .flatten();
    own.chain(
        material
            .textures()
            .filter_map(|texture| texture.extensions.as_ref()?.as_object())
            .flat_map(|extensions| extensions.keys().cloned()),
    )
}
