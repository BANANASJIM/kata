use std::cmp::Ordering;
use std::collections::BTreeMap;

use kata_lib::gltf::{self, Built, MTOON, TOON};
use kata_lib::mtoon::{MToon, SPEC_VERSION};
use kata_model::{PartTree, TextureRef, compact};
use serde_json::{Value, json};

use crate::{Error, Kind, Manifest, Profile, entry};

pub fn textures(mtoon: &MToon) -> impl Iterator<Item = &TextureRef> {
    [
        &mtoon.shade_multiply_texture,
        &mtoon.shading_shift_texture,
        &mtoon.matcap_texture,
        &mtoon.rim_multiply_texture,
        &mtoon.outline_width_multiply_texture,
        &mtoon.uv_animation_mask_texture,
    ]
    .into_iter()
    .filter_map(Option::as_ref)
}

pub fn prepare_direct(
    tree: &PartTree,
    mtoons: &BTreeMap<String, MToon>,
    profile: &Profile,
    manifest: &mut Manifest,
) -> Result<Vec<(usize, String, MToon)>, Error> {
    for name in mtoons.keys() {
        if !tree.materials.contains_key(name) {
            let known: Vec<&str> = tree.materials.keys().map(String::as_str).collect();
            return Err(Error::Input(format!(
                "mtoon entry names unknown material {name:?}; materials: {known:?}"
            )));
        }
    }
    let mut mapped = Vec::new();
    for (index, name) in tree.materials.keys().enumerate() {
        let Some(raw) = mtoons.get(name) else { continue };
        let value = within(raw.clone(), profile, name, manifest)?;
        mapped.push((index, name.clone(), value));
    }
    Ok(mapped)
}

/// The nearest values the format allows, each change in the manifest.
fn within(material: MToon, profile: &Profile, name: &str, manifest: &mut Manifest) -> Result<MToon, Error> {
    let mut value = serde_json::to_value(material).map_err(gltf::Error::from)?;
    for (field, [low, high]) in &profile.mtoon_ranges {
        let asked = value[field].clone();
        let numbers = match &mut value[field] {
            Value::Array(items) => items.iter_mut().collect(),
            one => vec![one],
        };
        for number in numbers {
            let was = number.as_f64();
            for (limit, beyond) in [(low, Ordering::Less), (high, Ordering::Greater)] {
                if let Some(limit) = limit
                    && was.is_some()
                    && was.partial_cmp(&limit.as_f64()) == Some(beyond)
                {
                    *number = json!(limit);
                }
            }
        }
        if value[field] != asked {
            entry(
                manifest,
                Kind::Converted,
                format!("material {name}"),
                format!(
                    "mtoon.{field} {asked} is outside what {} allows; wrote {}",
                    profile.name, value[field]
                ),
            );
        }
    }
    Ok(serde_json::from_value(value).map_err(gltf::Error::from)?)
}

pub fn write_direct(
    mapped: Vec<(usize, String, MToon)>,
    built: &mut Built,
    manifest: &mut Manifest,
) -> Result<(), Error> {
    for (index, name, material) in mapped {
        let mut value = compact(serde_json::to_value(material).map_err(gltf::Error::from)?);
        let missing = absent_fields(&value);
        gltf::index_textures(&mut value, &|image, sampler| {
            built.texture(image, sampler).ok_or_else(|| {
                gltf::Error::Unsupported(format!(
                    "material {name:?} uses image {image:?}, which the file does not hold"
                ))
            })
        })?;
        value["specVersion"] = json!(SPEC_VERSION);
        let extensions = built.root["materials"][index]
            .as_object_mut()
            .expect("material entry is an object")
            .entry("extensions")
            .or_insert_with(|| json!({}))
            .as_object_mut()
            .expect("material extensions is an object");
        extensions.remove(TOON);
        extensions.insert(MTOON.into(), value);
        entry(
            manifest,
            Kind::Converted,
            format!("material {name}"),
            format!("written as {MTOON}"),
        );
        if !missing.is_empty() {
            entry(
                manifest,
                Kind::Defaulted,
                format!("material {name}"),
                format!("absent MToon fields take the format defaults: {}", missing.join(", ")),
            );
        }
    }
    Ok(())
}

fn absent_fields(written: &Value) -> Vec<String> {
    serde_json::to_value(MToon::default())
        .ok()
        .and_then(|fields| fields.as_object().cloned())
        .into_iter()
        .flatten()
        .map(|(field, _)| field)
        .filter(|field| written.get(field).is_none())
        .map(|field| format!("mtoon.{field}"))
        .collect()
}
