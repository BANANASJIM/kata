use kata_model::{ChannelValue, Material, PartTree, Pbr, SemanticPath, registry};
use serde_json::{Value, json};

use super::{Data, SPEC};
use crate::{Error, input, parse};

pub(super) fn material(
    tree: &PartTree,
    data: &Data,
    role: &str,
    source: Option<&String>,
    fixed: bool,
    reveal: f64,
) -> Result<Material, Error> {
    let spec = &data.materials[role];
    let mut material = match source {
        Some(name) => tree.materials.get(name).cloned().ok_or_else(|| {
            input(format!(
                "missing {role} material {name}; add it with with_material first"
            ))
        })?,
        None => Material {
            pbr_metallic_roughness: Some(Pbr {
                base_color_factor: Some(if role == "lid" && fixed {
                    data.materials["sclera"].color
                } else {
                    spec.color
                }),
                ..Pbr::default()
            }),
            ..Material::default()
        },
    };
    material.double_sided = Some(true);
    if spec.blend {
        material.alpha_mode = Some(kata_model::AlphaMode::Blend);
    }
    let toon = material.toon.get_or_insert_default();
    toon.class = Some("eye".into());
    let channel = |value: Value| ChannelValue {
        value: Some(value),
        ..ChannelValue::default()
    };
    toon.channels.insert("eye.layer".into(), channel(json!(spec.layer)));
    // Preserve older unshaded layers. New optics need a neutral shade so
    // fallback lighting cannot wash out the iris at high elevations.
    let unshaded = tree
        .materials
        .get(&format!("eyes.{role}"))
        .and_then(|m| m.toon.as_ref())
        .is_some_and(|t| !t.channels.contains_key("shade"));
    if source.is_none() && !unshaded {
        let tint = match role {
            "lashes" | "line" | "brow" => data.ink_shade,
            _ => data.optic_shade,
        };
        toon.channels.insert(
            "shade".into(),
            ChannelValue {
                base_tint: Some(tint),
                ..ChannelValue::default()
            },
        );
    }
    let reveal = if role == "lashes" { reveal } else { 0. };
    toon.channels
        .insert("eye.see_through_hair".into(), channel(json!(reveal)));
    Ok(material)
}

/// The return wall is pink on the moving white. Change only the stock
/// material when the rig switches construction. Painted walls stay intact.
pub(super) fn sync_lid(tree: &mut PartTree, data: &Data, face: &SemanticPath, fixed: bool) -> Result<(), Error> {
    let Some(layer) = tree
        .parts
        .iter()
        .filter(|(path, _)| path.as_str().rsplit('.').next() == Some("lid"))
        .filter_map(|(_, m)| m.params(SPEC.name))
        .find(|p| p["face"] == face.as_str())
    else {
        return Ok(());
    };
    if layer["materials"].get("lid").is_some() || layer["fixed_white"] == fixed {
        return Ok(());
    }
    if layer.get("fixed_white").is_none() && fixed {
        // Older fixed whites also shipped with a pink wall.
        let white = parse(&format!("{}.sclera", layer["prefix"].as_str().unwrap_or(&data.prefix)))?;
        if tree
            .parts
            .get(&white)
            .is_none_or(|m| !m.morphs.iter().any(|(n, _)| n == "retract.L"))
        {
            return Ok(());
        }
    }
    let stock = |fixed| material(tree, data, "lid", None, fixed, 0.).map(|m| m.with_core(&registry().core));
    if tree.materials.get("eyes.lid") == Some(&stock(!fixed)?) {
        let next = stock(fixed)?;
        tree.materials.insert("eyes.lid".into(), next);
    }
    Ok(())
}
