use std::cmp::Ordering;
use std::collections::BTreeMap;

use kata_lib::gltf::{self, Built, MTOON};
use kata_model::{AlphaMode, MTOON_SPEC_VERSION, MToon, Material, PartTree, TextureRef, compact};
use serde_json::{Value, json};

use crate::{Error, Kind, Manifest, Profile, entry};

pub fn textures(mtoon: &MToon) -> impl Iterator<Item = &TextureRef> {
    mtoon.textures()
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
    for (index, (name, base)) in tree.materials.iter().enumerate() {
        let Some(raw) = mtoons.get(name) else { continue };
        let value = within(raw.clone(), base, profile, name, manifest)?;
        mapped.push((index, name.clone(), value));
    }
    Ok(mapped)
}

fn check_finite(material: &MToon, name: &str) -> Result<(), Error> {
    let scalar = |field: &str, value: Option<f32>| -> Result<(), Error> {
        if let Some(v) = value
            && !v.is_finite()
        {
            return Err(Error::Input(format!(
                "material {name}: mtoon.{field} must be finite; got {v}"
            )));
        }
        Ok(())
    };
    let vec3 = |field: &str, value: Option<[f32; 3]>| -> Result<(), Error> {
        if let Some(arr) = value
            && arr.iter().any(|v| !v.is_finite())
        {
            return Err(Error::Input(format!(
                "material {name}: mtoon.{field} must be finite; got {arr:?}"
            )));
        }
        Ok(())
    };
    vec3("shadeColorFactor", material.shade_color_factor)?;
    scalar("shadingShiftFactor", material.shading_shift_factor)?;
    scalar("shadingToonyFactor", material.shading_toony_factor)?;
    scalar("giEqualizationFactor", material.gi_equalization_factor)?;
    vec3("matcapFactor", material.matcap_factor)?;
    vec3("parametricRimColorFactor", material.parametric_rim_color_factor)?;
    scalar("rimLightingMixFactor", material.rim_lighting_mix_factor)?;
    scalar(
        "parametricRimFresnelPowerFactor",
        material.parametric_rim_fresnel_power_factor,
    )?;
    scalar("parametricRimLiftFactor", material.parametric_rim_lift_factor)?;
    scalar("outlineWidthFactor", material.outline_width_factor)?;
    vec3("outlineColorFactor", material.outline_color_factor)?;
    scalar("outlineLightingMixFactor", material.outline_lighting_mix_factor)?;
    scalar(
        "uvAnimationScrollXSpeedFactor",
        material.uv_animation_scroll_x_speed_factor,
    )?;
    scalar(
        "uvAnimationScrollYSpeedFactor",
        material.uv_animation_scroll_y_speed_factor,
    )?;
    scalar(
        "uvAnimationRotationSpeedFactor",
        material.uv_animation_rotation_speed_factor,
    )?;
    for tex in material.textures() {
        scalar("texture.scale", tex.scale)?;
        scalar("texture.strength", tex.strength)?;
    }
    Ok(())
}

/// The nearest values the format allows, each change in the manifest.
fn within(
    mut material: MToon,
    base: &Material,
    profile: &Profile,
    name: &str,
    manifest: &mut Manifest,
) -> Result<MToon, Error> {
    check_finite(&material, name)?;
    if let Some(offset) = material.render_queue_offset_number {
        let alpha_mode = base.alpha_mode.as_ref().unwrap_or(&AlphaMode::Opaque);
        let z_write = material.transparent_with_z_write.unwrap_or(false);
        let (low, high) = match (alpha_mode, z_write) {
            (AlphaMode::Blend, false) => (-9_i32, 0_i32),
            (AlphaMode::Blend, true) => (0_i32, 9_i32),
            (AlphaMode::Opaque | AlphaMode::Mask, _) => (0_i32, 0_i32),
        };
        let clamped = offset.clamp(low, high);
        if clamped != offset {
            material.render_queue_offset_number = Some(clamped);
            entry(
                manifest,
                Kind::Converted,
                format!("material {name}"),
                format!(
                    "mtoon.renderQueueOffsetNumber {offset} is outside [{low}, {high}] for {alpha_mode:?} \
                     (transparentWithZWrite={z_write}); wrote {clamped}"
                ),
            );
        }
    }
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
        value["specVersion"] = json!(MTOON_SPEC_VERSION);
        let extensions = built.root["materials"][index]
            .as_object_mut()
            .expect("material entry is an object")
            .entry("extensions")
            .or_insert_with(|| json!({}))
            .as_object_mut()
            .expect("material extensions is an object");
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

#[cfg(test)]
mod tests {
    use kata_model::{AlphaMode, MToon, Material};

    use super::within;
    use crate::{Manifest, Profile};

    #[test]
    fn within_clamps_shading_shift_and_render_queue_by_alpha_mode() {
        let profile = Profile::builtin("vrm1").expect("vrm1");

        // shadingShiftFactor is clamped to [-1, 1].
        let shift = within(
            MToon {
                shading_shift_factor: Some(2.5),
                ..MToon::default()
            },
            &Material::default(),
            &profile,
            "skin",
            &mut Manifest::new(),
        )
        .expect("clamped");
        assert!(shift.shading_shift_factor.is_some_and(|v| (v - 1.0).abs() < 1e-6));

        // OPAQUE and MASK force renderQueueOffsetNumber to 0.
        for mode in [None, Some(AlphaMode::Opaque), Some(AlphaMode::Mask)] {
            let base = Material {
                alpha_mode: mode,
                ..Material::default()
            };
            let out = within(
                MToon {
                    render_queue_offset_number: Some(5),
                    ..MToon::default()
                },
                &base,
                &profile,
                "m",
                &mut Manifest::new(),
            )
            .expect("clamped");
            assert_eq!(out.render_queue_offset_number, Some(0));
        }

        // BLEND without zWrite clamps to [-9, 0]; with zWrite clamps to [0, 9].
        let blend = Material {
            alpha_mode: Some(AlphaMode::Blend),
            ..Material::default()
        };
        for (z_write, asked, expected) in [(false, 4, 0), (false, -20, -9), (true, -3, 0), (true, 25, 9)] {
            let out = within(
                MToon {
                    transparent_with_z_write: Some(z_write),
                    render_queue_offset_number: Some(asked),
                    ..MToon::default()
                },
                &blend,
                &profile,
                "glass",
                &mut Manifest::new(),
            )
            .expect("clamped");
            assert_eq!(out.render_queue_offset_number, Some(expected));
        }
    }

    #[test]
    fn within_rejects_nonfinite_mtoon_fields() {
        let profile = Profile::builtin("vrm1").expect("vrm1");
        for bad in [
            MToon {
                shading_shift_factor: Some(f32::NAN),
                ..MToon::default()
            },
            MToon {
                outline_width_factor: Some(f32::INFINITY),
                ..MToon::default()
            },
            MToon {
                shade_color_factor: Some([1.0, f32::NAN, 0.0]),
                ..MToon::default()
            },
        ] {
            assert!(within(bad, &Material::default(), &profile, "bad", &mut Manifest::new()).is_err());
        }
    }
}
