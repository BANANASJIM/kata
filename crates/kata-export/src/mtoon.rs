//! The VRM 1.0 mapping of a semantic toon material: `VRMC_materials_mtoon` from `KATA_materials_toon`.

use std::cmp::Ordering;
use std::collections::BTreeMap;

use kata_lib::gltf::{self, Built, MTOON, TOON};
use kata_lib::mtoon::{MToon, OutlineWidthMode, SPEC_VERSION};
use kata_model::{
    ChannelValue, Component, Interpolation, MM_PER_M, Material, Origin, OutlineMode, OutlineUnit, PartTree, Ramp,
    TextureRef, Toon, compact, registry,
};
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

/// Validate and clamp direct `MToon` definitions against the profile without legacy `KATA_materials_toon`.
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

/// Only upload textures that survive the mapping. The preview and writer use
/// the same `MToon` values, including approximations and defaulted fields.
pub fn map(
    tree: &mut PartTree,
    profile: &Profile,
    manifest: &mut Manifest,
) -> Result<Vec<(usize, String, MToon)>, Error> {
    let mut mapped = Vec::new();
    for (index, (name, material)) in tree.materials.iter().enumerate() {
        let Some(toon) = &material.toon else { continue };
        let defaults = toon.class.as_ref().and_then(|class| registry().classes.get(class));
        for semantic in toon.channels.keys().chain(
            defaults
                .into_iter()
                .flat_map(|d| d.keys())
                .filter(|k| !toon.channels.contains_key(*k)),
        ) {
            if !MAPPED.contains(&semantic.as_str()) {
                crate::lost(tree, manifest, name, &profile.name, semantic, "mtoon");
            }
        }
        if let Some(ramp) = &toon.ramp {
            if !ramp.rows.is_empty() {
                crate::lost(tree, manifest, name, &profile.name, "ramp.rows", "default ramp");
            }
            if ramp.stops.iter().any(|stop| stop.cool.is_some()) {
                crate::lost(tree, manifest, name, &profile.name, "ramp.cool", "warm stops");
            }
        }
        let value = within(mtoon(name, material, toon, manifest), profile, name, manifest)?;
        mapped.push((index, name.clone(), value));
    }
    for (_, name, value) in &mapped {
        tree.materials.get_mut(name).expect("mapped material").toon = Some(value.clone().into_toon());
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

pub fn write(mapped: Vec<(usize, String, MToon)>, built: &mut Built, manifest: &mut Manifest) -> Result<(), Error> {
    write_entries(mapped, built, manifest, &format!("{TOON} written as {MTOON}"))
}

pub fn write_direct(
    mapped: Vec<(usize, String, MToon)>,
    built: &mut Built,
    manifest: &mut Manifest,
) -> Result<(), Error> {
    write_entries(mapped, built, manifest, &format!("written as {MTOON}"))
}

fn write_entries(
    mapped: Vec<(usize, String, MToon)>,
    built: &mut Built,
    manifest: &mut Manifest,
    note: &str,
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
        entry(manifest, Kind::Converted, format!("material {name}"), note);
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

/// A channel the material states itself or through its class; the registry's own defaults are the format's.
fn stated(toon: &Toon, channel: &str) -> Option<ChannelValue> {
    registry()
        .resolve(toon, channel)
        .filter(|resolved| resolved.source != Origin::Registry)
        .map(|resolved| resolved.channel)
}

fn number(toon: &Toon, channel: &str) -> Option<f32> {
    serde_json::from_value(stated(toon, channel)?.value?).ok()
}

fn vector(toon: &Toon, channel: &str) -> Option<[f32; 3]> {
    serde_json::from_value(stated(toon, channel)?.value?).ok()
}

/// The texture of a channel; `MToon` reads each from one component, which the file shows as is if the channel reads another.
fn texture(
    toon: &Toon,
    channel: &str,
    expected: Component,
    subject: &str,
    manifest: &mut Manifest,
) -> Option<TextureRef> {
    let value = stated(toon, channel)?;
    let found = value
        .component
        .or_else(|| registry().channels.get(channel).and_then(|def| def.component));
    if value.texture.is_some() && found != Some(expected) {
        entry(
            manifest,
            Kind::Suspect,
            subject,
            format!(
                "the texture of {channel} is read from {found:?}; MToon reads {expected:?}, so it shows as is, unrepacked"
            ),
        );
    }
    value.texture
}

fn mtoon(name: &str, material: &Material, toon: &Toon, manifest: &mut Manifest) -> MToon {
    let subject = format!("material {name}");
    let shade = stated(toon, "shade");
    let (shade_color, shade_texture) = match shade {
        Some(ChannelValue {
            base_tint: Some(tint), ..
        }) => {
            let base = material.pbr_metallic_roughness.as_ref();
            let factor = base
                .and_then(|pbr| pbr.base_color_factor)
                .or_else(|| registry().core.pbr_metallic_roughness.as_ref()?.base_color_factor)
                .unwrap_or_default();
            (
                Some(std::array::from_fn(|axis| factor[axis] * tint[axis])),
                base.and_then(|pbr| pbr.base_color_texture.clone()),
            )
        }
        Some(shade) => (vector(toon, "shade"), shade.texture),
        None => (None, None),
    };
    let bias = stated(toon, "shadow_bias");
    let (ramp, origin) = registry().ramp(toon);
    let (shift, toony) = (origin == Origin::Material || bias.is_some())
        .then(|| shift_toony(ramp, &subject, manifest))
        .unzip();
    let constant = number(toon, "shadow_bias").unwrap_or_default()
        + bias.as_ref().and_then(|bias| bias.offset).unwrap_or_default();
    let shift_texture = texture(toon, "shadow_bias", Component::R, &subject, manifest).map(|texture| TextureRef {
        scale: bias.as_ref().and_then(|bias| bias.scale),
        ..texture
    });
    let outline = toon.outline.as_ref();
    let (mode, width) = outline.map_or((None, None), |outline| match (outline.mode, outline.unit) {
        (OutlineMode::None, _) => (Some(OutlineWidthMode::None), outline.width),
        (OutlineMode::Hull, OutlineUnit::ScreenRatio) => (Some(OutlineWidthMode::ScreenCoordinates), outline.width),
        (OutlineMode::Hull, OutlineUnit::WorldMm) => (
            Some(OutlineWidthMode::WorldCoordinates),
            outline.width.map(|width| width / MM_PER_M),
        ),
    });
    MToon {
        transparent_with_z_write: stated(toon, "order.z_write").and_then(|channel| channel.value?.as_bool()),
        render_queue_offset_number: stated(toon, "order.queue_offset")
            .and_then(|channel| i32::try_from(channel.value?.as_i64()?.clamp(i32::MIN.into(), i32::MAX.into())).ok()),
        shade_color_factor: shade_color,
        shade_multiply_texture: shade_texture,
        shading_shift_factor: shift.map(|shift| shift + constant),
        shading_shift_texture: shift_texture,
        shading_toony_factor: toony,
        gi_equalization_factor: number(toon, "gi_equalization"),
        matcap_factor: vector(toon, "matcap"),
        matcap_texture: stated(toon, "matcap").and_then(|channel| channel.texture),
        parametric_rim_color_factor: vector(toon, "rim.color"),
        rim_multiply_texture: stated(toon, "rim.color").and_then(|channel| channel.texture),
        rim_lighting_mix_factor: number(toon, "rim.lighting_mix"),
        parametric_rim_fresnel_power_factor: number(toon, "rim.fresnel_power"),
        parametric_rim_lift_factor: number(toon, "rim.lift"),
        outline_width_mode: mode,
        outline_width_factor: width,
        outline_width_multiply_texture: texture(toon, "outline.width", Component::G, &subject, manifest),
        outline_color_factor: vector(toon, "outline.color"),
        outline_lighting_mix_factor: number(toon, "outline.lighting_mix"),
        uv_animation_mask_texture: texture(toon, "uv_animation.mask", Component::B, &subject, manifest),
        uv_animation_scroll_x_speed_factor: number(toon, "uv_animation.scroll_x"),
        uv_animation_scroll_y_speed_factor: number(toon, "uv_animation.scroll_y"),
        uv_animation_rotation_speed_factor: number(toon, "uv_animation.rotation"),
    }
}

const MAPPED: [&str; 17] = [
    "shade",
    "shadow_bias",
    "gi_equalization",
    "matcap",
    "rim.color",
    "rim.lighting_mix",
    "rim.fresnel_power",
    "rim.lift",
    "outline.width",
    "outline.color",
    "outline.lighting_mix",
    "uv_animation.mask",
    "uv_animation.scroll_x",
    "uv_animation.scroll_y",
    "uv_animation.rotation",
    "order.z_write",
    "order.queue_offset",
];

/// `MToon`'s shift and toony for a two-colour linear ramp from `a` to `b` in N.L: shift = -(a+b)/2, toony = 1-(b-a)/2.
fn shift_toony(ramp: &Ramp, subject: &str, manifest: &mut Manifest) -> (f32, f32) {
    let [first, .., last] = &ramp.stops[..] else {
        unreachable!("a ramp has two stops")
    };
    let exact = last.at > first.at
        && last.at - first.at <= 2.0
        && ramp.stops.len() == 2
        && (first.color.as_str(), last.color.as_str()) == ("shade", "base")
        && ramp.interpolation == Interpolation::Linear;
    if !exact {
        entry(
            manifest,
            Kind::Suspect,
            subject,
            "MToon has one linear shade-to-base transition; the ramp is fitted to its first and last stops",
        );
    }
    let toony = (1.0 - (last.at - first.at) / 2.0).clamp(0.0, 1.0 - f32::EPSILON);
    (-(first.at + last.at) / 2.0, toony)
}
