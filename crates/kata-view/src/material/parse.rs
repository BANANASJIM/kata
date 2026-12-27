use std::collections::{BTreeMap, BTreeSet};

use kata_model::{AlphaMode, MagFilter, MinFilter, Sampler, Wrap};
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::ramp::parse_ramp;
use super::types::{
    BlendMode, CompareOp, Component, CoreSurface, CullMode, DrawState, MAGENTA, MatcapBlend, Prepared, ShadowReceive,
    ShadowReceiveMode, StencilConfig, StencilKey, StencilOp, StencilPassConfig, StructuredMaterial, TangentAxis,
    TextureBinding,
};
use crate::light;
use crate::program::hybrid_default;
use crate::recipe::MAX_SHADOW_LAYERS;
use crate::scene::Scene;
use crate::{Error, SceneInput};

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Sections {
    open_pbr: BTreeMap<String, Value>,
    kata_toon: BTreeMap<String, Value>,
    draw: BTreeMap<String, Value>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawStencilPass {
    #[serde(default = "default_true")]
    enabled: bool,
    #[serde(default = "default_one")]
    opacity: f32,
    #[serde(default, rename = "ref")]
    reference: Option<u32>,
    #[serde(default)]
    read_mask: Option<u32>,
    #[serde(default)]
    write_mask: Option<u32>,
    #[serde(default)]
    compare: Option<CompareOp>,
    #[serde(default)]
    pass_op: Option<StencilOp>,
    #[serde(default)]
    fail_op: Option<StencilOp>,
    #[serde(default)]
    depth_fail_op: Option<StencilOp>,
    #[serde(default)]
    depth_compare: Option<CompareOp>,
    #[serde(default)]
    cull: Option<CullMode>,
    #[serde(default)]
    blend_mode: Option<BlendMode>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawStencil {
    #[serde(default, rename = "ref")]
    reference: u32,
    #[serde(default = "default_mask")]
    read_mask: u32,
    #[serde(default = "default_mask")]
    write_mask: u32,
    #[serde(default = "default_always")]
    compare: CompareOp,
    #[serde(default)]
    pass_op: StencilOp,
    #[serde(default)]
    fail_op: StencilOp,
    #[serde(default)]
    depth_fail_op: StencilOp,
    #[serde(default)]
    passes: BTreeMap<String, RawStencilPass>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct RawShadowReceive {
    #[serde(default)]
    layer: u32,
    #[serde(default = "default_one")]
    weight: f32,
    #[serde(default = "default_radius")]
    radius: f32,
    #[serde(default = "default_one")]
    bias: f32,
    #[serde(default)]
    mode: ShadowReceiveMode,
}

const fn default_true() -> bool {
    true
}

const fn default_mask() -> u32 {
    0xFF
}

const fn default_always() -> CompareOp {
    CompareOp::Always
}

const fn default_one() -> f32 {
    1.0
}

const fn default_radius() -> f32 {
    1.2
}

pub(super) fn read_json<T: serde::de::DeserializeOwned>(value: &Value) -> Option<T> {
    serde_json::from_value(value.clone()).ok()
}

fn slot(name: &str, prefix: &str) -> Result<(), Error> {
    if name.starts_with(prefix) && name.len() > prefix.len() {
        Ok(())
    } else {
        Err(Error::Material(format!("expected {prefix}<name>, got {name}")))
    }
}

fn parse_wrap(value: &Value) -> Option<Wrap> {
    if let Some(code) = value.as_u64().and_then(|c| u32::try_from(c).ok()) {
        return Wrap::from_gl(code);
    }
    match value.as_str()? {
        "clamp_to_edge" | "clamp" => Some(Wrap::ClampToEdge),
        "mirrored_repeat" | "mirror" => Some(Wrap::MirroredRepeat),
        "repeat" | "periodic" => Some(Wrap::Repeat),
        _ => None,
    }
}

fn parse_mag_filter(value: &Value) -> Option<MagFilter> {
    if let Some(code) = value.as_u64().and_then(|c| u32::try_from(c).ok()) {
        return MagFilter::from_gl(code);
    }
    match value.as_str()? {
        "nearest" | "closest" => Some(MagFilter::Nearest),
        "linear" | "cubic" => Some(MagFilter::Linear),
        _ => None,
    }
}

fn parse_min_filter(value: &Value) -> Option<MinFilter> {
    if let Some(code) = value.as_u64().and_then(|c| u32::try_from(c).ok()) {
        return MinFilter::from_gl(code);
    }
    match value.as_str()? {
        "nearest" | "closest" => Some(MinFilter::Nearest),
        "linear" | "cubic" => Some(MinFilter::Linear),
        "nearest_mipmap_nearest" => Some(MinFilter::NearestMipmapNearest),
        "linear_mipmap_nearest" => Some(MinFilter::LinearMipmapNearest),
        "nearest_mipmap_linear" => Some(MinFilter::NearestMipmapLinear),
        "linear_mipmap_linear" => Some(MinFilter::LinearMipmapLinear),
        _ => None,
    }
}

fn parse_sampler(value: &Value) -> Option<Sampler> {
    let obj = value.as_object()?;
    let wrap_s = obj
        .get("wrapS")
        .or_else(|| obj.get("uaddressmode"))
        .and_then(parse_wrap);
    let wrap_t = obj
        .get("wrapT")
        .or_else(|| obj.get("vaddressmode"))
        .and_then(parse_wrap);
    let filter_type = obj.get("filtertype");
    let mag_filter = obj.get("magFilter").or(filter_type).and_then(parse_mag_filter);
    let min_filter = obj.get("minFilter").or(filter_type).and_then(parse_min_filter);
    Some(Sampler {
        mag_filter,
        min_filter,
        wrap_s,
        wrap_t,
    })
}

fn parse_scale(value: &Value) -> Option<f32> {
    if let Some(n) = read_json::<f32>(value) {
        return Some(n);
    }
    let [sx, sy] = read_json::<[f32; 2]>(value)?;
    Some(f32::midpoint(sx, sy))
}

fn parse_texture_binding(
    material_name: &str,
    path: &str,
    value: &Value,
    images: &BTreeMap<String, crate::TextureData>,
    missing: &mut BTreeSet<String>,
    missing_paths: &mut BTreeSet<String>,
) -> Result<Option<TextureBinding>, Error> {
    let Some(obj) = value.as_object() else {
        return Ok(None);
    };
    let Some(image_val) = obj.get("image") else {
        return Ok(None);
    };
    let Some(image) = image_val.as_str() else {
        return Err(Error::Material(format!(
            "{material_name}: {path}.image must be a string"
        )));
    };
    slot(image, "image/")?;
    if !images.contains_key(image) {
        missing.insert(image.to_owned());
        missing_paths.insert(path.to_owned());
        return Ok(None);
    }
    let component = obj
        .get("component")
        .and_then(Value::as_str)
        .map(|text| {
            Component::parse(text).ok_or_else(|| {
                Error::Material(format!(
                    "{material_name}: {path}.component must be r/g/b/a or x/y/z/w, got {text:?}"
                ))
            })
        })
        .transpose()?;
    let tex_coord = obj.get("texcoord").and_then(read_json::<u32>).unwrap_or(0);
    let sampler = obj.get("sampler").and_then(parse_sampler);
    let scale = obj.get("scale").and_then(parse_scale);
    let offset = obj.get("offset").and_then(read_json::<f32>);
    let factor = obj.get("factor").cloned();
    let transform = obj
        .get("extensions")
        .and_then(|ext| ext.get("KHR_texture_transform"))
        .cloned()
        .or_else(|| obj.get("transform").cloned());
    Ok(Some(TextureBinding {
        image: image.to_owned(),
        tex_coord,
        sampler,
        component,
        scale,
        offset,
        factor,
        transform,
    }))
}

fn collect_textures(
    material_name: &str,
    prefix: &str,
    map: &BTreeMap<String, Value>,
    images: &BTreeMap<String, crate::TextureData>,
    textures: &mut BTreeMap<String, TextureBinding>,
    missing: &mut BTreeSet<String>,
    missing_paths: &mut BTreeSet<String>,
) -> Result<(), Error> {
    for (key, value) in map {
        let path = format!("{prefix}.{key}");
        if let Some(obj) = value.as_object() {
            if obj.contains_key("image") {
                if let Some(binding) =
                    parse_texture_binding(material_name, &path, value, images, missing, missing_paths)?
                {
                    textures.insert(path, binding);
                }
            } else {
                let nested: BTreeMap<String, Value> = obj.iter().map(|(k, v)| (k.clone(), v.clone())).collect();
                collect_textures(material_name, &path, &nested, images, textures, missing, missing_paths)?;
            }
        }
    }
    Ok(())
}

fn parse_draw_state(
    name: &str,
    fields: &BTreeMap<String, Value>,
    losses: &mut Vec<String>,
) -> Result<DrawState, Error> {
    let mut draw = DrawState::default();
    for (key, value) in fields {
        match key.as_str() {
            "alpha_mode" => {
                draw.alpha_mode = match value.as_str() {
                    Some("opaque") => AlphaMode::Opaque,
                    Some("mask") => AlphaMode::Mask,
                    Some("blend") => AlphaMode::Blend,
                    _ => return Err(Error::Material(format!("{name}: invalid draw.alpha_mode {value}"))),
                };
            }
            "alpha_cutoff" => {
                draw.alpha_cutoff =
                    read_json(value).ok_or_else(|| Error::Material(format!("{name}: invalid draw.alpha_cutoff")))?;
            }
            "blend_mode" => {
                draw.blend_mode = read_json(value)
                    .ok_or_else(|| Error::Material(format!("{name}: invalid draw.blend_mode {value}")))?;
            }
            "double_sided" => {
                draw.double_sided = value
                    .as_bool()
                    .ok_or_else(|| Error::Material(format!("{name}: invalid draw.double_sided")))?;
            }
            "render_queue" => {
                draw.render_queue =
                    read_json(value).ok_or_else(|| Error::Material(format!("{name}: invalid draw.render_queue")))?;
            }
            "depth_write" => {
                draw.depth_write = Some(
                    value
                        .as_bool()
                        .ok_or_else(|| Error::Material(format!("{name}: invalid draw.depth_write")))?,
                );
            }
            "stencil" => {
                draw.stencil = Some(parse_stencil(name, value)?);
            }
            "cast_shadow" => {
                draw.cast_shadow = parse_cast_shadow(name, value)?;
            }
            "receive_shadow" => {
                draw.receive_shadow = parse_receive_shadow(name, value)?;
            }
            _ => losses.push(format!("{name}: draw.{key}")),
        }
    }
    Ok(draw)
}

fn parse_stencil(name: &str, value: &Value) -> Result<StencilConfig, Error> {
    let raw: RawStencil = serde_json::from_value(value.clone())
        .map_err(|err| Error::Material(format!("{name}: invalid draw.stencil: {err}")))?;
    let passes = raw
        .passes
        .into_iter()
        .map(|(pass_id, p)| {
            if !(0.0..=1.0).contains(&p.opacity) {
                return Err(Error::Material(format!(
                    "{name}: draw.stencil.passes.{pass_id}.opacity must be in [0, 1], got {}",
                    p.opacity
                )));
            }
            Ok((
                pass_id,
                StencilPassConfig {
                    enabled: p.enabled,
                    opacity: p.opacity,
                    reference: p.reference,
                    compare: p.compare,
                    pass_op: p.pass_op,
                    fail_op: p.fail_op,
                    depth_fail_op: p.depth_fail_op,
                    read_mask: p.read_mask,
                    write_mask: p.write_mask,
                    depth_compare: p.depth_compare,
                    cull: p.cull,
                    blend_mode: p.blend_mode,
                },
            ))
        })
        .collect::<Result<_, _>>()?;
    Ok(StencilConfig {
        reference: raw.reference,
        state: StencilKey {
            compare: raw.compare,
            pass_op: raw.pass_op,
            fail_op: raw.fail_op,
            depth_fail_op: raw.depth_fail_op,
            read_mask: raw.read_mask,
            write_mask: raw.write_mask,
        },
        passes,
    })
}

fn parse_cast_shadow(name: &str, value: &Value) -> Result<u32, Error> {
    if let Some(enabled) = value.as_bool() {
        return Ok(u32::from(enabled));
    }
    if let Some(mask) = value.as_u64() {
        return u32::try_from(mask).map_err(|_| Error::Material(format!("{name}: draw.cast_shadow out of u32 range")));
    }
    if let Some(layers) = value.as_array() {
        let mut mask = 0u32;
        for item in layers {
            let idx = item
                .as_u64()
                .and_then(|v| usize::try_from(v).ok())
                .filter(|&v| v < MAX_SHADOW_LAYERS)
                .ok_or_else(|| {
                    Error::Material(format!(
                        "{name}: draw.cast_shadow layer index {item} must be in 0..{MAX_SHADOW_LAYERS}"
                    ))
                })?;
            mask |= 1u32 << idx;
        }
        return Ok(mask);
    }
    Err(Error::Material(format!(
        "{name}: draw.cast_shadow must be bool, integer bitmask, or list of layer indices"
    )))
}

fn parse_receive_shadow(name: &str, value: &Value) -> Result<ShadowReceive, Error> {
    if let Some(enabled) = value.as_bool() {
        return Ok(ShadowReceive {
            weight: if enabled { 1.0 } else { 0.0 },
            ..ShadowReceive::default()
        });
    }
    if let Some(weight) = read_json::<f32>(value) {
        return Ok(ShadowReceive {
            weight,
            ..ShadowReceive::default()
        });
    }
    if value.is_object() {
        let raw: RawShadowReceive = serde_json::from_value(value.clone())
            .map_err(|err| Error::Material(format!("{name}: invalid draw.receive_shadow: {err}")))?;
        if raw.layer as usize >= MAX_SHADOW_LAYERS {
            return Err(Error::Material(format!(
                "{name}: draw.receive_shadow.layer {} must be in 0..{MAX_SHADOW_LAYERS}",
                raw.layer
            )));
        }
        return Ok(ShadowReceive {
            layer: raw.layer,
            weight: raw.weight,
            radius: raw.radius,
            bias: raw.bias,
            mode: raw.mode,
        });
    }
    Err(Error::Material(format!(
        "{name}: draw.receive_shadow must be bool, number, or object"
    )))
}

fn parse_core_surface(
    open_pbr: &BTreeMap<String, Value>,
    textures: &BTreeMap<String, TextureBinding>,
    missing_paths: &BTreeSet<String>,
    fallback_base: [f32; 3],
) -> CoreSurface {
    let mut surface = CoreSurface::with_base(fallback_base);
    let base_weight = open_pbr.get("base_weight").and_then(read_json::<f32>).unwrap_or(1.0);
    if let Some(binding) = textures.get("open_pbr.base_color") {
        let tint = binding
            .factor
            .as_ref()
            .and_then(read_json::<[f32; 3]>)
            .unwrap_or([1.0, 1.0, 1.0]);
        surface.base_color = tint.map(|c| c * base_weight);
        surface.base_color_texture = Some(binding.clone());
    } else if missing_paths.contains("open_pbr.base_color") {
        surface.base_color = MAGENTA;
    } else if let Some(rgb) = open_pbr.get("base_color").and_then(read_json::<[f32; 3]>) {
        surface.base_color = rgb.map(|c| c * base_weight);
    } else {
        surface.base_color = fallback_base.map(|c| c * base_weight);
    }

    if let Some(binding) = textures.get("open_pbr.geometry_opacity") {
        surface.opacity = binding.factor.as_ref().and_then(read_json::<f32>).unwrap_or(1.0);
        surface.opacity_texture = Some(binding.clone());
    } else if let Some(alpha) = open_pbr.get("geometry_opacity").and_then(read_json::<f32>) {
        surface.opacity = alpha;
    }
    if let Some(scale) = textures
        .get("open_pbr.geometry_normal")
        .and_then(|binding| binding.scale)
    {
        surface.normal_scale = scale;
    }
    if let Some(binding) = textures.get("open_pbr.specular_roughness") {
        surface.roughness = binding.factor.as_ref().and_then(read_json::<f32>).unwrap_or(1.0);
    } else if let Some(rough) = open_pbr.get("specular_roughness").and_then(read_json::<f32>) {
        surface.roughness = rough;
    }
    if let Some(binding) = textures.get("open_pbr.base_metalness") {
        surface.metalness = binding.factor.as_ref().and_then(read_json::<f32>).unwrap_or(1.0);
    } else if let Some(metal) = open_pbr.get("base_metalness").and_then(read_json::<f32>) {
        surface.metalness = metal;
    }

    if let Some(w) = open_pbr.get("specular_weight").and_then(read_json::<f32>) {
        surface.specular_weight = w;
    }
    if let Some(c) = open_pbr.get("specular_color").and_then(read_json::<[f32; 3]>) {
        surface.specular_color = c;
    }
    if let Some(ior) = open_pbr.get("specular_ior").and_then(read_json::<f32>) {
        surface.specular_ior = ior;
    }
    if let Some(w) = open_pbr.get("coat_weight").and_then(read_json::<f32>) {
        surface.coat_weight = w;
    }
    if let Some(r) = open_pbr.get("coat_roughness").and_then(read_json::<f32>) {
        surface.coat_roughness = r;
    }
    if let Some(w) = open_pbr.get("fuzz_weight").and_then(read_json::<f32>) {
        surface.fuzz_weight = w;
    }
    if let Some(c) = open_pbr.get("fuzz_color").and_then(read_json::<[f32; 3]>) {
        surface.fuzz_color = c;
    }
    if let Some(r) = open_pbr.get("fuzz_roughness").and_then(read_json::<f32>) {
        surface.fuzz_roughness = r;
    }
    if let Some(w) = open_pbr.get("subsurface_weight").and_then(read_json::<f32>) {
        surface.subsurface_weight = w;
    }
    if let Some(c) = open_pbr.get("subsurface_color").and_then(read_json::<[f32; 3]>) {
        surface.subsurface_color = c;
    }

    let luminance = open_pbr
        .get("emission_luminance")
        .and_then(read_json::<f32>)
        .unwrap_or(0.0);
    // When emission_color is textured, bind() already carries its factor so s.emissive holds luminance only.
    let emission_rgb = if textures.contains_key("open_pbr.emission_color") {
        [1.0, 1.0, 1.0]
    } else if missing_paths.contains("open_pbr.emission_color") {
        MAGENTA
    } else {
        open_pbr
            .get("emission_color")
            .and_then(read_json::<[f32; 3]>)
            .unwrap_or([1.0, 1.0, 1.0])
    };
    surface.emission = emission_rgb.map(|c| c * luminance);
    surface
}

fn parse_reference_frame(name: &str, value: &Value) -> Result<String, Error> {
    let frame = value.as_str().filter(|frame| light::is_name(frame));
    frame.map(str::to_owned).ok_or_else(|| {
        Error::Material(format!(
            "{name}: kata_toon.reference_frame must name a frame, got {value}"
        ))
    })
}

fn parse_matcap_blend(name: &str, value: &Value) -> Result<MatcapBlend, Error> {
    if value.is_string()
        && let Some(blend) = read_json::<MatcapBlend>(value)
    {
        return Ok(blend);
    }
    Err(Error::Material(format!(
        "{name}: kata_toon.matcap_blend got {value}, allowed: add, multiply, screen"
    )))
}

fn parse_specular_tangent_axis(name: &str, kata_toon: &BTreeMap<String, Value>) -> Result<TangentAxis, Error> {
    let Some(band) = kata_toon.get("specular_band") else {
        return Ok(TangentAxis::U);
    };
    let Some(obj) = band.as_object() else {
        return Err(Error::Material(format!(
            "{name}: kata_toon.specular_band must be an object, got {band}"
        )));
    };
    if let Some(value) = obj.get("shadow_gain") {
        let is_tex = value.as_object().is_some_and(|m| m.contains_key("image"));
        let is_nonneg = value
            .as_f64()
            .is_some_and(|v| v.is_finite() && (0.0..=f64::from(f32::MAX)).contains(&v));
        if !is_tex && !is_nonneg {
            return Err(Error::Material(format!(
                "{name}: kata_toon.specular_band.shadow_gain got {value}, allowed: a finite non-negative number or texture binding"
            )));
        }
    }
    if let Some(value) = obj.get("view_pitch_clamp") {
        let is_tex = value.as_object().is_some_and(|m| m.contains_key("image"));
        let is_unit = value.as_f64().is_some_and(|v| (0.0..=1.0).contains(&v));
        if !is_tex && !is_unit {
            return Err(Error::Material(format!(
                "{name}: kata_toon.specular_band.view_pitch_clamp got {value}, allowed: a finite number in [0, 1] or texture binding"
            )));
        }
    }
    let Some(axis_val) = obj.get("tangent_axis") else {
        return Ok(TangentAxis::U);
    };
    if axis_val.is_string()
        && let Some(axis) = read_json::<TangentAxis>(axis_val)
    {
        return Ok(axis);
    }
    Err(Error::Material(format!(
        "{name}: kata_toon.specular_band.tangent_axis got {axis_val}, allowed: u, v"
    )))
}

/// A number of `shadow_transition` as the shader holds it, or None where a texture gives it.
fn transition_number(name: &str, fields: &Map<String, Value>, key: &str) -> Result<Option<f32>, Error> {
    let path = format!("kata_toon.shadow_transition.{key}");
    let value = fields.get(key).cloned().unwrap_or_else(|| hybrid_default(&path));
    if value.get("image").is_some() {
        return Ok(None);
    }
    let number = read_json::<f32>(&value).filter(|number| number.is_finite());
    number
        .map(Some)
        .ok_or_else(|| Error::Material(format!("{name}: {path} must be a finite number, got {value}")))
}

fn check_shadow_transition(name: &str, value: &Value) -> Result<(), Error> {
    let fail = |what: String| Err(Error::Material(format!("{name}: kata_toon.shadow_transition{what}")));
    let Some(fields) = value.as_object() else {
        return fail(format!(" must be an object, got {value}"));
    };
    for key in ["width", "grazing_width"] {
        if let Some(width) = transition_number(name, fields, key)?
            && width <= 0.0
        {
            return fail(format!(".{key} must be positive, got {width}"));
        }
    }
    // A textured end can hold anything in 0..1, so the other end only has to leave it room.
    let start = transition_number(name, fields, "horizontal_start")?.unwrap_or(0.0);
    let end = transition_number(name, fields, "horizontal_end")?.unwrap_or(1.0);
    if !(0.0 <= start && start < end && end <= 1.0) {
        return fail(format!(
            " needs 0 <= horizontal_start < horizontal_end <= 1, got {start} and {end}"
        ));
    }
    Ok(())
}

fn check_npr_fields(name: &str, kata_toon: &BTreeMap<String, Value>) -> Result<(), Error> {
    if let Some(value) = kata_toon.get("ramp_row_count") {
        let valid = value.as_u64().is_some_and(|n| (1..=u64::from(u32::MAX)).contains(&n));
        if !valid {
            return Err(Error::Material(format!(
                "{name}: kata_toon.ramp_row_count got {value}, allowed: an integer in [1, {}]",
                u32::MAX
            )));
        }
    }
    if let Some(value) = kata_toon.get("ramp_id") {
        let is_tex = value.as_object().is_some_and(|obj| obj.contains_key("image"));
        let is_u32 = value.as_u64().is_some_and(|n| u32::try_from(n).is_ok());
        if !is_tex && !is_u32 {
            return Err(Error::Material(format!(
                "{name}: kata_toon.ramp_id got {value}, allowed: a non-negative u32 integer or texture binding"
            )));
        }
    }
    if let Some(value) = kata_toon.get("ramp_texture")
        && !value.as_object().is_some_and(|obj| obj.contains_key("image"))
    {
        return Err(Error::Material(format!(
            "{name}: kata_toon.ramp_texture got {value}, allowed: a texture binding mapping with 'image'"
        )));
    }
    if let Some(value) = kata_toon.get("occlusion_shadow_bias") {
        let is_tex = value.as_object().is_some_and(|obj| obj.contains_key("image"));
        let is_nonneg = value
            .as_f64()
            .is_some_and(|v| v.is_finite() && (0.0..=f64::from(f32::MAX)).contains(&v));
        if !is_tex && !is_nonneg {
            return Err(Error::Material(format!(
                "{name}: kata_toon.occlusion_shadow_bias got {value}, allowed: a finite non-negative number or texture binding"
            )));
        }
    }
    for key in ["occlusion", "matcap_mask"] {
        if let Some(value) = kata_toon.get(key) {
            let is_tex = value.as_object().is_some_and(|obj| obj.contains_key("image"));
            let is_unit = value.as_f64().is_some_and(|v| (0.0..=1.0).contains(&v));
            if !is_tex && !is_unit {
                return Err(Error::Material(format!(
                    "{name}: kata_toon.{key} got {value}, allowed: a finite number in [0, 1] or texture binding"
                )));
            }
        }
    }
    Ok(())
}

pub fn prepare(input: &SceneInput<'_>, scene: &Scene, fallback_base: [f32; 3]) -> Result<Prepared, Error> {
    for name in input.materials.keys() {
        slot(name, "material/")?;
    }
    for name in input.images.keys() {
        slot(name, "image/")?;
    }
    let mut out = Prepared {
        materials: BTreeMap::new(),
        missing: BTreeSet::new(),
        losses: Vec::new(),
    };
    for name in scene.shown.iter().filter_map(|p| p.material) {
        if out.materials.contains_key(name) {
            continue;
        }
        slot(name, "material/")?;
        let sections: Sections = if let Some(data) = input.materials.get(name) {
            serde_json::from_value(data.clone()).map_err(|err| Error::Material(format!("{name}: {err}")))?
        } else {
            out.missing.insert(name.to_owned());
            Sections {
                open_pbr: BTreeMap::from([("base_color".into(), json!(MAGENTA))]),
                ..Sections::default()
            }
        };
        let outline = super::toon::parse(name, &sections.kata_toon)?;
        let mut textures = BTreeMap::new();
        let mut missing_textures = BTreeSet::new();
        collect_textures(
            name,
            "open_pbr",
            &sections.open_pbr,
            input.images,
            &mut textures,
            &mut out.missing,
            &mut missing_textures,
        )?;
        collect_textures(
            name,
            "kata_toon",
            &sections.kata_toon,
            input.images,
            &mut textures,
            &mut out.missing,
            &mut missing_textures,
        )?;
        let surface = parse_core_surface(&sections.open_pbr, &textures, &missing_textures, fallback_base);
        let draw = parse_draw_state(name, &sections.draw, &mut out.losses)?;
        if (surface.opacity < 1.0 || surface.opacity_texture.is_some()) && draw.alpha_mode == AlphaMode::Opaque {
            out.losses
                .push(format!("{name}: open_pbr.geometry_opacity ignored in opaque mode"));
        }
        check_npr_fields(name, &sections.kata_toon)?;
        let ramp = parse_ramp(name, &sections.kata_toon)?;
        let matcap_blend = sections
            .kata_toon
            .get("matcap_blend")
            .map(|value| parse_matcap_blend(name, value))
            .transpose()?
            .unwrap_or_default();
        let specular_tangent_axis = parse_specular_tangent_axis(name, &sections.kata_toon)?;
        let has_toon = !sections.kata_toon.is_empty();
        let reference_frame = sections
            .kata_toon
            .get("reference_frame")
            .map(|value| parse_reference_frame(name, value))
            .transpose()?;
        if let Some(value) = sections.kata_toon.get("shadow_transition") {
            check_shadow_transition(name, value)?;
        }
        out.materials.insert(
            name.to_owned(),
            StructuredMaterial {
                surface,
                draw,
                outline,
                ramp,
                matcap_blend,
                specular_tangent_axis,
                has_toon,
                reference_frame,
                raw_open_pbr: sections.open_pbr,
                raw_kata_toon: sections.kata_toon,
                raw_draw: sections.draw,
                textures,
                missing_textures,
            },
        );
    }
    Ok(out)
}
