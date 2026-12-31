use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use kata_model::ColorSpace;
use serde_json::Value;

use super::{ABI_SOURCE, COLOR_PASS, HOST, Manifest, PASS_BLEND, PASS_OPACITY, Program, VertexMode};
use crate::light::LIGHTS;
use crate::material::ChannelType;
use crate::recipe::MAX_SHADOW_LAYERS;

pub(super) type ActiveInputs<'a> = (&'a BTreeSet<String>, usize, &'a BTreeMap<String, Vec<usize>>);

pub(super) fn prelude(
    manifest: &Manifest,
    active: Option<ActiveInputs<'_>>,
    vertex_inputs: &BTreeSet<String>,
) -> String {
    format!(
        "{}\n{ABI_SOURCE}\n{}\n",
        host(),
        generated(manifest, active, vertex_inputs)
    )
}

pub(super) fn fragments(manifest: &Manifest) -> String {
    let extrude = if manifest.passes.iter().any(|p| p.vertex == VertexMode::Extrude) {
        include_str!("../hull.wgsl")
    } else {
        ""
    };
    std::iter::once(format!(
        "override {PASS_OPACITY}: f32 = 1.0;\noverride {PASS_BLEND}: u32 = 0u;\n{extrude}"
    ))
    .chain(manifest.passes.iter().enumerate().map(|(index, pass)| {
        COLOR_PASS
            .replace("ENTRY", &pass.entry)
            .replace("kata_color", &format!("kata_pass_{index}"))
            .replace(
                "IS_EXTRUDE",
                if pass.vertex == VertexMode::Extrude {
                    "true"
                } else {
                    "false"
                },
            )
            .replace("IS_SURFACE", if index == 0 { "true" } else { "false" })
            .replace(
                "MOVE_ALPHA",
                if index == 0 && manifest.displaced_alpha {
                    "true"
                } else {
                    "false"
                },
            )
    }))
    .collect()
}

pub(super) fn host() -> String {
    format!(
        "enable primitive_index;\nconst LIGHTS: u32 = {LIGHTS}u;\nconst SHADOW_LAYERS: u32 = {MAX_SHADOW_LAYERS}u;\n\
         const KATA_EPSILON: f32 = {:e};\n{HOST}",
        f32::EPSILON
    )
}

const fn wgsl(ty: ChannelType) -> &'static str {
    match ty {
        ChannelType::F32 => "f32",
        ChannelType::Vec2 => "vec2<f32>",
        ChannelType::Vec3 => "vec3<f32>",
        ChannelType::Vec4 => "vec4<f32>",
        ChannelType::U32 => "u32",
        ChannelType::I32 => "i32",
        ChannelType::Bool => "bool",
    }
}

fn literal(ty: ChannelType, value: &Value) -> String {
    let numbers: Vec<f64> = value.as_array().map_or_else(
        || vec![value.as_f64().unwrap_or_default()],
        |items| items.iter().filter_map(Value::as_f64).collect(),
    );
    let floats = numbers
        .iter()
        .map(|number| format!("{number:?}"))
        .collect::<Vec<_>>()
        .join(", ");
    match ty {
        ChannelType::F32 => floats,
        ChannelType::Vec2 | ChannelType::Vec3 | ChannelType::Vec4 => format!("{}({floats})", wgsl(ty)),
        ChannelType::U32 => format!("{value}u"),
        ChannelType::I32 => format!("{value}i"),
        ChannelType::Bool => value.to_string(),
    }
}

fn sample_statement(index: usize, use_level: bool, slots: &[usize]) -> String {
    let sample_call = |pool_idx: usize| {
        if use_level {
            format!("textureSampleLevel(kata_input_{index}, kata_pool_{pool_idx}, uv_t, 0.0)")
        } else {
            format!("textureSample(kata_input_{index}, kata_pool_{pool_idx}, uv_t)")
        }
    };
    if slots.len() <= 1 {
        let s = slots.first().copied().unwrap_or(0);
        return format!(
            "let uv_t = kata_uv(uv, kata_inputs.uv[{index}], kata_inputs.transform[{index}]);\n    let sample = {};",
            sample_call(s)
        );
    }
    let mut cases = String::new();
    for &s in &slots[..slots.len() - 1] {
        writeln!(cases, "        case {s}u: {{ sample = {}; }}", sample_call(s)).expect("string");
    }
    let last = *slots.last().expect("non-empty");
    writeln!(cases, "        default: {{ sample = {}; }}", sample_call(last)).expect("string");
    format!(
        "let uv_t = kata_uv(uv, kata_inputs.uv[{index}], kata_inputs.transform[{index}]);\n    \
         var sample = vec4<f32>(1.0);\n    \
         switch u32(round(kata_inputs.sampler_slot[{index}].x)) {{\n{cases}    }}"
    )
}

/// The input bindings with their shared sampler pool, accessors, and the params constant.
fn generated(manifest: &Manifest, active: Option<ActiveInputs<'_>>, vertex_inputs: &BTreeSet<String>) -> String {
    let count = manifest.inputs.len().max(1);
    let mut text = format!(
        "struct KataInputs {{\n    values: array<vec4<f32>, {count}>,\n    decode: array<vec4<f32>, {count}>,\n    uv: array<vec4<f32>, {count}>,\n    transform: array<vec4<f32>, {count}>,\n    sampler_slot: array<vec4<f32>, {count}>,\n}}\n\
         @group(2) @binding(0) var<uniform> kata_inputs: KataInputs;\n"
    );
    let pool_size = match active {
        Some((_, size, _)) => size,
        None => usize::from(!manifest.inputs.is_empty()),
    };
    for s in 0..pool_size {
        writeln!(text, "@group(2) @binding({}) var kata_pool_{s}: sampler;", 1 + s).expect("string");
    }
    let mut tex_slot = 0usize;
    for (index, (name, input)) in manifest.inputs.iter().enumerate() {
        let colour = Program::encoding(input).color_space == ColorSpace::Srgb;
        let pick = |swizzle: &str| format!("select(value{swizzle}, decoded{swizzle}, decode.x > 0.5)");
        let scalar = "select(value.x, decoded[u32(decode.w)], decode.x > 0.5)".to_owned();
        let expr = match input.ty {
            ChannelType::Vec3 if colour => "value.rgb * sample.rgb".to_owned(),
            ChannelType::Vec4 if colour => "value * sample".to_owned(),
            ChannelType::F32 => scalar,
            ChannelType::Vec2 => pick(".xy"),
            ChannelType::Vec3 => pick(".xyz"),
            ChannelType::Vec4 => pick(""),
            ChannelType::U32 => format!("u32(round(max(0.0, {scalar})))"),
            ChannelType::I32 => format!("i32(round({scalar}))"),
            ChannelType::Bool => format!("{scalar} > 0.5"),
        };
        let is_active = active.is_none_or(|(set, _, _)| set.contains(name));
        let (sample_stmt, size_expr) = if is_active {
            let binding = 1 + pool_size + tex_slot;
            tex_slot += 1;
            writeln!(
                text,
                "@group(2) @binding({binding}) var kata_input_{index}: texture_2d<f32>;"
            )
            .expect("string");
            let use_level = vertex_inputs.contains(name) || input.mipmaps == Some(false);
            let slots: &[usize] = match active {
                Some((_, _, map)) => map.get(name).map_or(&[0][..], Vec::as_slice),
                None => &[0][..],
            };
            (
                sample_statement(index, use_level, slots),
                format!("textureDimensions(kata_input_{index})"),
            )
        } else {
            ("let sample = vec4<f32>(1.0);".to_owned(), "vec2<u32>(1u)".to_owned())
        };
        writeln!(
            text,
            "fn has_{name}() -> bool {{ return kata_inputs.transform[{index}].w > 0.5; }}\n\
             fn textured_{name}() -> bool {{ return kata_inputs.decode[{index}].x > 0.5; }}\n\
             fn size_{name}() -> vec2<u32> {{ return {size_expr}; }}\n\
             fn coord_{name}(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {{ return select(a, b, kata_inputs.transform[{index}].z == 1.0); }}\n\
             fn uv_{name}(g: Geometry) -> vec2<f32> {{ return coord_{name}(g.uv0, g.uv1); }}\n\
             fn read_{name}(uv: vec2<f32>) -> {ty} {{\n\
                 {sample_stmt}\n\
                 let value = kata_inputs.values[{index}];\n\
                 let decode = kata_inputs.decode[{index}];\n\
                 let decoded = sample * decode.y + decode.z;\n\
                 return {expr};\n\
             }}",
            ty = wgsl(input.ty)
        )
        .expect("string");
    }
    if !manifest.params.is_empty() {
        let fields: Vec<String> = manifest
            .params
            .iter()
            .map(|(name, param)| format!("    {name}: {},\n", wgsl(param.ty)))
            .collect();
        let values: Vec<String> = manifest
            .params
            .values()
            .map(|param| literal(param.ty, &param.default))
            .collect();
        write!(
            text,
            "struct Params {{\n{}}}\nconst params = Params({});\n",
            fields.concat(),
            values.join(", ")
        )
        .expect("writing to a string");
    }
    text
}
