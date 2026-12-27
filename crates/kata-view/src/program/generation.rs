use std::collections::BTreeSet;
use std::fmt::Write as _;

use kata_model::ColorSpace;
use serde_json::Value;

use super::{ABI_SOURCE, COLOR_PASS, HOST, Manifest, PASS_OPACITY, Program, VertexMode};
use crate::light::LIGHTS;
use crate::material::{BlendMode, ChannelType};
use crate::recipe::MAX_SHADOW_LAYERS;

pub(super) fn prelude(
    manifest: &Manifest,
    active: Option<&BTreeSet<String>>,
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
    std::iter::once(format!("override {PASS_OPACITY}: f32 = 1.0;\n{extrude}"))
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
                .replace(
                    "PASS_IS_MULTIPLY",
                    if pass.blend == Some(BlendMode::Multiply) {
                        "true"
                    } else {
                        "false"
                    },
                )
                .replace(
                    "PASS_IS_PREMULTIPLIED",
                    if pass.blend == Some(BlendMode::Premultiplied) {
                        "true"
                    } else {
                        "false"
                    },
                )
                .replace("PASS_HAS_BLEND", if pass.blend.is_some() { "true" } else { "false" })
        }))
        .collect()
}

pub(super) fn host() -> String {
    format!(
        "enable primitive_index;\nconst LIGHTS: u32 = {LIGHTS}u;\nconst SHADOW_LAYERS: u32 = {MAX_SHADOW_LAYERS}u;\n{HOST}"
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

/// The input bindings with their accessors, and the params constant.
fn generated(manifest: &Manifest, active: Option<&BTreeSet<String>>, vertex_inputs: &BTreeSet<String>) -> String {
    let count = manifest.inputs.len().max(1);
    let mut text = format!(
        "struct KataInputs {{\n    values: array<vec4<f32>, {count}>,\n    decode: array<vec4<f32>, {count}>,\n    uv: array<vec4<f32>, {count}>,\n    transform: array<vec4<f32>, {count}>,\n}}\n\
         @group(2) @binding(0) var<uniform> kata_inputs: KataInputs;\n"
    );
    let mut slot = 0;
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
        let (sample, size_expr) = if active.is_none_or(|set| set.contains(name)) {
            let [texture, sampler] = [1, 2].map(|b| b + slot * 2);
            slot += 1;
            writeln!(
                text,
                "@group(2) @binding({texture}) var kata_input_{index}: texture_2d<f32>;\n\
                 @group(2) @binding({sampler}) var kata_sampler_{index}: sampler;"
            )
            .expect("string");
            let sample = if vertex_inputs.contains(name) || input.mipmaps == Some(false) {
                format!(
                    "textureSampleLevel(kata_input_{index}, kata_sampler_{index}, kata_uv(uv, kata_inputs.uv[{index}], kata_inputs.transform[{index}]), 0.0)"
                )
            } else {
                format!(
                    "textureSample(kata_input_{index}, kata_sampler_{index}, kata_uv(uv, kata_inputs.uv[{index}], kata_inputs.transform[{index}]))"
                )
            };
            (sample, format!("textureDimensions(kata_input_{index})"))
        } else {
            ("vec4<f32>(1.0)".to_owned(), "vec2<u32>(1u)".to_owned())
        };
        writeln!(
            text,
            "fn has_{name}() -> bool {{ return kata_inputs.transform[{index}].w > 0.5; }}\n\
             fn textured_{name}() -> bool {{ return kata_inputs.decode[{index}].x > 0.5; }}\n\
             fn size_{name}() -> vec2<u32> {{ return {size_expr}; }}\n\
             fn coord_{name}(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {{ return select(a, b, kata_inputs.transform[{index}].z == 1.0); }}\n\
             fn uv_{name}(g: Geometry) -> vec2<f32> {{ return coord_{name}(g.uv0, g.uv1); }}\n\
             fn read_{name}(uv: vec2<f32>) -> {ty} {{\n\
                 let sample = {sample};\n\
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
