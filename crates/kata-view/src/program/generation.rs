use super::{ABI_SOURCE, COLOR_PASS, HOST, Manifest, Program};
use crate::light::LIGHTS;
use kata_model::{ChannelType, ColorSpace, registry};
use serde_json::Value;
use std::collections::BTreeSet;
use std::fmt::Write as _;

pub(super) fn prelude(manifest: &Manifest, active: Option<&BTreeSet<String>>) -> String {
    format!("{}\n{ABI_SOURCE}\n{}\n", host(), generated(manifest, active))
}

pub(super) fn fragments(manifest: &Manifest) -> String {
    let hull = if manifest.passes.iter().skip(1).any(|p| p.id == "hull") {
        include_str!("../hull.wgsl")
    } else {
        ""
    };
    std::iter::once(hull.to_owned())
        .chain(manifest.passes.iter().enumerate().map(|(index, pass)| {
            // A single-pass kata.shading/1 manifest can give its surface any id.
            let id = if index == 0 { "surface" } else { &pass.id };
            COLOR_PASS
                .replace("ENTRY", &pass.entry)
                .replace("kata_color", &format!("kata_{id}"))
                .replace("IS_HULL", if id == "hull" { "true" } else { "false" })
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
    format!("enable primitive_index;\nconst LIGHTS: u32 = {LIGHTS}u;\n{HOST}")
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
fn generated(manifest: &Manifest, active: Option<&BTreeSet<String>>) -> String {
    let count = manifest.inputs.len().max(1);
    let mut text = format!(
        "struct KataInputs {{\n    values: array<vec4<f32>, {count}>,\n    decode: array<vec4<f32>, {count}>,\n    uv: array<vec4<f32>, {count}>,\n    transform: array<vec4<f32>, {count}>,\n}}\n\
         @group(2) @binding(0) var<uniform> kata_inputs: KataInputs;\n"
    );
    let mut slot = 0;
    for (index, (name, input)) in manifest.inputs.iter().enumerate() {
        let colour = Program::encoding(input).color_space == ColorSpace::Srgb;
        let pick = |swizzle: &str| format!("select(value{swizzle}, decoded{swizzle}, decode.x > 0.5)");
        let scalar = pick("[u32(decode.w)]");
        let body = match input.ty {
            ChannelType::Vec3 if colour => "value.rgb * sample.rgb".to_owned(),
            ChannelType::Vec4 if colour => "value * sample".to_owned(),
            ChannelType::F32 => scalar,
            ChannelType::Vec2 => pick(".xy"),
            ChannelType::Vec3 => pick(".xyz"),
            ChannelType::Vec4 => pick(""),
            ChannelType::U32 => format!("u32(round({scalar}))"),
            ChannelType::I32 => format!("i32(round({scalar}))"),
            ChannelType::Bool => format!("{scalar} > 0.5"),
        };
        let sample = if active.is_none_or(|set| set.contains(&input.semantic)) {
            let [texture, sampler] = [1, 2].map(|b| b + slot * 2);
            slot += 1;
            writeln!(
                text,
                "@group(2) @binding({texture}) var kata_input_{index}: texture_2d<f32>;
@group(2) @binding({sampler}) var kata_sampler_{index}: sampler;"
            )
            .expect("string");
            format!(
                "textureSampleLevel(kata_input_{index}, kata_sampler_{index}, kata_uv(uv, kata_inputs.uv[{index}], kata_inputs.transform[{index}]), 0.0)"
            )
        } else {
            "vec4<f32>(1.0)".to_owned()
        };
        if let Some(def) = registry().channels.get(&input.semantic) {
            for (id, choice) in def.choices.iter().enumerate() {
                writeln!(text, "const {name}_{choice} = {id}u;").expect("string");
            }
        }
        writeln!(
            text,
            "fn has_{name}() -> bool {{ return kata_inputs.transform[{index}].w > 0.0; }}
fn coord_{name}(a: vec2<f32>, b: vec2<f32>) -> vec2<f32> {{ return select(a,b,kata_inputs.transform[{index}].z == 1.0); }}
fn uv_{name}(g: Geometry) -> vec2<f32> {{ return coord_{name}(g.uv0,g.uv1); }}
fn read_{name}(uv: vec2<f32>) -> {ty} {{
    let sample = {sample};
    let value = kata_inputs.values[{index}];
    let decode = kata_inputs.decode[{index}];
    let decoded = sample * decode.y + decode.z;
    return {body};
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
