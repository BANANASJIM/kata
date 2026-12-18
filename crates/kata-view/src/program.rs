//! Shading programs: a manifest and WGSL written against the `kata.shading/1` ABI, checked with naga.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use kata_model::{ChannelType, ColorSpace, Component, Encoding, Sampling, registry};
use naga::valid::{Capabilities, ModuleInfo, ValidationFlags, Validator};
use naga::{Block, Expression, Function, Handle, Module, Span, Statement, Type, TypeInner};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::Error;
use crate::light::LIGHTS;

pub const ABI: &str = "kata.shading/1";
pub const ABI_SOURCE: &str = include_str!("../../../assets/shading/abi.wgsl");
const HOST: &str = include_str!("host.wgsl");
const GEOMETRY_PASS: &str = include_str!("geometry.wgsl");
const COLOR_PASS: &str = include_str!("color.wgsl");
const BUILTINS: [(&str, &str); 4] = [
    (
        include_str!("../../../assets/shading/clay.json"),
        include_str!("../../../assets/shading/clay.wgsl"),
    ),
    (
        include_str!("../../../assets/shading/flat.json"),
        include_str!("../../../assets/shading/flat.wgsl"),
    ),
    (
        include_str!("../../../assets/shading/toon.json"),
        include_str!("../../../assets/shading/toon.wgsl"),
    ),
    (
        include_str!("../../../assets/shading/hybrid.json"),
        include_str!("../../../assets/shading/hybrid.wgsl"),
    ),
];
const SIGNATURE: [&str; 4] = ["Geometry", "Surface", "ShadingContext", "ShadeResult"];
/// Host accessors of material data beyond the channels, and what each reads.
const HOST_READS: [(&str, &str); 4] = [
    ("cast_shadow", "shadows"),
    ("ramp_bounds", "ramp"),
    ("regional_ramp", "regional_ramp"),
    ("filtered_ramp", "regional_ramp"),
];
pub const DEBUG: &[&str] = &[
    "color",
    "shadow",
    "specular",
    "matcap",
    "rim",
    "hair_band",
    "eye",
    "diffuse",
    "outline",
    "row",
    "cast",
    "scatter",
    "fiber",
    "ramp",
    "reflection",
    "emitted",
];

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Manifest {
    pub abi: String,
    pub name: String,
    pub source: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub inputs: BTreeMap<String, Input>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub params: BTreeMap<String, Param>,
    pub passes: Vec<Pass>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub raw: bool,
    /// Let the surface entry move a cutout or a translucent texel with its colour.
    #[serde(default, rename = "displacedAlpha", skip_serializing_if = "std::ops::Not::not")]
    pub displaced_alpha: bool,
}

/// A material channel the program reads through `read_<name>(uv)`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct Input {
    pub semantic: String,
    #[serde(rename = "type")]
    pub ty: ChannelType,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub default: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub range: Option<[f32; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color_space: Option<ColorSpace>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub component: Option<Component>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampling: Option<Sampling>,
}

/// A constant of the program, `params.<name>` in WGSL.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Param {
    #[serde(rename = "type")]
    pub ty: ChannelType,
    pub default: Value,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pass {
    pub id: String,
    pub entry: String,
}

/// What the program's entry can reach: `Surface` fields, inputs, and other material data.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Reads {
    pub surface: BTreeSet<String>,
    pub inputs: BTreeSet<String>,
    pub material: BTreeSet<String>,
}

#[derive(Clone, Debug, Serialize)]
pub struct Program {
    pub manifest: Manifest,
    pub source: String,
    pub reads: Reads,
}

/// A program as a value: the manifest and the WGSL; `reads` is worked out again and may be left out.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ProgramValue {
    pub manifest: Value,
    pub source: String,
    #[serde(default, rename = "reads", skip_serializing)]
    _reads: serde::de::IgnoredAny,
}

/// A shading program by its built-in name, or given as a value.
#[derive(Clone, Debug, PartialEq, Serialize)]
#[serde(untagged)]
pub enum ShadingChoice {
    Named(String),
    Given(ProgramValue),
}

// Deriving this for an untagged enum would hide which field of the program is wrong.
impl<'de> Deserialize<'de> for ShadingChoice {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        match Value::deserialize(deserializer)? {
            Value::String(name) => Ok(Self::Named(name)),
            value => serde_json::from_value(value)
                .map(Self::Given)
                .map_err(serde::de::Error::custom),
        }
    }
}

impl Program {
    /// Check a manifest and its WGSL against the ABI.
    ///
    /// # Errors
    /// A manifest error names its JSON pointer; a WGSL error its file, line and column.
    pub fn load(manifest: &Value, source: &str) -> Result<Self, Error> {
        let manifest: Manifest = serde_path_to_error::deserialize(manifest).map_err(|error| {
            let pointer = error.path().iter().fold(String::new(), |mut pointer, segment| {
                write!(pointer, "/{segment}").expect("writing to a string");
                pointer
            });
            Error::Manifest(format!("{pointer}: {}", error.inner()))
        })?;
        check(&manifest).map_err(|(pointer, message)| Error::Manifest(format!("{pointer}: {message}")))?;

        let head = prelude(&manifest, None);
        let program = format!("{head}{source}\n");
        let at = Located {
            file: &manifest.source,
            source,
            start: head.len(),
        };
        let parsed = naga::front::wgsl::parse_str(&program).map_err(|error| {
            let span = error.labels().next().map_or_else(Span::default, |(span, _)| span);
            at.error(&program, span, error.message())
        })?;
        for (index, pass) in manifest.passes.iter().enumerate() {
            let entry = &pass.entry;
            let shade = parsed
                .functions
                .iter()
                .find(|(_, function)| function.name.as_deref() == Some(entry.as_str()))
                .map(|(handle, _)| handle)
                .ok_or_else(|| {
                    Error::Manifest(format!(
                        "/passes/{index}/entry: {} defines no function {entry}",
                        manifest.source
                    ))
                })?;
            if signature(&parsed, &parsed.functions[shade]) != SIGNATURE {
                return Err(at.error(
                    &program,
                    parsed.functions.get_span(shade),
                    &format!("{entry} must be fn(Geometry, Surface, ShadingContext) -> ShadeResult"),
                ));
            }
        }
        let module = format!("{program}{}", fragments(&manifest));
        let parsed = naga::front::wgsl::parse_str(&module).map_err(|error| {
            let span = error.labels().next().map_or_else(Span::default, |(span, _)| span);
            at.error(&module, span, error.message())
        })?;
        let info = validate(&parsed).map_err(|error| {
            let span = error.spans().last().map_or_else(Span::default, |(span, _)| *span);
            at.error(&module, span, &chain(error.as_inner()))
        })?;
        let reads = reads(&parsed, &info, &manifest);
        Ok(Self {
            manifest,
            source: source.to_owned(),
            reads,
        })
    }

    pub(crate) fn module(&self, active: &BTreeSet<String>) -> String {
        format!(
            "{}{}\n{}",
            prelude(&self.manifest, Some(active)),
            self.source,
            fragments(&self.manifest)
        )
    }

    pub(crate) fn pass(&self, id: &str) -> Option<&Pass> {
        self.manifest.passes.iter().skip(1).find(|pass| pass.id == id)
    }

    /// # Errors
    /// Names the built-in programs when `name` is none of them.
    pub fn builtin(name: &str) -> Result<Self, Error> {
        if let Some(key) = name.strip_prefix("debug.") {
            return inspect(key);
        }
        let (manifest, source) = builtins()
            .find(|(manifest, _)| manifest["name"] == name)
            .ok_or_else(|| Error::Shading {
                name: name.to_owned(),
                known: builtins()
                    .filter_map(|(manifest, _)| manifest["name"].as_str().map(str::to_owned))
                    .collect::<Vec<_>>()
                    .join(", "),
            })?;
        Self::load(&manifest, source)
    }

    /// # Errors
    /// As [`Program::load`] or [`Program::builtin`].
    pub fn choose(choice: &ShadingChoice) -> Result<Self, Error> {
        match choice {
            ShadingChoice::Named(name) => Self::builtin(name),
            ShadingChoice::Given(value) => Self::load(&value.manifest, &value.source),
        }
    }

    /// The registry's encoding of an input, or for a channel of the agent's own, the manifest's.
    #[must_use]
    pub fn encoding(input: &Input) -> Encoding {
        if registry().channels.contains_key(&input.semantic) {
            return registry().encoding(&input.semantic);
        }
        Encoding {
            color_space: input.color_space.unwrap_or(ColorSpace::Linear),
            sampling: input.sampling.unwrap_or_default(),
        }
    }
}

/// The built-in programs: each manifest and WGSL.
pub fn builtins() -> impl Iterator<Item = (Value, &'static str)> {
    let list: Vec<(Value, &str)> = BUILTINS
        .iter()
        .map(|(m, s)| (serde_json::from_str(m).expect("bundled JSON"), *s))
        .collect();
    let (hybrid, source) = list.last().expect("hybrid");
    let variants = [("cel", "cel"), ("pbr", "physical"), ("mtoon", "mtoon")].map(|(name, param)| {
        let mut variant = hybrid.clone();
        variant["name"] = name.into();
        variant["params"][param]["default"] = true.into();
        if name == "pbr" {
            variant["passes"].as_array_mut().expect("passes").truncate(1);
        }
        (variant, *source)
    });
    list.into_iter().chain(variants)
}

fn prelude(manifest: &Manifest, active: Option<&BTreeSet<String>>) -> String {
    format!("{}\n{ABI_SOURCE}\n{}\n", host(), generated(manifest, active))
}

fn fragments(manifest: &Manifest) -> String {
    let hull = if manifest.passes.iter().skip(1).any(|p| p.id == "hull") {
        include_str!("hull.wgsl")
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

/// A diagnostic is itself a program. Raw mode bypasses f16 rounding and blending.
fn inspect(key: &str) -> Result<Program, Error> {
    let (mut manifest, source) = builtins().find(|(m, _)| m["name"] == "hybrid").expect("hybrid");
    manifest["name"] = format!("debug.{key}").into();
    let outline = key == "outline";
    manifest["raw"] = (!outline).into();
    manifest["passes"]
        .as_array_mut()
        .expect("passes")
        .truncate(if outline { 2 } else { 1 });
    if let Some(index) = DEBUG.iter().position(|name| *name == key) {
        manifest["params"]["debug"]["default"] = index.into();
        return Program::load(&manifest, source);
    }
    let Some((input, definition)) = manifest["inputs"]
        .as_object()
        .and_then(|inputs| inputs.iter().find(|(_, v)| v["semantic"] == key))
    else {
        return Err(Error::Shading {
            name: key.into(),
            known: format!("{} or a hybrid input semantic", DEBUG.join(", ")),
        });
    };
    let sample = format!("read_{input}(uv_{input}(g))");
    let rgb = match definition["type"].as_str() {
        Some("vec4" | "vec3") => format!("{sample}.rgb"),
        Some("vec2") => format!("vec3<f32>({sample},0.0)"),
        Some("bool") => format!("vec3<f32>(select(0.0,1.0,{sample}))"),
        _ => format!("vec3<f32>(f32({sample}))"),
    };
    manifest["inputs"] = serde_json::json!({input:definition});
    Program::load(
        &manifest,
        &format!(
            "fn shade(g:Geometry,s:Surface,ctx:ShadingContext)->ShadeResult{{return ShadeResult({rgb},s.base.a);}}"
        ),
    )
}

/// The geometry pass, which no program changes.
pub fn geometry_module() -> String {
    format!("{}\n{GEOMETRY_PASS}", host())
}

fn host() -> String {
    format!("enable primitive_index;\nconst LIGHTS: u32 = {LIGHTS}u;\n{HOST}")
}

struct Located<'a> {
    file: &'a str,
    source: &'a str,
    start: usize,
}

impl Located<'_> {
    /// An error at `span` of `module`, told by its line and column in the program's own file.
    fn error(&self, module: &str, span: Span, message: &str) -> Error {
        let offset = span.to_range().map_or(0, |range| range.start);
        let Some(offset) = offset
            .checked_sub(self.start)
            .filter(|offset| *offset <= self.source.len())
        else {
            let line = module[..offset].matches('\n').count() + 1;
            return Error::Wgsl(format!("the Kata host, line {line}: {message}"));
        };
        let before = &self.source[..offset];
        let line = before.matches('\n').count() + 1;
        let column = offset - before.rfind('\n').map_or(0, |at| at + 1) + 1;
        let text = self.source.lines().nth(line - 1).unwrap_or_default();
        Error::Wgsl(format!(
            "{}:{line}:{column}: {message}\n{line:>5} | {text}\n      | {}^",
            self.file,
            " ".repeat(column - 1)
        ))
    }
}

fn validate(module: &Module) -> Result<ModuleInfo, Box<naga::WithSpan<naga::valid::ValidationError>>> {
    Validator::new(
        ValidationFlags::all(),
        Capabilities::PRIMITIVE_INDEX | Capabilities::MULTISAMPLED_SHADING,
    )
    .validate(module)
}

fn chain(error: &dyn std::error::Error) -> String {
    let mut text = error.to_string();
    let mut source = error.source();
    while let Some(next) = source {
        write!(text, ": {next}").expect("writing to a string");
        source = next.source();
    }
    text
}

fn signature(module: &Module, function: &Function) -> Vec<String> {
    let name = |ty: Handle<Type>| module.types[ty].name.clone().unwrap_or_default();
    function
        .arguments
        .iter()
        .map(|argument| name(argument.ty))
        .chain(function.result.as_ref().map(|result| name(result.ty)))
        .collect()
}

fn identifier(name: &str) -> bool {
    name.starts_with(|c: char| c.is_ascii_lowercase() || c == '_')
        && name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

fn check_passes(manifest: &Manifest) -> Result<(), (String, String)> {
    let fail = |pointer: String, message: String| Err((pointer, message));
    if manifest.abi != ABI {
        return fail("/abi".into(), format!("expected {ABI}, got {:?}", manifest.abi));
    }
    if manifest.raw && manifest.passes.len() != 1 {
        return fail(
            "/passes".into(),
            "raw float32 output only supports a single surface pass".into(),
        );
    }
    let mut ids = BTreeSet::new();
    for (index, pass) in manifest.passes.iter().enumerate() {
        if !ids.insert(&pass.id) {
            return fail(format!("/passes/{index}/id"), format!("duplicate pass {}", pass.id));
        }
    }
    if manifest.passes.is_empty()
        || (manifest.passes.len() > 1 && manifest.passes[0].id != "surface")
        || manifest
            .passes
            .iter()
            .skip(1)
            .any(|p| !matches!(p.id.as_str(), "hull" | "cornea" | "reveal"))
    {
        return fail(
            "/passes".into(),
            format!(
                "{ABI} expects surface and optional hull, cornea and reveal passes, got {}",
                manifest.passes.len()
            ),
        );
    }
    Ok(())
}

fn check(manifest: &Manifest) -> Result<(), (String, String)> {
    check_passes(manifest)?;
    let fail = |pointer: String, message: String| Err((pointer, message));
    let registry = registry();
    for (name, input) in &manifest.inputs {
        let pointer = format!("/inputs/{name}");
        if !identifier(name) {
            return fail(pointer, "an input name is a lowercase WGSL identifier".into());
        }
        let default = match registry.channels.get(&input.semantic) {
            Some(def) => {
                if def.ty != input.ty {
                    return fail(
                        format!("{pointer}/type"),
                        format!(
                            "{} is {} in the registry, got {}",
                            input.semantic,
                            json(def.ty),
                            json(input.ty)
                        ),
                    );
                }
                if input.color_space.is_some() || input.component.is_some() || input.sampling.is_some() {
                    return fail(
                        pointer,
                        format!(
                            "the registry decides how {} decodes; colorSpace, component and sampling are for your own \
                             channels",
                            input.semantic
                        ),
                    );
                }
                input.default.as_ref().or(def.default.as_ref())
            }
            None if input.semantic.starts_with(&registry.custom_prefix) => input.default.as_ref(),
            None => {
                return fail(
                    format!("{pointer}/semantic"),
                    format!(
                        "no channel {}; channels: {}; your own start with {}",
                        input.semantic,
                        registry.channels.keys().cloned().collect::<Vec<_>>().join(", "),
                        registry.custom_prefix
                    ),
                );
            }
        };
        match default {
            None => {
                return fail(
                    format!("{pointer}/default"),
                    format!("required, as {} has no registry default", input.semantic),
                );
            }
            Some(value) if !input.ty.fits(value) => {
                return fail(
                    format!("{pointer}/default"),
                    format!("expected {}, got {value}", json(input.ty)),
                );
            }
            Some(_) => {}
        }
    }
    for (name, param) in &manifest.params {
        let pointer = format!("/params/{name}");
        if !identifier(name) {
            return fail(pointer, "a param name is a lowercase WGSL identifier".into());
        }
        if !param.ty.fits(&param.default) {
            return fail(
                format!("{pointer}/default"),
                format!("expected {}, got {}", json(param.ty), param.default),
            );
        }
    }
    Ok(())
}

fn json(ty: ChannelType) -> Value {
    serde_json::to_value(ty).expect("a type serializes")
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

/// What the entry reaches: generated accessors, host accessors, and `Surface` fields read anywhere it calls.
fn reads(module: &Module, info: &ModuleInfo, manifest: &Manifest) -> Reads {
    let surface = module
        .types
        .iter()
        .find(|(_, ty)| ty.name.as_deref() == Some("Surface"))
        .map(|(handle, _)| handle);
    let mut reached = BTreeSet::new();
    let mut stack: Vec<Handle<Function>> = module
        .functions
        .iter()
        .filter(|(_, function)| {
            manifest.passes.iter().any(|p| {
                function.name.as_deref() == Some(&p.entry)
                    || (p.id == "hull" && function.name.as_deref() == Some("extrude"))
            })
        })
        .map(|(handle, _)| handle)
        .collect();
    while let Some(function) = stack.pop() {
        if reached.insert(function) {
            calls(&module.functions[function].body, &mut stack);
        }
    }
    let mut reads = Reads::default();
    for &function in &reached {
        let name = module.functions[function].name.as_deref().unwrap_or_default();
        if let Some(input) = name
            .strip_prefix("read_")
            .filter(|input| manifest.inputs.contains_key(*input))
        {
            reads.inputs.insert(input.to_owned());
        }
        if let Some((_, data)) = HOST_READS.iter().find(|(accessor, _)| *accessor == name) {
            reads.material.insert((*data).to_owned());
        }
        for (_, expression) in module.functions[function].expressions.iter() {
            let Expression::AccessIndex { base, index } = *expression else {
                continue;
            };
            let ty = &info[function][base].ty;
            let target = match ty.inner_with(&module.types) {
                TypeInner::Pointer { base, .. } => Some(*base),
                _ => ty.handle(),
            };
            if let Some(target) = target.filter(|target| Some(*target) == surface)
                && let TypeInner::Struct { members, .. } = &module.types[target].inner
            {
                reads.surface.extend(members[index as usize].name.clone());
            }
        }
    }
    if reads.material.contains("regional_ramp") {
        reads.material.insert("ramp".into());
    }
    reads
}

fn calls(block: &Block, stack: &mut Vec<Handle<Function>>) {
    for statement in block {
        match statement {
            Statement::Call { function, .. } => stack.push(*function),
            Statement::Block(inner) => calls(inner, stack),
            Statement::If { accept, reject, .. } => {
                calls(accept, stack);
                calls(reject, stack);
            }
            Statement::Switch { cases, .. } => cases.iter().for_each(|case| calls(&case.body, stack)),
            Statement::Loop { body, continuing, .. } => {
                calls(body, stack);
                calls(continuing, stack);
            }
            _ => {}
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{DEBUG, Program, builtins, geometry_module, validate};

    #[test]
    fn builtin_programs_and_the_geometry_pass_are_valid_wgsl() {
        for (manifest, source) in builtins() {
            Program::load(&manifest, source).expect("built-in program loads");
        }
        for key in DEBUG {
            Program::builtin(&format!("debug.{key}")).expect("debug program loads");
        }
        let module = naga::front::wgsl::parse_str(&geometry_module()).expect("geometry pass parses");
        validate(&module).expect("geometry pass validates");
    }
}
