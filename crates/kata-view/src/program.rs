//! Shading programs: a manifest and WGSL written against the `kata.shading/1` ABI, checked via `kata-gpu`.

mod generation;
mod validation;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use kata_model::ColorSpace;
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::Error;
use crate::material::{BlendMode, ChannelType, CompareOp, Component, Encoding, Sampling, StencilKey, StencilOp};
use crate::recipe::Normals;
use generation::{fragments, host, prelude};
use validation::check;

pub const ABI: &str = "kata.shading/1";
pub const ABI_SOURCE: &str = include_str!("../../../assets/shading/abi.wgsl");
/// The pipeline constant `color.wgsl` scales a pass by.
pub const PASS_OPACITY: &str = "kata_pass_opacity";
/// The pipeline constant encoding the resolved pass blend mode (`0=none, 1=alpha, 2=multiply, 3=add, 4=premultiplied`).
pub const PASS_BLEND: &str = "kata_pass_blend";
const HOST: &str = include_str!("host.wgsl");
const GEOMETRY_PASS: &str = include_str!("geometry.wgsl");
const COLOR_PASS: &str = include_str!("color.wgsl");
const BUILTINS: [(&str, &str); 10] = [
    (
        include_str!("../../../assets/shading/attribute.json"),
        include_str!("../../../assets/shading/attribute.wgsl"),
    ),
    (
        include_str!("../../../assets/shading/backface.json"),
        include_str!("../../../assets/shading/backface.wgsl"),
    ),
    (
        include_str!("../../../assets/shading/clay.json"),
        include_str!("../../../assets/shading/clay.wgsl"),
    ),
    (
        include_str!("../../../assets/shading/flat.json"),
        include_str!("../../../assets/shading/flat.wgsl"),
    ),
    (
        include_str!("../../../assets/shading/matcap.json"),
        include_str!("../../../assets/shading/matcap.wgsl"),
    ),
    (
        include_str!("../../../assets/shading/polygroup.json"),
        include_str!("../../../assets/shading/polygroup.wgsl"),
    ),
    (
        include_str!("../../../assets/shading/toon.json"),
        include_str!("../../../assets/shading/toon.wgsl"),
    ),
    (
        include_str!("../../../assets/shading/uv_checker.json"),
        include_str!("../../../assets/shading/uv_checker.wgsl"),
    ),
    (
        include_str!("../../../assets/shading/zebra.json"),
        include_str!("../../../assets/shading/zebra.wgsl"),
    ),
    (
        include_str!("../../../assets/shading/hybrid.json"),
        include_str!("../../../assets/shading/hybrid.wgsl"),
    ),
];
pub const DEBUG: &[&str] = &[
    "color",
    "shadow",
    "specular",
    "matcap",
    "rim",
    "diffuse",
    "outline",
    "cast",
    "subsurface",
    "fuzz",
    "ramp",
    "coat",
    "emitted",
    "anisotropy",
    "ao",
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
    /// The normals the program draws with unless the look says otherwise.
    #[serde(default)]
    pub normals: Normals,
    /// Let the surface entry move a cutout or a translucent texel with its colour.
    #[serde(default, rename = "displacedAlpha", skip_serializing_if = "std::ops::Not::not")]
    pub displaced_alpha: bool,
}

/// A material input the program reads through `read_<name>(uv)`, addressed by dot path into `{open_pbr, kata_toon, draw}`.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
pub struct Input {
    pub path: String,
    #[serde(rename = "type")]
    pub ty: ChannelType,
    pub default: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub range: Option<[f32; 2]>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub color_space: Option<ColorSpace>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub component: Option<Component>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sampling: Option<Sampling>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mipmaps: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub clamp: Option<bool>,
}

/// A constant of the program, `params.<name>` in WGSL.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Param {
    #[serde(rename = "type")]
    pub ty: ChannelType,
    pub default: Value,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PassPhase {
    #[default]
    Surface,
    PostOpaque,
    Overlay,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum VertexMode {
    #[default]
    Standard,
    Extrude,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CullFace {
    Front,
    Back,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PassRequire {
    #[default]
    None,
    Outline,
    StencilOptIn,
}

const fn default_stencil_mask() -> u32 {
    0xFF
}

const fn default_compare_always() -> CompareOp {
    CompareOp::Always
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PassStencil {
    #[serde(default = "default_compare_always")]
    pub compare: CompareOp,
    #[serde(default)]
    pub pass_op: StencilOp,
    #[serde(default)]
    pub fail_op: StencilOp,
    #[serde(default)]
    pub depth_fail_op: StencilOp,
    #[serde(default = "default_stencil_mask")]
    pub read_mask: u32,
    #[serde(default = "default_stencil_mask")]
    pub write_mask: u32,
    #[serde(default, rename = "ref")]
    pub reference: u32,
}

impl PassStencil {
    #[must_use]
    pub const fn key(self) -> StencilKey {
        StencilKey {
            compare: self.compare,
            pass_op: self.pass_op,
            fail_op: self.fail_op,
            depth_fail_op: self.depth_fail_op,
            read_mask: self.read_mask,
            write_mask: self.write_mask,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Pass {
    pub id: String,
    pub entry: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub phase: Option<PassPhase>,
    #[serde(default)]
    pub vertex: VertexMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cull: Option<CullFace>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub blend: Option<BlendMode>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub depth_write: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub depth_compare: Option<CompareOp>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stencil: Option<PassStencil>,
    #[serde(default)]
    pub require: PassRequire,
}

impl Pass {
    #[must_use]
    pub const fn effective_phase(&self, index: usize) -> PassPhase {
        if let Some(phase) = self.phase {
            return phase;
        }
        if index == 0 {
            PassPhase::Surface
        } else if matches!(self.vertex, VertexMode::Extrude) {
            PassPhase::PostOpaque
        } else {
            PassPhase::Overlay
        }
    }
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
    #[serde(skip)]
    vertex_inputs: BTreeSet<String>,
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

        let (reads, vertex_inputs) = validation::inspect_shader(&manifest, source)?;

        Ok(Self {
            manifest,
            source: source.to_owned(),
            reads,
            vertex_inputs,
        })
    }

    pub(crate) fn module(
        &self,
        active: &BTreeSet<String>,
        pool_size: usize,
        input_samplers: &BTreeMap<String, Vec<usize>>,
    ) -> String {
        format!(
            "{}{}\n{}",
            prelude(
                &self.manifest,
                Some((active, pool_size, input_samplers)),
                &self.vertex_inputs
            ),
            self.source,
            fragments(&self.manifest)
        )
    }

    #[must_use]
    pub fn has_extrude_pass(&self) -> bool {
        self.manifest
            .passes
            .iter()
            .any(|pass| pass.vertex == VertexMode::Extrude)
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

    /// Texture encoding declared by the manifest input.
    #[must_use]
    pub fn encoding(input: &Input) -> Encoding {
        Encoding {
            color_space: input.color_space.unwrap_or(ColorSpace::Linear),
            sampling: input.sampling.unwrap_or_default(),
            mipmaps: input.mipmaps.unwrap_or(true),
            clamp: input.clamp.unwrap_or(false),
        }
    }
}

/// The built-in programs: each manifest and WGSL.
pub fn builtins() -> impl Iterator<Item = (Value, &'static str)> {
    let list: Vec<(Value, &str)> = BUILTINS
        .iter()
        .map(|(m, s)| (serde_json::from_str(m).expect("bundled JSON"), *s))
        .collect();
    let (hybrid, source) = list.iter().find(|(m, _)| m["name"] == "hybrid").expect("hybrid");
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

/// The default the hybrid program declares for the material value at `path`.
pub fn hybrid_default(path: &str) -> Value {
    let (manifest, _) = builtins().find(|(m, _)| m["name"] == "hybrid").expect("hybrid");
    let inputs = manifest["inputs"].as_object().expect("inputs");
    let input = inputs.values().find(|input| input["path"] == path);
    input.expect("a hybrid input")["default"].clone()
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
        .and_then(|inputs| inputs.iter().find(|(name, v)| *name == key || v["path"] == key))
    else {
        return Err(Error::Shading {
            name: key.into(),
            known: format!("{} or a hybrid input path", DEBUG.join(", ")),
        });
    };
    let sample = format!("read_{input}(uv_{input}(g))");
    let rgb = match definition["type"].as_str() {
        Some("vec4" | "vec3") => format!("{sample}.rgb"),
        Some("vec2") => format!("vec3<f32>({sample}, 0.0)"),
        Some("bool") => format!("vec3<f32>(select(0.0, 1.0, {sample}))"),
        _ => format!("vec3<f32>(f32({sample}))"),
    };
    manifest["inputs"] = serde_json::json!({input: definition});
    Program::load(
        &manifest,
        &format!(
            "fn shade(g: Geometry, s: Surface, ctx: ShadingContext) -> ShadeResult {{ return ShadeResult({rgb}, s.base.a); }}"
        ),
    )
}

/// The geometry pass, which no program changes.
#[must_use]
pub fn geometry_module() -> String {
    format!("{}\n{GEOMETRY_PASS}", host())
}

#[cfg(test)]
mod tests {
    use super::{DEBUG, Program, builtins, geometry_module};

    #[test]
    fn debug_ids_match_the_shader() {
        for (name, id) in [
            ("color", 0),
            ("shadow", 1),
            ("diffuse", 5),
            ("outline", 6),
            ("anisotropy", 13),
            ("ao", 14),
        ] {
            let program = Program::builtin(&format!("debug.{name}")).expect("debug program");
            assert_eq!(program.manifest.params["debug"].default, id);
        }
    }

    #[test]
    fn builtin_programs_and_the_geometry_pass_are_valid_wgsl() {
        for (manifest, source) in builtins() {
            Program::load(&manifest, source).expect("built-in program loads");
        }
        for key in DEBUG {
            Program::builtin(&format!("debug.{key}")).expect("debug program loads");
        }
        kata_gpu::wgsl::validate_render(&geometry_module()).expect("geometry pass validates");
    }
}
