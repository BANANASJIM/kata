//! Shading programs: a manifest and WGSL written against the `kata.shading/1` ABI, checked with naga.

mod generation;
mod validation;

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

use kata_model::{ChannelType, ColorSpace, Component, Encoding, Sampling, registry};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::Error;
use generation::{fragments, host, prelude};
use validation::check;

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
pub const DEBUG: &[&str] = &[
    "color",
    "shadow",
    "specular",
    "matcap",
    "rim",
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

        let reads = validation::inspect_shader(&manifest, source)?;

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

fn hybrid_debug() -> impl Iterator<Item = &'static str> {
    let (first, rest) = DEBUG.split_at(5);
    first
        .iter()
        .copied()
        .chain(["hair_band", "eye"])
        .chain(rest.iter().copied())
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
    if let Some(index) = hybrid_debug().position(|name| name == key) {
        manifest["params"]["debug"]["default"] = index.into();
        return Program::load(&manifest, source);
    }
    let Some((input, definition)) = manifest["inputs"]
        .as_object()
        .and_then(|inputs| inputs.iter().find(|(_, v)| v["semantic"] == key))
    else {
        return Err(Error::Shading {
            name: key.into(),
            known: format!(
                "{} or a hybrid input semantic",
                hybrid_debug().collect::<Vec<_>>().join(", ")
            ),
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

#[cfg(test)]
mod tests {
    use super::{Program, builtins, geometry_module, validation::validate};

    #[test]
    fn hybrid_debug_ids_match_the_shader() {
        for (name, id) in [("hair_band", 5), ("eye", 6), ("diffuse", 7), ("outline", 8)] {
            let program = Program::builtin(&format!("debug.{name}")).expect("debug program");
            assert_eq!(program.manifest.params["debug"].default, id);
        }
    }

    #[test]
    fn builtin_programs_and_the_geometry_pass_are_valid_wgsl() {
        for (manifest, source) in builtins() {
            Program::load(&manifest, source).expect("built-in program loads");
        }
        for key in super::hybrid_debug() {
            Program::builtin(&format!("debug.{key}")).expect("debug program loads");
        }
        let module = naga::front::wgsl::parse_str(&geometry_module()).expect("geometry pass parses");
        validate(&module).expect("geometry pass validates");
    }
}
