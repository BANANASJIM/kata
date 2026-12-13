//! Shading programs: the ABI, the built-in programs, and checking an agent's own.

use std::path::Path;

use kata_model::{JSON_TY, OpSpec, Param, Ty};
use kata_view::{ABI, ABI_SOURCE, LIGHTS, Program};
use serde_json::{Map, Value, json};

use crate::spec::{op, param};
use crate::{Error, RECIPES, bundled};

pub const PROGRAM_TY: Ty = Ty::Object("ShadingProgram");

pub const DEFAULT_SHADING: OpSpec = op(
    "default_shading",
    "The shading ABI and the built-in programs written against it: {abi, abi_source: the WGSL declarations every \
     program sees (LIGHTS is the light count, lights), lights, default: the program render uses, programs: {name: \
     {manifest, source}}}. A program defines fn shade(g: Geometry, s: Surface, ctx: ShadingContext) -> ShadeResult; \
     the built-ins are examples on the same ABI, to copy and change",
    &[],
    &[],
)
.returns(JSON_TY)
.errors(&["bundled_data"]);

const MANIFEST: Param = param(
    "manifest",
    "a manifest file, its source WGSL file named relative to it, or the manifest as a value {abi: kata.shading/1, \
     name, source: the WGSL file name, used in diagnostics, inputs: {name: {semantic: a registry channel or your \
     own (studio.*), type: f32 | vec2 | vec3 | vec4 | u32 | i32 | bool, default (required where the registry has \
     none), range, and for your own channels colorSpace, component, sampling}}, params: {name: {type, default}}, \
     passes: [{id, entry}]}; an input is read as read_<name>(uv), a param as params.<name>",
)
.of(Ty::Union(&[Ty::File, Ty::Object("Manifest")]));
const SOURCE: Param = param(
    "source",
    "the WGSL when manifest is a value; None reads the manifest's source file",
)
.of(Ty::Str)
.optional();

pub const LOAD_SHADING: OpSpec = op(
    "load_shading",
    "Check a shading program against the ABI: the manifest's types (errors name the JSON pointer, what was \
     expected and what was found), then the WGSL with naga (errors name the file, line and column, with the line). \
     Returns {manifest, source, reads}, a value render takes as shading; reads lists what the entry can reach: \
     surface fields, inputs and other material data (ramp), from which render's coverage reports the material \
     data the program leaves unread and the defaults its inputs take",
    &[MANIFEST, SOURCE],
    &[],
)
.returns(PROGRAM_TY)
.errors(&["invalid_input", "io"])
.examples(&[
    "rim = kata.load_shading(\"examples/shading/rim.json\")\nr = kata.render(c, \"closeup\", shading=rim)\nprint(r.summary[\"coverage\"])",
]);

pub fn default_shading() -> Result<Value, Error> {
    let bundle: Value = bundled("bundled recipes", RECIPES)?;
    let programs: Map<String, Value> = kata_view::builtins()
        .map(|(manifest, source)| {
            (
                manifest["name"].as_str().unwrap_or_default().to_owned(),
                json!({"manifest": manifest, "source": source}),
            )
        })
        .collect();
    Ok(json!({
        "abi": ABI,
        "abi_source": ABI_SOURCE,
        "lights": LIGHTS,
        "default": bundle["options"]["shading"]["program"],
        "programs": programs,
    }))
}

/// A program from a manifest file, its source read from beside it.
pub fn load_file(manifest: &Path) -> Result<Program, Error> {
    let read = |path: &Path| {
        std::fs::read_to_string(path).map_err(|source| Error::Io {
            file: path.display().to_string(),
            source,
        })
    };
    let value: Value = crate::from_json(&manifest.display().to_string(), &read(manifest)?)?;
    let source = match value["source"].as_str() {
        Some(file) => read(&manifest.parent().unwrap_or_else(|| Path::new("")).join(file))?,
        None => String::new(),
    };
    Ok(Program::load(&value, &source)?)
}
