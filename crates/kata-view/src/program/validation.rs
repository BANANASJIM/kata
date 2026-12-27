use std::collections::BTreeSet;

use kata_gpu::wgsl::Module;
use serde_json::Value;

use super::generation::{fragments, prelude};
use super::{ABI, Error, Manifest, PassPhase, Reads, VertexMode};
use crate::material::ChannelType;

const SIGNATURE: [&str; 4] = ["Geometry", "Surface", "ShadingContext", "ShadeResult"];
/// Host accessors of material data beyond manifest inputs, and what each reads.
const HOST_READS: [(&str, &str); 10] = [
    ("cast_shadow", "shadows"),
    ("shadow_receiver", "shadows"),
    ("shadow_receive_mode", "shadows"),
    ("ramp_bounds", "ramp"),
    ("ramp_row_bounds", "regional_ramp"),
    ("regional_ramp", "regional_ramp"),
    ("filtered_ramp", "regional_ramp"),
    ("matcap_blend_mode", "matcap_blend"),
    ("spec_band_tangent_axis", "specular_band_tangent_axis"),
    ("has_reference_frame", "reference_frame"),
];

struct Located<'a> {
    file: &'a str,
    source: &'a str,
    start: usize,
}

impl Located<'_> {
    /// An error at byte `offset` of `module`, told by its line and column in the program's own file.
    fn error(&self, module: &str, offset: usize, message: &str) -> Error {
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

fn identifier(name: &str) -> bool {
    name.starts_with(|c: char| c.is_ascii_lowercase() || c == '_')
        && name
            .chars()
            .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_')
}

fn valid_material_path(path: &str) -> bool {
    let mut segments = path.split('.');
    let Some(root) = segments.next() else {
        return false;
    };
    if !matches!(root, "open_pbr" | "kata_toon" | "draw") {
        return false;
    }
    let rest: Vec<&str> = segments.collect();
    !rest.is_empty() && rest.iter().all(|seg| !seg.is_empty())
}

fn check_passes(manifest: &Manifest) -> Result<(), (String, String)> {
    let fail = |pointer: String, message: String| Err((pointer, message));
    if manifest.abi != ABI {
        return fail("/abi".into(), format!("expected {ABI}, got {:?}", manifest.abi));
    }
    if manifest.passes.is_empty() {
        return fail("/passes".into(), format!("{ABI} requires at least one pass"));
    }
    if manifest.raw && manifest.passes.len() != 1 {
        return fail(
            "/passes".into(),
            "raw float32 output only supports a single surface pass".into(),
        );
    }
    let mut ids = BTreeSet::new();
    for (index, pass) in manifest.passes.iter().enumerate() {
        if !identifier(&pass.id) {
            return fail(
                format!("/passes/{index}/id"),
                "a pass id must be a lowercase WGSL identifier".into(),
            );
        }
        if !ids.insert(&pass.id) {
            return fail(format!("/passes/{index}/id"), format!("duplicate pass {}", pass.id));
        }
        let phase = pass.effective_phase(index);
        if index == 0 && phase != PassPhase::Surface {
            return fail(
                "/passes/0/phase".into(),
                "the first pass must use phase \"surface\"".into(),
            );
        }
        if index > 0 && phase == PassPhase::Surface {
            return fail(
                format!("/passes/{index}/phase"),
                "only the first pass may use phase \"surface\"".into(),
            );
        }
    }
    Ok(())
}

pub(super) fn check(manifest: &Manifest) -> Result<(), (String, String)> {
    check_passes(manifest)?;
    let fail = |pointer: String, message: String| Err((pointer, message));
    for (name, input) in &manifest.inputs {
        let pointer = format!("/inputs/{name}");
        if !identifier(name) {
            return fail(pointer, "an input name is a lowercase WGSL identifier".into());
        }
        if !valid_material_path(&input.path) {
            return fail(
                format!("{pointer}/path"),
                format!(
                    "expected a dot path starting with open_pbr., kata_toon., or draw.; got {:?}",
                    input.path
                ),
            );
        }
        if !input.ty.fits(&input.default) {
            return fail(
                format!("{pointer}/default"),
                format!("expected {}, got {}", json(input.ty), input.default),
            );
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

pub(super) fn inspect_shader(manifest: &Manifest, source: &str) -> Result<(Reads, BTreeSet<String>), Error> {
    let has_extrude = manifest.passes.iter().any(|pass| pass.vertex == VertexMode::Extrude);
    let vertex_inputs = if has_extrude {
        let all_inputs: BTreeSet<String> = manifest.inputs.keys().cloned().collect();
        let probe_prefix = prelude(manifest, None, &all_inputs);
        let probe_program = format!("{probe_prefix}{source}\n");
        let probe_at = Located {
            file: &manifest.source,
            source,
            start: probe_prefix.len(),
        };
        let probe_module = format!("{probe_program}{}", fragments(manifest));
        let parsed = Module::parse(&probe_module)
            .map_err(|error| probe_at.error(&probe_module, error.offset, &error.message))?;
        let validated = parsed
            .validate_render()
            .map_err(|error| probe_at.error(&probe_module, error.offset, &error.message))?;
        validated
            .reachable(&["extrude"], "Surface")
            .functions
            .into_iter()
            .filter_map(|name| {
                name.strip_prefix("read_")
                    .filter(|input| manifest.inputs.contains_key(*input))
                    .map(str::to_owned)
            })
            .collect()
    } else {
        BTreeSet::new()
    };

    let prefix = prelude(manifest, None, &vertex_inputs);
    let program = format!("{prefix}{source}\n");
    let at = Located {
        file: &manifest.source,
        source,
        start: prefix.len(),
    };
    let parsed = Module::parse(&program).map_err(|error| at.error(&program, error.offset, &error.message))?;
    for (index, pass) in manifest.passes.iter().enumerate() {
        let entry = &pass.entry;
        let Some((offset, signature)) = parsed.function_signature(entry) else {
            return Err(Error::Manifest(format!(
                "/passes/{index}/entry: {} defines no function {entry}",
                manifest.source
            )));
        };
        if signature != SIGNATURE {
            return Err(at.error(
                &program,
                offset,
                &format!("{entry} must be fn(Geometry, Surface, ShadingContext) -> ShadeResult"),
            ));
        }
    }
    let module = format!("{program}{}", fragments(manifest));
    let parsed = Module::parse(&module).map_err(|error| at.error(&module, error.offset, &error.message))?;
    let validated = parsed
        .validate_render()
        .map_err(|error| at.error(&module, error.offset, &error.message))?;

    let mut entries: Vec<&str> = manifest.passes.iter().map(|pass| pass.entry.as_str()).collect();
    if has_extrude {
        entries.push("extrude");
    }
    let reached = validated.reachable(&entries, "Surface");
    let mut reads = Reads {
        surface: reached.struct_fields,
        ..Reads::default()
    };
    for name in &reached.functions {
        if let Some(input) = name
            .strip_prefix("read_")
            .filter(|input| manifest.inputs.contains_key(*input))
        {
            reads.inputs.insert(input.to_owned());
        }
        if let Some((_, data)) = HOST_READS.iter().find(|(accessor, _)| *accessor == name) {
            reads.material.insert((*data).to_owned());
        }
    }
    let context = validated.reachable(&entries, "ShadingContext").struct_fields;
    if context.contains("reference_frame") {
        reads.material.insert("reference_frame".into());
    }
    if reads.material.contains("regional_ramp") {
        reads.material.insert("ramp".into());
    }
    Ok((reads, vertex_inputs))
}
