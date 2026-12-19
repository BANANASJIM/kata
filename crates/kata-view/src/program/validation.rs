use super::{
    ABI, Error, Manifest, Reads,
    generation::{fragments, prelude},
};
use kata_model::{ChannelType, registry};
use naga::valid::{Capabilities, ModuleInfo, ValidationFlags, Validator};
use naga::{Block, Expression, Function, Handle, Module, Span, Statement, Type, TypeInner};
use serde_json::Value;
use std::collections::BTreeSet;
use std::fmt::Write as _;

const SIGNATURE: [&str; 4] = ["Geometry", "Surface", "ShadingContext", "ShadeResult"];
/// Host accessors of material data beyond the channels, and what each reads.
const HOST_READS: [(&str, &str); 4] = [
    ("cast_shadow", "shadows"),
    ("ramp_bounds", "ramp"),
    ("regional_ramp", "regional_ramp"),
    ("filtered_ramp", "regional_ramp"),
];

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

pub(super) fn validate(module: &Module) -> Result<ModuleInfo, Box<naga::WithSpan<naga::valid::ValidationError>>> {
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

pub(super) fn check(manifest: &Manifest) -> Result<(), (String, String)> {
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

pub(super) fn inspect_shader(manifest: &Manifest, source: &str) -> Result<Reads, Error> {
    let head = prelude(manifest, None);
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
    let module = format!("{program}{}", fragments(manifest));
    let parsed = naga::front::wgsl::parse_str(&module).map_err(|error| {
        let span = error.labels().next().map_or_else(Span::default, |(span, _)| span);
        at.error(&module, span, error.message())
    })?;
    let info = validate(&parsed).map_err(|error| {
        let span = error.spans().last().map_or_else(Span::default, |(span, _)| *span);
        at.error(&module, span, &chain(error.as_inner()))
    })?;

    Ok(reads(&parsed, &info, manifest))
}
