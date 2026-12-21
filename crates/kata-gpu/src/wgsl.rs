//! WGSL parsing, validation, and static reachability inspection backed by `naga`.
use std::collections::BTreeSet;
use std::fmt::Write as _;

use naga::valid::{Capabilities, ModuleInfo, ValidationFlags, Validator};
use naga::{Block, Expression, Function, Handle, Span, Statement, Type, TypeInner};

/// Byte offset and message from WGSL parsing or validation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WgslError {
    pub offset: usize,
    pub message: String,
}

/// Reachable functions and accessed fields of a named struct from a set of WGSL entries.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Reachable {
    pub functions: BTreeSet<String>,
    pub struct_fields: BTreeSet<String>,
}

/// Parsed WGSL module.
pub struct Module(naga::Module);

/// Validated WGSL module ready for static inspection.
pub struct ValidatedModule<'a> {
    module: &'a naga::Module,
    info: ModuleInfo,
}

/// Parse and validate compute WGSL without a GPU device.
pub fn validate(source: &str) -> Result<(), String> {
    let module = naga::front::wgsl::parse_str(source).map_err(|e| e.emit_to_string(source))?;
    Validator::new(ValidationFlags::all(), Capabilities::default())
        .validate(&module)
        .map_err(|e| e.emit_to_string(source))?;
    Ok(())
}

/// Parse and validate render WGSL using the capabilities required by Kata's renderer.
pub fn validate_render(source: &str) -> Result<(), String> {
    let module = naga::front::wgsl::parse_str(source).map_err(|e| e.emit_to_string(source))?;
    Validator::new(
        ValidationFlags::all(),
        Capabilities::PRIMITIVE_INDEX | Capabilities::MULTISAMPLED_SHADING,
    )
    .validate(&module)
    .map_err(|e| e.emit_to_string(source))?;
    Ok(())
}

impl Module {
    /// Parse a WGSL source string, reporting the byte offset of the first label on failure.
    pub fn parse(source: &str) -> Result<Self, WgslError> {
        naga::front::wgsl::parse_str(source).map(Self).map_err(|error| {
            let span = error.labels().next().map_or_else(Span::default, |(span, _)| span);
            WgslError {
                offset: span_offset(span),
                message: error.message().to_owned(),
            }
        })
    }

    /// Byte offset and named argument/return types of function `name`, if present.
    #[must_use]
    pub fn function_signature(&self, name: &str) -> Option<(usize, Vec<String>)> {
        let (handle, function) = self
            .0
            .functions
            .iter()
            .find(|(_, function)| function.name.as_deref() == Some(name))?;
        let type_name = |ty: Handle<Type>| self.0.types[ty].name.clone().unwrap_or_default();
        let types = function
            .arguments
            .iter()
            .map(|argument| type_name(argument.ty))
            .chain(function.result.as_ref().map(|result| type_name(result.ty)))
            .collect();
        Some((span_offset(self.0.functions.get_span(handle)), types))
    }

    /// Validate with render capabilities, reporting the deepest span byte offset on failure.
    pub fn validate_render(&self) -> Result<ValidatedModule<'_>, WgslError> {
        let info = Validator::new(
            ValidationFlags::all(),
            Capabilities::PRIMITIVE_INDEX | Capabilities::MULTISAMPLED_SHADING,
        )
        .validate(&self.0)
        .map_err(|error| {
            let span = error.spans().last().map_or_else(Span::default, |(span, _)| *span);
            WgslError {
                offset: span_offset(span),
                message: error_chain(error.as_inner()),
            }
        })?;
        Ok(ValidatedModule { module: &self.0, info })
    }
}

impl ValidatedModule<'_> {
    /// Functions reachable from `entries` and member fields accessed on `struct_name`.
    #[must_use]
    pub fn reachable(&self, entries: &[&str], struct_name: &str) -> Reachable {
        let target_struct = self
            .module
            .types
            .iter()
            .find(|(_, ty)| ty.name.as_deref() == Some(struct_name))
            .map(|(handle, _)| handle);
        let mut reached = BTreeSet::new();
        let mut stack: Vec<Handle<Function>> = self
            .module
            .functions
            .iter()
            .filter(|(_, function)| function.name.as_deref().is_some_and(|name| entries.contains(&name)))
            .map(|(handle, _)| handle)
            .collect();
        while let Some(function) = stack.pop() {
            if reached.insert(function) {
                collect_calls(&self.module.functions[function].body, &mut stack);
            }
        }
        let mut out = Reachable::default();
        for &function in &reached {
            if let Some(name) = self.module.functions[function].name.as_deref() {
                out.functions.insert(name.to_owned());
            }
            for (_, expression) in self.module.functions[function].expressions.iter() {
                let Expression::AccessIndex { base, index } = *expression else {
                    continue;
                };
                let ty = &self.info[function][base].ty;
                let target = match ty.inner_with(&self.module.types) {
                    TypeInner::Pointer { base, .. } => Some(*base),
                    _ => ty.handle(),
                };
                if let Some(target) = target.filter(|target| Some(*target) == target_struct)
                    && let TypeInner::Struct { members, .. } = &self.module.types[target].inner
                {
                    out.struct_fields.extend(members[index as usize].name.clone());
                }
            }
        }
        out
    }
}

fn span_offset(span: Span) -> usize {
    span.to_range().map_or(0, |range| range.start)
}

fn error_chain(error: &dyn std::error::Error) -> String {
    let mut text = error.to_string();
    let mut source = error.source();
    while let Some(next) = source {
        write!(text, ": {next}").expect("writing to a string");
        source = next.source();
    }
    text
}

fn collect_calls(block: &Block, stack: &mut Vec<Handle<Function>>) {
    for statement in block {
        match statement {
            Statement::Call { function, .. } => stack.push(*function),
            Statement::Block(inner) => collect_calls(inner, stack),
            Statement::If { accept, reject, .. } => {
                collect_calls(accept, stack);
                collect_calls(reject, stack);
            }
            Statement::Switch { cases, .. } => cases.iter().for_each(|case| collect_calls(&case.body, stack)),
            Statement::Loop { body, continuing, .. } => {
                collect_calls(body, stack);
                collect_calls(continuing, stack);
            }
            _ => {}
        }
    }
}
