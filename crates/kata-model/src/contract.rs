use std::fmt;

use serde::ser::{Serialize, SerializeMap, Serializer};
use serde_json::{Map, Value, json};

/// The type of a parameter or result, as every front end (Python, CLI, MCP) presents it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ty {
    /// Not declared yet; the contract test refuses it on a published op.
    Any,
    Nothing,
    Bool,
    Int,
    Float,
    Str,
    Bytes,
    File,
    /// A Kata value class, like Character or Receipt.
    Value(&'static str),
    /// A numeric array: dtype and shape, like float32 and [N, 3].
    Array(&'static str, &'static [&'static str]),
    /// A JSON object of a named Kata shape, described by the parameter's help.
    Object(&'static str),
    Choice(&'static [&'static str]),
    List(&'static Self),
    Map(&'static Self),
    Tuple(&'static [Self]),
    Union(&'static [Self]),
}

pub const CHARACTER_TY: Ty = Ty::Value("Character");
pub const EDIT_TY: Ty = Ty::Value("Edit");
pub const RECEIPT_TY: Ty = Ty::Value("Receipt");
pub const JSON_TY: Ty = Ty::Object("JSON");
pub const POINTS_TY: Ty = Ty::Array("float32", &["N", "3"]);
pub const FACES_TY: Ty = Ty::Array("uint32", &["F", "3"]);

impl Ty {
    #[must_use]
    pub fn schema(&self) -> Value {
        match self {
            Self::Any => json!({}),
            Self::Nothing => json!({"type": "null"}),
            Self::Bool => json!({"type": "boolean"}),
            Self::Int => json!({"type": "integer"}),
            Self::Float => json!({"type": "number"}),
            Self::Str => json!({"type": "string"}),
            Self::Bytes => json!({"type": "string", "format": "bytes"}),
            Self::File => json!({"type": "string", "format": "path"}),
            Self::Value(name) => json!({"kata": name}),
            Self::Array(dtype, shape) => {
                let dims: Vec<Value> = shape
                    .iter()
                    .map(|dim| dim.parse::<u64>().map_or_else(|_| json!(dim), |size| json!(size)))
                    .collect();
                json!({"type": "array", "dtype": dtype, "shape": dims})
            }
            Self::Object(name) => json!({"type": "object", "title": name}),
            Self::Choice(names) => json!({"enum": names}),
            Self::List(item) => json!({"type": "array", "items": item.schema()}),
            Self::Map(value) => json!({"type": "object", "additionalProperties": value.schema()}),
            Self::Tuple(items) => {
                json!({"type": "array", "prefixItems": items.iter().map(Self::schema).collect::<Vec<_>>()})
            }
            Self::Union(options) => json!({"anyOf": options.iter().map(Self::schema).collect::<Vec<_>>()}),
        }
    }

    /// Whether a value of this type carries a quantity that needs a unit.
    #[must_use]
    pub fn numeric(&self) -> bool {
        match self {
            Self::Int | Self::Float | Self::Array(..) => true,
            Self::List(item) | Self::Map(item) => item.numeric(),
            Self::Tuple(items) | Self::Union(items) => items.iter().any(Self::numeric),
            _ => false,
        }
    }

    #[must_use]
    pub fn declared(&self) -> bool {
        match self {
            Self::Any => false,
            Self::List(item) | Self::Map(item) => item.declared(),
            Self::Tuple(items) | Self::Union(items) => items.iter().all(Self::declared),
            _ => true,
        }
    }
}

impl fmt::Display for Ty {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let join = |f: &mut fmt::Formatter<'_>, items: &[Self], by: &str| -> fmt::Result {
            for (index, item) in items.iter().enumerate() {
                if index > 0 {
                    f.write_str(by)?;
                }
                write!(f, "{item}")?;
            }
            Ok(())
        };
        match self {
            Self::Any => f.write_str("any"),
            Self::Nothing => f.write_str("None"),
            Self::Bool => f.write_str("bool"),
            Self::Int => f.write_str("int"),
            Self::Float => f.write_str("float"),
            Self::Str => f.write_str("str"),
            Self::Bytes => f.write_str("bytes"),
            Self::File => f.write_str("file"),
            Self::Value(name) | Self::Object(name) => f.write_str(name),
            Self::Array(dtype, shape) => write!(f, "{dtype}[{}]", shape.join(", ")),
            Self::Choice(names) => write!(f, "{}", names.join(" | ")),
            Self::List(item) => write!(f, "[{item}]"),
            Self::Map(value) => write!(f, "{{str: {value}}}"),
            Self::Tuple(items) => {
                f.write_str("(")?;
                join(f, items, ", ")?;
                f.write_str(")")
            }
            Self::Union(options) => join(f, options, " | "),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Defaults(pub fn() -> Value);

impl Serialize for Defaults {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        (self.0)().serialize(serializer)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Param {
    pub name: &'static str,
    pub help: &'static str,
    pub ty: Ty,
    pub unit: Option<&'static str>,
    /// The default as a Python literal (None, True, 4); absent for a required parameter.
    pub default: Option<&'static str>,
    /// Defaults inside an object parameter, derived from its typed struct.
    pub defaults: Option<Defaults>,
    pub keyword: bool,
}

impl Param {
    #[must_use]
    pub const fn new(name: &'static str, help: &'static str) -> Self {
        Self {
            name,
            help,
            ty: Ty::Any,
            unit: None,
            default: None,
            defaults: None,
            keyword: false,
        }
    }

    #[must_use]
    pub const fn of(self, ty: Ty) -> Self {
        Self { ty, ..self }
    }

    #[must_use]
    pub const fn unit(self, unit: &'static str) -> Self {
        Self {
            unit: Some(unit),
            ..self
        }
    }

    #[must_use]
    pub const fn or(self, default: &'static str) -> Self {
        Self {
            default: Some(default),
            ..self
        }
    }

    /// Optional, None by default.
    #[must_use]
    pub const fn optional(self) -> Self {
        self.or("None")
    }

    #[must_use]
    pub const fn defaults(self, defaults: fn() -> Value) -> Self {
        Self {
            defaults: Some(Defaults(defaults)),
            ..self
        }
    }

    #[must_use]
    pub const fn with_help(self, help: &'static str) -> Self {
        Self { help, ..self }
    }

    #[must_use]
    pub const fn keyword(self) -> Self {
        Self { keyword: true, ..self }
    }

    #[must_use]
    pub fn optional_none(&self) -> bool {
        self.default == Some("None")
    }

    /// The default as JSON: None is null, True and False are booleans, numbers are numbers.
    #[must_use]
    pub fn default_value(&self) -> Option<Value> {
        self.default.map(|text| match text {
            "None" => Value::Null,
            "True" => Value::Bool(true),
            "False" => Value::Bool(false),
            quoted if quoted.len() > 1 && quoted.starts_with('\'') && quoted.ends_with('\'') => {
                json!(quoted[1..quoted.len() - 1])
            }
            other => serde_json::from_str(other).unwrap_or_else(|_| json!(other)),
        })
    }

    #[must_use]
    pub fn schema(&self) -> Value {
        let mut schema = self.ty.schema();
        if self.optional_none() {
            schema = json!({"anyOf": [schema, {"type": "null"}]});
        }
        let object = schema.as_object_mut().expect("schemas are objects");
        object.insert("description".into(), json!(self.help));
        if let Some(unit) = self.unit {
            object.insert("unit".into(), json!(unit));
        }
        if let Some(default) = self.default_value() {
            object.insert("default".into(), default);
        }
        if let Some(defaults) = &self.defaults {
            object.insert("defaults".into(), (defaults.0)());
        }
        if self.keyword {
            object.insert("keyword_only".into(), json!(true));
        }
        schema
    }
}

#[derive(Clone, Copy, Debug, Default, serde::Serialize)]
pub struct Footprint {
    pub changes: &'static [&'static str],
    pub knock_on: &'static [&'static str],
    pub side_effects: &'static [&'static str],
}

#[derive(Clone, Copy, Debug)]
pub struct OpSpec {
    pub name: &'static str,
    pub summary: &'static str,
    pub params: &'static [Param],
    pub footprint: Footprint,
    pub returns: Ty,
    pub errors: &'static [&'static str],
    pub examples: &'static [&'static str],
    /// A method or property of Character rather than a module function; its character is the receiver.
    pub method: bool,
}

impl OpSpec {
    #[must_use]
    pub const fn new(name: &'static str, summary: &'static str, params: &'static [Param]) -> Self {
        Self {
            name,
            summary,
            params,
            footprint: Footprint {
                changes: &[],
                knock_on: &[],
                side_effects: &[],
            },
            returns: Ty::Any,
            errors: &[],
            examples: &[],
            method: false,
        }
    }

    #[must_use]
    pub const fn footprint(self, footprint: Footprint) -> Self {
        Self { footprint, ..self }
    }

    #[must_use]
    pub const fn changes(self, changes: &'static [&'static str]) -> Self {
        Self {
            footprint: Footprint {
                changes,
                ..self.footprint
            },
            ..self
        }
    }

    #[must_use]
    pub const fn method(self) -> Self {
        Self { method: true, ..self }
    }

    #[must_use]
    pub const fn returns(self, returns: Ty) -> Self {
        Self { returns, ..self }
    }

    #[must_use]
    pub const fn errors(self, errors: &'static [&'static str]) -> Self {
        Self { errors, ..self }
    }

    #[must_use]
    pub const fn examples(self, examples: &'static [&'static str]) -> Self {
        Self { examples, ..self }
    }

    /// The summary up to its first sentence or clause break.
    #[must_use]
    pub fn headline(&self) -> &'static str {
        let end = [". ", "; ", ": "]
            .iter()
            .filter_map(|mark| self.summary.find(mark))
            .min()
            .unwrap_or(self.summary.len());
        self.summary[..end].trim_end_matches('.')
    }

    /// One line: the call with its parameters and what it returns.
    #[must_use]
    pub fn signature(&self) -> String {
        let mut parts = Vec::new();
        let mut starred = false;
        for param in self.params {
            if param.keyword && !starred {
                parts.push("*".to_owned());
                starred = true;
            }
            let none = if param.optional_none() { " | None" } else { "" };
            let typed = format!("{}: {}{none}", param.name, param.ty);
            parts.push(
                param
                    .default
                    .map_or_else(|| typed.clone(), |default| format!("{typed} = {default}")),
            );
        }
        let receiver = if self.method { "Character." } else { "" };
        format!("{receiver}{}({}) -> {}", self.name, parts.join(", "), self.returns)
    }

    #[must_use]
    pub fn input_schema(&self) -> Value {
        let properties: Map<String, Value> = self
            .params
            .iter()
            .map(|param| (param.name.to_owned(), param.schema()))
            .collect();
        let required: Vec<&str> = self
            .params
            .iter()
            .filter(|param| param.default.is_none())
            .map(|param| param.name)
            .collect();
        json!({"type": "object", "properties": properties, "required": required})
    }
}

impl Serialize for OpSpec {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut map = serializer.serialize_map(None)?;
        map.serialize_entry("name", self.name)?;
        if self.method {
            map.serialize_entry("method", &true)?;
        }
        map.serialize_entry("signature", &self.signature())?;
        map.serialize_entry("summary", self.summary)?;
        map.serialize_entry("input_schema", &self.input_schema())?;
        map.serialize_entry("output_schema", &self.returns.schema())?;
        let footprint = self.footprint;
        let lists = [
            ("changes", footprint.changes),
            ("knock_on", footprint.knock_on),
            ("side_effects", footprint.side_effects),
        ];
        if lists.iter().any(|(_, items)| !items.is_empty()) {
            let shown: Map<String, Value> = lists
                .into_iter()
                .filter(|(_, items)| !items.is_empty())
                .map(|(name, items)| (name.to_owned(), json!(items)))
                .collect();
            map.serialize_entry("footprint", &shown)?;
        }
        map.serialize_entry("errors", self.errors)?;
        if !self.examples.is_empty() {
            map.serialize_entry("examples", self.examples)?;
        }
        map.end()
    }
}
