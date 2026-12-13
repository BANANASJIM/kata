use std::path::{Path, PathBuf};

use kata_model::{OpSpec, PartTree};
use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::{Edit, Error, from_json};

/// A named group of ops that share a subject.
pub struct Domain {
    pub name: &'static str,
    pub summary: &'static str,
    pub ops: &'static [Op],
}

pub type Run = fn(&Args<'_>) -> Result<Out, Error>;

/// An op's contract and, when a front end can call it by name, its handler.
#[derive(Clone, Copy)]
pub struct Op {
    pub spec: OpSpec,
    pub run: Option<Run>,
}

impl Op {
    #[must_use]
    pub const fn new(spec: OpSpec, run: Run) -> Self {
        Self { spec, run: Some(run) }
    }

    /// An op its front ends serve themselves.
    #[must_use]
    pub const fn contract(spec: OpSpec) -> Self {
        Self { spec, run: None }
    }

    pub fn call(&self, args: &Args<'_>) -> Result<Out, Error> {
        let run = self
            .run
            .ok_or_else(|| Error::Input(format!("{} is served by its front end, not by name", self.spec.name)))?;
        run(args)
    }
}

/// One argument, as a front end converts it from its parameter's type.
pub enum Arg<'a> {
    None,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    /// JSON text.
    Json(String),
    File(PathBuf),
    Character(&'a PartTree),
}

/// The arguments of one call, by parameter name.
#[derive(Default)]
pub struct Args<'a>(Vec<(&'static str, Arg<'a>)>);

impl<'a> Args<'a> {
    pub fn push(&mut self, name: &'static str, arg: Arg<'a>) {
        self.0.push((name, arg));
    }

    /// The argument, with one the op does not take reading as None.
    fn get(&self, name: &str) -> &Arg<'a> {
        self.0
            .iter()
            .find(|(given, _)| *given == name)
            .map_or(&Arg::None, |(_, arg)| arg)
    }

    fn mismatch(name: &str, what: &str) -> Error {
        Error::Input(format!("{name} needs {what}"))
    }

    pub fn character(&self, name: &str) -> Result<&'a PartTree, Error> {
        self.character_opt(name)?
            .ok_or_else(|| Self::mismatch(name, "a character"))
    }

    pub fn character_opt(&self, name: &str) -> Result<Option<&'a PartTree>, Error> {
        match self.get(name) {
            Arg::Character(tree) => Ok(Some(tree)),
            Arg::None => Ok(None),
            _ => Err(Self::mismatch(name, "a character")),
        }
    }

    pub fn str(&self, name: &str) -> Result<&str, Error> {
        self.str_opt(name)?.ok_or_else(|| Self::mismatch(name, "a string"))
    }

    pub fn str_opt(&self, name: &str) -> Result<Option<&str>, Error> {
        match self.get(name) {
            Arg::Str(text) => Ok(Some(text)),
            Arg::None => Ok(None),
            _ => Err(Self::mismatch(name, "a string")),
        }
    }

    pub fn file(&self, name: &str) -> Result<&Path, Error> {
        match self.get(name) {
            Arg::File(path) => Ok(path.as_path()),
            _ => Err(Self::mismatch(name, "a file")),
        }
    }

    /// A JSON-shaped argument, parsed into what the op takes.
    pub fn json<T: DeserializeOwned>(&self, name: &str) -> Result<T, Error> {
        self.json_opt(name)?.ok_or_else(|| Self::mismatch(name, "a value"))
    }

    pub fn json_opt<T: DeserializeOwned>(&self, name: &str) -> Result<Option<T>, Error> {
        let text = match self.get(name) {
            Arg::None => return Ok(None),
            Arg::Json(text) => text.clone(),
            Arg::Bool(value) => value.to_string(),
            Arg::Int(value) => value.to_string(),
            Arg::Float(value) => serde_json::Value::from(*value).to_string(),
            Arg::Str(text) => serde_json::Value::from(text.as_str()).to_string(),
            Arg::File(_) | Arg::Character(_) => return Err(Self::mismatch(name, "a value")),
        };
        from_json(name, &text).map(Some)
    }
}

/// What an op returns, for a front end to present.
pub enum Out {
    Edit(Box<Edit>),
    /// JSON text.
    Json(String),
    /// A PNG and its JSON report.
    Picture(Vec<u8>, String),
}

impl Out {
    #[must_use]
    pub fn edit(edit: Edit) -> Self {
        Self::Edit(Box::new(edit))
    }

    pub fn json(value: &impl Serialize) -> Self {
        Self::Json(serde_json::to_string(value).expect("values serialize"))
    }

    pub fn picture((png, report): (Vec<u8>, impl Serialize)) -> Self {
        Self::Picture(png, serde_json::to_string(&report).expect("values serialize"))
    }
}
