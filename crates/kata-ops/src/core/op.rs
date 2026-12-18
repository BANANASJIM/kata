use std::path::{Path, PathBuf};

use kata_model::{Diff, Mesh, OpSpec, PartTree, Report, Skeleton};
use kata_view::Render;
use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::{Edit, Error, Receipt, from_json};

/// A named group of ops that share a subject.
pub struct Domain {
    pub name: &'static str,
    pub summary: &'static str,
    /// How the domain's recorded steps run again.
    pub replays: &'static [crate::recipe::replay::Replay],
    pub ops: &'static [Op],
    /// The bundled data the domain's ops read, which `data` returns by name.
    pub data: &'static [Data],
}

pub type Run = fn(&Args<'_>) -> Result<Out, Error>;

/// One piece of bundled data, as `data` lists and returns it.
pub struct Data {
    pub name: &'static str,
    pub summary: &'static str,
    pub read: fn() -> Result<Out, Error>,
}

/// An op's contract and, when a front end can call it by name, its handler.
#[derive(Clone, Copy)]
pub struct Op {
    pub spec: OpSpec,
    pub run: Option<Run>,
    pub recovery: Option<fn(&kata_model::Step) -> String>,
}

impl Op {
    #[must_use]
    pub const fn new(spec: OpSpec, run: Run) -> Self {
        Self {
            run: Some(run),
            ..Self::contract(spec)
        }
    }

    /// An op its front ends serve themselves.
    #[must_use]
    pub const fn contract(spec: OpSpec) -> Self {
        Self {
            spec,
            run: None,
            recovery: None,
        }
    }

    #[must_use]
    pub const fn recovery(self, explain: fn(&kata_model::Step) -> String) -> Self {
        Self {
            recovery: Some(explain),
            ..self
        }
    }

    pub fn call(&self, args: &Args<'_>) -> Result<Out, Error> {
        let run = self
            .run
            .ok_or_else(|| Error::Input(format!("{} is served by its front end, not by name", self.spec.name)))?;
        let given = args.character_opt("character").ok().flatten();
        let _scope = given.map(crate::recipe::pending::Scope::enter);
        let mut out = run(args).map_err(|error| error.suggest(format!("kata.spec({:?})", self.spec.name)))?;
        if let Out::Edit(edit) = &mut out {
            crate::recipe::pending::admit(&mut edit.value, given)?;
        }
        Ok(out)
    }
}

/// A numeric array as a front end hands it over: row-major values and their shape.
pub struct Array<T> {
    pub values: Vec<T>,
    pub shape: Vec<usize>,
}

impl<T: Copy> Array<T> {
    /// Rows of a fixed width, as `(N, width)`.
    pub fn rows<const N: usize>(&self, name: &str) -> Result<&[[T; N]], Error> {
        match self.shape.as_slice() {
            [_, width] if *width == N => Ok(self.values.as_chunks().0),
            shape => Err(Error::Input(format!("{name} needs shape (N, {N}); got {shape:?}"))),
        }
    }
}

/// The immutable inputs needed to resolve sources and to repeat the shot.
pub struct Frame {
    pub sources: super::subdivision::Sources,
    pub tree: PartTree,
    pub render: Render,
    pub overrides: crate::Overrides,
    pub pose: Option<crate::Pose>,
    pub channels: Vec<crate::Channel>,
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
    Bytes(Vec<u8>),
    F32(Array<f32>),
    F64(Array<f64>),
    U32(Array<u32>),
    U16(Array<u16>),
    U8(Array<u8>),
    Bools(Array<bool>),
    List(Vec<Self>),
    Map(Vec<(String, Self)>),
    Character(&'a PartTree),
    Part(&'a Mesh),
    Skeleton(&'a Skeleton),
    Render(&'a Render),
    /// A render with its immutable inputs, for queries and replay.
    Frame(&'a Frame),
    Camera(&'a kata_view::Camera),
}

fn nested<T: Serialize>(values: &[T], shape: &[usize]) -> String {
    match shape {
        [] | [_] => serde_json::to_string(values).expect("numbers serialize"),
        [_, rest @ ..] => {
            let size = rest.iter().product::<usize>().max(1);
            let rows: Vec<String> = values.chunks(size).map(|row| nested(row, rest)).collect();
            format!("[{}]", rows.join(","))
        }
    }
}

impl Arg<'_> {
    /// The argument as JSON text, for an op that takes it as a value.
    fn json(&self) -> Option<String> {
        Some(match self {
            Self::None => "null".to_owned(),
            Self::Json(text) => text.clone(),
            Self::Bool(value) => value.to_string(),
            Self::Int(value) => value.to_string(),
            Self::Float(value) => serde_json::Value::from(*value).to_string(),
            Self::Str(text) => serde_json::Value::from(text.as_str()).to_string(),
            Self::F32(array) => nested(&array.values, &array.shape),
            Self::F64(array) => nested(&array.values, &array.shape),
            Self::U32(array) => nested(&array.values, &array.shape),
            Self::U16(array) => nested(&array.values, &array.shape),
            Self::U8(array) => nested(&array.values, &array.shape),
            Self::Bools(array) => nested(&array.values, &array.shape),
            Self::List(items) => format!(
                "[{}]",
                items.iter().map(Self::json).collect::<Option<Vec<_>>>()?.join(",")
            ),
            Self::Map(entries) => {
                let entries = entries
                    .iter()
                    .map(|(key, value)| Some(format!("{}:{}", serde_json::Value::from(key.as_str()), value.json()?)))
                    .collect::<Option<Vec<_>>>()?;
                format!("{{{}}}", entries.join(","))
            }
            Self::Frame(frame) => serde_json::to_string(&frame.render.camera).expect("a camera serializes"),
            Self::Camera(camera) => serde_json::to_string(camera).expect("a camera serializes"),
            Self::File(_)
            | Self::Bytes(_)
            | Self::Character(_)
            | Self::Part(_)
            | Self::Skeleton(_)
            | Self::Render(_) => {
                return None;
            }
        })
    }
}

/// The arguments of one call, by parameter name.
#[derive(Default)]
pub struct Args<'a>(Vec<(&'static str, Arg<'a>)>);

impl<'a> Args<'a> {
    pub fn push(&mut self, name: &'static str, arg: Arg<'a>) {
        self.0.push((name, arg));
    }

    #[must_use]
    pub fn entries(&self) -> &[(&'static str, Arg<'a>)] {
        &self.0
    }

    /// The argument, with one the op does not take reading as None.
    #[must_use]
    pub fn get(&self, name: &str) -> &Arg<'a> {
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

    /// One character or a list of them.
    pub fn characters(&self, name: &str) -> Result<Vec<&'a PartTree>, Error> {
        let one = |arg: &Arg<'a>| match arg {
            Arg::Character(tree) => Ok(*tree),
            _ => Err(Self::mismatch(name, "a character or a list of them")),
        };
        match self.get(name) {
            Arg::List(items) => items.iter().map(one).collect(),
            arg => Ok(vec![one(arg)?]),
        }
    }

    pub fn part(&self, name: &str) -> Result<&'a Mesh, Error> {
        match self.get(name) {
            Arg::Part(mesh) => Ok(mesh),
            _ => Err(Self::mismatch(name, "a part")),
        }
    }

    pub fn skeleton(&self, name: &str) -> Result<&'a Skeleton, Error> {
        match self.get(name) {
            Arg::Skeleton(skeleton) => Ok(skeleton),
            _ => Err(Self::mismatch(name, "a skeleton")),
        }
    }

    pub fn render(&self, name: &str) -> Result<&'a Render, Error> {
        match self.get(name) {
            Arg::Render(render) => Ok(render),
            Arg::Frame(frame) => Ok(&frame.render),
            _ => Err(Self::mismatch(name, "a render")),
        }
    }

    pub fn frame(&self, name: &str) -> Result<&'a Frame, Error> {
        match self.get(name) {
            Arg::Frame(frame) => Ok(frame),
            _ => Err(Self::mismatch(name, "a render with its character and view inputs")),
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

    pub fn file_opt(&self, name: &str) -> Result<Option<&Path>, Error> {
        match self.get(name) {
            Arg::File(path) => Ok(Some(path.as_path())),
            Arg::None => Ok(None),
            _ => Err(Self::mismatch(name, "a file")),
        }
    }

    pub fn f32(&self, name: &str) -> Result<&Array<f32>, Error> {
        match self.get(name) {
            Arg::F32(array) => Ok(array),
            _ => Err(Self::mismatch(name, "a float32 array")),
        }
    }

    pub fn u32(&self, name: &str) -> Result<&Array<u32>, Error> {
        match self.get(name) {
            Arg::U32(array) => Ok(array),
            _ => Err(Self::mismatch(name, "a uint32 array")),
        }
    }

    pub fn u16(&self, name: &str) -> Result<&Array<u16>, Error> {
        match self.get(name) {
            Arg::U16(array) => Ok(array),
            _ => Err(Self::mismatch(name, "a uint16 array")),
        }
    }

    /// The argument as JSON text, for an op that reads it itself.
    pub fn text_opt(&self, name: &str) -> Result<Option<String>, Error> {
        match self.get(name) {
            Arg::None => Ok(None),
            arg => arg.json().map(Some).ok_or_else(|| Self::mismatch(name, "a value")),
        }
    }

    /// A JSON-shaped argument, parsed into what the op takes.
    pub fn json<T: DeserializeOwned>(&self, name: &str) -> Result<T, Error> {
        self.json_opt(name)?.ok_or_else(|| Self::mismatch(name, "a value"))
    }

    pub fn json_opt<T: DeserializeOwned>(&self, name: &str) -> Result<Option<T>, Error> {
        match self.get(name) {
            Arg::None => Ok(None),
            arg => {
                let text = arg.json().ok_or_else(|| Self::mismatch(name, "a value"))?;
                from_json(name, &text).map(Some)
            }
        }
    }
}

/// What an op returns, for a front end to present.
pub enum Out {
    None,
    Edit(Box<Edit>),
    /// JSON text.
    Json(String),
    /// A PNG and its JSON report.
    Picture(Vec<u8>, String),
    Bytes(Vec<u8>),
    Str(String),
    F32(Array<f32>),
    U32(Array<u32>),
    U16(Array<u16>),
    U8(Array<u8>),
    Tuple(Vec<Self>),
    List(Vec<Self>),
    Map(Vec<(String, Self)>),
    Render(Box<Frame>),
    Camera(Box<kata_view::Camera>),
    Character(Box<PartTree>),
    Part(Box<Mesh>),
    Report(Report),
    Receipt(Box<Receipt>),
    Diff(Diff),
}

impl Out {
    #[must_use]
    /// A preview returns its input untouched; any other edit has its generated expression binds
    /// brought in step before it is returned.
    pub fn edit(mut edit: Edit) -> Self {
        if edit.receipt.mode != crate::Mode::Exact {
            let added = crate::core::connections::expressions::reconcile(&mut edit.value);
            if !added.is_empty() {
                edit.receipt
                    .extras
                    .insert("expressions".into(), serde_json::json!(added));
            }
            edit.receipt.warnings.extend(
                crate::core::connections::expressions::conflicts(&edit.value)
                    .iter()
                    .map(ToString::to_string),
            );
        }
        Self::Edit(Box::new(edit))
    }

    /// The result as the caller receives it: a new character whose new built-in steps record what they read, with
    /// each caller's sample decided on the finished character, and whose caller-made parts keep their expression
    /// bindings in step with their morphs since `given`, the character the op was given. A plan only estimates,
    /// so it is left as it is; an exact preview decides on the character it computed.
    pub fn finished(self, given: Option<&PartTree>) -> Result<Self, Error> {
        let Self::Edit(mut edit) = self else {
            return Ok(self);
        };
        if matches!(edit.receipt.mode, crate::Mode::Plan | crate::Mode::Coarse) {
            return Ok(Self::Edit(edit));
        }
        // A caller-made part's new morph may be one that parts connected to it inherit.
        if let Some(given) = given
            && crate::core::connections::expressions::follow_morphs(given, &mut edit.value)
        {
            let added = crate::core::connections::expressions::reconcile(&mut edit.value);
            if !added.is_empty() {
                let listed = edit
                    .receipt
                    .extras
                    .entry("expressions")
                    .or_insert_with(|| serde_json::json!([]));
                if let Some(list) = listed.as_array_mut() {
                    list.extend(added.into_iter().map(serde_json::Value::from));
                }
            }
        }
        if edit.receipt.mode == crate::Mode::Exact {
            return Ok(Self::Edit(edit));
        }
        let before = edit.value.clone();
        crate::recipe::pending::stamp(&mut edit.value);
        crate::recipe::pending::recheck(&mut edit.value)?;
        edit.receipt.pending(&before, &edit.value);
        Ok(Self::Edit(edit))
    }

    pub fn json(value: &impl Serialize) -> Self {
        Self::Json(serde_json::to_string(value).expect("values serialize"))
    }

    pub fn picture((png, report): (Vec<u8>, impl Serialize)) -> Self {
        Self::Picture(png, serde_json::to_string(&report).expect("values serialize"))
    }

    /// Rows of a fixed width as an `(N, width)` array.
    #[must_use]
    pub fn rows<const N: usize>(rows: &[[f32; N]]) -> Self {
        Self::F32(Array {
            values: rows.as_flattened().to_vec(),
            shape: vec![rows.len(), N],
        })
    }

    #[must_use]
    pub fn vector(values: Vec<f32>) -> Self {
        let shape = vec![values.len()];
        Self::F32(Array { values, shape })
    }
}
