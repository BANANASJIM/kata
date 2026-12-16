//! What the Python front end tells the recorder about each outermost call.
use std::path::{Path, PathBuf};

use kata_model::PartTree;
use kata_ops::{Arg, Out};
use kata_record::{Call, Note, Outcome, Picture};
use serde_json::{Map, Value, json};

/// Longest list, string and argument text kept whole; a viewer shows these, it does not replay them.
const ITEMS: usize = 8;
const LETTERS: usize = 160;
const TEXT: usize = 1 << 16;

const PNG: &[u8] = b"\x89PNG";

fn brief(value: Value) -> Value {
    match value {
        Value::Array(items) if items.len() > ITEMS => json!(format!("[{} items]", items.len())),
        Value::Array(items) => items.into_iter().map(brief).collect(),
        Value::Object(map) => map.into_iter().map(|(key, value)| (key, brief(value))).collect(),
        Value::String(text) if text.chars().count() > LETTERS => {
            json!(text.chars().take(LETTERS).chain(['…']).collect::<String>())
        }
        other => other,
    }
}

fn shape(dtype: &str, shape: &[usize]) -> Value {
    json!(format!("{dtype}{shape:?}"))
}

fn argument(arg: &Arg<'_>) -> Option<Value> {
    Some(match arg {
        Arg::Bool(value) => json!(value),
        Arg::Int(value) => json!(value),
        Arg::Float(value) => json!(value),
        Arg::Str(text) => brief(json!(text)),
        Arg::Json(text) if text.len() > TEXT => json!(format!("[{} KB]", text.len() >> 10)),
        Arg::Json(text) => brief(serde_json::from_str(text).ok()?),
        Arg::File(path) => json!(path.to_string_lossy()),
        Arg::F32(array) => shape("float32", &array.shape),
        Arg::F64(array) => shape("float64", &array.shape),
        Arg::U32(array) => shape("uint32", &array.shape),
        Arg::U16(array) => shape("uint16", &array.shape),
        Arg::Bools(array) => shape("bool", &array.shape),
        Arg::Map(entries) => Value::Object(
            entries
                .iter()
                .filter_map(|(key, value)| Some((key.clone(), argument(value)?)))
                .collect(),
        ),
        Arg::List(items) => brief(items.iter().filter_map(argument).collect()),
        _ => return None,
    })
}

pub fn began(op: &str, args: &[(&'static str, Arg<'_>)]) -> Option<Call> {
    if !kata_record::active() {
        return None;
    }
    let inputs: Vec<&PartTree> = args
        .iter()
        .filter_map(|(_, arg)| match arg {
            Arg::Character(tree) => Some(*tree),
            _ => None,
        })
        .collect();
    let args: Map<String, Value> = args
        .iter()
        .filter_map(|(name, arg)| Some(((*name).to_owned(), argument(arg)?)))
        .filter(|(_, value)| !value.is_null())
        .collect();
    kata_record::began(op, &inputs, args)
}

fn made(out: &Out) -> Option<&PartTree> {
    match out {
        Out::Character(tree) => Some(tree),
        Out::Tuple(outs) => outs.iter().find_map(made),
        _ => None,
    }
}

fn parts<'a>(fields: impl Iterator<Item = &'a String>) -> Vec<String> {
    let mut parts: Vec<String> = fields
        .filter_map(|field| Some(field.split_once('/')?.0.to_owned()))
        .collect();
    parts.sort_unstable();
    parts.dedup();
    parts
}

pub fn outcome(result: &Result<Out, kata_ops::Error>) -> Outcome {
    match result {
        Ok(Out::Edit(edit)) => {
            let diff = &edit.receipt.diff;
            Outcome {
                output: Some(edit.value.clone()),
                dry: edit.receipt.mode != kata_ops::Mode::Candidate,
                changed: parts(diff.created.iter().chain(&diff.changed).chain(&diff.removed)),
                warnings: edit.receipt.warnings.clone(),
                ..Outcome::default()
            }
        }
        Ok(Out::Picture(png, _)) => pictured(Picture::png(png.clone())),
        Ok(Out::Bytes(png)) if png.starts_with(PNG) => pictured(Picture::png(png.clone())),
        Ok(Out::Render(frame)) => rendered(&frame.render),
        Ok(out) => Outcome {
            output: made(out).cloned(),
            ..Outcome::default()
        },
        Err(error) => failed(error),
    }
}

fn pictured(picture: Picture) -> Outcome {
    Outcome {
        image: Some(picture),
        ..Outcome::default()
    }
}

fn rendered(render: &kata_ops::Render) -> Outcome {
    let encode = render.displayed();
    pictured(Picture::later(move || encode().ok()))
}

fn failed(error: &kata_ops::Error) -> Outcome {
    Outcome {
        error: Some(error.to_string()),
        ..Outcome::default()
    }
}

/// Records a call that is not in the operation registry.
pub fn recorded<T>(
    op: &str,
    inputs: &[&PartTree],
    args: Value,
    outcome: impl FnOnce(&T) -> Outcome,
    run: impl FnOnce() -> Result<T, kata_ops::Error>,
) -> Result<T, kata_ops::Error> {
    let Value::Object(args) = args else { return run() };
    let args = args.into_iter().filter(|(_, value)| !value.is_null());
    let call = kata_record::began(op, inputs, args.map(|(name, value)| (name, brief(value))).collect());
    let result = run();
    if let Some(call) = call {
        call.ended(result.as_ref().map_or_else(failed, outcome));
    }
    result
}

pub fn render(
    tree: &PartTree,
    args: Value,
    run: impl FnOnce() -> Result<kata_ops::Render, kata_ops::Error>,
) -> Result<kata_ops::Render, kata_ops::Error> {
    recorded("render", &[tree], args, rendered, run)
}

/// Records a character method that makes a new character.
pub fn made_by(
    op: &str,
    tree: &PartTree,
    args: Value,
    changed: Option<&str>,
    run: impl FnOnce() -> Result<PartTree, kata_ops::Error>,
) -> Result<PartTree, kata_ops::Error> {
    let made = |tree: &PartTree| Outcome {
        output: Some(tree.clone()),
        changed: changed.into_iter().map(ToOwned::to_owned).collect(),
        ..Outcome::default()
    };
    recorded(op, &[tree], args, made, run)
}

pub fn save(tree: &PartTree, file: &Path) -> Result<(), kata_ops::Error> {
    let saved = |(): &()| Outcome {
        output: Some(tree.clone()),
        saved: true,
        ..Outcome::default()
    };
    recorded("save", &[], json!({"file": file.to_string_lossy()}), saved, || {
        kata_ops::save(tree, file)
    })
}

pub fn note(
    text: String,
    detail: Option<String>,
    images: &[PathBuf],
    ask: bool,
    done: bool,
) -> Result<(), kata_ops::Error> {
    let mut note = Note::default().marked(ask, done);
    note.text = text;
    note.detail = detail;
    for file in images {
        let bytes = std::fs::read(file).map_err(|source| kata_ops::Error::Io {
            file: file.display().to_string(),
            source,
        })?;
        note.attach(bytes)
            .map_err(|expected| kata_ops::input(format!("{} needs to be {expected}", file.display())))?;
    }
    kata_record::note(note);
    Ok(())
}
