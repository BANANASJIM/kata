//! Reading op arguments and shaping op results, shared by every handler.

use kata_view::{Backend, Recipe};
use serde::de::DeserializeOwned;
use serde_json::{Value, json};

use crate::{Args, Error, Out, recipe_arg};

/// An error the front end reports as data, whatever its kind.
pub fn as_problem(error: &Error) -> Error {
    Error::Problem(Box::new(error.problem()))
}

pub fn backend(args: &Args<'_>) -> Result<Option<Backend>, Error> {
    args.str_opt("backend")?
        .map(|name| from_name("backend", name))
        .transpose()
}

pub fn recipe(args: &Args<'_>, name: &str) -> Result<Recipe, Error> {
    recipe_arg(&args.json::<Value>(name)?)
}

pub fn recipe_opt(args: &Args<'_>, name: &str) -> Result<Option<Recipe>, Error> {
    args.json_opt::<Value>(name)?.as_ref().map(recipe_arg).transpose()
}

pub fn recipes(args: &Args<'_>, name: &str) -> Result<Option<Vec<Recipe>>, Error> {
    args.json_opt::<Vec<Value>>(name)?
        .map(|views| views.iter().map(recipe_arg).collect())
        .transpose()
}

pub fn u32_rows<const N: usize>(rows: &[[u32; N]]) -> Out {
    Out::U32(crate::Array {
        values: rows.as_flattened().to_vec(),
        shape: vec![rows.len(), N],
    })
}

pub fn u32_vector(values: Vec<u32>) -> Out {
    let shape = vec![values.len()];
    Out::U32(crate::Array { values, shape })
}

pub fn skin((joints, weights): &crate::Skin) -> Out {
    Out::Tuple(vec![
        Out::U16(crate::Array {
            values: joints.as_flattened().to_vec(),
            shape: vec![joints.len(), 4],
        }),
        Out::rows(weights),
    ])
}

pub fn weight_columns(rows: &[crate::Weights]) -> Out {
    let joints: Vec<[u16; 4]> = rows.iter().map(|row| row.joints).collect();
    let weights: Vec<[f32; 4]> = rows.iter().map(|row| row.weights).collect();
    Out::Map(vec![
        (
            "joints".to_owned(),
            Out::U16(crate::Array {
                values: joints.as_flattened().to_vec(),
                shape: vec![joints.len(), 4],
            }),
        ),
        ("weights".to_owned(), Out::rows(&weights)),
        (
            "dropped".to_owned(),
            Out::vector(rows.iter().map(|row| row.dropped).collect()),
        ),
    ])
}

/// The size, backend and mapping a shading sheet or sweep renders with.
pub fn overrides(args: &Args<'_>) -> Result<crate::Overrides, Error> {
    Ok(crate::Overrides {
        size: args.json_opt("size")?,
        backend: backend(args)?,
        mapping: args.json_opt("mapping")?,
        ..Default::default()
    })
}
pub fn from_json<T: DeserializeOwned>(what: &str, text: &str) -> Result<T, Error> {
    let mut reader = serde_json::Deserializer::from_str(text);
    let value = serde_path_to_error::deserialize(&mut reader).map_err(|error| {
        let (line, column) = (error.inner().line(), error.inner().column());
        let rest = text
            .lines()
            .nth(line.saturating_sub(1))
            .and_then(|line| line.get(column.saturating_sub(1)..));
        // Python writes these where JSON has no number.
        let word = ["NaN", "Infinity"]
            .into_iter()
            .find(|word| rest.is_some_and(|rest| rest.starts_with(word)));
        if let Some(word) = word {
            return Error::Problem(Box::new(crate::Problem {
                message: format!(
                    "{what}: {} is {}; give finite numbers",
                    error.path(),
                    word.to_lowercase()
                ),
                ..field_error(what, &error).problem()
            }));
        }
        field_error(what, &error)
    })?;
    reader.end().map_err(|error| Error::Input(format!("{what}: {error}")))?;
    Ok(value)
}

/// An enum variant given by its name, like a backend.
pub fn from_name<T: DeserializeOwned>(what: &str, name: &str) -> Result<T, Error> {
    from_json(what, &json!(name).to_string())
}
pub fn typed<T: DeserializeOwned>(flag: &str, raw: &Value) -> Result<T, Error> {
    serde_path_to_error::deserialize(raw).map_err(|error| field_error(flag, &error))
}

fn field_error(what: &str, error: &serde_path_to_error::Error<serde_json::Error>) -> Error {
    let path = error.path().to_string();
    let target = match path.as_str() {
        "." => what.to_owned(),
        _ if path.starts_with('[') => format!("{what}{path}"),
        _ => format!("{what}.{path}"),
    };
    Error::Problem(Box::new(crate::Problem {
        code: "invalid_input",
        message: format!("{what}: {}", error.inner()),
        target: Some(target),
        ..crate::Problem::default()
    }))
}
