//! Eyes, brows and mouths.
pub mod brows;
pub mod eyes;
pub mod mouth;

use kata_kernel::field::FieldError;
use kata_model::{Mesh, PartTree, SemanticPath};
use serde_json::Value;

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct Error(String);

impl From<FieldError> for Error {
    fn from(error: FieldError) -> Self {
        Self(error.0)
    }
}

fn input(message: impl std::fmt::Display) -> Error {
    Error(message.to_string())
}
fn bundled<T: serde::de::DeserializeOwned>(name: &str, text: &str) -> Result<T, Error> {
    serde_json::from_str(text).map_err(|e| input(format!("{name}: {e}")))
}

fn typed<T: serde::de::DeserializeOwned>(name: &str, value: &Value) -> Result<T, Error> {
    serde_json::from_value(value.clone()).map_err(|e| input(format!("{name}: {e}")))
}
fn parse(path: &str) -> Result<SemanticPath, Error> {
    path.parse().map_err(input)
}
fn part<'a>(tree: &'a PartTree, path: &str) -> Result<&'a Mesh, Error> {
    tree.parts
        .get(&parse(path)?)
        .ok_or_else(|| input(format!("no part {path}")))
}
