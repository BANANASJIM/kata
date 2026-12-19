//! Data compiled into the library, and how it parses.
use serde::de::DeserializeOwned;

use crate::Error;

pub const DEFAULT_POSES: &str = include_str!("../../../../assets/poses.json");
pub const RECIPE: &str = include_str!("../../../../assets/recipe.json");

/// Parse a bundled asset; a failure is Kata's, not the caller's.
pub fn bundled<T: DeserializeOwned>(what: &str, text: &str) -> Result<T, Error> {
    serde_json::from_str(text).map_err(|error| Error::Bundled(format!("{what}: {error}")))
}
