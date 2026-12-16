//! Data compiled into the library, and how it parses.
use serde::de::DeserializeOwned;

use crate::Error;

pub const DEFAULT_POSES: &str = include_str!("../../../../assets/poses.json");
pub const RECIPE: &str = include_str!("../../../../assets/recipe.json");
pub const THRESHOLDS: &str = include_str!("../../../../assets/check.json");

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Thresholds {
    pub touch: f32,
    pub self_contact: Vec<String>,
    pub rank: Vec<kata_check::Measure>,
    pub top: usize,
    pub views: Vec<[f64; 2]>,
}

pub fn thresholds() -> Result<Thresholds, Error> {
    bundled("bundled thresholds", THRESHOLDS)
}

/// Parse a bundled asset; a failure is Kata's, not the caller's.
pub fn bundled<T: DeserializeOwned>(what: &str, text: &str) -> Result<T, Error> {
    serde_json::from_str(text).map_err(|error| Error::Bundled(format!("{what}: {error}")))
}
