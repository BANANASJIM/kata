use serde::Deserialize;
use serde_json::{Map, Value};

use crate::Error;

const BUILTIN: &[(&str, &str)] = &[("vrm1", include_str!("../profiles/vrm1.json"))];

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Profile {
    pub name: String,
    pub spec_version: String,
    pub humanoid: Vec<Bone>,
    pub expressions: Expressions,
    pub meta: MetaRules,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Bone {
    pub name: String,
    pub parent: Option<String>,
    pub required: bool,
    pub requires_parent: bool,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Expressions {
    pub preset: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetaRules {
    pub required: Vec<String>,
    pub defaults: Map<String, Value>,
}

impl Profile {
    pub fn parse(text: &str) -> Result<Self, Error> {
        serde_json::from_str(text).map_err(|error| Error::Input(format!("profile: {error}")))
    }

    #[must_use]
    pub fn builtin(name: &str) -> Option<Self> {
        BUILTIN
            .iter()
            .find(|(known, _)| *known == name)
            .map(|(_, text)| Self::parse(text).expect("built-in profiles parse"))
    }

    #[must_use]
    pub fn builtin_names() -> Vec<&'static str> {
        BUILTIN.iter().map(|(name, _)| *name).collect()
    }
}
