pub mod algorithm;
pub mod asset;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use kata_model::{JSON_TY, OpSpec, Param, Ty};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::spec::{op, param};
use crate::{Error, input};

/// The environment variable naming the index file when `index` is not given.
pub const INDEX_ENV: &str = "KATA_LOCAL_INDEX";

const KIND: Param = param(
    "kind",
    "only this kind of resource, like component_library, base or reference_character; None lists every kind",
)
.of(Ty::Str)
.optional();
const INDEX: Param = param(
    "index",
    "JSON index file of local resources: {resources: [{name, kind, path, description, provenance}]}, paths \
     relative to the file. An asset entry adds id, version, sha256 (of the file), and may add license, author, \
     source (where the original came from), units, axes and numbering (how point and face IDs are assigned). \
     Each id and version names one content. None reads the \
     file named by the KATA_LOCAL_INDEX environment variable",
)
.of(Ty::File)
.keyword()
.optional();

pub const RESOURCES: OpSpec = op(
    "resources",
    "List the local resources an agent can use by path, from a local index file: component libraries, \
     bases, reference characters, recipes, assets. Each has a name, kind, absolute path, short description, \
     provenance (like local research only) and whether the path exists. Returns {index, kinds, resources}",
    &[KIND, INDEX],
    &[],
)
.returns(JSON_TY)
.errors(&["invalid_input", "unknown_name", "io"])
.examples(&["for r in kata.resources('base')['resources']:\n    print(r['name'], r['path'])"]);

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Index {
    pub resources: Vec<Entry>,
}

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Entry {
    pub name: String,
    pub kind: String,
    pub path: String,
    #[serde(default)]
    description: String,
    #[serde(default)]
    provenance: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub version: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sha256: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    license: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    author: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    source: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    units: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    axes: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    numbering: Option<String>,
    /// For an algorithm: the Python packages it needs, by name, at the version given.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub requires: BTreeMap<String, String>,
    /// Whether the asset may be published with Kata; assets derived from games stay on this machine.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub public: Option<bool>,
    /// The other assets this one uses, each by id and version.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub uses: Vec<Uses>,
}

/// An asset another asset uses, pinned by version.
#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Uses {
    pub id: String,
    pub version: u32,
}

impl Entry {
    #[must_use]
    pub fn license(&self) -> Option<&str> {
        self.license.as_deref()
    }

    #[must_use]
    pub fn author(&self) -> Option<&str> {
        self.author.as_deref()
    }

    #[must_use]
    pub fn source(&self) -> Option<&str> {
        self.source.as_deref()
    }
}

/// The index file and its entries, from `index` or the file `KATA_LOCAL_INDEX` names.
pub fn read(index: Option<&Path>) -> Result<(PathBuf, Index), Error> {
    let file = match index {
        Some(file) => file.to_owned(),
        None => std::env::var_os(INDEX_ENV).map(PathBuf::from).ok_or_else(|| {
            input(format!(
                "no resource index: pass index or set {INDEX_ENV} to a JSON file of local resources"
            ))
        })?,
    };
    let text = std::fs::read_to_string(&file).map_err(|source| Error::Io {
        file: file.display().to_string(),
        source,
    })?;
    let parsed = serde_json::from_str(&text).map_err(|e| input(format!("{}: {e}", file.display())))?;
    Ok((file, parsed))
}

/// The resources of the index file, or of the file `KATA_LOCAL_INDEX` names, optionally of one kind.
///
/// # Errors
/// `invalid_input` when no index is named or the index is malformed, `io` when it cannot be read,
/// `unknown_name` for a kind the index lacks.
pub fn resources(kind: Option<&str>, index: Option<&Path>) -> Result<Value, Error> {
    let (file, parsed) = read(index)?;
    let root = file.parent().unwrap_or_else(|| Path::new("."));
    let mut kinds: Vec<&str> = parsed.resources.iter().map(|entry| entry.kind.as_str()).collect();
    kinds.sort_unstable();
    kinds.dedup();
    if let Some(kind) = kind
        && !kinds.contains(&kind)
    {
        return Err(Error::unknown(
            "unknown_name",
            kind,
            &kinds,
            format!("the index has no resource of kind {kind}"),
        ));
    }
    let listed: Vec<Value> = parsed
        .resources
        .iter()
        .filter(|entry| kind.is_none_or(|kind| entry.kind == kind))
        .map(|entry| {
            let path = root.join(&entry.path);
            let mut value = json!(entry);
            value["path"] = json!(path.display().to_string());
            value["exists"] = json!(path.exists());
            value
        })
        .collect();
    Ok(json!({"index": file.display().to_string(), "kinds": kinds, "resources": listed}))
}

pub fn run_resources(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    crate::resources(args.str_opt("kind")?, args.file_opt("index")?)
        .map(|listed| crate::Out::json(&listed))
        .map_err(|error| crate::args::as_problem(&error))
}
