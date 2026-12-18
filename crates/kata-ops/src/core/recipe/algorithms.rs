//! The agent's algorithms Kata can run again.
//!
//! Code registered in this session under a name and version, or an algorithm asset from the local index by id,
//! version and content hash. A front end fills the table and loads asset files; the recipe keeps only the name
//! and version, or the asset id, version and hash, never the code.
use std::collections::{BTreeMap, HashMap};
use std::path::Path;
use std::sync::{Arc, LazyLock, RwLock};

use kata_model::{Mesh, OpSpec, Step, Ty};

use crate::spec::{op, param};
use serde_json::Value;

pub const SPEC: OpSpec = op(
    "register_algorithm",
    "Register a Python function as the algorithm name at version, for this session. When a freeform step that names \
     this algorithm and version goes out of date, Kata calls run(part, reads, params) and uses the Part it returns: part \
     is the part as the steps before it left it (None for a first step), reads maps each read, as recipe lists it, to its \
     output Part, and params is the step's parameters. The recipe keeps only the name and version. An exception keeps \
     the step waiting, with the error in its request.",
    &[
        param("name", "the algorithm key that freeform sources name").of(Ty::Str),
        param("version", "the version freeform sources name; change it when the code changes").of(Ty::Union(&[Ty::Int, Ty::Str])).unit("version number"),
        param("run", "run(part, reads, params) -> Part").of(Ty::Value("_Algorithm")),
    ],
    &[],
)
.returns(Ty::Nothing)
.errors(&["invalid_input"])
.examples(&["kata.register_algorithm('band', 1, lambda part, reads, params: reads['head.face'])"]);

/// What a caller's step computes from: the part before the step (none for a first step), each read output by
/// the key its source names, and its parameters.
pub struct Input<'a> {
    pub part: Option<&'a Mesh>,
    pub reads: Vec<(String, Mesh)>,
    pub params: &'a Value,
}

pub type Algorithm = Arc<dyn Fn(Input<'_>) -> Result<Mesh, String> + Send + Sync>;

/// Loads the code in a checked algorithm file, after checking the packages it needs: file, hash, packages.
pub type Loader = Arc<dyn Fn(&Path, &str, &BTreeMap<String, String>) -> Result<Algorithm, String> + Send + Sync>;

static REGISTERED: LazyLock<RwLock<HashMap<(String, String), Algorithm>>> = LazyLock::new(RwLock::default);
static LOADER: RwLock<Option<Loader>> = RwLock::new(None);
/// Asset code loaded in this session, by content hash and the packages it needs.
type Loaded = HashMap<(String, BTreeMap<String, String>), Algorithm>;
static LOADED: LazyLock<RwLock<Loaded>> = LazyLock::new(RwLock::default);

/// Sets how algorithm asset files are loaded.
pub fn set_loader(loader: Loader) {
    *LOADER.write().expect("algorithm loader") = Some(loader);
}

/// The code of algorithm asset `id` at `version` with content `sha256`, after checking the index entry, the
/// file and the packages it needs; else why it cannot run.
pub fn load(id: &str, version: u32, sha256: &str) -> Result<Algorithm, String> {
    let located = crate::core::resources::algorithm::locate(id, Some(version)).map_err(|e| {
        format!("{e}. Put the algorithm asset back in the local index, or return the new Part with freeform")
    })?;
    crate::core::resources::algorithm::check(id, &located, sha256)?;
    // The import is kept for the session; the entry, the file and the packages it needs are checked each time.
    let key = (sha256.to_owned(), located.requires.clone());
    if let Some(run) = LOADED.read().expect("loaded algorithms").get(&key) {
        return Ok(run.clone());
    }
    let loader = LOADER
        .read()
        .expect("algorithm loader")
        .clone()
        .ok_or("no front end loads algorithm assets here")?;
    let run =
        loader(&located.file, sha256, &located.requires).map_err(|e| format!("algorithm asset {id}@{version}: {e}"))?;
    LOADED.write().expect("loaded algorithms").insert(key, run.clone());
    Ok(run)
}

/// A version as a key: a whole number and a string are different versions, so 1 and "1" do not meet. None
/// for anything else, such as 1.5.
#[must_use]
pub fn version_key(version: &Value) -> Option<String> {
    match version {
        Value::Number(n) if n.is_i64() || n.is_u64() => Some(format!("integer {n}")),
        Value::String(s) if !s.trim().is_empty() => Some(format!("string {s:?}")),
        _ => None,
    }
}

/// A version as messages show it.
#[must_use]
pub fn version_text(version: &Value) -> String {
    match version {
        Value::String(s) => format!("{s:?}"),
        other => other.to_string(),
    }
}

/// Registers `run` as the algorithm `name` at `version`, in place of one registered before.
pub fn register(name: &str, version: &Value, run: Algorithm) -> Result<(), String> {
    let version = version_key(version).ok_or("give the algorithm version as a whole number or a non-empty string")?;
    REGISTERED
        .write()
        .expect("algorithm table")
        .insert((name.to_owned(), version), run);
    Ok(())
}

/// The algorithm registered under `name` at `version`.
#[must_use]
pub fn find(name: &str, version: &Value) -> Option<Algorithm> {
    let version = version_key(version)?;
    REGISTERED
        .read()
        .expect("algorithm table")
        .get(&(name.to_owned(), version))
        .cloned()
}

/// The code a caller's step names: registered under its name and version, or its algorithm asset; else why
/// Kata cannot run it.
pub fn code(step_params: &Value) -> Result<Algorithm, String> {
    let p = step_params;
    let version = version_text(&p["version"]);
    if let Some(id) = p["asset"].as_str() {
        let pinned = p["sha256"]
            .as_str()
            .ok_or_else(|| format!("algorithm asset {id} step has no sha256"))?;
        let version = p["version"]
            .as_u64()
            .and_then(|v| u32::try_from(v).ok())
            .ok_or_else(|| format!("algorithm asset {id}: the step's version {version} is not a whole number"))?;
        return load(id, version, pinned);
    }
    let Some(name) = p["name"].as_str() else {
        return Err(HAND.into());
    };
    find(name, &p["version"]).ok_or_else(|| {
        format!(
            "no algorithm {name} version {version} is registered in this session. Register it with \
             register_algorithm, or return the new Part with freeform"
        )
    })
}

/// Why a waiting caller's step has no new result yet, from what its source names and what Kata can run.
#[must_use]
pub fn why_waiting(step: &Step) -> String {
    match code(&step.params) {
        Err(why) => why,
        Ok(_) => "its inputs changed without a replay of this part. revise(character, path, step) runs it now".into(),
    }
}

/// A caller's step without an algorithm.
pub const HAND: &str = "a result handed in by hand. Return a new Part with freeform for this step, or give source.name and \
                        version of an algorithm registered with register_algorithm";
