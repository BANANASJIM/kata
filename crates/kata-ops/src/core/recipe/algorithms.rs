//! The agent's algorithms Kata can run again: code registered in this session under a name and version. A
//! front end fills this table; the recipe keeps only the name and version, never the code.
use std::collections::HashMap;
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

static REGISTERED: LazyLock<RwLock<HashMap<(String, String), Algorithm>>> = LazyLock::new(RwLock::default);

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

/// Why a waiting caller's step has no new result yet, from what its source names and what is registered.
#[must_use]
pub fn why_waiting(step: &Step) -> String {
    let p = &step.params;
    let Some(name) = p["name"].as_str() else {
        return HAND.into();
    };
    let version = version_text(&p["version"]);
    if find(name, &p["version"]).is_none() {
        return format!(
            "no algorithm {name} version {version} is registered in this session. Register it with \
             register_algorithm, or return the new Part with freeform"
        );
    }
    format!(
        "its inputs changed without a replay of this part. revise(character, path, step) runs {name} version {version} now"
    )
}

/// A caller's step without an algorithm.
pub const HAND: &str = "a result handed in by hand. Return a new Part with freeform for this step, or give source.name and \
                        version of an algorithm registered with register_algorithm";
