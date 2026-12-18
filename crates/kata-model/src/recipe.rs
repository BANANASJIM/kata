use std::{collections::BTreeMap, sync::Arc};

use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{Mesh, SemanticPath};

/// A part's ordered steps: each one call that made or changed it.
pub type Recipe = Vec<Arc<Step>>;

/// One recorded call: the op and the parameters it ran with, what else it read, what it kept.
#[derive(Clone, Debug)]
pub struct Step {
    /// The edit that installed this step. Simultaneous writes share a number.
    pub order: Option<u64>,
    /// A group keeps only the membership needed to recognize a returning part.
    pub departed: BTreeMap<SemanticPath, Value>,
    /// The name the step answers to; without one it answers to `op#index`.
    pub id: Option<String>,
    pub op: String,
    pub version: u32,
    pub params: Value,
    /// Other parts the step read; the part's own earlier steps are implied.
    pub reads: Vec<SemanticPath>,
    /// Arrays the step keeps for itself, such as an edit layer's offsets.
    pub stash: Value,
    /// The part as this step left it, kept when the step cannot run again or is frozen.
    pub output: Option<Arc<Mesh>>,
    /// For a caller's step whose last sample no longer fits the part it finds, so that it hands that part on:
    /// the sample, to take again once it fits.
    pub sample: Option<Arc<Mesh>>,
    pub freeze: Freeze,
    /// For a binding: what it saw when it was made, where later revisions changed it.
    /// `params` holds its own parameters then, `earlier` the parameters of revised steps it read, by `path:step`.
    pub bound: Value,
    /// For a step whose output came from outside Kata: a signature of each input it was computed from, by name.
    pub inputs: Value,
    /// The part as this step found it, kept in memory only.
    pub before: Option<Arc<Mesh>>,
}

impl PartialEq for Step {
    fn eq(&self, other: &Self) -> bool {
        self.order == other.order
            && self.departed == other.departed
            && (&self.id, &self.op, self.version, &self.params, &self.reads, &self.stash)
                == (
                    &other.id,
                    &other.op,
                    other.version,
                    &other.params,
                    &other.reads,
                    &other.stash,
                )
            && (
                self.output.as_deref(),
                self.sample.as_deref(),
                &self.freeze,
                &self.bound,
                &self.inputs,
            ) == (
                other.output.as_deref(),
                other.sample.as_deref(),
                &other.freeze,
                &other.bound,
                &other.inputs,
            )
    }
}

/// How much of a step's output stays as it is when its inputs change.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Freeze {
    Whole(bool),
    Ids { ids: Vec<u64> },
    Region { region: String },
}

impl Default for Freeze {
    fn default() -> Self {
        Self::Whole(false)
    }
}

impl Freeze {
    #[must_use]
    pub const fn is_off(&self) -> bool {
        matches!(self, Self::Whole(false))
    }
}

/// What a step read: a part as it is, or the output of one of its steps.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Read {
    Part(SemanticPath),
    Step { part: SemanticPath, step: String },
}

impl Read {
    #[must_use]
    pub const fn part(&self) -> &SemanticPath {
        match self {
            Self::Part(part) | Self::Step { part, .. } => part,
        }
    }

    /// The name a step's `inputs` keeps this read under.
    #[must_use]
    pub fn key(&self) -> String {
        match self {
            Self::Part(part) => part.to_string(),
            Self::Step { part, step } => format!("{part}:{step}"),
        }
    }
}

/// A recipe as files before the step list kept it: each step's predecessor nested under `params.on`. Read only.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Source {
    pub op: String,
    pub params: Value,
}

/// A step as files keep it; `output` is the index of a glTF mesh no node uses.
#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StepFile {
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub departed: BTreeMap<SemanticPath, Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub order: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    pub op: String,
    #[serde(default = "first", skip_serializing_if = "is_first")]
    pub version: u32,
    pub params: Value,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reads: Vec<SemanticPath>,
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub stash: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output: Option<usize>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub sample: Option<usize>,
    #[serde(default, skip_serializing_if = "Freeze::is_off")]
    pub freeze: Freeze,
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub bound: Value,
    #[serde(default, skip_serializing_if = "Value::is_null")]
    pub inputs: Value,
}

const fn first() -> u32 {
    1
}

#[allow(clippy::trivially_copy_pass_by_ref)]
const fn is_first(version: &u32) -> bool {
    *version == 1
}

const LINK: &str = "on";

impl Step {
    #[must_use]
    pub fn new(op: &str, params: Value) -> Self {
        Self {
            departed: BTreeMap::new(),
            order: None,
            id: None,
            op: op.to_owned(),
            version: 1,
            params,
            reads: Vec::new(),
            stash: Value::Null,
            output: None,
            sample: None,
            freeze: Freeze::default(),
            bound: Value::Null,
            inputs: Value::Null,
            before: None,
        }
    }

    /// The step's name: its id, or `op#index`.
    #[must_use]
    pub fn name(&self, index: usize) -> String {
        self.id.clone().unwrap_or_else(|| format!("{}#{index}", self.op))
    }

    #[must_use]
    pub fn file(&self, output: Option<usize>, sample: Option<usize>) -> StepFile {
        StepFile {
            departed: self.departed.clone(),
            order: self.order,
            id: self.id.clone(),
            op: self.op.clone(),
            version: self.version,
            params: self.params.clone(),
            reads: self.reads.clone(),
            stash: self.stash.clone(),
            output,
            sample,
            freeze: self.freeze.clone(),
            bound: self.bound.clone(),
            inputs: self.inputs.clone(),
        }
    }

    #[must_use]
    pub fn from_file(file: StepFile, output: Option<Arc<Mesh>>, sample: Option<Arc<Mesh>>) -> Self {
        Self {
            departed: file.departed,
            order: file.order,
            id: file.id,
            op: file.op,
            version: file.version,
            params: file.params,
            reads: file.reads,
            stash: file.stash,
            output,
            sample,
            freeze: file.freeze,
            bound: file.bound,
            inputs: file.inputs,
            before: None,
        }
    }
}

/// Steps from a nested source, the innermost first.
#[must_use]
pub fn flatten(source: &Source) -> Recipe {
    let mut steps = Vec::new();
    let mut next = Some(source.clone());
    while let Some(Source { op, mut params }) = next.take() {
        if let Value::Object(map) = &mut params
            && let Some(inner) = map.get(LINK).and_then(|inner| Source::deserialize(inner).ok())
        {
            map.shift_remove(LINK);
            next = Some(inner);
        }
        steps.push(Arc::new(Step::new(&op, params)));
    }
    steps.reverse();
    steps
}

/// The steps as JSON for a reader. A kept output shows as `true`.
#[must_use]
pub fn describe(steps: &[Arc<Step>]) -> Value {
    steps
        .iter()
        .map(|step| {
            let mut file = serde_json::to_value(step.file(None, None)).expect("steps serialize");
            if step.output.is_some() {
                file["output"] = Value::Bool(true);
            }
            if step.sample.is_some() {
                file["sample"] = Value::Bool(true);
            }
            file
        })
        .collect()
}

/// Steps from the JSON `describe` gives; an `output` or `sample` flag cannot carry its mesh and is dropped.
pub fn parse(value: &Value) -> Result<Recipe, serde_json::Error> {
    if value.is_null() {
        return Ok(Vec::new());
    }
    Vec::<Value>::deserialize(value)?
        .into_iter()
        .map(|mut item| {
            if let Value::Object(map) = &mut item {
                for key in ["output", "sample"] {
                    if map.get(key).is_some_and(Value::is_boolean) {
                        map.remove(key);
                    }
                }
            }
            Ok(Arc::new(Step::from_file(StepFile::deserialize(item)?, None, None)))
        })
        .collect()
}

impl Mesh {
    /// The last step, the one that made the part as it is.
    #[must_use]
    pub fn top(&self) -> Option<&Step> {
        self.recipe.last().map(AsRef::as_ref)
    }

    /// The latest step of this op.
    #[must_use]
    pub fn step(&self, op: &str) -> Option<&Step> {
        self.recipe.iter().rev().map(AsRef::as_ref).find(|step| step.op == op)
    }

    /// The parameters of the latest step of this op.
    #[must_use]
    pub fn params(&self, op: &str) -> Option<&Value> {
        self.step(op).map(|step| &step.params)
    }

    /// This mesh with no steps, as a step keeps it.
    #[must_use]
    pub fn bare(&self) -> Self {
        Self {
            recipe: Vec::new(),
            ..self.clone()
        }
    }
}
