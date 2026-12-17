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
    /// The name the step answers to; legacy steps have none and answer to `op#index`.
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
    pub freeze: Freeze,
    /// Where a legacy `on` link sat among the parameters.
    pub link: Option<usize>,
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
            && (self.output.as_deref(), &self.freeze, self.link) == (other.output.as_deref(), &other.freeze, other.link)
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

/// The op and parameters of a step as old files nest them, each one's predecessor under `params.on`.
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
    #[serde(default, skip_serializing_if = "Freeze::is_off")]
    pub freeze: Freeze,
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
            freeze: Freeze::default(),
            link: None,
            before: None,
        }
    }

    /// What old files could hold: an op and its parameters, nothing kept beside them.
    #[must_use]
    pub fn is_legacy(&self) -> bool {
        self.departed.is_empty()
            && self.order.is_none()
            && self.id.is_none()
            && self.version == 1
            && self.reads.is_empty()
            && self.stash.is_null()
            && self.output.is_none()
            && self.freeze.is_off()
    }

    /// The step's name: its id, or `op#index` for a legacy step.
    #[must_use]
    pub fn name(&self, index: usize) -> String {
        self.id.clone().unwrap_or_else(|| format!("{}#{index}", self.op))
    }

    #[must_use]
    pub fn file(&self, output: Option<usize>) -> StepFile {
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
            freeze: self.freeze.clone(),
        }
    }

    /// A step appended the way old ops did, its predecessor nested last among the parameters.
    #[must_use]
    pub fn linked(op: &str, params: Value) -> Self {
        Self {
            link: Some(usize::MAX),
            ..Self::new(op, params)
        }
    }

    #[must_use]
    pub fn from_file(file: StepFile, output: Option<Arc<Mesh>>) -> Self {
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
            freeze: file.freeze,
            link: None,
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
        let mut step = Step::new(&op, Value::Null);
        if let Value::Object(map) = &mut params
            && let Some(index) = map.keys().position(|key| key == LINK)
            && let Ok(inner) = Source::deserialize(&map[LINK])
        {
            map.shift_remove(LINK);
            step.link = Some(index);
            next = Some(inner);
        }
        step.params = params;
        steps.push(Arc::new(step));
    }
    steps.reverse();
    steps
}

/// The nested source of steps that old files can hold, or None when some step needs the newer form.
#[must_use]
pub fn nest(steps: &[Arc<Step>]) -> Option<Source> {
    let mut nested: Option<Source> = None;
    for step in steps {
        if !step.is_legacy() || step.link.is_some() != nested.is_some() {
            return None;
        }
        let mut params = step.params.clone();
        if let (Some(index), Some(inner)) = (step.link, nested.take()) {
            let Value::Object(map) = &mut params else { return None };
            let inner = serde_json::to_value(inner).expect("sources serialize");
            map.shift_insert(index.min(map.len()), LINK.to_owned(), inner);
        }
        nested = Some(Source {
            op: step.op.clone(),
            params,
        });
    }
    nested
}

/// The steps as JSON for a reader: legacy ones nested as old files hold them, otherwise a list.
#[must_use]
pub fn describe(steps: &[Arc<Step>]) -> Value {
    if steps.is_empty() {
        return Value::Null;
    }
    nest(steps).map_or_else(
        || {
            steps
                .iter()
                .map(|step| {
                    let mut file = serde_json::to_value(step.file(None)).expect("steps serialize");
                    if step.output.is_some() {
                        file["output"] = Value::Bool(true);
                    }
                    file
                })
                .collect()
        },
        |source| serde_json::to_value(source).expect("sources serialize"),
    )
}

/// Steps from the JSON `describe` gives; an `output` flag cannot carry its mesh and is dropped.
pub fn parse(value: &Value) -> Result<Recipe, serde_json::Error> {
    match value {
        Value::Null => Ok(Vec::new()),
        Value::Array(items) => items
            .iter()
            .map(|item| {
                let mut item = item.clone();
                if let Value::Object(map) = &mut item
                    && map.get("output").is_some_and(Value::is_boolean)
                {
                    map.remove("output");
                }
                Ok(Arc::new(Step::from_file(StepFile::deserialize(item)?, None)))
            })
            .collect(),
        other => Ok(flatten(&Source::deserialize(other)?)),
    }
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
