mod scope;
mod summary;

use kata_model::{Diff, PartTree, SemanticPath};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

/// How a receipt or report says the call used the character's own mapping.
pub const OWN_MAPPING: &str = "mapping: the character's own";

/// Decimal places of measures in a summary.
pub const DIGITS: usize = 4;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Mode {
    #[default]
    Candidate,
    Plan,
    Coarse,
    Exact,
    Report,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Status {
    Pass,
    Fail,
    Unknown,
}

impl Status {
    #[must_use]
    pub const fn tested(pass: bool) -> Self {
        if pass { Self::Pass } else { Self::Fail }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Reading {
    #[serde(skip_serializing_if = "Option::is_none")]
    step: Option<String>,
    name: String,
    requested: Value,
    actual: Value,
    unit: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    status: Option<Status>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Readings {
    pub effects: Vec<Reading>,
    pub checks: Vec<Reading>,
}

impl Readings {
    pub fn effect(&mut self, name: &str, requested: impl Serialize, actual: impl Serialize, unit: &str) {
        self.effects.push(Reading {
            name: name.into(),
            step: None,
            requested: json!(requested),
            actual: json!(actual),
            unit: unit.into(),
            status: None,
        });
    }

    pub fn check(
        &mut self,
        name: &str,
        status: Status,
        requested: impl Serialize,
        actual: impl Serialize,
        unit: &'static str,
    ) {
        self.checks.push(Reading {
            name: name.into(),
            step: None,
            requested: json!(requested),
            actual: json!(actual),
            unit: unit.into(),
            status: Some(status),
        });
    }

    pub const fn is_empty(&self) -> bool {
        self.effects.is_empty() && self.checks.is_empty()
    }

    pub fn include(&mut self, step: &str, mut rows: Self) {
        for row in rows.effects.iter_mut().chain(&mut rows.checks) {
            row.step = Some(step.into());
        }
        self.effects.extend(rows.effects);
        self.checks.extend(rows.checks);
    }
}

/// What one op did to a character, in the same shape for every op that returns one.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Receipt {
    pub op: &'static str,
    /// Field paths created, changed bit for bit, or removed, as `kata.diff` gives them.
    pub diff: Diff,
    pub mode: Mode,
    pub scope: scope::Scope,
    #[serde(flatten)]
    pub readings: Readings,
    pub repeat: Value,
    pub preview: Value,
    pub next: Value,
    /// Values the op chose because the call gave none.
    pub defaults: Vec<String>,
    /// What the result could not keep.
    pub losses: Vec<String>,
    /// Changes nobody declared, values outside their typical range, checks left open.
    pub warnings: Vec<String>,
    /// Measured quantities that moved: name to [before, after].
    pub measures: Map<String, Value>,
    /// The op's own details, like moved vertices per part or a fold report.
    #[serde(flatten)]
    pub extras: Map<String, Value>,
}

/// A new character value and the receipt of the op that made it.
#[derive(Clone, Debug)]
pub struct Edit {
    pub value: PartTree,
    pub receipt: Receipt,
}

impl Receipt {
    #[must_use]
    pub fn new(op: &'static str, before: &PartTree, after: &PartTree) -> Self {
        let mut receipt = Self { op, ..Self::default() };
        receipt.refresh(before, after);
        let stale = crate::recipe::samples::stale(after);
        for (name, details) in &stale {
            receipt.warnings.push(format!(
                "{name}: stale samples after changes to {}. Recompute target positions and any explicit matrices, then revise samples.",
                details["changed"]
            ));
        }
        if !stale.is_empty() {
            receipt.extras.insert("stale_samples".into(), Value::Object(stale));
        }
        let rest = crate::core::rest::report(before, after);
        if !rest.is_empty() {
            receipt.extras.insert("rest_shape".into(), Value::Object(rest));
        }
        receipt.pending(after, after);
        receipt
    }

    /// States the samples that wait for the caller in `after`, in place of what `before` said.
    pub fn pending(&mut self, before: &PartTree, after: &PartTree) {
        let mut said = crate::recipe::pending::warnings(&crate::recipe::pending::paths(before));
        said.extend(crate::recipe::pending::dangling(before));
        self.warnings.retain(|warning| !said.contains(warning));
        self.extras.shift_remove("pending");
        let listed = self.extras.shift_remove("requests").is_some();
        if let Some(Value::Object(notes)) = self.extras.get_mut("replay").and_then(|replay| replay.get_mut("notes")) {
            let mut current = Vec::new();
            for (key, note) in notes.iter_mut() {
                if crate::recipe::pending::settle_note(after, key, note) == Some(false) {
                    current.push(key.clone());
                }
            }
            for key in current {
                if notes[&key].as_object().is_some_and(serde_json::Map::is_empty) {
                    notes.shift_remove(&key);
                }
                self.scope.blocked.remove(&key);
                self.scope.kept.retain(|kept| *kept != key);
            }
        }
        let pending = crate::recipe::pending::paths(after);
        if !pending.is_empty() {
            self.warnings.extend(crate::recipe::pending::warnings(&pending));
            self.warnings.extend(crate::recipe::pending::dangling(after));
            self.extras.insert("pending".into(), json!(pending));
        }
        if listed || !pending.is_empty() {
            self.extras.insert(
                "requests".into(),
                json!(crate::recipe::pending::requests(after, &pending)),
            );
        }
    }

    pub fn refresh(&mut self, before: &PartTree, after: &PartTree) {
        self.diff = crate::diff(before, after);
        self.scope.parts = scope::measure(&self.diff, before, after);
        let changed = !self.diff.created.is_empty() || !self.diff.removed.is_empty() || !self.diff.changed.is_empty();
        self.preview = if !changed || (before.parts.is_empty() && after.parts.is_empty()) {
            Value::Null
        } else {
            let mut plan = json!({"framing":"union"});
            if !self.scope.parts.is_empty() {
                plan["parts"] = json!(self.scope.parts.keys().collect::<Vec<_>>());
            }
            plan
        };
        self.next = if self.preview.is_null() {
            Value::Null
        } else {
            json!({"op":crate::review::REVIEW_NAME,"inputs":["candidate","original"],"args":{"plan":self.preview}})
        };
    }

    #[must_use]
    pub fn replay_notes(&self, mut notes: Value) -> Value {
        if !self.readings.is_empty() {
            // Samples pending midway through a replay are not the final state, which the outer receipt reports.
            let pending: Vec<SemanticPath> = self
                .extras
                .get("pending")
                .and_then(|paths| serde_json::from_value(paths.clone()).ok())
                .unwrap_or_default();
            let midway = crate::recipe::pending::warnings(&pending.iter().collect::<Vec<_>>());
            notes["readings"] = json!(self.readings);
            notes["warnings"] = json!(self.warnings.iter().filter(|w| !midway.contains(w)).collect::<Vec<_>>());
        }
        notes
    }

    pub fn repeat_with(&mut self, args: Value) {
        self.repeat = json!({"op":self.op,"inputs":["original"]});
        self.repeat["args"] = args;
    }

    pub fn folded(&mut self, folds: &kata_kernel::fold::Folds) {
        let count = folds.inverted + folds.collapsed;
        if count > 0 {
            self.warnings.push(format!(
                "{} inverted, {} collapsed triangles on {}. See folds.faces and folds.kinds in matching order",
                folds.inverted,
                folds.collapsed,
                folds
                    .faces
                    .keys()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
            if folds.inverted > 0 {
                self.warnings.push(
                    "Inverted means the normal turned more than 90 degrees from its reference. \
                     Turning the whole part can also cause this."
                        .into(),
                );
            }
        }
        self.extras.insert("folds".into(), json!(folds));
    }

    #[must_use]
    pub fn with(mut self, key: &str, value: impl Serialize) -> Self {
        self.extras.insert(key.to_owned(), json!(value));
        self
    }

    #[must_use]
    pub const fn into_edit(self, value: PartTree) -> Edit {
        Edit { value, receipt: self }
    }
}
