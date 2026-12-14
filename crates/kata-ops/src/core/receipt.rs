use std::collections::BTreeMap;
use std::fmt::Write as _;

use kata_model::{Diff, PartTree};
use serde::Serialize;
use serde_json::{Map, Value, json};

/// How a receipt or report says the call used the character's own mapping.
pub const OWN_MAPPING: &str = "mapping: the character's own";

/// Fields, warnings and measures a summary names before it counts the rest.
const SHOWN: usize = 6;
/// Decimal places of measures in a summary.
pub const DIGITS: usize = 4;

/// What one op did to a character, in the same shape for every op that returns one.
#[derive(Clone, Debug, Default, Serialize)]
pub struct Receipt {
    pub op: &'static str,
    /// Field paths created, changed bit for bit, or removed, as `kata.diff` gives them.
    pub diff: Diff,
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
        Self {
            op,
            diff: crate::diff(before, after),
            ..Self::default()
        }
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

    /// A few lines an agent can read at a glance; the receipt's fields hold the rest.
    #[must_use]
    pub fn summary(&self) -> String {
        let mut out = format!("{}: {}", self.op, changes(&self.diff));
        for (name, change) in self.measures.iter().take(SHOWN) {
            let _ = write!(out, "\n  measure {name} {}", measure(change));
        }
        if self.measures.len() > SHOWN {
            let _ = write!(out, "\n  +{} more measures", self.measures.len() - SHOWN);
        }
        for (label, items) in [
            ("warnings", &self.warnings),
            ("losses", &self.losses),
            ("defaults", &self.defaults),
        ] {
            if items.is_empty() {
                continue;
            }
            let _ = write!(
                out,
                "\n{label}: {}",
                items.iter().take(SHOWN).cloned().collect::<Vec<_>>().join("; ")
            );
            if items.len() > SHOWN {
                let _ = write!(out, "; +{} more", items.len() - SHOWN);
            }
        }
        out
    }
}

/// A warning when a fold guard scaled the edit down.
#[must_use]
pub fn folded(report: &kata_kernel::fold::Report) -> Option<String> {
    (report.backtracks > 0).then(|| {
        format!(
            "folds: applied at factor {} after {} backtracks (see folds)",
            report.factor, report.backtracks
        )
    })
}

fn changes(diff: &Diff) -> String {
    let mut groups: BTreeMap<&str, Vec<String>> = BTreeMap::new();
    for (mark, paths) in [("+", &diff.created), ("", &diff.changed), ("-", &diff.removed)] {
        for path in paths {
            let (group, field) = path.split_once('/').unwrap_or((path, ""));
            groups.entry(group).or_default().push(format!("{mark}{field}"));
        }
    }
    if groups.is_empty() {
        return "nothing changed".to_owned();
    }
    groups
        .into_iter()
        .map(|(group, mut fields)| {
            let more = fields.len().saturating_sub(SHOWN);
            fields.truncate(SHOWN);
            let tail = if more > 0 { format!(" +{more}") } else { String::new() };
            format!("{group} ({}{tail})", fields.join(", "))
        })
        .collect::<Vec<_>>()
        .join("; ")
}

fn number(value: &Value) -> Option<Vec<f64>> {
    match value {
        Value::Number(number) => number.as_f64().map(|x| vec![x]),
        Value::Array(items) => items.iter().map(Value::as_f64).collect(),
        _ => None,
    }
}

fn measure(change: &Value) -> String {
    let pair = change.as_array().filter(|pair| pair.len() == 2);
    let Some((was, now)) = pair.and_then(|pair| Some((number(&pair[0])?, number(&pair[1])?))) else {
        return change.to_string();
    };
    if let ([was], [now]) = (was.as_slice(), now.as_slice()) {
        return format!("{was:.DIGITS$} -> {now:.DIGITS$} ({:+.DIGITS$})", now - was);
    }
    let moved = was.iter().zip(&now).map(|(a, b)| (b - a).powi(2)).sum::<f64>().sqrt();
    format!("moved {moved:.DIGITS$}")
}
