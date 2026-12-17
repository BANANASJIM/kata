use std::collections::BTreeMap;
use std::fmt::Write as _;

use kata_model::Diff;
use serde_json::Value;

use super::{DIGITS, Mode, Receipt, SHOWN};

impl Receipt {
    /// A few lines an agent can read at a glance; the receipt's fields hold the rest.
    #[must_use]
    pub fn summary(&self) -> String {
        let mut out = match self.mode {
            Mode::Plan | Mode::Coarse => format!(
                "{} {:?}: {} steps would rebuild, {} kept, final geometry not evaluated",
                self.op,
                self.mode,
                self.scope.rebuilt.len(),
                self.scope.kept.len()
            ),
            Mode::Exact => format!("{} exact dry run (input returned): {}", self.op, changes(&self.diff)),
            Mode::Candidate | Mode::Report => format!("{}: {}", self.op, changes(&self.diff)),
        };
        for (path, part) in self.scope.parts.iter().take(SHOWN) {
            let movement = &part["motion"];
            if let Some(mm) = movement["max_mm"].as_f64() {
                let _ = write!(
                    out,
                    "\n  {path} moved {} of {} matched, max {mm:.DIGITS$} mm",
                    movement["moved"], movement["matched"]
                );
            }
        }
        for row in self.readings.checks.iter().chain(&self.readings.effects).take(SHOWN) {
            let _ = write!(out, "\n  ");
            if let Some(step) = &row.step {
                let _ = write!(out, "{step} ");
            }
            let _ = write!(out, "{} ", row.name);
            if let Some(status) = row.status {
                let _ = write!(out, "{status:?} ");
            }
            let _ = write!(out, "{} -> {} {}", brief(&row.requested), brief(&row.actual), row.unit);
        }
        if let Some((first, _)) = self.scope.blocked.first_key_value() {
            let count = self.scope.blocked.len();
            let _ = write!(
                out,
                "\n  blocked steps: {count} (first: {first}). See scope.blocked for reasons."
            );
        }
        if let Some(next) = self.next["op"].as_str() {
            let inputs = self.next["inputs"].as_array().expect("call inputs");
            let roles = inputs.iter().filter_map(Value::as_str).collect::<Vec<_>>().join(", ");
            let _ = write!(out, "\n  next {next}({roles}, **args)");
        }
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

fn brief(value: &Value) -> String {
    match value {
        Value::Object(map) if map.len() == 1 => {
            let (key, child) = map.iter().next().expect("one field");
            let sep = if child.is_object() { "." } else { "=" };
            format!("{key}{sep}{}", brief(child))
        }
        Value::Object(map) => format!("{{{}}}", map.keys().take(SHOWN).cloned().collect::<Vec<_>>().join(", ")),
        Value::Array(list) if list.len() > SHOWN || list.iter().any(|x| x.is_array() || x.is_object()) => {
            format!("[{} items]", list.len())
        }
        Value::Number(n) if n.is_f64() => {
            let x = n.as_f64().expect("float");
            let decimal = format!("{x:.DIGITS$}");
            let short = decimal.trim_end_matches('0').trim_end_matches('.');
            if x.abs() > 0. && matches!(short, "0" | "-0") {
                format!("{x:.DIGITS$e}")
            } else {
                short.into()
            }
        }
        Value::Null => "unknown".into(),
        _ => value.to_string(),
    }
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
