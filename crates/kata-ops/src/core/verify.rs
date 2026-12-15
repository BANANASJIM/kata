use std::fmt::Write as _;

use kata_kernel::spec::{Measure, Point, measure};
use kata_model::{CHARACTER_TY, Ty, glob};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::receipt::DIGITS;
use crate::reshape::{ControlSet, SET_PARAM};
use crate::spec::{op, param};
use crate::{CheckReport, Error, OpSpec, PartTree, diff, fingerprint};

pub const VERIFY: OpSpec = op(
    "verify",
    "Check an agent's written expectation against what a script did, one result per claim: pass, fail or unknown, \
     with where it was decided. Every key of expect is optional and a missing key makes no claim; met is true only \
     when every claim passes, so a claim nothing covers is unknown and not met. A glob is a field path (like \
     face.eye.L/positions) where * stands for any run of characters, / and . included, and every other character \
     stands for itself. may_change lists globs and any changed path matching none is a surprise, with its kind \
     (created, changed or removed), except paths a must_change glob matches, which are always allowed; must_change \
     lists globs and any that matches no changed path is missing (one matching path meets a glob); problems.max \
     bounds the problem count of check, read from the given report of new and not run here: unknown without a \
     report, one of another character, or when the report skipped poses and the count is within max; measures bound \
     a measure of new (min, max) or its change from old (max_change), a measure being a name from the control set or \
     a measure value as deform_controls defines them, and with no bound only report it; unknown where it cannot be \
     measured. Changed means created, changed or removed. Locations and the summary list the first few places (the \
     bundled top, default_thresholds) and count the rest unless detail",
    &[
        param("old", "a character").of(CHARACTER_TY),
        param("new", "a character").of(CHARACTER_TY),
        param(
            "expect",
            "{may_change: [glob], must_change: [glob], problems: {max: int}, measures: [{measure: NAME or MEASURE, \
             min, max, max_change}]}, every key optional; a JSON file in the CLI",
        )
        .of(Ty::Object("Expect"))
        .unit("measure bounds in meters"),
        param("check", "a check report of new; needed for a problems claim to pass")
            .of(Ty::Object("CheckReport"))
            .optional(),
        SET_PARAM,
        param("detail", "list every place and the whole summary, which can be long")
            .of(Ty::Bool)
            .or("False")
            .keyword(),
    ],
    &[],
)
.returns(Ty::Object("Verdict"))
.errors(&["invalid_input", "unknown_measure", "bundled_data"])
.examples(&[
    "verdict = kata.verify(before, after, {\"must_change\": [\"body.skin/positions\"], \"measures\": [{\"measure\": \
     \"waist_width\", \"max_change\": 0.02}]}, kata.check(after))\nprint(verdict[\"summary\"])",
]);

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Expect {
    may_change: Option<Vec<String>>,
    must_change: Option<Vec<String>>,
    problems: Option<ProblemClaim>,
    measures: Option<Vec<MeasureClaim>>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProblemClaim {
    max: usize,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum MeasureRef {
    Name(String),
    Value(Measure),
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct MeasureClaim {
    measure: MeasureRef,
    min: Option<f32>,
    max: Option<f32>,
    max_change: Option<f32>,
}

#[derive(Debug, Serialize)]
pub struct ProblemCount {
    pub count: usize,
    pub max: usize,
}

#[derive(Debug, Serialize)]
pub struct Surprise {
    pub path: String,
    pub kind: &'static str,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Status {
    Pass,
    Fail,
    Unknown,
}

#[derive(Debug, Serialize)]
pub struct Outcome {
    pub claim: String,
    pub status: Status,
    /// Where the claim was decided: field paths, poses, landmarks or joints.
    pub location: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub actual: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct Verdict {
    pub met: bool,
    pub results: Vec<Outcome>,
    pub claims: Vec<&'static str>,
    pub surprises: Vec<Surprise>,
    pub missing: Vec<String>,
    pub problems: Option<ProblemCount>,
    pub summary: String,
}

fn any_match(globs: &[String], path: &str) -> bool {
    globs.iter().any(|pattern| glob(pattern, path))
}

const fn decided(fails: bool) -> Status {
    if fails { Status::Fail } else { Status::Pass }
}

const fn outcome(claim: String, status: Status, location: Vec<String>) -> Outcome {
    Outcome {
        claim,
        status,
        location,
        actual: None,
        reason: None,
    }
}

/// The first `limit` places, all for 0, then how many more there are of `total`.
fn counted(mut places: Vec<String>, limit: usize, total: usize) -> Vec<String> {
    if limit > 0 && places.len() > limit {
        places.truncate(limit);
    }
    if total > places.len() {
        places.push(format!("+{} more", total - places.len()));
    }
    places
}

/// The outcome of a problems claim, and the count it was decided on when the report is of new.
fn problems(
    claim: &ProblemClaim,
    check: Option<&CheckReport>,
    new: &PartTree,
    limit: usize,
) -> (Outcome, Option<ProblemCount>) {
    let name = format!("problems.max {}", claim.max);
    let actual = fingerprint(new);
    let unusable = match check.map(|report| report.inputs.character.as_ref()) {
        None => Some("no check report of new was given; pass check(new)".to_owned()),
        Some(None) => Some("the report names no character; run check(new) again".to_owned()),
        Some(Some(checked)) if *checked != actual => Some(format!(
            "the report is of character {checked}, not of new ({actual}); pass check(new)"
        )),
        Some(Some(_)) => None,
    };
    let (Some(report), None) = (check, &unusable) else {
        let unknown = Outcome {
            reason: unusable,
            ..outcome(name, Status::Unknown, Vec::new())
        };
        return (unknown, None);
    };
    let over = report.problems > claim.max;
    let coverage = &report.coverage;
    let skipped: Vec<&kata_check::Skip> = coverage
        .skipped_poses
        .iter()
        .chain(
            coverage
                .skipped_relations
                .iter()
                .filter(|skip| skip.what.starts_with(kata_check::RIGID)),
        )
        .collect();
    let (status, location, reason) = if over || skipped.is_empty() {
        let sites = report
            .issues
            .iter()
            .filter(|issue| over && kata_check::PROBLEMS.contains(&issue.kind))
            .map(|issue| {
                format!(
                    "{} x {} ({:?}, {} in {})",
                    issue.a.path, issue.b.path, issue.kind, issue.count, issue.worst
                )
            });
        (
            decided(over),
            counted(sites.collect(), limit, report.totals.problem_issues()),
            None,
        )
    } else {
        let reason = format!(
            "check skipped {} poses or rigid attachments ({}), so problems there are not counted",
            skipped.len(),
            skipped[0].reason
        );
        (
            Status::Unknown,
            counted(
                skipped.iter().map(|skip| skip.what.clone()).collect(),
                limit,
                skipped.len(),
            ),
            Some(reason),
        )
    };
    let count = ProblemCount {
        count: report.problems,
        max: claim.max,
    };
    let result = Outcome {
        actual: Some(json!(report.problems)),
        reason,
        ..outcome(name, status, location)
    };
    (result, Some(count))
}

fn sites(measure: &Measure) -> Vec<String> {
    fn located(point: &Point) -> Vec<String> {
        match point {
            Point::Landmark(path, name) => vec![format!("{path}/landmarks.{name}")],
            Point::Region(path, name) => vec![format!("{path}/regions.{name}")],
            Point::Joint(name) => vec![format!("skeleton/{name}")],
            Point::Point(_) => Vec::new(),
            Point::Mix(terms) => terms.iter().flat_map(|(at, _)| located(at)).collect(),
        }
    }
    match measure {
        Measure::Span(points) | Measure::Tilt(points) => points.iter().flat_map(located).collect(),
        Measure::Height(at) => located(at),
        Measure::Extent { part, region, .. } => vec![
            region
                .as_ref()
                .map_or_else(|| format!("{part}/positions"), |r| format!("{part}/regions.{r}")),
        ],
        Measure::Width(width) => {
            let surface = width.region.as_ref().map_or_else(
                || format!("{}/positions", width.part),
                |region| format!("{}/regions.{region}", width.part),
            );
            let at: Vec<String> = located(&width.at).into_iter().filter(|at| *at != surface).collect();
            std::iter::once(surface).chain(at).collect()
        }
    }
}

fn brief(value: &Value) -> String {
    match value {
        Value::Number(number) => number
            .as_f64()
            .filter(|_| number.is_f64())
            .map_or_else(|| number.to_string(), |x| format!("{x:.DIGITS$}")),
        Value::Array(items) => format!("[{}]", items.iter().map(brief).collect::<Vec<_>>().join(", ")),
        other => other.to_string(),
    }
}

fn measured(claim: &MeasureClaim, set: &ControlSet, old: &PartTree, new: &PartTree) -> Result<Outcome, Error> {
    let (label, spec) = match &claim.measure {
        MeasureRef::Name(name) => {
            let spec = set.measures.get(name).ok_or_else(|| {
                let known: Vec<&str> = set.measures.keys().map(String::as_str).collect();
                let message = format!("no measure {name} in the control set; measures: {}", known.join(", "));
                Error::unknown("unknown_measure", name, known, message)
            })?;
            (name.clone(), spec)
        }
        MeasureRef::Value(spec) => (json!(spec).to_string(), spec),
    };
    if let (Some(min), Some(max)) = (claim.min, claim.max)
        && min > max
    {
        return Err(Error::Input(format!(
            "expect.measures {label}: min {min} is above max {max}"
        )));
    }
    let mut name = format!("measure {label}");
    if claim.min.is_some() || claim.max.is_some() {
        let bound = |value: Option<f32>| value.map_or_else(|| "..".to_owned(), |value| value.to_string());
        let _ = write!(name, " in [{}, {}]", bound(claim.min), bound(claim.max));
    }
    if let Some(change) = claim.max_change {
        let _ = write!(name, " change <= {change}");
    }
    let location = sites(spec);
    let unknown = |why: String| Outcome {
        reason: Some(why),
        ..outcome(name.clone(), Status::Unknown, location.clone())
    };
    let now = match measure(new, &new.mapping.bones, spec) {
        Ok(now) if now.is_finite() => now,
        Ok(now) => return Ok(unknown(format!("new measures {now}, not a finite length"))),
        Err(error) => return Ok(unknown(format!("new: {}", error.0))),
    };
    let was = match claim
        .max_change
        .map(|_| measure(old, &old.mapping.bones, spec))
        .transpose()
    {
        Ok(Some(was)) if !was.is_finite() => return Ok(unknown(format!("old measures {was}, not a finite length"))),
        Ok(was) => was,
        Err(error) => return Ok(unknown(format!("old: {}", error.0))),
    };
    let outside = claim.min.is_some_and(|min| now < min) || claim.max.is_some_and(|max| now > max);
    let moved = claim
        .max_change
        .zip(was)
        .is_some_and(|(limit, was)| (now - was).abs() > limit);
    Ok(Outcome {
        actual: Some(was.map_or_else(|| json!(now), |was| json!([was, now]))),
        ..outcome(name, decided(outside || moved), location)
    })
}

fn summary(met: bool, results: &[Outcome]) -> String {
    let count = |status| results.iter().filter(|result| result.status == status).count();
    let mut out = format!(
        "verify: {} ({} pass, {} fail, {} unknown)",
        if met { "met" } else { "not met" },
        count(Status::Pass),
        count(Status::Fail),
        count(Status::Unknown)
    );
    for result in results.iter().filter(|result| result.status != Status::Pass) {
        let status = if result.status == Status::Fail {
            "fail"
        } else {
            "unknown"
        };
        let _ = write!(out, "\n  {status} {}", result.claim);
        if let Some(actual) = &result.actual {
            let _ = write!(out, " = {}", brief(actual));
        }
        if !result.location.is_empty() {
            let _ = write!(out, " at {}", result.location.join(", "));
        }
        if let Some(reason) = &result.reason {
            let _ = write!(out, ": {reason}");
        }
    }
    out
}

pub fn verify(
    old: &PartTree,
    new: &PartTree,
    expect: &Expect,
    check: Option<&CheckReport>,
    set: &ControlSet,
    detail: bool,
) -> Result<Verdict, Error> {
    let limit = if detail { 0 } else { crate::thresholds()?.top };
    let difference = diff(old, new);
    let changed: Vec<(&String, &'static str)> = [
        (&difference.created, "created"),
        (&difference.changed, "changed"),
        (&difference.removed, "removed"),
    ]
    .into_iter()
    .flat_map(|(paths, kind)| paths.iter().map(move |path| (path, kind)))
    .collect();
    let required = expect.must_change.as_deref().unwrap_or_default();
    let mut results = Vec::new();
    let surprises = expect.may_change.as_ref().map_or_else(Vec::new, |allowed| {
        let surprises: Vec<Surprise> = changed
            .iter()
            .filter(|(path, _)| !any_match(allowed, path) && !any_match(required, path))
            .map(|(path, kind)| Surprise {
                path: (*path).clone(),
                kind,
            })
            .collect();
        results.push(outcome(
            format!("may_change [{}]", allowed.join(", ")),
            decided(!surprises.is_empty()),
            counted(
                surprises.iter().map(|surprise| surprise.path.clone()).collect(),
                limit,
                surprises.len(),
            ),
        ));
        surprises
    });
    let mut missing = Vec::new();
    for pattern in required {
        let hits: Vec<String> = changed
            .iter()
            .filter(|(path, _)| glob(pattern, path))
            .map(|(path, _)| (*path).clone())
            .collect();
        if hits.is_empty() {
            missing.push(pattern.clone());
        }
        results.push(outcome(
            format!("must_change {pattern}"),
            decided(hits.is_empty()),
            counted(hits.clone(), limit, hits.len()),
        ));
    }
    let problem_count = expect.problems.as_ref().and_then(|claim| {
        let (result, count) = problems(claim, check, new, limit);
        results.push(result);
        count
    });
    for claim in expect.measures.iter().flatten() {
        results.push(measured(claim, set, old, new)?);
    }
    let claims = [
        ("may_change", expect.may_change.is_some()),
        ("must_change", expect.must_change.is_some()),
        ("problems", expect.problems.is_some()),
        ("measures", expect.measures.is_some()),
    ]
    .into_iter()
    .filter_map(|(name, made)| made.then_some(name))
    .collect();
    let met = results.iter().all(|result| result.status == Status::Pass);
    crate::board::checkpoint(new, if met { "verify.pass" } else { "verify.fail" });
    Ok(Verdict {
        met,
        summary: summary(met, &results),
        results,
        claims,
        surprises,
        missing,
        problems: problem_count,
    })
}

pub fn run_verify(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let check: Option<crate::CheckReport> = args.json_opt("check")?;
    let set = crate::reshape::control_set(args.json_opt("control_set")?)?;
    crate::verify(
        args.character("old")?,
        args.character("new")?,
        &args.json("expect")?,
        check.as_ref(),
        &set,
        args.json("detail")?,
    )
    .map(|verdict| crate::Out::json(&verdict))
}
