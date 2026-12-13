use serde::{Deserialize, Serialize};

use super::{CheckReport, Error, OpSpec, PartTree, diff, op, param};

pub const VERIFY: OpSpec = op(
    "verify",
    "Check an agent's written expectation against what a script did: the diff old to new, matched with globs. \
     A glob is a field path (like face.eye.L/positions) where * stands for any run of characters, / and . included, \
     and every other character stands for itself. Every key of expect is optional and a missing key makes no claim: \
     may_change lists globs and any changed path matching none is a surprise, with its kind (created, changed or removed), except paths a \
     must_change glob matches, which are always allowed; must_change lists globs and any that matches no changed \
     path is missing (one matching path meets a glob); problems.max bounds the problem count of check, which is read from the \
     given report and not run here. Changed means created, changed or removed",
    &[
        param("old", "a character"),
        param("new", "a character"),
        param(
            "expect",
            "{may_change: [glob], must_change: [glob], problems: {max: int}}, every key optional",
        ),
        super::Param {
            default: Some("None"),
            ..param("check", "a check report of new; required when expect has problems")
        },
    ],
    &[],
);

#[derive(Debug, Default, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Expect {
    may_change: Option<Vec<String>>,
    must_change: Option<Vec<String>>,
    problems: Option<ProblemClaim>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
struct ProblemClaim {
    max: usize,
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

#[derive(Debug, Serialize)]
pub struct Verdict {
    pub met: bool,
    pub claims: Vec<&'static str>,
    pub surprises: Vec<Surprise>,
    pub missing: Vec<String>,
    pub problems: Option<ProblemCount>,
}

fn matches(glob: &str, path: &str) -> bool {
    let Some((head, rest)) = glob.split_once('*') else {
        return glob == path;
    };
    path.strip_prefix(head).is_some_and(|tail| {
        (0..=tail.len())
            .filter(|&at| tail.is_char_boundary(at))
            .any(|at| matches(rest, &tail[at..]))
    })
}

fn any_match(globs: &[String], path: &str) -> bool {
    globs.iter().any(|glob| matches(glob, path))
}

pub fn verify(old: &PartTree, new: &PartTree, expect: &Expect, check: Option<&CheckReport>) -> Result<Verdict, Error> {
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
    let surprises = expect.may_change.as_ref().map_or_else(Vec::new, |allowed| {
        changed
            .iter()
            .filter(|(path, _)| !any_match(allowed, path) && !any_match(required, path))
            .map(|(path, kind)| Surprise {
                path: (*path).clone(),
                kind,
            })
            .collect()
    });
    let missing = expect.must_change.as_ref().map_or_else(Vec::new, |required| {
        required
            .iter()
            .filter(|glob| !changed.iter().any(|(path, _)| matches(glob, path)))
            .cloned()
            .collect()
    });
    let problems = expect
        .problems
        .as_ref()
        .map(|claim| {
            check
                .map(|report| ProblemCount {
                    count: report.problems,
                    max: claim.max,
                })
                .ok_or_else(|| Error::Input("expect.problems needs a check report of new".into()))
        })
        .transpose()?;
    let claims = [
        ("may_change", expect.may_change.is_some()),
        ("must_change", expect.must_change.is_some()),
        ("problems", expect.problems.is_some()),
    ]
    .into_iter()
    .filter_map(|(name, made)| made.then_some(name))
    .collect();
    Ok(Verdict {
        met: surprises.is_empty() && missing.is_empty() && problems.as_ref().is_none_or(|p| p.count <= p.max),
        claims,
        surprises,
        missing,
        problems,
    })
}
