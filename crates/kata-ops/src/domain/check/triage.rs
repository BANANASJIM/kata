//! Which check issues show: the pixels of their faces in rendered views, to rank by what a viewer would see.

use std::collections::BTreeMap;

use kata_check::{Finding, rank};
use kata_model::{OpSpec, PartTree, Ty};

use crate::spec::{CHARACTER, op, param};
use crate::{CheckReport, DEFAULT_POSES, Error, Overrides, PoseSet, bundled, recipe, render_recipe, thresholds};

use super::{Show, check, shorten};

pub const TRIAGE: OpSpec = op(
    "triage",
    "Rank a check report's issues by what shows: render the character in every pose that has findings from each \
     view, count the pixels whose faces are the faces of an issue, and set each issue's visible to its largest count \
     over poses and views. Issues rank problems first, then by the bundled rank (visible, size, poses, count); the \
     result is a check report with the first top issues and the rest counted in omitted. A report without findings \
     (check without detail) is checked again with detail, with the character's own relations and the report's touch. \
     Faces seen are the faces involved, not only where the crossing is",
    &[
        CHARACTER,
        param(
            "report",
            "a check report of the character, ideally with its findings (check with detail)",
        )
        .of(Ty::Object("CheckReport")),
        param(
            "poses",
            "the pose set the report was checked with, to pose the renders; None is default_poses",
        )
        .of(Ty::Object("PoseSet"))
        .optional()
        .keyword(),
        param("mapping", "as for check; None is the character's own")
            .of(Ty::Object("Mapping"))
            .optional()
            .keyword(),
        param(
            "views",
            "bundled recipe names to render; None is the bundled triage views (default_thresholds)",
        )
        .of(Ty::List(&Ty::Str))
        .optional()
        .keyword(),
        param("top", "issues to list, all for 0; None is the bundled number")
            .of(Ty::Int)
            .unit("issues")
            .optional()
            .keyword(),
        param("backend", "auto or cpu, as for render; None keeps the bundled one")
            .of(Ty::Choice(&["auto", "cpu"]))
            .optional()
            .keyword(),
    ],
    &[],
)
.returns(Ty::Object("CheckReport"))
.errors(&["invalid_input", "unknown_name", "bundled_data", "render"])
.examples(&[
    "report = kata.check(character, detail=True)\nfor issue in kata.triage(character, report)[\"issues\"]:\n    \
     print(issue[\"a\"][\"path\"], issue[\"b\"][\"path\"], issue[\"visible\"])",
]);

/// What triage reads from the caller beyond the character and the report.
#[derive(Default)]
pub struct Request<'a> {
    pub poses: Option<&'a PoseSet>,
    pub mapping: Option<&'a kata_model::Mapping>,
    pub views: Option<&'a [String]>,
    pub top: Option<usize>,
    pub backend: Option<kata_view::Backend>,
}

pub fn triage(tree: &PartTree, report: &CheckReport, request: &Request) -> Result<CheckReport, Error> {
    let bundle = thresholds()?;
    let rechecked;
    let report = if report.findings.is_empty() && !report.issues.is_empty() {
        let show = Show {
            top: Some(0),
            detail: true,
        };
        let touch = Some(report.inputs.touch);
        rechecked = check(tree, request.poses, request.mapping, None, touch, None, show)?;
        &rechecked
    } else {
        report
    };
    let mut issues = kata_check::issues(&report.findings, report.coverage.neutral.as_deref(), &bundle.rank);
    let places: BTreeMap<_, usize> = issues
        .iter()
        .enumerate()
        .map(|(at, issue)| ((issue.kind, &issue.a.path, &issue.b.path, &issue.region), at))
        .collect();
    let defaults: PoseSet = bundled("bundled poses", DEFAULT_POSES)?;
    let set = request.poses.unwrap_or(&defaults);
    let mapping = request.mapping.unwrap_or(&tree.mapping);
    let recipes = request
        .views
        .unwrap_or(&bundle.views)
        .iter()
        .map(|name| recipe(name))
        .collect::<Result<Vec<_>, _>>()?;
    let overrides = Overrides {
        backend: request.backend,
        mapping: Some(mapping.clone()),
        ..Overrides::default()
    };
    let mut seen = vec![0; issues.len()];
    for pose in &report.coverage.poses {
        let findings: Vec<&Finding> = report.findings.iter().filter(|finding| finding.pose == *pose).collect();
        if findings.is_empty() {
            continue;
        }
        let spec = set.poses.iter().find(|spec| spec.name == *pose).ok_or_else(|| {
            Error::Input(format!(
                "pose {pose} is not in poses; give the pose set the report was checked with"
            ))
        })?;
        let mut faces: BTreeMap<(&str, u32), Vec<usize>> = BTreeMap::new();
        for finding in findings {
            let at = places[&(finding.kind, &finding.a.path, &finding.b.path, &finding.region)];
            for site in [&finding.a, &finding.b] {
                for face in site.faces.iter().flat_map(|&[first, last]| first..=last) {
                    faces.entry((site.path.as_str(), face)).or_default().push(at);
                }
            }
        }
        for at in faces.values_mut() {
            at.dedup();
        }
        for recipe in &recipes {
            let render = render_recipe(tree, recipe.clone(), &overrides, Some(spec))?;
            let mut counts = vec![0; issues.len()];
            for &[part, face] in &render.id {
                let Ok(part) = usize::try_from(part) else { continue };
                let found = faces.get(&(render.parts[part].as_str(), u32::try_from(face).expect("faces fit")));
                for &at in found.into_iter().flatten() {
                    counts[at] += 1;
                }
            }
            for (most, count) in seen.iter_mut().zip(counts) {
                *most = (*most).max(count);
            }
        }
    }
    for (issue, visible) in issues.iter_mut().zip(seen) {
        issue.visible = Some(visible);
    }
    rank(&mut issues, &bundle.rank);
    let top = request.top.unwrap_or(bundle.top);
    Ok(shorten(
        CheckReport {
            issues,
            omitted: 0,
            findings: Vec::new(),
            ..report.clone()
        },
        top,
    ))
}
