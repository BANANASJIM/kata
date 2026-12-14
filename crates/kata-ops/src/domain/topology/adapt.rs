use kata_lib::subd;
use kata_model::{JSON_TY, Mesh, OpSpec, PartTree, SemanticPath, Step, Ty};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

use super::{CAGE, PART, apply};
use crate::recipe::{edit, replay::Ran};
use crate::spec::{op, param};
use crate::{Args, Error, Out, input, typed};

pub(super) const ADAPT: OpSpec = op(
    crate::core::subdivision::ADAPT,
    "Fit the unchanged cage and named alternatives, retaining the crossing-free fit with lowest worst-group error. \
    Returns a cage and {selected, trials, fit}. Compare groups by (P95 + max) / tolerance, including reverse coverage at feature tolerance when requested. \
    Replay applies the winning edits and fitted point offsets without retaining the target. constraints rechecks the winning pins, slides and clearance.",
    &[
        CAGE,
        param("target", "Registered target Part for fitting and measurement only.").of(PART),
        param("settings", "Shared subd_fit settings. Set coverage to test missing surfaces.").of(Ty::Object("SubdFit")),
        param(
            "trials",
            "Map of names to {edits: ordered list of {op: edit}, release: vertices to free from pins and slides, \
             settings: optional top-level replacements after editing}. Curves follow inserted vertices. Replace paired \
             curves or constraints on deleted rows explicitly. Use the same level and coverage across trials.",
        )
        .of(Ty::Object("TopologyTrials")),
    ],
    &["<cage>/*"],
)
.returns(Ty::Tuple(&[PART, JSON_TY]))
.errors(&["invalid_input"]);

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Trial {
    edits: Vec<BTreeMap<String, Value>>,
    release: BTreeSet<usize>,
    settings: serde_json::Map<String, Value>,
}

fn follow(vertices: &[usize], splits: &[Vec<usize>], map: &[Option<usize>]) -> Result<Vec<usize>, Error> {
    let mut chain = Vec::new();
    for (i, &v) in vertices.iter().enumerate() {
        if i > 0 {
            for row in splits {
                let a = vertices[i - 1];
                if row[0] == a && row.last() == Some(&v) {
                    chain.extend_from_slice(&row[1..row.len() - 1]);
                } else if row[0] == v && row.last() == Some(&a) {
                    chain.extend(row[1..row.len() - 1].iter().rev().copied());
                }
            }
        }
        chain.push(
            map.get(v)
                .copied()
                .flatten()
                .ok_or_else(|| input(format!("replace constraint on removed or missing vertex {v}")))?,
        );
    }
    Ok(chain)
}

fn prepare(cage: &Mesh, base: &Value, trial: &Trial) -> Result<(Mesh, subd::Settings), Error> {
    let mut mesh = cage.clone();
    let mut raw = base.clone();
    let settings = raw.as_object_mut().ok_or_else(|| input("settings must be an object"))?;
    for key in trial.settings.keys() {
        settings.remove(key);
    }
    for &v in &trial.release {
        if v >= mesh.positions.len() {
            return Err(input(format!("no vertex {v} to release")));
        }
    }
    let mut update = |splits: &[Vec<usize>], map: &[Option<usize>], release: bool| -> Result<(), Error> {
        let pins = |row: &mut Value| -> Result<(), Error> {
            let mut ids: Vec<usize> = typed("constraint", row)?;
            if release {
                ids.retain(|v| !trial.release.contains(v));
            }
            *row = json!(follow(&ids, &[], map)?);
            Ok(())
        };
        if let Some(row) = settings.get_mut("fixed") {
            pins(row)?;
        }
        if let Some(rows) = settings.get_mut("slides").and_then(Value::as_array_mut) {
            for slide in rows {
                pins(slide.get_mut("vertices").ok_or_else(|| input("slide needs vertices"))?)?;
            }
        }
        if let Some(curves) = settings.get_mut("curves").and_then(Value::as_object_mut) {
            for curve in curves.values_mut() {
                let ids: Vec<usize> = typed("curve", &curve["vertices"])?;
                curve["vertices"] = json!(follow(&ids, splits, map)?);
            }
        }
        Ok(())
    };
    update(&[], &(0..mesh.positions.len()).map(Some).collect::<Vec<_>>(), true)?;
    for action in &trial.edits {
        let Some((name, params)) = action.first_key_value().filter(|_| action.len() == 1) else {
            return Err(input("one op per trial edit"));
        };
        let (edited, report) = apply(&mesh, name, params)?;
        if let Some(rows) = report.get("remap") {
            let splits: Vec<Vec<usize>> = report
                .get("splits")
                .map(|v| typed("splits", v))
                .transpose()?
                .unwrap_or_default();
            update(&splits, &typed::<Vec<_>>("remap", rows)?, false)?;
        }
        mesh = edited;
    }
    settings.extend(trial.settings.clone());
    Ok((mesh, typed("settings", &raw)?))
}

fn score(report: &Value, feature: f64) -> f64 {
    let error = |r: &Value, tol: f64| (r["p95_m"].as_f64().expect("p95") + r["max_m"].as_f64().expect("max")) / tol;
    let mut worst = 0_f64;
    for key in ["regions", "curves"] {
        for r in report[key].as_object().expect("groups").values() {
            worst = worst.max(error(r, r["tolerance_m"].as_f64().expect("tolerance")));
        }
    }
    if let Some(c) = report.get("coverage") {
        worst = worst.max(error(c, feature));
    }
    worst
}

pub(super) fn run_adapt(args: &Args<'_>) -> Result<Out, Error> {
    let cage = args.part("cage")?;
    let target = args.part("target")?;
    let base: Value = args.json("settings")?;
    let trials: BTreeMap<String, Trial> = args.json("trials")?;
    if trials.contains_key("refit") {
        return Err(input("refit is reserved for unchanged topology"));
    }
    let mut winner = None;
    let mut best = f64::INFINITY;
    let mut results = json!({});
    let mut refit = None;
    for (name, trial) in std::iter::once(("refit".into(), Trial::default())).chain(trials) {
        if trial
            .settings
            .keys()
            .any(|k| matches!(k.as_str(), "coverage" | "feature_m" | "tolerance_m" | "stages"))
        {
            return Err(input("share coverage, tolerances and stages across trials"));
        }
        let (mesh, settings) = prepare(cage, &base, &trial)?;
        let (fitted, fit) = subd::fit(&mesh, target, &settings).map_err(input)?;
        let after = &fit["after"];
        let error = score(after, settings.feature_m);
        let eligible = ["cage", "surface"]
            .iter()
            .all(|&key| fit["crossings"][key]["count"] == 0);
        let baseline = *refit.get_or_insert(error);
        results[&name] = json!({"score":error,"gain":baseline-error,"eligible":eligible,"vertices":mesh.positions.len(),
            "crossings":fit["crossings"],"separation":fit["separation"],"after":after});
        if eligible && error < best {
            best = error;
            winner = Some((name, mesh, fitted, fit, settings));
        }
    }
    let (name, before, mut mesh, fit, settings) =
        winner.ok_or_else(|| input(format!("all trials crossed: {results}")))?;
    // The registered target is evaluation-only. Replay the winning displacement
    // in each point's local frame without saving target samples or guide curves.
    edit::checkpoint(&mut mesh.recipe, &before);
    let constraints = settings.constraints(&before).map_err(input)?;
    let mut stash = edit::layer_stash(&before, &mesh, &[]).expect("fitted controls agree across seam copies");
    stash["constraints"] = json!(constraints);
    mesh.recipe.push(
        Step {
            stash,
            ..Step::new(
                ADAPT.name,
                json!({"selected":name,"level":fit["level"],"normals":"recompute"}),
            )
        }
        .into(),
    );
    let checks = constraints.check(&mesh);
    Ok(Out::Tuple(vec![
        Out::Part(Box::new(mesh)),
        Out::json(&json!({"selected":name,"trials":results,"fit":fit,"constraints":checks})),
    ]))
}

pub(super) fn replay(tree: &PartTree, path: &SemanticPath, step: &Step) -> Result<Ran, Error> {
    let mut ran = edit::run(tree, path, step)?;
    ran.notes["method"] = json!("transport_offsets");
    subd::set_level(&mut ran.mesh, typed("level", &step.params["level"])?).map_err(input)?;
    Ok(ran)
}
