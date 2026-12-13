mod spec;

use std::path::Path;

use kata_kernel::{Pose, spec::measure};
use kata_model::{PartTree, bounds};
use kata_param::{EyeCheck, Template, Transfer};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::{Edit, Error, Receipt, deform, fingerprint, input, load, modeling::stamp, part, sculpt};
pub use kata_param::Params;
pub use spec::{CHECK, FIT, GENERATE, LAYERS, SPEC, TUNE};

#[derive(Serialize, Deserialize)]
struct State {
    template: String,
    params: Params,
    detail: bool,
    #[serde(default, skip_serializing_if = "Transfer::is_empty")]
    transfer: Transfer,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    on: Option<Value>,
}

const SHAPED: [&str; 3] = ["param_generate", "param_fit", "param_tune"];

// Edits stamp the source they replaced under params.on, so the saved shape
// sits at the first param stamp down that chain. Params are absolute, so a
// new stamp supersedes the earlier one and keeps only the other edits.
fn history(tree: &PartTree, path: &str) -> Result<Option<Value>, Error> {
    Ok(part(tree, path)?.source.as_ref().and_then(|source| {
        if SHAPED.contains(&source.op.as_str()) {
            source.params.get("on").cloned()
        } else {
            Some(json!(source))
        }
    }))
}

struct Asset {
    template: Template,
    id: String,
}

impl Asset {
    fn read(path: &Path) -> Result<Self, Error> {
        let (tree, _) = load(path)?;
        let id = fingerprint(&tree);
        let template = Template::new(tree).map_err(|e| input(format!("{}: {e}", path.display())))?;
        Ok(Self { template, id })
    }

    fn state(&self, tree: &PartTree) -> Result<State, Error> {
        let path = self.template.driver.as_str();
        let mesh = part(tree, path)?;
        let mut source = mesh.source.as_ref().map(|source| json!(source));
        while let Some(at) = source.take_if(|at| !SHAPED.iter().any(|op| at["op"] == *op)) {
            source = at["params"].get("on").cloned();
        }
        let source = source.ok_or_else(|| {
            input(format!(
                "{path} has no saved shape (source {:?}), run param_fit first",
                mesh.source
            ))
        })?;
        let state: State = serde_json::from_value(source["params"].clone()).map_err(input)?;

        if state.template != self.id || state.params.keys().ne(self.template.definition.controls.keys()) {
            return Err(input(format!(
                "{path} needs template {}, got {}. Run param_fit to change templates",
                state.template, self.id
            )));
        }
        Ok(state)
    }

    fn apply(
        &self,
        tree: Option<&PartTree>,
        state: &State,
        values: &Params,
        stacks: &sculpt::Stacks,
    ) -> Result<PartTree, Error> {
        let mut value = tree
            .map_or_else(
                || self.template.generate(values, state.detail),
                |character| self.template.tune(character, &state.params, values, &state.transfer),
            )
            .map_err(input)?;
        sculpt::replay(&mut value, stacks)?;
        kata_rig::refit(&mut value, &self.template.definition.joint_anchors).map_err(input)?;
        Ok(value)
    }

    fn change(
        &self,
        tree: Option<&PartTree>,
        mut state: State,
        params: &Params,
        delta: &Params,
        poses: &[Pose],
    ) -> Result<Edit, Error> {
        let mut requested = state.params.clone();
        for name in params.keys().chain(delta.keys()) {
            if !requested.contains_key(name) {
                return Err(Error::unknown(
                    "unknown_name",
                    name,
                    requested.keys(),
                    format!("unknown control {name}, see param_spec"),
                ));
            }
        }
        requested.extend(params.clone());
        for (name, d) in delta {
            *requested.get_mut(name).expect("known control") += d;
        }
        let clean = tree.map(sculpt::peel).transpose()?;
        let empty = sculpt::Stacks::new();
        let (base, stacks) = clean
            .as_ref()
            .map_or((None, &empty), |(base, stacks)| (Some(base.as_ref()), stacks));
        if let Some(base) = base {
            state.on = history(base, self.template.driver.as_str())?;
        }
        let mut result = self.apply(base, &state, &requested, stacks)?;
        let mut eyes = self.template.eyes(&result, poses);
        let mut applied = requested.clone();
        let mut rejected = None;
        if !eyes.crossings.is_empty() {
            let policy = deform::control_set(None)?.folds;
            let mut factor = 1.0;
            for attempt in 0..=policy.attempts {
                factor *= if attempt == policy.attempts {
                    0.0
                } else {
                    f64::from(policy.factor)
                };
                let values = state
                    .params
                    .iter()
                    .map(|(key, &start)| (key.clone(), f64::mul_add(factor, requested[key] - start, start)))
                    .collect();
                let candidate = self.apply(base, &state, &values, stacks)?;
                let check = self.template.eyes(&candidate, poses);
                if check.crossings.is_empty() {
                    applied = values;
                    result = candidate;
                    rejected = Some(eye_report(&eyes));
                    eyes = check;
                    break;
                }
            }
        }
        state.params.clone_from(&applied);
        let op = if tree.is_some() { TUNE.name } else { GENERATE.name };
        let mut edit = self.finish(op, tree, &state, result, &eyes);
        if applied != requested {
            edit.receipt
                .losses
                .push("shortened the requested change to avoid eye crossings".into());
            edit.receipt = edit
                .receipt
                .with("requested", requested)
                .with("rejected_eyes", rejected);
        }
        if tree.is_none() {
            edit.receipt.defaults = applied
                .iter()
                .filter(|(k, _)| !params.contains_key(*k))
                .map(|(k, v)| format!("{k}: {v}"))
                .collect();
            if !state.detail && self.template.has_detail() {
                edit.receipt.losses.push("omitted template detail D".into());
            }
        }
        Ok(edit)
    }

    fn finish(
        &self,
        op: &'static str,
        tree: Option<&PartTree>,
        state: &State,
        mut value: PartTree,
        eyes: &EyeCheck,
    ) -> Edit {
        let path = &self.template.driver;
        let driver = value.parts.get_mut(path).expect("shape driver");
        if let Some(source) = driver.source.as_mut().filter(|s| s.op == sculpt::SCULPT.name) {
            std::sync::Arc::make_mut(source).params["on"] = json!({"op": op, "params":state});
        } else {
            stamp(driver, op, json!(state));
        }
        let empty = PartTree::default();
        let mut receipt = Receipt::new(op, tree.unwrap_or(&empty), &value)
            .with("params", &state.params)
            .with("detail", state.detail);
        let mut baseline = tree.unwrap_or(&self.template.rest).clone();
        if op == FIT.name {
            baseline
                .parts
                .get_mut(path)
                .expect("fit target")
                .landmarks
                .clone_from(&value.parts[path].landmarks);
        }
        let before = &baseline;
        if !self.template.definition.joint_anchors.is_empty() {
            receipt = receipt.with("joints", deform::joints(before, &value, 0.0));
        }
        let size = |c: &PartTree| {
            let [lo, hi] = bounds(c.parts[path].positions.iter().copied());
            (glam::Vec3::from(hi) - glam::Vec3::from(lo)).to_array()
        };
        receipt
            .measures
            .insert("extent_m".into(), json!([size(before), size(&value)]));
        for (name, spec) in &self.template.definition.measures {
            match (
                measure(before, &before.mapping.bones, spec),
                measure(&value, &value.mapping.bones, spec),
            ) {
                (Ok(a), Ok(b)) => {
                    receipt.measures.insert(name.clone(), json!([a, b]));
                }
                (Err(e), _) | (_, Err(e)) => receipt.warnings.push(format!("unmeasured {name}: {e}")),
            }
        }
        for (name, &v) in &state.params {
            let control = &self.template.definition.controls[name];
            let [lo, hi] = control.range;
            if !(lo..=hi).contains(&v) && v.to_bits() != control.default.to_bits() {
                receipt.warnings.push(format!("{name} = {v} outside [{lo}, {hi}]"));
            }
        }
        for path in self.template.paths().filter(|p| !value.parts.contains_key(*p)) {
            receipt.warnings.push(format!("missing follower {path}"));
        }
        if !self.template.definition.eye_layers.is_empty() {
            if eyes.status() != "pass" {
                receipt.warnings.push(format!("eye layers: {}", eyes.status()));
            }
            receipt = receipt.with("eyes", eye_report(eyes));
        }
        receipt.into_edit(value)
    }
}

pub fn spec(file: &Path, tree: Option<&PartTree>) -> Result<Value, Error> {
    let asset = Asset::read(file)?;
    let template = &asset.template;
    let state = tree.map(|tree| asset.state(tree)).transpose()?;
    let mut out = json!(template.definition);
    for key in template.definition.controls.keys() {
        let control = &mut out["controls"][key];
        control["type"] = json!("number");
        control["changes"] = json!(template.affected(key));
    }
    out["driver"] = json!(template.driver);
    out["parts"] = json!(template.paths().collect::<Vec<_>>());
    out["template"] = json!(asset.id);
    out["params"] = state
        .as_ref()
        .map_or_else(|| json!(template.defaults()), |s| json!(s.params));
    out["detail"] = json!(state.map_or_else(|| template.has_detail(), |s| s.detail));
    Ok(out)
}

pub fn generate(file: &Path, params: &Params, detail: bool, poses: &[Pose]) -> Result<Edit, Error> {
    let asset = Asset::read(file)?;
    let state = State {
        template: asset.id.clone(),
        params: asset.template.defaults(),
        detail: detail && asset.template.has_detail(),
        transfer: Transfer::new(),
        on: None,
    };
    asset.change(None, state, params, &Params::new(), poses)
}

pub fn tune(tree: &PartTree, file: &Path, params: &Params, delta: &Params, poses: &[Pose]) -> Result<Edit, Error> {
    let asset = Asset::read(file)?;
    let state = asset.state(tree)?;
    asset.change(Some(tree), state, params, delta, poses)
}

pub fn fit(tree: &PartTree, file: &Path, detail: bool, poses: &[Pose]) -> Result<Edit, Error> {
    let asset = Asset::read(file)?;
    part(tree, asset.template.driver.as_str())?;
    let (base, stacks) = sculpt::peel(tree)?;
    let fitted = asset.template.fit(&base, detail).map_err(input)?;
    let mut report = json!(fitted);
    report["correspondence"] = if fitted.transfer.contains_key(&asset.template.driver) {
        json!("surface")
    } else {
        json!("vertex")
    };
    let mut value = fitted.value;
    sculpt::replay(&mut value, &stacks)?;
    let anchors = &asset.template.definition.joint_anchors;
    kata_rig::refit(&mut value, anchors).map_err(input)?;
    let mut eyes = asset.template.eyes(&value, poses);
    let mut kept = detail;
    if !detail && !eyes.crossings.is_empty() {
        let driver = &asset.template.driver;
        let mut fallback = tree.clone();
        fallback
            .parts
            .get_mut(driver)
            .expect("fit target")
            .landmarks
            .clone_from(&value.parts[driver].landmarks);
        kata_rig::refit(&mut fallback, anchors).map_err(input)?;
        let original = asset.template.eyes(&fallback, poses);
        if original.crossings.is_empty() {
            report["rejected_eyes"] = eye_report(&eyes);
            value = fallback;
            eyes = original;
            kept = true;
        }
    }
    let state = State {
        template: asset.id.clone(),
        params: fitted.params,
        detail: kept,
        transfer: fitted.transfer,
        on: history(&base, asset.template.driver.as_str())?,
    };
    let mut edit = asset.finish(FIT.name, Some(tree), &state, value, &eyes);
    edit.receipt.measures.insert(
        "fit_rms_m".into(),
        json!([fitted.rms_m, if kept { 0.0 } else { fitted.rms_m }]),
    );
    if kept != detail {
        edit.receipt
            .losses
            .push("kept D because P alone introduced eye crossings".into());
    } else if !detail {
        edit.receipt
            .losses
            .push(format!("discarded target residual D, maximum {} m", fitted.max_m));
    }
    edit.receipt = edit.receipt.with("fit", report);
    Ok(edit)
}

fn eye_report(check: &EyeCheck) -> Value {
    let mut report = json!(check);
    report["status"] = json!(check.status());
    report
}

pub fn check(tree: &PartTree, file: &Path, poses: &[Pose]) -> Result<Value, Error> {
    Ok(eye_report(&Asset::read(file)?.template.eyes(tree, poses)))
}

pub type Layers = std::collections::BTreeMap<kata_model::SemanticPath, String>;

#[must_use]
pub fn layer_check(tree: &PartTree, layers: &Layers, poses: &[Pose]) -> Value {
    eye_report(&kata_param::check_layers(tree, layers, None, poses))
}

fn samples(args: &crate::Args<'_>) -> Result<Vec<Pose>, Error> {
    Ok(args.json_opt("poses")?.unwrap_or_default())
}

fn run_spec(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    spec(args.file("template")?, args.character_opt("character")?)
        .map(|spec| crate::Out::json(&spec))
        .map_err(|error| crate::core::run::as_problem(&error))
}

fn run_generate(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let poses = samples(args)?;
    let params = args.json_opt("params")?.unwrap_or_default();
    generate(args.file("template")?, &params, args.json("detail")?, &poses)
        .map(crate::Out::edit)
        .map_err(|error| crate::core::run::as_problem(&error))
}

fn run_fit(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let poses = samples(args)?;
    fit(
        args.character("character")?,
        args.file("template")?,
        args.json("detail")?,
        &poses,
    )
    .map(crate::Out::edit)
    .map_err(|error| crate::core::run::as_problem(&error))
}

fn run_tune(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let poses = samples(args)?;
    let params = args.json_opt("params")?.unwrap_or_default();
    let delta = args.json_opt("delta")?.unwrap_or_default();
    tune(
        args.character("character")?,
        args.file("template")?,
        &params,
        &delta,
        &poses,
    )
    .map(crate::Out::edit)
    .map_err(|error| crate::core::run::as_problem(&error))
}

fn run_check(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let poses = samples(args)?;
    check(args.character("character")?, args.file("template")?, &poses)
        .map(|check| crate::Out::json(&check))
        .map_err(|error| crate::core::run::as_problem(&error))
}

fn run_layer_check(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let layers = args.json("layers")?;
    let poses = samples(args)?;
    Ok(crate::Out::json(&layer_check(
        args.character("character")?,
        &layers,
        &poses,
    )))
}

pub const DOMAIN: crate::Domain = crate::Domain {
    name: "param",
    summary: "parametric heads and bodies: generate, fit, tune and check",
    ops: &[
        crate::Op::new(SPEC, run_spec),
        crate::Op::new(GENERATE, run_generate),
        crate::Op::new(FIT, run_fit),
        crate::Op::new(TUNE, run_tune),
        crate::Op::new(CHECK, run_check),
        crate::Op::new(LAYERS, run_layer_check),
    ],
};
