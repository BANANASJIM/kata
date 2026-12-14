use crate::recipe::{
    self,
    replay::{self, Parameter, Ran, Replay},
};
use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Args, Error, Out, Receipt, input, parse, typed};
use kata_lib::subd::patch::{self, Patch};
use kata_model::{EDIT_TY, JSON_TY, OpSpec, PartTree, SemanticPath, Step, Ty};

use serde_json::{Value, json};

macro_rules! generator {
    ($spec:ident,$handler:ident,$name:literal,$help:literal,$more:literal) => {
        pub(super) const $spec: OpSpec = op(
            $name,
            concat!(
                $help,
                " Returns a quad cage and patch diagnostics on the level-one limit surface."
            ),
            &[
                CHARACTER,
                PATH,
                param(
                    "patch",
                    concat!("Named curves, columns and rows as for surface_loft. ", $more),
                )
                .of(Ty::Object("SurfacePatch"))
                .unit("m, normalized u and v"),
            ],
            &["<path>/*"],
        )
        .returns(EDIT_TY)
        .errors(&["invalid_input", "unknown_name", "unknown_part"]);
        pub(super) fn $handler(args: &Args<'_>) -> Result<Out, Error> {
            generate(args, &$spec, &args.json("patch")?)
        }
    };
}

generator!(
    SWEEP,
    run_sweep,
    "surface_sweep",
    "Transport a profile along a rail by double reflection with distributed closure roll.",
    "rail and profile name curves. across sets local X. Profile XYZ are across, tangent cross across, tangent. Optional law rows [v, scale_x, scale_y, twist_deg] run from 0 to 1."
);
generator!(
    COONS,
    run_coons,
    "surface_coons",
    "Fill four compatible directed boundaries by transfinite interpolation.",
    "bottom and top run along u, left and right along v. Use curve names. All four corners must agree."
);
generator!(
    BLEND,
    run_blend,
    "surface_blend",
    "Build a cubic transition between two boundaries using adjacent support curves.",
    "Name before, start, end, after curves running along u. scales [start, end] give tangent lengths relative to the local gap. Inspect join for sampled position and normal errors."
);

pub(super) const INSPECT: OpSpec = op(
    "surface_inspect",
    "Recheck a curve-built patch after hand edits. Requires unchanged grid topology. Reports station and half-step limit error, section curvature, cage crossings and transition joins.",
    &[CHARACTER, PATH],
    &[],
)
.returns(JSON_TY)
.errors(&["invalid_input", "unknown_name", "unknown_part"]);

fn reads(step: &Step) -> Vec<SemanticPath> {
    step.params["patch"]["curves"]
        .as_object()
        .into_iter()
        .flat_map(serde_json::Map::values)
        .filter_map(|c| parse(c.get("path")?.as_str()?).ok())
        .collect()
}

fn decode(op: &str, mut patch: Value) -> Result<Patch, Error> {
    let fields = patch.as_object_mut().ok_or_else(|| input("give a patch object"))?;
    fields.insert(
        "kind".into(),
        json!(op.strip_prefix("surface_").expect("surface generator")),
    );
    typed("patch", &patch)
}

fn resolve(tree: &PartTree, target: &SemanticPath, op: &str, raw: &Value) -> Result<Patch, Error> {
    let mut patch = raw.clone();
    crate::core::patch::resolve(tree, target, &mut patch)?;
    decode(op, patch)
}

pub(super) fn generate(args: &Args<'_>, spec: &OpSpec, raw: &Value) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let path = parse(args.str("path")?)?;
    let (mesh, report) = resolve(tree, &path, spec.name, raw)?.build(None).map_err(input)?;
    let value = recipe::generated(tree.clone(), path, mesh, spec, raw)?;
    let receipt = Receipt::new(spec.name, tree, &value).with("patch", report);
    Ok(Out::edit(receipt.into_edit(value)))
}

pub(super) fn run_inspect(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let path = args.str("path")?;
    let mesh = crate::part(tree, path)?;
    let step = crate::core::patch::generator(mesh)?;
    let (_, report) = resolve(tree, &parse(path)?, &step.op, &step.params["patch"])?
        .build(Some(mesh))
        .map_err(input)?;
    Ok(Out::json(&report))
}

fn rebuild(tree: &PartTree, path: &SemanticPath, step: &Step) -> Result<Ran, Error> {
    if step.params["patch"].get("curves").is_none() && step.op == super::loft::LOFT.name {
        return replay::call(tree, path, step);
    }
    let (mesh, notes) = resolve(tree, path, &step.op, &step.params["patch"])?
        .build(None)
        .map_err(input)?;
    Ok(Ran {
        mesh,
        notes,
        params: None,
    })
}

fn parameters(step: &Step, support: &[(u64, f64)], regions: &[&str]) -> Result<Vec<Parameter>, Error> {
    let raw = &step.params["patch"];
    if raw.get("curves").is_none() {
        return super::loft::parameters(step, support, regions);
    }
    let mut params = Vec::new();
    let Some([u, v]) = crate::core::patch::material(raw, support) else {
        return Ok(params);
    };
    let patch = decode(&step.op, raw.clone())?;
    for (name, t) in patch.form.sites(u, v) {
        let curve = patch
            .curves
            .get(name)
            .ok_or_else(|| input(format!("missing curve {name}")))?;
        let control = patch::dominant(curve, patch.alignment.get(name), t).map_err(input)?;
        let prefix = crate::core::patch::prefix(name);
        for axis in 0..3 {
            params.push(Parameter {
                pointer: format!("{prefix}/controls/{}/{axis}", replay::escape(control)),
                unit: "m",
            });
        }
    }
    Ok(params)
}

pub(super) const fn generator(op: &'static str) -> Replay {
    Replay::new(op, rebuild).start().reads(reads).parameters(parameters)
}
