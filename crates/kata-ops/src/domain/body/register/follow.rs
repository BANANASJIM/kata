//! Share a registration's parameters across meshes in the same reference space.
use super::{Map, Ramp, Values, append, fit_of, transform, values_of};
use crate::recipe::replay::{self, Ran, Replay};
use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Args, Error, Out, input, parse, part};
use kata_model::{EDIT_TY, OpSpec, PartTree, SemanticPath, Step, Ty};
use serde_json::json;
use std::collections::BTreeSet;

pub const SPEC: OpSpec = op(
    "anatomy_follow",
    "Apply a named registration step to another rest mesh in the same coordinates on CUDA. \
     Reads the driver's fit and coefficients, independently of edits or freezes on its geometry. \
     Revising the driver replays followers. The skeleton, atlas anchors and muscle paths stay with \
     the original registration. Inspect registration.values and folded_point_ids on each layer.",
    &[
        CHARACTER,
        PATH,
        param("driver", "Path of the part carrying the registration.").of(Ty::Str),
        param(
            "step",
            "Name of its anatomy_register, anatomy_warp or anatomy_follow step as listed by recipe.",
        )
        .of(Ty::Str),
        param(
            "values",
            "Absolute coefficient overrides for this layer. Omitted names follow the driver. \
             Revise an override to null to resume following that coefficient.",
        )
        .of(Ty::Map(&Ty::Float))
        .unit("coefficient")
        .keyword()
        .optional(),
        param(
            "falloff_m",
            "Optional replacement rest ramps [[start XYZ, end XYZ], ...] as in anatomy_register. \
             Omit to inherit the driver's ramps. An empty list gives full influence.",
        )
        .of(Ty::List(&Ty::List(&Ty::List(&Ty::Float))))
        .unit("m")
        .keyword()
        .optional(),
    ],
    &[
        "{path}/positions",
        "{path}/normals",
        "{path}/recipe",
        "<dependent layers>/*",
    ],
)
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part", "unknown_name", "bundled_data"]);

pub const REPLAY: Replay = Replay::new(SPEC.name, rebuild).reads(|step| replay::named(step, "/driver"));

fn rebuild(tree: &PartTree, path: &SemanticPath, step: &Step) -> Result<Ran, Error> {
    transform(tree, path, &resolve(tree, path, step)?)
}

pub(super) fn resolve(tree: &PartTree, path: &SemanticPath, step: &Step) -> Result<Map, Error> {
    let mut seen = BTreeSet::from([path.clone()]);
    let mut values = values_of(step)?;
    let mut limits = None;
    let mut source = step;
    loop {
        if limits.is_none() && !source.params["falloff_m"].is_null() {
            limits = Some(crate::typed("falloff_m", &source.params["falloff_m"])?);
        }
        let driver = source.params["driver"]
            .as_str()
            .ok_or_else(|| input("provide a driver path"))?;
        let name = source.params["step"]
            .as_str()
            .ok_or_else(|| input("provide a driver step"))?;
        if !seen.insert(parse(driver)?) {
            return Err(input(format!("registration cycle through {driver}")));
        }
        let mesh = part(tree, driver)?;
        source = &mesh.recipe[replay::find(mesh, driver, name)?];
        for (key, value) in values_of(source)? {
            values.entry(key).or_insert(value);
        }
        if super::declares_fit(&source.op) {
            break;
        }
        if source.op != SPEC.name {
            return Err(input(format!("{driver}:{name} is not a registration step")));
        }
    }
    let mut fit = fit_of(source)?;
    if let Some(ramps) = limits {
        fit.falloff_m = ramps;
    }
    fit.anchors.clear();
    fit.paths.clear();
    Map::new(fit, values)
}

pub fn run_follow(args: &Args<'_>) -> Result<Out, Error> {
    let driver = args.str("driver")?;
    let name = args.str("step")?;
    let values: Values = args.json_opt("values")?.unwrap_or_default();
    let mut params = json!({"driver":driver,"step":name,"values":values});
    if let Some(ramps) = args.json_opt::<Vec<Ramp>>("falloff_m")? {
        params["falloff_m"] = json!(ramps);
    }
    let step = Step::new(SPEC.name, params);
    append(args.character("character")?, args.str("path")?, SPEC.name, step)
}
