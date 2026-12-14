//! Read-only response for fitting and tracing a point back to its drivers.
use super::Fit;
use crate::spec::{op, param};
use crate::{Args, Array, Error, Out, input};
use glam::DVec3;
use kata_anatomy::registration::{Basis, Response};
use kata_model::{JSON_TY, OpSpec, POINTS_TY, Param, Ty};
use serde_json::json;

pub const FIT: Param = param(
    "fit",
    "The same registration model as anatomy_register, without a post-registration field.",
)
.of(Ty::Object("AnatomyFit"))
.unit("m");
pub const POINTS: Param = param("points", "Source points in the rest atlas.")
    .of(POINTS_TY)
    .unit("m");

const INPUTS: &[Param] = &[
    FIT,
    POINTS,
    param("controls", "Ordered control names for the response columns.").of(Ty::List(&Ty::Str)),
    param(
        "values",
        "Evaluate at these coefficients, including turns in radians. Omitted values are zero.",
    )
    .of(Ty::Map(&Ty::Float))
    .unit("coefficient")
    .keyword()
    .optional(),
];

pub const SPEC: OpSpec = op(
    "anatomy_basis",
    "Evaluate an anatomy_register model on CUDA at arbitrary rest points. Returns (basis, report). \
     basis[:, :, 0] gives positions at values in metres. Each following column gives the XYZ derivative \
     in metres per coefficient in the requested order. For turns this is a local linearization. \
     For a triangle hit, interpolate the three vertex rows with its barycentric weights. \
     The report includes the device and ordered names. No character or recipe is changed.",
    INPUTS,
    &[],
)
.returns(Ty::Tuple(&[Ty::Array("float32", &["N", "3", "C+1"]), JSON_TY]))
.errors(&["invalid_input"]);

pub const JACOBIAN: OpSpec = op(
    "anatomy_jacobian",
    "Evaluate the spatial derivative of an anatomy_register model on CUDA. Returns (J, report). \
     J[p, i, j, 0] is the derivative of mapped coordinate i with respect to rest coordinate j \
     at the supplied values. Later columns give its derivatives in control order, including falloff. \
     For turns these columns are a local linearization. Use the determinant to check local orientation \
     at sampled points. Positive samples cannot rule out folds elsewhere or self-intersection. Pure query.",
    INPUTS,
    &[],
)
.returns(Ty::Tuple(&[Ty::Array("float32", &["N", "3", "3", "C+1"]), JSON_TY]))
.errors(&["invalid_input"]);

pub fn run_jacobian(args: &Args<'_>) -> Result<Out, Error> {
    evaluate(args, Response::Jacobian)
}

pub fn run_basis(args: &Args<'_>) -> Result<Out, Error> {
    evaluate(args, Response::Position)
}

fn evaluate(args: &Args<'_>, kind: Response) -> Result<Out, Error> {
    let mut fit: Fit = args.json("fit")?;
    let coefficients = fit.resolve(args.json_opt("values")?.unwrap_or_default())?;
    let names: Vec<String> = args.json("controls")?;
    let points = args.f32("points")?.rows::<3>("points")?;
    let model = build(&fit, &names, points)?;
    let (device, values) = kata_anatomy::registration::basis(&model, points, kind).map_err(input)?;
    let array = Array {
        shape: match kind {
            Response::Position => vec![points.len(), 3, names.len() + 1],
            Response::Jacobian => vec![points.len(), 3, 3, names.len() + 1],
        },
        values,
    };
    Ok(Out::Tuple(vec![
        Out::F32(array),
        Out::json(&json!({"cuda":{"device":device,"samples":points.len()},"controls":names,"values":coefficients})),
    ]))
}

pub(super) fn build(fit: &Fit, names: &[String], points: &[[f32; 3]]) -> Result<Basis, Error> {
    if !fit.field.terms.is_empty() {
        return Err(input("use the linear model before the ambient field"));
    }
    if points.is_empty() {
        return Err(input("provide at least one rest point"));
    }
    let offsets = names
        .iter()
        .map(|n| {
            let mut column = vec![DVec3::ZERO; fit.pairs.len()];
            let entries = fit
                .controls
                .get(n)
                .ok_or_else(|| input(format!("unknown registration control {n}")))?;
            for &(i, delta) in entries {
                *column
                    .get_mut(i)
                    .ok_or_else(|| input(format!("control {n} references missing pair {i}")))? += DVec3::from(delta);
            }
            Ok(column)
        })
        .collect::<Result<Vec<_>, Error>>()?;
    Basis::fit(&fit.pairs, &offsets, fit.support_m, &fit.falloff_m).map_err(input)
}
