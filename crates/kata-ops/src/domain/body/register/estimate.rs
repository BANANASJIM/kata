//! Fit selected coefficients to corresponding landmark or point-to-plane observations.
use super::{Fit, Values, basis};
use crate::spec::{op, param};
use crate::{Arg, Args, Error, Out, input};
use kata_model::{JSON_TY, OpSpec, POINTS_TY, Ty};
use serde_json::json;

pub const SPEC: OpSpec = op(
    "anatomy_estimate",
    "Estimate registration coefficients on CUDA from corresponding rest and target samples. \
     Minimize the sum of squared XYZ errors (optionally dotted with directions) plus squared \
     penalty times squared coefficient change from values. Returns values for anatomy_register, \
     delta for the selected names, residual_m per sample (distance or the signed projection of \
     estimate minus target) and CUDA metadata. With turns, takes one Gauss-Newton step at values \
     and reports the predicted linearized residual. Re-evaluate at the new values before accepting. \
     Pure query. Verify folds and coverage after applying.",
    &[
        basis::FIT,
        basis::POINTS,
        param("targets", "Observed world positions corresponding to points.")
            .of(POINTS_TY)
            .unit("m"),
        param(
            "penalties",
            "Select controls by name with a positive penalty per coefficient. Unlisted controls stay fixed.",
        )
        .of(Ty::Map(&Ty::Float))
        .unit("m/coefficient"),
        param("values", "Prior coefficients. Omitted values are zero.")
            .of(Ty::Map(&Ty::Float))
            .unit("coefficient")
            .keyword()
            .optional(),
        param(
            "directions",
            "One projection vector per sample. Use unit normals for point-to-plane errors. \
             Scale by the square root of confidence for weighting.",
        )
        .of(POINTS_TY)
        .unit("dimensionless")
        .keyword()
        .optional(),
    ],
    &[],
)
.returns(JSON_TY)
.errors(&["invalid_input"]);

pub fn run_estimate(args: &Args<'_>) -> Result<Out, Error> {
    let mut fit: Fit = args.json("fit")?;
    let mut values = fit.resolve(args.json_opt("values")?.unwrap_or_default())?;
    let penalties: Values = args.json("penalties")?;
    let points = args.f32("points")?.rows::<3>("points")?;
    let targets = args.f32("targets")?.rows::<3>("targets")?;
    let directions = match args.get("directions") {
        Arg::None => None,
        _ => Some(args.f32("directions")?.rows::<3>("directions")?),
    };
    let names: Vec<_> = penalties.keys().cloned().collect();
    let model = basis::build(&fit, &names, points)?;
    let weights = penalties.into_values().collect::<Vec<_>>();
    let solution =
        kata_anatomy::registration::estimate(&model, points, targets, directions, &weights).map_err(input)?;
    let delta: Values = names.into_iter().zip(solution.delta).collect();
    for (name, x) in &delta {
        *values.get_mut(name).expect("resolved control") += x;
    }
    Ok(Out::json(
        &json!({"values":values,"delta":delta,"residual_m":solution.residual,"linearized":!fit.turns.is_empty(),
            "cuda":{"device":solution.device,"samples":points.len()}}),
    ))
}
