use kata_lib::subd::curve::{self, Curve};
use kata_model::{JSON_TY, OpSpec, Ty};
use serde_json::json;

use crate::spec::{op, param};
use crate::{Args, Error, Out, input};

const POINTS: Ty = Ty::List(&Ty::Tuple(&[Ty::Float, Ty::Float, Ty::Float]));

pub(super) const FIT: OpSpec = op(
    "curve_fit",
    "Fit ordered bind-space observations to named XYZ controls by chord-parameterized least squares. \
     Open cubic sections interpolate the endpoints. Closed periodic cubic B-spline poles need not lie on the curve. \
     Returns {curve, t, rms_m, max_m, worst: observation index}. Pass curve to curve_sample or curve_bind.",
    &[
        param("points", "Ordered XYZ observations. Omit the repeated endpoint.")
            .of(POINTS)
            .unit("m"),
        param(
            "controls",
            "Distinct control names in order. At most one per observation.",
        )
        .of(Ty::List(&Ty::Str)),
        param(
            "tangents",
            "Open endpoint derivatives with respect to t, in order. Defaults to the end observation secants.",
        )
        .of(POINTS)
        .keyword()
        .optional()
        .unit("m"),
        param("closed", "Fit a periodic curve with the first observation at t=0.")
            .of(Ty::Bool)
            .keyword()
            .or("False"),
    ],
    &[],
)
.returns(JSON_TY)
.errors(&["invalid_input"])
.examples(&["fit = kata.curve_fit(points, ['base', 'tip', 'bridge'])"]);

pub(super) const SAMPLE: OpSpec = op(
    "curve_sample",
    "Sample a directed 3D curve. Give one of count, t or s_m, or omit all three for chord subdivision. \
     Returns length_m and samples {t, s_m, point, d1, d2, tangent, curvature_per_m, offset: endpoint tangent \
     contribution, weights: [control name, weight] pairs}. Derivatives use normalized t, right-sided at joins \
     and left-sided at the open end. Zero speed gives null direction and curvature.",
    &[
        param(
            "curve",
            "{order: names, controls: {name: XYZ}, closed: false, linear: false}. Uniform open Hermite with optional \
             tangents (default stationary ends) or periodic cubic B-spline as in surface_basis. Set linear for segments.",
        )
        .of(Ty::Object("Curve"))
        .unit("m"),
        param("count", "Equal arc distances including open endpoints or a single copy of the seam.")
            .of(Ty::Int)
            .keyword()
            .optional()
            .unit("points"),
        param("t", "Material parameters in [0,1].")
            .of(Ty::List(&Ty::Float))
            .keyword()
            .optional()
            .unit("turn"),
        param("s_m", "Distances from the directed start.")
            .of(Ty::List(&Ty::Float))
            .keyword()
            .optional()
            .unit("m"),
        param("tolerance_m", "Position tolerance for the arc lookup polyline, independent of count.")
            .of(Ty::Float)
            .keyword()
            .unit("m")
            .or(curve::ARC_TOLERANCE_M),
    ],
    &[],
)
.returns(JSON_TY)
.errors(&["invalid_input"])
.examples(&["row = kata.curve_sample(fit['curve'], count=16)"]);

pub(super) fn run_fit(args: &Args<'_>) -> Result<Out, Error> {
    let points: Vec<[f64; 3]> = args.json("points")?;
    Ok(Out::json(
        &curve::fit(
            &points,
            args.json("controls")?,
            args.json("closed")?,
            args.json_opt("tangents")?,
        )
        .map_err(input)?,
    ))
}

pub(super) fn run_sample(args: &Args<'_>) -> Result<Out, Error> {
    let curve: Curve = args.json("curve")?;
    let path = curve.path().map_err(input)?;
    let table = path.arc(args.json("tolerance_m")?).map_err(input)?;
    let distances = |s: Vec<f64>| {
        s.into_iter()
            .map(|v| table.parameter(v).map_err(input))
            .collect::<Result<Vec<_>, _>>()
    };
    let params = match (
        args.json_opt::<u32>("count")?,
        args.json_opt("t")?,
        args.json_opt("s_m")?,
    ) {
        (None, None, None) => table.t[..table.t.len() - usize::from(curve.closed)].to_vec(),
        (None, Some(t), None) => t,
        (None, None, Some(s)) => distances(s)?,
        (Some(n), None, None) => {
            if n < 2 + u32::from(curve.closed) {
                return Err(input("too few samples for this curve"));
            }
            let edges = n - u32::from(!curve.closed);
            distances(
                (0..n)
                    .map(|i| table.length() * (f64::from(i) / f64::from(edges)))
                    .collect(),
            )?
        }
        _ => return Err(input("choose only one of count, t or s_m")),
    };
    let samples = params
        .into_iter()
        .map(|t| path.sample(t, &table).map_err(input))
        .collect::<Result<Vec<_>, _>>()?;
    Ok(Out::json(&json!({"length_m":table.length(),"samples":samples})))
}
