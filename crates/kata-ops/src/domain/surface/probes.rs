use crate::spec::{op, param};
use crate::{Args, Error, Out, input};
use kata_model::{JSON_TY, OpSpec, Ty};

pub(super) const SPEC: OpSpec = op(
    "surface_probe_order",
    "Rank measurements on CUDA by the expected reduction in total target variance. Columns are \
     responses to independent unit Gaussian changes. Scale surface_response columns by control \
     standard deviations first. Each pick conditions the next, assuming independent measurement \
     errors. Returns {device, prior_m2, picks: [{row, reduction_m2}]} with zero-based candidate \
     rows. Exact ties use input order. Stops when no remaining row reduces uncertainty.",
    &[
        param("candidates", "Response of each available measurement.")
            .of(Ty::Array("float32", &["N", "C"]))
            .unit("m"),
        param(
            "targets",
            "Responses to predict in the same columns. Repeat or scale rows for priority.",
        )
        .of(Ty::Array("float32", &["M", "C"]))
        .unit("m"),
        param(
            "noise",
            "Positive measurement error standard deviation for each candidate.",
        )
        .of(Ty::Array("float32", &["N"]))
        .unit("m"),
        param("count", "Maximum number of distinct measurements to select.")
            .of(Ty::Int)
            .unit("rows"),
    ],
    &[],
)
.returns(JSON_TY)
.errors(&["invalid_input"]);

pub(super) fn run_probes(args: &Args<'_>) -> Result<Out, Error> {
    let candidates = args.f32("candidates")?;
    let targets = args.f32("targets")?;
    let noise = args.f32("noise")?;
    let &[rows, columns] = candidates.shape.as_slice() else {
        return Err(input("candidates needs shape (N,C)"));
    };
    if !matches!(targets.shape.as_slice(), [_, c] if *c == columns) || noise.shape != [rows] {
        return Err(input("targets needs shape (M,C) and noise needs shape (N,)"));
    }
    let result = kata_anatomy::probes::rank(
        &candidates.values,
        &targets.values,
        &noise.values,
        columns,
        args.json("count")?,
    )
    .map_err(input)?;
    Ok(Out::json(&result))
}
