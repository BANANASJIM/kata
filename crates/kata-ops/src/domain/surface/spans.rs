use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Args, Error, Out, input, part};
use kata_anatomy::spans::Cuts;
use kata_model::{JSON_TY, OpSpec, Ty};

pub const SPEC: OpSpec = op(
    "surface_spans",
    "Measure projected widths and gaps in parallel bind mesh sections on CUDA. Returns \
     {device, normal, axis, rows} for one axis or {device, normal, profiles: [{axis, rows}, ...]} \
     for axes in input order. Directions are normalized. Each row {offset_m, spans} follows the \
     supplied offset order. Spans are sorted pairs of endpoints {at_m, anchor, corner, gradient}. \
     at_m is the signed coordinate from origin along axis. The anchor works with address. Its \
     edge starts at corner and ends at the next triangle corner. Dot gradient with a displacement \
     interpolated at the anchor to predict the change in at_m at fixed offset, valid while this \
     edge controls the endpoint. Remeasure after a switch or tie. Touching and overlapping \
     intervals merge. A projected gap does not measure 3D clearance.",
    &[
        CHARACTER,
        PATH,
        param(
            "plane",
            "{origin, normal, offsets_m, axis: XYZ or axes: [XYZ, ...], optional region}. Project \
             each axis into the plane. Cut at each signed distance in metres along normal. As in \
             surface_section, on-plane vertices count as positive. Skip coplanar faces and point contacts.",
        )
        .of(Ty::Object("ParallelCuts"))
        .unit("m"),
    ],
    &[],
)
.returns(JSON_TY)
.errors(&["invalid_input", "unknown_part"]);

pub fn run_spans(args: &Args<'_>) -> Result<Out, Error> {
    let mesh = part(args.character("character")?, args.str("path")?)?;
    let cuts: Cuts = args.json("plane")?;
    Ok(Out::json(&cuts.measure(mesh).map_err(input)?))
}
