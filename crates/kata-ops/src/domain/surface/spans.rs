use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Args, Error, Out, input, part};
use kata_anatomy::spans::Cuts;
use kata_model::{JSON_TY, OpSpec, Ty};

pub const SPEC: OpSpec = op(
    "surface_spans",
    "Measure projected widths and gaps in parallel sections of the bind mesh on CUDA. Returns      {device, normal, axis, rows} with normalized directions and one {offset_m, spans} per input      offset in order. Spans are sorted pairs of endpoints {at_m, anchor, corner}. at_m is the      signed coordinate from origin along axis. Each anchor works with address. Its edge starts      at the given triangle corner and ends at the next. Touching and overlapping intervals merge.      Empty rows mean no cut. A gap in projection does not measure 3D clearance.",
    &[
        CHARACTER, PATH,
        param("plane", "{origin, normal, axis, offsets_m, optional region}. Project axis into the             plane. Cut at each signed distance in metres along normal. As in surface_section,             on-plane vertices count as positive. Skip coplanar faces and point contacts.")
            .of(Ty::Object("ParallelCuts")).unit("m"),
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
