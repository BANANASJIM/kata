use super::attach::REGION;
use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Args, Error, Out, input, part};
use kata_model::{JSON_TY, OpSpec, POINTS_TY};

pub(super) const SPEC: OpSpec = op(
    "surface_nearest",
    "Project world points onto a bind surface on CUDA. Returns {device, hits} in point order. \
     Each hit gives unsigned distance_m, anchor for address, geometric normal and gradient for \
     surface_response. Gradient points from the query to the closest point and is zero at zero \
     distance. Ignore zero-area triangles. An empty selection gives null hits. Exact ties use \
     selection order. Check visibility separately before using a partial reference.",
    &[
        CHARACTER,
        PATH,
        param("points", "Fixed query positions in world coordinates.")
            .of(POINTS_TY)
            .unit("m"),
        REGION.keyword(),
    ],
    &[],
)
.returns(JSON_TY)
.errors(&["invalid_input", "unknown_part"]);

pub(super) fn run_nearest(args: &Args<'_>) -> Result<Out, Error> {
    let mesh = part(args.character("character")?, args.str("path")?)?;
    let points = args.f32("points")?.rows("points")?;
    let result = kata_anatomy::nearest::measure(mesh, points, args.str_opt("region")?).map_err(input)?;
    Ok(Out::json(&result))
}
