use super::clearance::REGION;
use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Arg, Args, Error, Out, input, part};
use kata_model::{JSON_TY, OpSpec, POINTS_TY, Ty};

pub(super) const SPEC: OpSpec = op(
    "surface_nearest",
    "Project world points onto a bind surface on CUDA. Returns {device, hits} in point order. \
     Each hit gives unsigned distance_m, anchor for address, geometric normal and gradient for \
     surface_response. Gradient points from the query to the closest point and is zero at zero \
     distance. Ignore zero-area triangles. An empty selection gives null hits. Exact ties use \
     selection order. Supply normals and min_cos together to search only compatible triangles, \
     returning null where none qualify. Check visibility separately before using a partial reference.",
    &[
        CHARACTER,
        PATH,
        param("points", "Fixed query positions in world coordinates.")
            .of(POINTS_TY)
            .unit("m"),
        REGION.keyword(),
        param("normals", "One nonzero world normal per point. Magnitudes are ignored.")
            .of(POINTS_TY)
            .unit("dimensionless")
            .keyword()
            .optional(),
        param(
            "min_cos",
            "Minimum cosine in [-1, 1] between query and oriented triangle normals.",
        )
        .of(Ty::Float)
        .unit("dimensionless")
        .keyword()
        .optional(),
    ],
    &[],
)
.returns(JSON_TY)
.errors(&["invalid_input", "unknown_part"]);

pub(super) fn run_nearest(args: &Args<'_>) -> Result<Out, Error> {
    let mesh = part(args.character("character")?, args.str("path")?)?;
    let points = args.f32("points")?.rows("points")?;
    let filter = match (args.get("normals"), args.get("min_cos")) {
        (Arg::None, Arg::None) => None,
        (Arg::F32(normals), Arg::Float(cos)) => Some((normals.rows("normals")?, *cos)),
        _ => return Err(input("supply normals and min_cos together")),
    };
    let result = kata_anatomy::nearest::measure(mesh, points, args.str_opt("region")?, filter).map_err(input)?;
    Ok(Out::json(&result))
}
