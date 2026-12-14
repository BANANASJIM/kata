use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Args, Error, Out, input, part};
use kata_anatomy::contours::Planes;
use kata_model::{JSON_TY, OpSpec, Ty};

pub const SPEC: OpSpec = op(
    "surface_contours",
    "Trace parallel bind mesh cuts on CUDA. Returns {device, normal, rows} with normalized normal \
     and one {offset_m, contours} per input offset in order. Each contour has points_m, matching \
     address anchors, length_m, closed and signed_area_m2 (null for an open path). Closed paths omit \
     the repeated first point. Outward winding gives positive outer area along the normal. Joins \
     require two opposite crossings of the same indexed edge. Seams, branches and winding breaks \
     stay open. On-plane vertices count as positive. Skip coplanar faces and isolated points.",
    &[
        CHARACTER,
        PATH,
        param(
            "plane",
            "{origin, normal, offsets_m, optional region}. Signed offsets along the plane normal in metres.",
        )
        .of(Ty::Object("ContourPlanes"))
        .unit("m"),
    ],
    &[],
)
.returns(JSON_TY)
.errors(&["invalid_input", "unknown_part"]);

pub fn run_contours(args: &Args<'_>) -> Result<Out, Error> {
    let mesh = part(args.character("character")?, args.str("path")?)?;
    let plane: Planes = args.json("plane")?;
    Ok(Out::json(&plane.contours(mesh).map_err(input)?))
}
