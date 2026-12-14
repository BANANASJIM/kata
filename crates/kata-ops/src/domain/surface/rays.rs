use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Args, Error, Out, input, part};
use kata_anatomy::rays::Rays;
use kata_model::{JSON_TY, OpSpec, Ty};

pub const SPEC: OpSpec = op(
    "surface_rays",
    "Cast two-sided rays against a bind mesh on CUDA. Returns {device, hits} in input order. \
     By default each ray returns null or the nearest {distance_m, anchor, normal, gradient}. \
     With all_hits=true each ray returns a list of all triangle hits at nonnegative distances, \
     nearest first. Exact ties follow selection order, including shared edges. Coplanar triangles \
     are skipped. The geometric normal follows winding. Pass anchor to address. Dot gradient \
     with a displacement interpolated at anchor to predict the change in distance along the fixed \
     ray. Remeasure after a face switch and check incidence near grazing hits.",
    &[
        CHARACTER,
        PATH,
        param("rays", "{origins_m: [XYZ, ...], directions: [XYZ, ...], optional region, optional all_hits: bool}. One nonzero direction per origin. Directions are normalized.")
        .of(Ty::Object("SurfaceRays")),
    ],
    &[],
)
.returns(JSON_TY)
.errors(&["invalid_input", "unknown_part"]);

pub fn run_rays(args: &Args<'_>) -> Result<Out, Error> {
    let mesh = part(args.character("character")?, args.str("path")?)?;
    let rays: Rays = args.json("rays")?;
    Ok(Out::json(&rays.measure(mesh).map_err(input)?))
}
