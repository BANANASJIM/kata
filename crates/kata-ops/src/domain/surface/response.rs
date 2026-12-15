use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Arg, Args, Array, Error, Out, input, part};
use kata_anatomy::response::{Sample, project};
use kata_model::{JSON_TY, OpSpec, Param, Ty};
use serde_json::json;

pub(super) const MOTIONS: Param = param(
    "motions",
    "One or more XYZ displacement fields in the part's point order.",
)
.of(Ty::Array("float32", &["N", "3", "C"]))
.unit("m per control unit");

pub(super) const SPEC: OpSpec = op(
    "surface_response",
    "Project point motions onto scalar measurements on CUDA. Supply surface_spans endpoints, \
     surface_nearest or surface_rays hits, or custom {anchor, gradient} records from this topology. \
     Interpolate XYZ at the triangle anchor, subtract query motion if supplied and dot the relative \
     displacement with the gradient. Returns (response, report) \
     in sample and column order. For anatomy_basis pass basis[:, :, 1:] on the posed sample topology. \
     The response is local to the measured face. Remeasure when visibility or active edges change.",
    &[
        CHARACTER,
        PATH,
        param("samples", "Nonempty list of hits. Flatten layers and omit misses.")
            .of(Ty::List(&Ty::Object("SurfaceSample"))),
        MOTIONS,
        param(
            "query_motions",
            "XYZ motion per sample in the same control columns, e.g. moving bone probes or fixed-direction ray origins.",
        )
        .of(Ty::Array("float32", &["S", "3", "C"]))
        .unit("m per control unit")
        .keyword()
        .optional(),
    ],
    &[],
)
.returns(Ty::Tuple(&[Ty::Array("float32", &["S", "C"]), JSON_TY]))
.errors(&["invalid_input", "unknown_part"]);

pub(super) fn run_response(args: &Args<'_>) -> Result<Out, Error> {
    let mesh = part(args.character("character")?, args.str("path")?)?;
    let samples: Vec<Sample> = args.json("samples")?;
    let (columns, fields) = motions(args, mesh.positions.len())?;
    let queries = match args.get("query_motions") {
        Arg::None => None,
        Arg::F32(q) if q.shape == [samples.len(), 3, columns] => Some(q.values.as_slice()),
        _ => return Err(input("query_motions needs shape (S,3,C) matching samples and motions")),
    };
    let (device, values) = project(mesh, &samples, fields, columns, queries).map_err(input)?;
    Ok(Out::Tuple(vec![
        Out::F32(Array {
            shape: vec![samples.len(), columns],
            values,
        }),
        Out::json(&json!({"device":device,"samples":samples.len(),"columns":columns})),
    ]))
}

pub(super) fn motions<'a>(args: &'a Args<'_>, points: usize) -> Result<(usize, &'a [f32]), Error> {
    let motions = args.f32("motions")?;
    let &[n, 3, columns] = motions.shape.as_slice() else {
        return Err(input("motions needs shape (N,3,C)"));
    };
    if n != points {
        return Err(input("motions needs one row per point"));
    }
    Ok((columns, &motions.values))
}
