use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Args, Array, Error, Out, input, part};
use kata_anatomy::response::{Sample, project};
use kata_model::{JSON_TY, OpSpec, Ty};
use serde_json::json;

pub(super) const SPEC: OpSpec = op(
    "surface_response",
    "Project point motions onto scalar measurements on CUDA. Supply surface_spans endpoints, \
     surface_rays hits or custom {anchor, gradient} records from this topology. For each hit and \
     column, interpolate XYZ at the triangle anchor, then dot with gradient. Returns (response, report) \
     in sample and column order. For anatomy_basis pass basis[:, :, 1:] on the posed sample topology. \
     The response is local to the measured face. Remeasure when visibility or active edges change.",
    &[
        CHARACTER,
        PATH,
        param("samples", "Nonempty list of hits. Flatten layers and omit misses.")
            .of(Ty::List(&Ty::Object("SurfaceSample"))),
        param(
            "motions",
            "One or more XYZ displacement fields in the part's point order.",
        )
        .of(Ty::Array("float32", &["N", "3", "C"]))
        .unit("m per control unit"),
    ],
    &[],
)
.returns(Ty::Tuple(&[Ty::Array("float32", &["S", "C"]), JSON_TY]))
.errors(&["invalid_input", "unknown_part"]);

pub(super) fn run_response(args: &Args<'_>) -> Result<Out, Error> {
    let mesh = part(args.character("character")?, args.str("path")?)?;
    let samples: Vec<Sample> = args.json("samples")?;
    let motions = args.f32("motions")?;
    let &[n, 3, columns] = motions.shape.as_slice() else {
        return Err(input("motions needs shape (N,3,C)"));
    };
    if n != mesh.positions.len() {
        return Err(input("motions needs one row per point"));
    }
    let (device, values) = project(mesh, &samples, &motions.values, columns).map_err(input)?;
    Ok(Out::Tuple(vec![
        Out::F32(Array {
            shape: vec![samples.len(), columns],
            values,
        }),
        Out::json(&json!({"device":device,"samples":samples.len(),"columns":columns})),
    ]))
}
