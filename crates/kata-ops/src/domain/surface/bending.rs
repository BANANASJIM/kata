use super::response::{MOTIONS, motions};
use crate::spec::{CHARACTER, PATH, op};
use crate::{Args, Array, Error, Out, input, part};
use kata_model::{JSON_TY, OpSpec, Ty};

pub(super) const SPEC: OpSpec = op(
    "surface_bending",
    "Measure displacement roughness on CUDA. Returns (G, {device, samples, area_m2}). For control      changes d, d.T @ G @ d is the integral of the squared cotangent Laplacian of the summed      motion, using barycentric vertex areas on the input triangles. Omit rows touching degenerate      triangles or edges with other than two incident faces. Separate vertex rows stay separate      across seams. A patch without interior samples contributes zero. Use as a quadratic      regularizer on displacements, independent of the original surface detail.",
    &[CHARACTER, PATH, MOTIONS],
    &[],
)
.returns(Ty::Tuple(&[Ty::Array("float32", &["C", "C"]), JSON_TY]))
.errors(&["invalid_input", "unknown_part"]);

pub(super) fn run_bending(args: &Args<'_>) -> Result<Out, Error> {
    let mesh = part(args.character("character")?, args.str("path")?)?;
    let (columns, fields) = motions(args, mesh.positions.len())?;
    let (values, coverage) = kata_anatomy::bending::gram(mesh, fields, columns).map_err(input)?;
    Ok(Out::Tuple(vec![
        Out::F32(Array {
            shape: vec![columns, columns],
            values,
        }),
        Out::json(&coverage),
    ]))
}
