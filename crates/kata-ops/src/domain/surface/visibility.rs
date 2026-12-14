use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Args, Array, Error, Out, input, part};
use kata_anatomy::visibility::{GRAZING, Views};
use kata_model::{JSON_TY, OpSpec, Ty};
use serde_json::json;

pub(super) const SPEC: OpSpec = op(
    "surface_visibility",
    "Test triangle anchors from V orthographic directions on CUDA. Returns (codes, report) in view \
     and sample order. Zero means visible. report.grazing marks a degenerate or edge-on sample \
     (absolute incidence cosine <= min_abs_cos). Otherwise the code is the nearest blocking triangle \
     from the sample towards the camera. Subtract the part's first_code to recover its triangle row. \
     The target itself blocks, except for the sampled triangle. Both sides block. Exact ties use \
     part then triangle order. Reuse anchors across poses with the same triangle order.",
    &[
        CHARACTER,
        PATH,
        param("faces", "Triangle rows on the target part, repeated rows allowed.")
            .of(Ty::Array("uint32", &["S"]))
            .unit("triangle index"),
        param(
            "barycentric",
            "One nonnegative weight triple per sample, summing to one.",
        )
        .of(Ty::Array("float32", &["S", "3"]))
        .unit("weight"),
        param(
            "views",
            "{directions: [XYZ, ...] from surface to eye, optional occluders: additional part paths, \
            optional min_abs_cos in [0,1] and offset_m >= 0 (both zero by default). Ray starts offset_m \
            towards the eye and includes hits at the start. Use a positive offset to ignore coincident surfaces.}",
        )
        .of(Ty::Object("SurfaceVisibility")),
    ],
    &[],
)
.returns(Ty::Tuple(&[Ty::Array("uint32", &["V", "S"]), JSON_TY]))
.errors(&["invalid_input", "unknown_part"]);

pub(super) fn run_visibility(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let path = args.str("path")?;
    let faces = args.u32("faces")?;
    if faces.shape.len() != 1 {
        return Err(input("faces needs shape (S,)"));
    }
    let weights = args.f32("barycentric")?.rows("barycentric")?;
    let views: Views = args.json("views")?;
    let mut meshes: Vec<&kata_model::Mesh> = Vec::new();
    let mut parts = Vec::new();
    let mut first = 1;
    for name in std::iter::once(path).chain(views.occluders.iter().map(String::as_str)) {
        let mesh = part(tree, name)?;
        if meshes.iter().any(|&m| std::ptr::eq(m, mesh)) {
            return Err(input("each part can appear only once in a visibility query"));
        }
        meshes.push(mesh);
        parts.push(json!({"path": name, "first_code": first, "triangles": mesh.indices.len()}));
        first += mesh.indices.len();
    }
    let (device, values) = views.measure(&meshes, &faces.values, weights).map_err(input)?;
    Ok(Out::Tuple(vec![
        Out::U32(Array {
            shape: vec![views.directions.len(), weights.len()],
            values,
        }),
        Out::json(&json!({"device": device, "parts": parts, "grazing": GRAZING})),
    ]))
}
