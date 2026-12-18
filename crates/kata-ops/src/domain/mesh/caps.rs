//! Open the caps whose edges discrete-shell bending cannot hinge, with geometry-central's edge flip.
use kata_anatomy::objects::rest_rows;
use kata_kernel::resample::{Stencil, resample};
use kata_lib::topology::hinge_faults;
use kata_model::{JSON_TY, Mesh, OpSpec, Ty};
use serde_json::{Value, json};

use crate::spec::{op, param};
use crate::{Args, Error, Out, input};

pub const SPEC: OpSpec = op(
    "flip_caps",
    "Flip outer edges of caps, inside points with three faces (a triangle split at a middle point), with \
     geometry-central's edge flip, in rounds until none is left or the caps left repeat. soft_solve refuses \
     bending_nm on a part with caps, because Stark's bending cannot hinge their outer edges. A cap takes the flip \
     that leaves no inside point with three faces if it can, then the one whose two new faces have the largest \
     smallest angle; never a boundary edge, one that would repeat an edge, one that turns a new face against the old \
     pair or one that folds the new edge past a right angle. Faces are judged on soft_rest_m when the part has it, \
     else on positions. Rows, point IDs and face numbers and IDs stay; only the corners of the flipped faces change, \
     and a landmark on one moves to the closest point on it. Seam copies are separate points here, so an edge along \
     a seam counts as boundary. Returns the part and a report: caps (point IDs at the start), flips [{cap, removed, \
     added, faces}] in order with edges as point ID pairs and face numbers, kept (caps left; split or move points \
     there by hand), finished (none left), faces (every changed face number) and hinge_faults (edges bending still \
     cannot hinge)",
    &[param("part", "a manifold triangle part").of(Ty::Value("Part"))],
    &["<part>/*"],
)
.returns(Ty::Tuple(&[Ty::Value("Part"), JSON_TY]))
.errors(&["invalid_input"]);

pub fn run(args: &Args<'_>) -> Result<Out, Error> {
    let (part, report) = flip_caps(args.part("part")?)?;
    Ok(Out::Tuple(vec![Out::Part(Box::new(part)), Out::json(&report)]))
}

pub fn flip_caps(part: &Mesh) -> Result<(Mesh, Value), Error> {
    if part
        .polygon_sizes
        .as_ref()
        .is_some_and(|sizes| sizes.iter().any(|&n| n != 3))
    {
        return Err(input("flip_caps needs a triangle part"));
    }
    let judged: Vec<[f64; 3]> = rest_rows(part).map_or_else(
        || part.positions.iter().map(|p| p.map(f64::from)).collect(),
        |rest| rest.as_chunks::<3>().0.iter().map(|p| p.map(f64::from)).collect(),
    );
    let flipped = kata_geodesic::flip_caps(&judged, &part.indices).map_err(input)?;
    let sorted = |mut t: [u32; 3]| {
        t.sort_unstable();
        t
    };
    let mut faces = Vec::new();
    let triangles: Vec<[u32; 3]> = part
        .indices
        .iter()
        .zip(flipped.triangles)
        .enumerate()
        .map(|(i, (&old, new))| {
            if sorted(old) == sorted(new) {
                return old;
            }
            faces.push(i);
            new
        })
        .collect();
    let rows: Vec<u32> = (0..).take(part.positions.len()).collect();
    let mesh = resample(part, &Stencil::select(part, &rows, triangles.into()))
        .map_err(input)?
        .mesh;
    let ids = part.point_keys();
    let id = |i: &u32| ids[*i as usize];
    let flips: Vec<Value> = flipped
        .flips
        .iter()
        .map(|f| {
            json!({"cap": id(&f.cap), "removed": f.removed.map(|i| id(&i)), "added": f.added.map(|i| id(&i)), "faces": f.faces})
        })
        .collect();
    let report = json!({
        "caps": flipped.found.iter().map(id).collect::<Vec<_>>(),
        "flips": flips,
        "kept": flipped.left.iter().map(id).collect::<Vec<_>>(),
        "finished": flipped.left.is_empty(),
        "faces": faces,
        "hinge_faults": hinge_faults(&mesh.indices).len(),
    });
    Ok((mesh, report))
}
