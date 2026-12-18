//! Open the caps whose edges discrete-shell bending cannot hinge, with geometry-central's edge flip.
use kata_kernel::resample::{Stencil, resample};
use kata_lib::topology::hinge_faults;
use kata_model::{JSON_TY, Mesh, OpSpec, Ty};
use serde_json::{Value, json};

use crate::spec::{op, param};
use crate::{Args, Error, Out, input};

pub const SPEC: OpSpec = op(
    "flip_caps",
    "Flip one outer edge of each cap, an inside point with three faces (a triangle split at a middle point), with \
     geometry-central's edge flip: the flip whose two new faces have the largest smallest angle, never a boundary \
     edge or one that would repeat an edge. soft_solve refuses bending_nm on a part with caps, because Stark's \
     bending cannot hinge their outer edges. Rows, point IDs and face numbers and IDs stay; only the corners of the \
     flipped faces change, and a landmark on one moves to the closest point on it. Seam copies are separate points \
     here, so an edge along a seam counts as boundary. Returns the part and a report: caps (point IDs), flips \
     [{cap, removed, added, faces}] with edges as point ID pairs and face numbers, opened (caps an earlier flip \
     already opened), kept (caps with no edge to flip), faces (every changed face number) and hinge_faults (edges \
     bending still cannot hinge)",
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
    let positions: Vec<[f64; 3]> = part.positions.iter().map(|p| p.map(f64::from)).collect();
    let flipped = kata_geodesic::flip_caps(&positions, &part.indices).map_err(input)?;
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
    let id = |i: u32| ids[i as usize];
    let edge = |e: [u32; 2]| e.map(id);
    let (mut caps, mut flips, mut opened, mut kept) = (vec![], vec![], vec![], vec![]);
    for cap in flipped.caps {
        match cap {
            kata_geodesic::Cap::Flipped {
                centre,
                removed,
                added,
                faces,
            } => {
                caps.push(id(centre));
                flips.push(json!({"cap": id(centre), "removed": edge(removed), "added": edge(added), "faces": faces}));
            }
            kata_geodesic::Cap::Opened { centre } => {
                caps.push(id(centre));
                opened.push(id(centre));
            }
            kata_geodesic::Cap::Kept { centre } => {
                caps.push(id(centre));
                kept.push(id(centre));
            }
        }
    }
    let left = hinge_faults(&mesh.indices).len();
    let report = json!({
        "caps": caps, "flips": flips, "opened": opened, "kept": kept, "faces": faces, "hinge_faults": left,
    });
    Ok((mesh, report))
}
