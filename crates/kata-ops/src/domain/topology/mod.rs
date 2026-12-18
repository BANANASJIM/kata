//! Polygon edits address rows in the input and return persistent point and face IDs.
#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::many_single_char_names
)]
mod adapt;
mod bridge;
mod guide;
mod inspect;
mod plan;
mod rotate;
mod row;
mod strip;

use crate::recipe::{
    append,
    edit::checkpoint,
    replay::{Ran, Replay},
};
use crate::spec::{op, param};
use crate::{Args, Error, Out, input, typed};
use kata_lib::subd;
use kata_model::{JSON_TY, Mesh, OpSpec, Param, PartTree, SemanticPath, Step, Ty};
use plan::{Edge, Plan};
use serde::Deserialize;
use serde_json::{Value, json};

const PART: Ty = Ty::Value("Part");
const CAGE: Param = param("cage", "Manifold polygon Part. Use input vertex and polygon indices.").of(PART);
const METRICS: OpSpec = op(
    "cage_topology",
    "Boundary loops with point IDs, clean ring counts, interior poles, triangle fans and area-weighted quad ratio.",
    &[CAGE],
    &[],
)
.returns(JSON_TY)
.errors(&["invalid_input"]);

fn run_metrics(args: &Args<'_>) -> Result<Out, Error> {
    let mesh = args.part("cage")?;
    subd::validate_cage(mesh).map_err(input)?;
    Ok(Out::json(&inspect::metrics(mesh)))
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum Action {
    RingInsert {
        edge: Edge,
        fraction: f32,
    },
    RingRemove {
        vertices: Vec<u32>,
        closed: bool,
    },
    Resample {
        vertices: Vec<u32>,
        closed: bool,
        count: usize,
    },
    RingResample {
        vertices: Vec<u32>,
        count: usize,
        transition: Option<usize>,
    },
    Densify {
        edges: Vec<Edge>,
        #[serde(default)]
        stops: Vec<usize>,
    },
    Reroute {
        edge: Edge,
        to: u32,
    },
    PoleMove {
        pole: u32,
        toward: u32,
    },
    RollIn {
        vertices: Vec<u32>,
        offsets: Vec<Vec<[f32; 3]>>,
        region: Option<String>,
    },
    PatchReplace {
        polygons: Vec<usize>,
        positions: Vec<[f32; 3]>,
        faces: Vec<Vec<u32>>,
    },
    SurfaceLayer {
        polygons: Vec<usize>,
        offset: [f32; 3],
        region: String,
    },
    Crease {
        #[serde(default)]
        edges: Vec<[usize; 2]>,
        #[serde(default)]
        vertices: Vec<usize>,
        sharpness: f32,
    },
}

fn change(mesh: &Mesh, name: &str, raw: &Value) -> Result<(Mesh, Value), Error> {
    let action: Action = typed("edit", &json!({(name):raw}))?;
    subd::validate_cage(mesh).map_err(input)?;
    let (out, mut report) = build(mesh, name, action).map_err(|e| input(e).suggest("kata.cage_topology(cage)"))?;
    subd::validate_cage(&out).map_err(input)?;
    report["before"] = inspect::metrics(mesh);
    report["after"] = inspect::metrics(&out);
    Ok((out, report))
}

fn replay(tree: &PartTree, path: &SemanticPath, step: &Step) -> Result<Ran, Error> {
    let (mesh, notes) = change(&tree.parts[path], &step.op, &step.params["edit"])?;
    Ok(Ran {
        mesh,
        notes,
        params: None,
    })
}

fn apply(mesh: &Mesh, name: &str, raw: &Value) -> Result<(Mesh, Value), Error> {
    let (mut out, report) = change(mesh, name, raw)?;
    checkpoint(&mut out.recipe, mesh);
    append(&mut out, name, json!({"edit":raw}));
    Ok((out, report))
}

fn build(mesh: &Mesh, name: &str, action: Action) -> Result<(Mesh, Value), String> {
    let mut p = Plan::new(mesh, name);
    match action {
        Action::RingInsert { edge, fraction } => strip::insert(&mut p, &[edge], fraction, &[])?,
        Action::RingRemove { vertices, closed } => strip::remove(&mut p, &vertices, closed)?,
        Action::Resample {
            vertices,
            closed,
            count,
        } => row::resample(&mut p, &vertices, count, closed, None)?,
        Action::RingResample {
            vertices,
            count,
            transition,
        } => row::resample(&mut p, &vertices, count, true, transition)?,
        Action::Densify { edges, stops } => strip::insert(&mut p, &edges, 0.5, &stops)?,
        Action::Reroute { edge, to } => rotate::reroute(&mut p, edge, to)?,
        Action::PoleMove { pole, toward } => rotate::move_pole(&mut p, pole, toward)?,
        Action::RollIn {
            vertices,
            offsets,
            region,
        } => {
            p.region = region;
            strip::roll(&mut p, &vertices, &offsets)?;
        }
        Action::PatchReplace {
            polygons,
            positions,
            faces,
        } => bridge::replace(&mut p, &polygons, &positions, &faces)?,
        Action::SurfaceLayer {
            polygons,
            offset,
            region,
        } => {
            p.region = Some(region);
            bridge::layer(&mut p, &polygons, offset)?;
        }
        Action::Crease {
            edges,
            vertices,
            sharpness,
        } => {
            if edges.is_empty() && vertices.is_empty() {
                return Err("select crease edges or corners".into());
            }
            for &e in &edges {
                p.incident(e.map(|v| v as u32))?;
            }
            return Ok((subd::crease::set_crease(mesh, &edges, &vertices, sharpness)?, json!({})));
        }
    }
    p.finish()
}

fn edit(args: &Args<'_>, spec: &OpSpec) -> Result<Out, Error> {
    let (mesh, report) = apply(args.part("cage")?, spec.name, &args.json("edit")?)?;
    Ok(Out::Tuple(vec![Out::Part(Box::new(mesh)), Out::json(&report)]))
}

macro_rules! operation {
    ($spec:ident,$handler:ident,$name:literal,$summary:literal,$schema:literal) => {
        const $spec: OpSpec = op(
            $name,
            concat!(
                $summary,
                " Returns a cage and topology report with before and after metrics."
            ),
            &[CAGE, param("edit", $schema).of(Ty::Object("TopologyEdit"))],
            &["<cage>/*"],
        )
        .returns(Ty::Tuple(&[PART, JSON_TY]))
        .errors(&["invalid_input"]);
        fn $handler(args: &Args<'_>) -> Result<Out, Error> {
            edit(args, &$spec)
        }
    };
}

operation!(
    INSERT,
    run_insert,
    "ring_insert",
    "Cut a whole quad strip across a directed seed edge.",
    "{edge: [from,to], fraction: strictly between zero and one}. splits lists the new edge chains."
);
operation!(
    REMOVE,
    run_remove,
    "ring_remove",
    "Dissolve an interior row between two quad strips.",
    "{vertices: ordered row, closed: bool}. Omit repeated endpoint. remap gives surviving indices or null."
);
operation!(
    RESAMPLE,
    run_resample,
    "resample",
    "Redistribute a row by arc length and bridge its fixed neighbors with the fewest triangles.",
    "{vertices: ordered row, closed: bool, count: new vertex count}. Stay inside one UV island. Omit repeated endpoint."
);
operation!(
    RING,
    run_ring,
    "ring_resample",
    "Redistribute a closed loop with optional all-quad transitions.",
    "{vertices: ordered loop, count: new vertex count, transition: optional edge index on the shorter ring for a two-edge count difference}. Omit repeated endpoint."
);
operation!(
    DENSIFY,
    run_densify,
    "densify",
    "Bisect parallel quad strips or end triple cuts in four-quad transitions.",
    "{edges: seed pairs, stops: optional terminal polygon indices}. One seed per strip. A nonempty stops list selects thirds."
);
operation!(
    REROUTE,
    run_reroute,
    "reroute",
    "Rotate the common edge of two quads or two triangles.",
    "{edge: vertex pair, to: vertex for the new diagonal}."
);
operation!(
    MOVE,
    run_move,
    "pole_move",
    "Transfer an irregular valence by one quad rotation.",
    "{pole: vertex with three or five neighbors, toward: adjacent regular vertex}. Inspect the other two affected vertices."
);
operation!(
    ROLL,
    run_roll,
    "roll_in",
    "Turn a boundary into a continuous inset wall.",
    "{vertices: ordered boundary without repeated endpoint, offsets: rows of XYZ vectors in meters from the input rim, region: optional new name}. Give one vector or one per vertex per row."
);
operation!(
    PATCH,
    run_patch,
    "patch_replace",
    "Replace a disk with an inset polygon patch, bridging unequal borders by dynamic programming.",
    "{polygons: indices to cut out, positions: template XYZ in meters, faces: lists of local indices}. Match winding and keep the cut inside one UV island."
);
operation!(
    LAYER,
    run_layer,
    "surface_layer",
    "Give selected polygons an independently fitted second surface.",
    "{polygons: indices, offset: XYZ meters, region: new name for the copy}. copies lists [old,new] vertex pairs."
);
operation!(
    CREASE,
    run_crease,
    "crease",
    "Set semi-sharp edges and corners with uniform decay per subdivision level.",
    "{edges: vertex pairs, vertices: corners, sharpness: subdivision steps}. Supply either or both lists. Zero clears the selection."
);

pub const DOMAIN: crate::Domain = crate::Domain {
    name: "topology",
    summary: "inspect and edit polygon cages with stable IDs and attribute transfer",
    replays: &[
        Replay::new(guide::BIND.name, guide::replay).parameters(guide::parameters),
        Replay::new(adapt::ADAPT.name, adapt::replay).takes(&["level", "normals"]),
        Replay::new(INSERT.name, replay).parameters(|_, _, _| {
            Ok(vec![crate::recipe::replay::Parameter {
                pointer: "/edit/fraction".into(),
                unit: "fraction",
            }])
        }),
        Replay::new(REMOVE.name, replay),
        Replay::new(RESAMPLE.name, replay),
        Replay::new(RING.name, replay),
        Replay::new(DENSIFY.name, replay),
        Replay::new(REROUTE.name, replay),
        Replay::new(MOVE.name, replay),
        Replay::new(ROLL.name, replay),
        Replay::new(PATCH.name, replay),
        Replay::new(LAYER.name, replay),
        Replay::new(CREASE.name, replay),
    ],
    ops: &[
        crate::Op::new(guide::BIND, guide::run_bind),
        crate::Op::new(adapt::ADAPT, adapt::run_adapt),
        crate::Op::new(METRICS, run_metrics),
        crate::Op::new(INSERT, run_insert),
        crate::Op::new(REMOVE, run_remove),
        crate::Op::new(RESAMPLE, run_resample),
        crate::Op::new(RING, run_ring),
        crate::Op::new(DENSIFY, run_densify),
        crate::Op::new(REROUTE, run_reroute),
        crate::Op::new(MOVE, run_move),
        crate::Op::new(ROLL, run_roll),
        crate::Op::new(PATCH, run_patch),
        crate::Op::new(LAYER, run_layer),
        crate::Op::new(CREASE, run_crease),
    ],
    data: &[],
};
