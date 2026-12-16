use std::collections::HashMap;

use super::{Connections, binding, supports};
use crate::recipe::edit::rows_by_id;
use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Args, Error, Out, input, parse, part, typed};
use kata_kernel::surface;
use kata_model::{Anchor, JSON_TY, Mesh, OpSpec, PartTree, Ty};
use serde_json::{Value, json};

pub const QUERY: OpSpec = op(
    "muscle_connections",
    "Find muscle or tendon connections from either the driven part or its support. Each row in connections \
     gives the driven path, step, stable id on that path, support, source, paused and point count. \
     Pass path and id to muscle_connection. Detached ids for this part appear separately in detached.",
    &[
        CHARACTER,
        PATH,
        param("details", "Include point_ids, final positions_m, oriented support_ids, faces (triangle rows), \
            bary and surface targets_m, in matching order. A problem identifies unresolved locations.")
            .of(Ty::Bool).keyword().or("False"),
    ],
    &[],
)
.returns(JSON_TY)
.errors(&["invalid_input", "unknown_part"])
.examples(&[
    "rows = kata.muscle_connections(ch, bone, details=True)['connections']\nrow = rows[0]\ntrial = kata.muscle_connection(ch, row['path'], {'id': row['id'], 'paused': True}, dry_run='exact')",
]);

fn locations(tree: &PartTree, mesh: &Mesh, lookup: &HashMap<u64, Vec<usize>>, row: &mut Value) -> Result<(), Error> {
    let ids: Vec<u64> = typed("point_ids", &row["point_ids"])?;
    let points = ids
        .iter()
        .map(|id| {
            let rows = lookup
                .get(id)
                .ok_or_else(|| input(format!("missing muscle point ID {id}")))?;
            Ok(mesh.positions[rows[0]])
        })
        .collect::<Result<Vec<_>, Error>>()?;
    row["positions_m"] = json!(points);
    let bone = part(tree, row["support"].as_str().expect("support path"))?;
    let keys = bone.point_keys();
    let faces: Vec<u32> = typed("faces", &row["faces"])?;
    let weights: Vec<[f32; 3]> = typed("bary", &row["bary"])?;
    let corners: Vec<[u64; 3]> = typed("support_ids", &row["support_ids"])?;
    let targets = faces
        .into_iter()
        .zip(weights)
        .zip(corners)
        .map(|((face, barycentric), ids)| {
            let (p, _) = surface::frame(bone, Anchor { face, barycentric }).map_err(input)?;
            if bone.indices[face as usize].map(|i| keys[i as usize]) != ids {
                return Err(input(format!("attachment face {face} changed topology")));
            }
            Ok(p.to_array())
        })
        .collect::<Result<Vec<_>, Error>>()?;
    row["targets_m"] = json!(targets);
    Ok(())
}

pub fn run_query(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let path = args.str("path")?;
    part(tree, path)?;
    let key = parse(path)?;
    let details = args.json("details")?;
    let mut detached = Vec::new();
    let mut connections = Vec::new();
    for (driven, mesh) in &tree.parts {
        let Some((index, step)) = binding(mesh) else { continue };
        if driven != &key && !supports(step, true).contains(&key) {
            continue;
        }
        let saved = Connections::load(&step.stash).map_err(input)?;
        if driven == &key {
            detached = saved.detached();
        }
        let lookup = details.then(|| rows_by_id(mesh));
        for mut row in saved.list(details) {
            if driven != &key && row["support"] != path {
                continue;
            }
            row["path"] = json!(driven);
            row["step"] = json!(step.name(index));
            if let Some(rows) = &lookup
                && let Err(problem) = locations(tree, mesh, rows, &mut row)
            {
                row["problem"] = json!(problem.to_string());
            }
            connections.push(row);
        }
    }
    Ok(Out::json(&json!({"connections":connections,"detached":detached})))
}
