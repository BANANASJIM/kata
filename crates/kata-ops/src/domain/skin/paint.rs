use super::samples::{candidates, finish};
use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Args, Error, Out, input, part, recipe};
use kata_kernel::weights::{INFLUENCES, pack_row};
use kata_model::{EDIT_TY, OpSpec, Ty};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

pub const SPEC: OpSpec = op(
    "skin_paint",
    "Replace selected weight rows by stable point ID, including every seam copy. Normalizes the supplied weights. \
     Replays after upstream fitting. Missing point IDs are errors.",
    &[
        CHARACTER,
        PATH,
        param(
            "rows",
            "Each row has point and weights, a map of up to four joint names to weights.",
        )
        .of(Ty::List(&Ty::Object("PaintRow"))),
    ],
    &["{path}/joints", "{path}/weights", "{path}/recipe"],
)
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part"]);

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Row {
    point: u64,
    weights: BTreeMap<String, f32>,
}

pub fn run_paint(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let path = args.str("path")?;
    let rows: Vec<Row> = args.json("rows")?;
    let mut mesh = part(tree, path)?.clone();
    let ids = recipe::edit::rows_by_id(&mesh);
    let (Some(joints), Some(weights)) = (&mut mesh.joints, &mut mesh.weights) else {
        return Err(input("paint requires an existing skin"));
    };
    let mut seen = BTreeSet::new();
    for row in &rows {
        let key = row.point;
        let copies = ids.get(&key).ok_or_else(|| input(format!("missing point {key}")))?;
        let values = &row.weights;
        if !seen.insert(key)
            || values.len() > INFLUENCES
            || values.values().any(|w| *w < 0.)
            || values.values().sum::<f32>() <= 0.
        {
            return Err(input(format!(
                "supply each point once with up to {INFLUENCES} nonnegative weights and a positive sum: {key}"
            )));
        }
        let names: Vec<_> = values.keys().cloned().collect();
        let indices = candidates(tree, &names)?;
        let packed = pack_row(indices.into_iter().zip(values.values().copied()), INFLUENCES).map_err(input)?;
        for &i in copies {
            Arc::make_mut(joints)[i] = packed.joints;
            Arc::make_mut(weights)[i] = packed.weights;
        }
    }
    finish(
        tree,
        path,
        SPEC.name,
        mesh,
        json!({"path":path,"rows":rows}),
        std::convert::identity,
    )
}
