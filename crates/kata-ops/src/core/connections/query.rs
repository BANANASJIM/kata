use super::{
    binding,
    frozen::Holds,
    trace::{Sites, Trace},
};
use crate::recipe::edit::rows_by_id;
use crate::recipe::replay;
use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Args, Error, Out, input, parse, part};
use kata_model::{JSON_TY, OpSpec, PartTree, SemanticPath, Step, Ty};
use serde_json::{Value, json};
use std::collections::BTreeSet;

pub const QUERY: OpSpec = op(
    "connections",
    "Find surface connections from either the driven part or its support. Each row in connections \
     gives the driven path, step, stable id on that path, support, source, paused and point count. \
     Check missing_support on paused rows. To undo a removal use the character from before removal. \
     frozen_count counts points blocked on this route by a freeze or a kept output when the support moves. \
     frozen_by names the steps. Another connection can still move the point. \
     Pass path and id to edit_connection for explicit links. Released ids appear in detached. Optional coverage lists cover sites by support, groups lists layouts and follow gives the object policy. \
     relations lists the meets on path, which apply after it follows its supports. others lists the other systems that touch path or read it: a bound layer (driver), anchors recorded on an attached surface (recorded: true; deforming the surface does not move path), rigid attachments to a joint, and every joint pose that moves path directly (joint or skin, host step, latest). warnings says when path's active connections or cover and a layer both move it.",
    &[
        CHARACTER,
        PATH,
        param("details", "Include point_ids, final positions_m, oriented support_ids, faces (triangle rows), \
            bary and surface targets_m, in matching order. These are triangle locations on the current surface before offsets. \
            Inspect frozen for blocked IDs and problem for unresolved links. Coverage includes fixed, suppressed (an explicit link takes precedence) \
            and lost ID lists. Unresolved positions, support IDs or targets are null.")
            .of(Ty::Bool).keyword().or("False"),
        param("point_ids", "Trace only these stable driven IDs on path to their saved supports. Implies details. \
            Counts refer to selected sites. uncaptured lists selected IDs without a link or cover site, even if they move indirectly.")
            .of(Ty::List(&Ty::Int)).unit("point ID").keyword().optional(),
    ],
    &[],
)
.returns(JSON_TY)
.errors(&["invalid_input", "unknown_part"])
.examples(&[
    "rows = kata.connections(ch, support, details=True)['connections']\nrow = rows[0]\ntrial = kata.edit_connection(ch, row['path'], {'id': row['id'], 'paused': True}, dry_run='exact')",
]);

pub(super) fn memberships<'a>(
    tree: &'a PartTree,
    path: &'a str,
) -> impl Iterator<Item = (&'a SemanticPath, String, &'a Step, &'a Value)> {
    tree.parts.iter().flat_map(move |(driver, mesh)| {
        mesh.recipe.iter().enumerate().filter_map(move |(i, step)| {
            let members = if step.stash.get("transform").is_some() {
                &step.stash["members"]
            } else if step.reads.is_empty() && replay::members::is_layout(step) {
                &step.stash
            } else {
                return None;
            };
            members
                .as_array()?
                .iter()
                .any(|m| m == path)
                .then(|| (driver, step.name(i), step.as_ref(), members))
        })
    })
}

fn groups(tree: &PartTree, path: &str) -> Vec<Value> {
    memberships(tree, path)
        .map(|(driver, name, step, members)| {
            let mut group = json!({"driver":driver, "step":name, "members":members});
            if replay::members::is_layout(step) {
                group["segments"] = step.params["layout"]["segments"].clone();
            }
            group
        })
        .collect()
}

pub fn run_query(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let path = args.str("path")?;
    let source = part(tree, path)?;
    let key = parse(path)?;
    let selection: Option<BTreeSet<u64>> = args.json_opt("point_ids")?;
    if let Some(ids) = &selection {
        let rows = rows_by_id(source);
        if let Some(id) = ids.iter().find(|id| !rows.contains_key(id)) {
            return Err(input(format!(
                "no point ID {id} on {path}. Select from character.part(path).point_ids"
            )));
        }
    }
    let details = args.json::<bool>("details")? || selection.is_some();
    let mut detached = Vec::new();
    let mut connections = Vec::new();
    let mut coverage = Vec::new();
    for (driven, mesh) in &tree.parts {
        if selection.is_some() && driven != &key {
            continue;
        }
        let trace = Trace::new(tree, driven, details);
        coverage.extend(super::cover::list(&trace, driven, &key, selection.as_ref())?);
        let Some((index, step, adapter)) = binding(mesh) else {
            continue;
        };
        if driven != &key
            && !replay::reads(step).contains(&key)
            && !step.params["connections"]
                .as_array()
                .is_some_and(|rows| rows.iter().any(|r| r["support"] == path))
        {
            continue;
        }
        let saved = (adapter.load)(&step.stash).map_err(input)?;
        if driven == &key {
            detached = saved.detached();
        }
        let holds = Holds::new(mesh, index)?;
        for (mut row, ids) in saved.selected(selection.as_ref()) {
            if driven != &key && row["support"] != path {
                continue;
            }
            row["path"] = json!(driven);
            row["step"] = json!(step.name(index));
            holds.describe(&mut row, ids.iter().copied(), details);
            trace.describe(&mut row, Sites::Links(&saved, &ids))?;
            connections.push(row);
        }
    }
    let mut result = json!({"connections":connections,"detached":detached});
    let meets = relations(source, selection.as_ref());
    if !meets.is_empty() {
        result["relations"] = json!(meets);
    }
    let picked = selection.as_ref().map(BTreeSet::len);
    let chosen = selection.clone();
    if let Some(mut ids) = selection {
        let captured = connections
            .iter()
            .chain(&coverage)
            .flat_map(|row| row["point_ids"].as_array().into_iter().flatten())
            .filter_map(Value::as_u64);
        for id in captured {
            ids.remove(&id);
        }
        result["uncaptured"] = json!(ids);
    }
    if !coverage.is_empty() {
        result["coverage"] = json!(coverage);
    }
    let mut others = super::drivers::rows(tree, &key);
    if let Some(picked) = picked {
        for row in others
            .iter_mut()
            .filter(|r| r["path"] == path && r.get("count").is_some())
        {
            row["count"] = json!(picked);
        }
    }
    if !others.is_empty() {
        result["others"] = json!(others);
    }
    let stacked = super::drivers::stacked(tree, &key, chosen.as_ref());
    if !stacked.is_empty() {
        result["warnings"] = json!(stacked);
    }
    let groups = groups(tree, path);
    if !groups.is_empty() {
        result["groups"] = json!(groups);
    }
    if let Some(step) = source.step(super::follow::SPEC.name) {
        result["follow"] = step.params.clone();
    }
    if let Some(steps) = source.recipe.first().and_then(|s| s.stash.get("suspended")) {
        result["suspended"] = steps.clone();
    }
    Ok(Out::json(&result))
}

/// The meets on the part, or those that use one of the selected points.
fn relations(source: &kata_model::Mesh, selection: Option<&BTreeSet<u64>>) -> Vec<Value> {
    let Some(meets) = binding(source).and_then(|(_, step, _)| step.params.get("meets")) else {
        return Vec::new();
    };
    meets
        .as_array()
        .into_iter()
        .flatten()
        .map(|m| {
            let mut row = m.clone();
            row["kind"] = json!("meet");
            row
        })
        .filter(|row| {
            selection.is_none_or(|ids| {
                ["a", "b"]
                    .iter()
                    .flat_map(|k| row[k].as_array().into_iter().flatten())
                    .any(|id| id.as_u64().is_some_and(|id| ids.contains(&id)))
            })
        })
        .collect()
}
