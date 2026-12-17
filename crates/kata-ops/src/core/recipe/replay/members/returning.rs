//! Preserve the place of a removed member, never its mesh or a second copy of
//! the group's settings. A copied step number alone does not identify a group.
use super::{is_layout, write_group};
use crate::{Error, typed};
use kata_model::{Mesh, PartTree, SemanticPath, Step};
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::BTreeSet;

#[derive(Serialize, Deserialize)]
struct Slot {
    fingerprint: String,
    lists: Vec<(String, usize)>,
}

fn fingerprint(path: &SemanticPath, mesh: &Mesh) -> String {
    let mut tree = PartTree::default();
    tree.parts.insert(path.clone(), mesh.clone());
    crate::core::diff::fingerprint(&tree)
}

pub(super) fn remember(root: &mut Step, path: &SemanticPath, mesh: &Mesh) {
    let mut lists = Vec::new();
    let mut remember = |key: String| {
        if let Some(index) = root
            .params
            .pointer(&key)
            .and_then(|v| v.as_array())
            .and_then(|a| a.iter().position(|v| v == path.as_str()))
        {
            lists.push((key, index));
        }
    };
    if is_layout(root) {
        for (i, _) in root.params["layout"]["segments"]
            .as_array()
            .into_iter()
            .flatten()
            .enumerate()
        {
            remember(format!("/layout/segments/{i}/parts"));
        }
    } else if root.op == crate::recipe::JOINT_POSE {
        remember("/skin".into());
        for key in root.params["objects"]
            .as_object()
            .into_iter()
            .flat_map(serde_json::Map::keys)
        {
            remember(format!("/objects/{}", super::super::escape(key)));
        }
    } else {
        remember("/field/parts".into());
        remember("/field/fixed".into());
        for (i, _) in root.params["field"]["terms"]
            .as_array()
            .into_iter()
            .flatten()
            .enumerate()
        {
            remember(format!("/field/terms/{i}/parts"));
        }
    }
    root.departed.insert(
        path.clone(),
        json!(Slot {
            fingerprint: fingerprint(path, mesh),
            lists
        }),
    );
}

/// Reattach only an original part to a surviving group that recorded its departure.
/// A different sample or an unrelated character enters as independent geometry.
pub fn rejoin(tree: &PartTree, path: &SemanticPath, mesh: &Mesh) -> Result<Option<PartTree>, Error> {
    let mut result = tree.clone();
    result.parts.insert(path.clone(), mesh.clone());
    let signature = fingerprint(path, mesh);
    for member in mesh
        .recipe
        .iter()
        .filter(|s| is_layout(s) || s.stash.get("transform").is_some())
    {
        // A single direct part already carries its complete pose and has
        // no surviving peer on which to store a departure slot.
        if member.op == crate::recipe::JOINT_POSE
            && member.stash["members"] == json!([path])
            && member.reads.is_empty()
            && !tree
                .parts
                .values()
                .any(|m| m.recipe.iter().any(|s| super::same_group(member, s)))
        {
            continue;
        }
        let Some((owner, step)) = tree.parts.iter().find_map(|(p, m)| {
            let s = m
                .recipe
                .iter()
                .find(|s| super::same_group(member, s) && s.departed.contains_key(path))?;
            Some((p, s))
        }) else {
            return Ok(None);
        };
        let mut root = step.as_ref().clone();
        let slot: Slot = typed(
            "returning member",
            &root.departed.remove(path).expect("recorded member"),
        )?;
        if slot.fingerprint != signature {
            return Ok(None);
        }
        for (key, index) in slot.lists {
            let Some(list) = root.params.pointer_mut(&key).and_then(|v| v.as_array_mut()) else {
                return Ok(None);
            };
            list.insert(index.min(list.len()), json!(path));
        }
        let members = if is_layout(&root) {
            &mut root.stash
        } else {
            &mut root.stash["members"]
        };
        let mut paths: BTreeSet<SemanticPath> = typed("members", members)?;
        paths.insert(path.clone());
        *members = json!(paths);
        let driver = if member.reads.is_empty() { path } else { owner };
        write_group(&mut result, paths, &root, driver)?;
    }
    Ok(Some(result))
}
