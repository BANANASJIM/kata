//! Sparse overrides of named columns. Never use a row from a different topology.
use std::collections::BTreeMap;

use kata_model::{Mesh, PartTree, SemanticPath, Step, element_id};
use serde::{Serialize, de::DeserializeOwned};
use serde_json::{Value, json};

use super::replay::Ran;
use crate::{Error, input, typed};

pub const FIELDS: &str = "fields";

pub(crate) fn topology(mesh: &Mesh) -> u64 {
    let faces = mesh.indices.iter().fold(0, |id, &[a, b, c]| {
        element_id(&[id, u64::from(a), u64::from(b), u64::from(c)])
    });
    element_id(&[element_id(&mesh.point_keys()), element_id(&mesh.face_keys()), faces])
}

fn morph_base(mesh: &Mesh) -> u64 {
    mesh.positions.iter().fold(0, |id, row| {
        let [x, y, z] = row.map(|v| u64::from(v.to_bits()));
        element_id(&[id, x, y, z])
    })
}

fn changes<'a, T: PartialEq + Serialize + 'a>(
    old: impl IntoIterator<Item = (&'a String, &'a T)>,
    new: impl IntoIterator<Item = (&'a String, &'a T)>,
) -> Value {
    let old: BTreeMap<_, _> = old.into_iter().collect();
    let mut patch = serde_json::Map::new();
    for key in old.keys() {
        patch.insert((*key).clone(), Value::Null);
    }
    for (key, value) in new {
        if old.get(key) == Some(&value) {
            patch.shift_remove(key);
        } else {
            patch.insert(key.clone(), json!(value));
        }
    }
    Value::Object(patch)
}

/// The columns in which two meshes differ, by name, geometry first.
#[must_use]
pub fn differing(a: &Mesh, b: &Mesh) -> Vec<&'static str> {
    [
        ("positions", a.positions == b.positions),
        ("triangles", a.indices == b.indices),
        ("polygon_sizes", a.polygon_sizes == b.polygon_sizes),
        ("point_ids", a.point_keys() == b.point_keys()),
        ("face_ids", a.face_keys() == b.face_keys()),
        ("normals", a.normals == b.normals),
        ("uvs", a.uvs == b.uvs),
        ("joints", a.joints == b.joints),
        ("weights", a.weights == b.weights),
        ("attributes", a.attributes == b.attributes),
        ("morphs", a.morphs == b.morphs),
        ("regions", a.regions == b.regions),
        ("landmarks", a.landmarks == b.landmarks),
    ]
    .into_iter()
    .filter(|(_, same)| !same)
    .map(|(name, _)| name)
    .collect()
}

/// The columns a `fields` step can set over a mesh of the same topology.
pub const LOCAL: [&str; 8] = [
    "normals",
    "uvs",
    "joints",
    "weights",
    "attributes",
    "morphs",
    "regions",
    "landmarks",
];

#[must_use]
pub fn record(old: &Mesh, new: &Mesh, changed: &[&str]) -> Step {
    let mut step = Step::new(FIELDS, json!({"changed":changed}));
    if changed.contains(&"joints") || changed.contains(&"weights") {
        step.set_skin_override(new.joints.as_ref(), new.weights.as_ref());
    }
    for &field in changed {
        step.stash[field] = match field {
            "joints" | "weights" => continue,
            "attributes" => changes(&old.attributes, &new.attributes),
            "landmarks" => changes(&old.landmarks, &new.landmarks),
            "regions" => changes(&old.regions, &new.regions),
            "uvs" => json!(new.uvs),
            "normals" => json!(new.normals),
            "morphs" => changes(
                old.morphs.iter().map(|(k, v)| (k, v)),
                new.morphs.iter().map(|(k, v)| (k, v)),
            ),
            _ => unreachable!("local fields"),
        };
    }
    if changed.contains(&"morphs") {
        step.params["morph_base"] = json!(morph_base(old));
    }
    step.stash["topology"] = json!(topology(old));
    step
}

fn apply<T: DeserializeOwned>(map: &mut BTreeMap<String, T>, patch: &Value) -> Result<(), Error> {
    for (key, value) in typed::<BTreeMap<String, Option<T>>>("field changes", patch)? {
        if let Some(value) = value {
            map.insert(key, value);
        } else {
            map.remove(&key);
        }
    }
    Ok(())
}

pub fn run(tree: &PartTree, path: &SemanticPath, step: &Step) -> Result<Ran, Error> {
    let mut mesh = tree.parts[path].clone();
    let data = step
        .stash
        .as_object()
        .ok_or_else(|| input("fields needs saved changes"))?;
    if data.get("topology") != Some(&json!(topology(&mesh))) {
        let mut ran = Ran::from(mesh);
        let fields = step.params["changed"].to_string();
        ran.notes = json!({"blocked":format!("topology changed, skipped {fields}. Restore the original sampling or reapply these fields with Part.replace on the revised mesh")});
        return Ok(ran);
    }
    for (key, value) in data {
        match key.as_str() {
            "topology" => {}
            "skin" => {
                (mesh.joints, mesh.weights) = step.skin_override().map_err(input)?.unzip();
                mesh.validate().map_err(input)?;
                crate::validate::check_skin(path, &mesh, tree.skeleton.as_ref())?;
            }
            "attributes" => apply(&mut mesh.attributes, value)?,
            "landmarks" => apply(&mut mesh.landmarks, value)?,
            "regions" => apply(&mut mesh.regions, value)?,
            "uvs" => mesh.uvs = typed(key, value)?,
            "normals" => mesh.normals = typed(key, value)?,
            "morphs" => {
                let mut targets: BTreeMap<_, _> = mesh.morphs.iter().cloned().collect();
                apply(&mut targets, value)?;
                mesh.morphs = mesh
                    .morphs
                    .into_iter()
                    .filter_map(|(k, _)| targets.remove(&k).map(|v| (k, v)))
                    .collect();
                mesh.morphs.extend(targets);
            }
            _ => return Err(input(format!("unknown local field {key}"))),
        }
    }
    let mut ran = Ran::from(mesh);
    if let Some(base) = step.params["morph_base"].as_u64()
        && base != morph_base(&ran.mesh)
        && let Some(morphs) = data.get("morphs").and_then(Value::as_object)
    {
        let names: Vec<_> = morphs.keys().filter(|name| !morphs[*name].is_null()).collect();
        if !names.is_empty() {
            ran.notes = json!({"fixed_morph_offsets": names});
        }
    }
    Ok(ran)
}
