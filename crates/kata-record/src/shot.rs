//! One version of a model as a viewer needs it: a glTF manifest and one data file per part.
use std::collections::BTreeMap;
use std::sync::Arc;

use kata_lib::gltf;
use kata_model::{Column, Mapping, Mesh, PartTree, Relations, SkinRows};
use serde_json::{Value, json};

use crate::hash;

pub struct Shot {
    /// The manifest's content hash, so equal pictures share a version.
    pub version: String,
    pub manifest: Vec<u8>,
    pub blobs: Vec<(String, Vec<u8>)>,
}

fn drawn(tree: &PartTree) -> PartTree {
    let mut tree = tree.clone();
    for mesh in tree.parts.values_mut() {
        mesh.polygon_sizes = None;
        mesh.point_ids = None;
        mesh.face_ids = None;
        mesh.attributes.clear();
        mesh.regions.clear();
        mesh.landmarks.clear();
        mesh.recipe.clear();
    }
    if let Some(skeleton) = &mut tree.skeleton {
        skeleton.bind_reference = None;
    }
    tree.relations = Relations::default();
    tree.mapping = Mapping::default();
    tree.standard = None;
    tree
}

fn accessors(mesh: &Value) -> impl Iterator<Item = usize> {
    let primitives = mesh["primitives"].as_array().into_iter().flatten();
    primitives.flat_map(|primitive| {
        let targets = primitive["targets"].as_array().into_iter().flatten();
        std::iter::once(&primitive["attributes"])
            .chain(targets)
            .filter_map(Value::as_object)
            .flat_map(|named| named.values())
            .chain(std::iter::once(&primitive["indices"]))
            .filter_map(index)
            .collect::<Vec<_>>()
    })
}

fn index(value: &Value) -> Option<usize> {
    value.as_u64().and_then(|value| usize::try_from(value).ok())
}

/// The buffer views each data file holds: one file per mesh, and one for each image or skin on its own.
fn groups(root: &Value) -> Vec<Vec<usize>> {
    let count = root["bufferViews"].as_array().map_or(0, Vec::len);
    let mut owner = vec![None; count];
    for (mesh, value) in root["meshes"].as_array().into_iter().flatten().enumerate() {
        for accessor in accessors(value) {
            if let Some(view) = index(&root["accessors"][accessor]["bufferView"]) {
                owner[view].get_or_insert(mesh);
            }
        }
    }
    let mut meshes: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    let mut alone = Vec::new();
    for (view, owner) in owner.into_iter().enumerate() {
        match owner {
            Some(mesh) => meshes.entry(mesh).or_default().push(view),
            None => alone.push(vec![view]),
        }
    }
    meshes.into_values().chain(alone).collect()
}

pub fn take(tree: &PartTree) -> Result<Shot, gltf::Error> {
    let tree = drawn(tree);
    let gltf::Built {
        mut root,
        bin,
        part_nodes,
        ..
    } = gltf::build(&tree)?;
    root["asset"]["generator"] = json!("kata");
    for (path, node) in &part_nodes {
        root["nodes"][*node]["extras"] = json!({"kata": {"path": path, "layer": tree.parts[path].layer}});
    }
    let mut blobs = Vec::new();
    let mut buffers = Vec::new();
    for group in groups(&root) {
        let mut bytes = Vec::new();
        for view in group {
            let view = &mut root["bufferViews"][view];
            let start = index(&view["byteOffset"]).unwrap_or_default();
            let length = index(&view["byteLength"]).unwrap_or_default();
            bytes.resize(bytes.len().next_multiple_of(4), 0);
            view["buffer"] = json!(buffers.len());
            view["byteOffset"] = json!(bytes.len());
            bytes.extend_from_slice(&bin[start..start + length]);
        }
        let name = hash(&bytes);
        buffers.push(json!({"byteLength": bytes.len(), "uri": format!("../data/{name}.bin")}));
        blobs.push((name, bytes));
    }
    if !buffers.is_empty() {
        root["buffers"] = Value::Array(buffers);
    }
    let manifest = serde_json::to_vec(&root)?;
    Ok(Shot {
        version: hash(&manifest),
        manifest,
        blobs,
    })
}

fn shared<T>(a: &Column<T>, b: &Column<T>) -> bool {
    Arc::ptr_eq(a, b)
}

fn both<T>(a: Option<&T>, b: Option<&T>, same: impl Fn(&T, &T) -> bool) -> bool {
    match (a, b) {
        (Some(a), Some(b)) => same(a, b),
        (None, None) => true,
        _ => false,
    }
}

fn rows<T>(a: &SkinRows<T>, b: &SkinRows<T>) -> bool {
    a.width == b.width && shared(&a.values, &b.values)
}

fn mesh(a: &Mesh, b: &Mesh) -> bool {
    shared(&a.positions, &b.positions)
        && shared(&a.indices, &b.indices)
        && both(a.normals.as_ref(), b.normals.as_ref(), shared)
        && both(a.uvs.as_ref(), b.uvs.as_ref(), shared)
        && both(a.joints.as_ref(), b.joints.as_ref(), rows)
        && both(a.weights.as_ref(), b.weights.as_ref(), rows)
        && a.material == b.material
        && a.layer == b.layer
        && a.morphs.len() == b.morphs.len()
        && a.morphs.iter().zip(&b.morphs).all(|((name, a), (other, b))| {
            name == other && shared(&a.positions, &b.positions) && both(a.normals.as_ref(), b.normals.as_ref(), shared)
        })
}

/// Whether two characters hold the very same drawn columns, which spares taking a shot to learn their version.
pub fn alike(a: &PartTree, b: &PartTree) -> bool {
    a.parts.len() == b.parts.len()
        && a.parts
            .iter()
            .zip(&b.parts)
            .all(|((path, a), (other, b))| path == other && mesh(a, b))
        && both(a.skeleton.as_ref(), b.skeleton.as_ref(), |a, b| {
            shared(&a.names, &b.names)
                && shared(&a.parents, &b.parents)
                && shared(&a.translations, &b.translations)
                && shared(&a.rotations, &b.rotations)
                && shared(&a.scales, &b.scales)
                && shared(&a.inverse_binds, &b.inverse_binds)
        })
        && a.materials == b.materials
        && a.images.len() == b.images.len()
        && a.images
            .iter()
            .zip(&b.images)
            .all(|((name, a), (other, b))| name == other && shared(&a.data, &b.data))
}
