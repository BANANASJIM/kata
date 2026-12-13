//! A bound layer is ordinary geometry. Compile its anchors to skin and morph targets.
use std::collections::{BTreeMap, BTreeSet};

use glam::Vec3;
use kata_kernel::{
    field::morph_target,
    spec::{landmarks, point},
    weights,
};
use kata_lib::mesh::vertex_normals;
use kata_model::{Anchor, Attribute, DROPPED_WEIGHT, EDIT_TY, Mesh, MorphBind, OpSpec, PartTree, SemanticPath, Ty};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Edit, Error, closest_points, generation_receipt, input, modeling::stamp, parse, part, strip};

pub const BIND: OpSpec = op(
    "layer_bind",
    "Bind a UV strip along landmark curves or bind an existing mesh to a driver surface. Keeps material and layer. \
     Replaces skin, morphs and expression binds on path. Rebuilds from the saved recipe on deform and param edits",
    &[CHARACTER, PATH, param("layer",
        "JSON object (file in CLI): {driver: PATH, rows: [{curve: landmark chain prefix, offsets: [[x,y,z],...], v}], \
         responses: {expression: [[dx,dy,dz],...]}}. At least two rows, one offset per mark or one for all. \
         Omit rows to bind the existing part by nearest triangle (optional region), or give anchors [{face,barycentric}] \
         and offsets per vertex. Responses add a local morph per expression, one delta per vertex or one for all. \
         Optional morphs lists driver targets to inherit, default all. None replays part.source.params.layer")
        .of(Ty::Object("Layer")).unit("offsets and deltas in model-space m, v in UV units").optional()],
    &["<path>/*","mapping/expressions","<dependent layers>/*"],
).returns(EDIT_TY).errors(&["invalid_input","unknown_part"])
.examples(&["edit = kata.layer_bind(character, 'makeup', {'driver': 'head.face'})"]);

type Rows = Vec<[f32; 3]>;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {
    curve: String,
    offsets: Rows,
    v: f32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Layer {
    driver: SemanticPath,
    #[serde(default)]
    rows: Vec<Row>,
    region: Option<String>,
    #[serde(default)]
    anchors: Vec<Anchor>,
    #[serde(default)]
    offsets: Rows,
    morphs: Option<Vec<String>>,
    #[serde(default)]
    responses: BTreeMap<String, Rows>,
}

fn expanded(values: &Rows, count: usize) -> Result<Rows, Error> {
    match values.as_slice() {
        [one] => Ok(vec![*one; count]),
        all if all.len() == count => Ok(values.clone()),
        _ => Err(input(format!("expected one or {count} vectors, got {}", values.len()))),
    }
}

fn strip_on(driver: &Mesh, rows: &[Row]) -> Result<(Mesh, Vec<Anchor>), Error> {
    let mut anchors = Vec::new();
    let mut points = Vec::new();
    for row in rows {
        let chain = landmarks(driver, &row.curve);
        if chain.is_empty() {
            return Err(input(format!("no marks on curve {}", row.curve)));
        }
        let offsets = expanded(&row.offsets, chain.len())?;
        points.push(
            chain
                .into_iter()
                .zip(offsets)
                .map(|((_, a), d)| {
                    anchors.push(a);
                    (point(driver, &driver.positions, a) + Vec3::from(d)).to_array()
                })
                .collect(),
        );
    }
    let mesh = strip(&points, &rows.iter().map(|r| r.v).collect::<Vec<_>>())?;
    Ok((mesh, anchors))
}

fn surface(tree: &PartTree, path: &SemanticPath, layer: &mut Layer) -> Result<(Mesh, Vec<Anchor>), Error> {
    let mut mesh = part(tree, path.as_str())?.clone();
    let driver = &tree.parts[&layer.driver];
    if layer.anchors.is_empty() {
        layer.anchors = closest_points(tree, layer.driver.as_str(), &mesh.positions, layer.region.as_deref())?
            .into_iter()
            .map(|p| p.anchor)
            .collect();
    }
    if layer.anchors.len() != mesh.positions.len()
        || layer.anchors.iter().any(|a| a.face as usize >= driver.indices.len())
    {
        return Err(input(format!("{path}: give one valid driver anchor per vertex")));
    }
    let feet = layer.anchors.iter().map(|&a| point(driver, &driver.positions, a));
    if layer.offsets.is_empty() {
        layer.offsets = feet
            .zip(mesh.positions.iter())
            .map(|(p, &v)| (Vec3::from(v) - p).to_array())
            .collect();
    } else {
        let offsets = expanded(&layer.offsets, mesh.positions.len())?;
        mesh.positions = feet.zip(offsets).map(|(p, d)| (p + Vec3::from(d)).to_array()).collect();
    }
    Ok((mesh, layer.anchors.clone()))
}

fn bake(tree: &mut PartTree, path: &SemanticPath, mut layer: Layer) -> Result<(), Error> {
    let driver = part(tree, layer.driver.as_str())?;
    let (mut mesh, anchors) = if layer.rows.is_empty() {
        surface(tree, path, &mut layer)?
    } else {
        if !layer.anchors.is_empty() || !layer.offsets.is_empty() || layer.region.is_some() {
            return Err(input("give rows or a surface binding, not both"));
        }
        strip_on(driver, &layer.rows)?
    };
    if let Some(old) = tree.parts.get(path) {
        mesh.material.clone_from(&old.material);
        mesh.layer = old.layer;
    }
    if layer.rows.is_empty() {
        mesh.normals = Some(vertex_normals(&mesh.positions, &mesh.indices));
    }
    mesh.joints = None;
    mesh.weights = None;
    mesh.attributes.remove(DROPPED_WEIGHT);
    if driver.joints.is_some() {
        let skin = anchors
            .iter()
            .map(|&a| weights::transfer(driver, a))
            .collect::<Result<Vec<_>, _>>()
            .map_err(input)?;
        mesh.joints = Some(skin.iter().map(|w| w.joints).collect());
        mesh.weights = Some(skin.iter().map(|w| w.weights).collect());
        mesh.attributes.insert(
            DROPPED_WEIGHT.into(),
            Attribute {
                width: 1,
                values: skin.iter().map(|w| w.dropped).collect(),
            },
        );
    }
    let inherit = |name: &String| layer.morphs.as_ref().is_none_or(|names| names.contains(name));
    if let Some(name) = layer
        .morphs
        .iter()
        .flatten()
        .find(|name| !driver.morphs.iter().any(|(m, _)| m == *name))
    {
        return Err(input(format!("{} has no morph {name}", layer.driver)));
    }
    mesh.morphs.clear();
    for (name, morph) in &driver.morphs {
        if inherit(name) {
            let values = anchors
                .iter()
                .map(|&a| point(driver, &morph.positions, a).to_array())
                .collect();
            mesh.morphs.push((name.clone(), morph_target(&mesh, values)));
        }
    }
    // Keep the driver's target order stable for fold comparisons, but avoid exporting
    // empty binds when an expression only moves a distant part of the surface.
    let moving: BTreeSet<_> = mesh
        .morphs
        .iter()
        .filter(|(_, target)| target.positions.as_flattened().iter().any(|&v| v != 0.))
        .map(|(name, _)| name)
        .collect();
    for (name, binds) in &mut tree.mapping.expressions {
        // Keep a mix's direct response targets. Inherited targets are rebuilt from its driver binds.
        binds.retain(|b| {
            b.part != *path
                || b.morph
                    .strip_prefix("response.")
                    .is_some_and(|k| k != name && layer.responses.contains_key(k))
        });
        let follows = binds
            .iter()
            .filter(|b| b.part == layer.driver && moving.contains(&b.morph))
            .map(|b| MorphBind {
                part: path.clone(),
                ..b.clone()
            })
            .collect::<Vec<_>>();
        binds.extend(follows);
    }
    for (name, values) in &layer.responses {
        let morph = format!("response.{name}");
        if mesh.morphs.iter().any(|(m, _)| *m == morph) {
            return Err(input(format!(
                "{path}: response conflicts with inherited morph {morph}"
            )));
        }
        let offsets = expanded(values, anchors.len())?;
        mesh.morphs.push((morph.clone(), morph_target(&mesh, offsets)));
        tree.mapping
            .expressions
            .entry(name.clone())
            .or_default()
            .push(MorphBind {
                part: path.clone(),
                morph,
                weight: 1.0,
            });
    }
    mesh.validate().map_err(input)?;
    stamp(&mut mesh, BIND.name, json!({"path":path,"layer":layer}));
    tree.parts.insert(path.clone(), mesh);
    Ok(())
}

fn saved(mesh: &Mesh) -> Option<&Value> {
    let source = mesh.source.as_ref()?;
    (source.op == BIND.name).then(|| &source.params["layer"])
}

// Drivers precede their children even when lexical order puts lashes before skin.
pub fn refresh(tree: &mut PartTree) -> Result<(), Error> {
    let mut pending = tree
        .parts
        .iter()
        .filter_map(|(p, m)| Some((p.clone(), saved(m)?)))
        .map(|(p, r)| Ok((p, Layer::deserialize(r).map_err(input)?)))
        .collect::<Result<BTreeMap<_, _>, Error>>()?;
    while !pending.is_empty() {
        let path = pending
            .iter()
            .find(|(_, l)| !pending.contains_key(&l.driver))
            .map(|(p, _)| p.clone())
            .ok_or_else(|| input(format!("cycle in layer drivers: {:?}", pending.keys())))?;
        bake(tree, &path, pending.remove(&path).expect("pending layer"))?;
    }
    Ok(())
}

pub fn bind(tree: &PartTree, path: &str, raw: Option<&Value>) -> Result<Edit, Error> {
    let key = parse(path)?;
    let raw = raw
        .or_else(|| tree.parts.get(&key).and_then(saved))
        .ok_or_else(|| input(format!("give a layer recipe for {path}")))?;
    let layer = Layer::deserialize(raw).map_err(input)?;
    let mut value = crate::modeling::attached(tree.clone(), &key, None);
    let mut placeholder = value.parts.get(&key).cloned().unwrap_or_default();
    if !value.parts.contains_key(&key) && layer.rows.is_empty() {
        return Err(input(format!("give rows to generate {path}")));
    }
    stamp(&mut placeholder, BIND.name, json!({"layer":layer}));
    value.parts.insert(key.clone(), placeholder);
    refresh(&mut value)?;
    let mut receipt = generation_receipt(BIND.name, tree, &value, path, "layer", raw)?;
    if let Some(old) = tree
        .parts
        .get(&key)
        .filter(|m| saved(m).is_none() && !m.morphs.is_empty())
    {
        receipt.losses.push(format!(
            "{path}: replaced {} original morphs with driver targets",
            old.morphs.len()
        ));
    }
    Ok(receipt.into_edit(value))
}
