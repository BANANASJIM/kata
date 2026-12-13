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
     Replaces skin by default, morphs and expression binds on path. Rebuilds from the saved recipe on deform and param edits",
    &[CHARACTER, PATH, param("layer",
        "JSON object (file in CLI): {driver: PATH, rows: [{curve: landmark chain prefix, offsets: [[x,y,z],...], v}], \
         responses: {expression: [[dx,dy,dz],...]}}. At least two rows, one offset per mark or one for all. \
         Omit rows to bind the existing part by nearest triangle (optional region), or give anchors [{face,barycentric}] \
         and offsets per vertex. On a garment driver, seam: {id, at, origin} follows a seam (first side) or interface, \
         at is normalized material arc length (scalar or per vertex). Keep existing offsets or give offsets or an origin \
         to place there. Optional seat: {axis: outward XYZ, clearance in m} slides the complete mesh as a unit to first contact \
         with the driver or its region on every bind. Recomputes anchors after drape. Responses add a local morph per expression, one delta per vertex or one for all. \
         On existing geometry, keep_skin: true preserves authored joints and weights through all rebinds. \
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
struct Seam {
    id: SemanticPath,
    at: kata_lib::strip::Profile,
    origin: Option<[f32; 3]>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Layer {
    #[serde(skip_serializing_if = "Option::is_none")]
    seam: Option<Seam>,
    #[serde(skip_serializing_if = "Option::is_none")]
    seat: Option<kata_garment::seat::Seat>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    keep_skin: bool,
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
    let mut seat = layer.seat.as_ref();
    if let Some(seam) = &layer.seam {
        let draft: kata_garment::drape::Draft =
            crate::modeling::typed("driver.pattern", crate::garment::source(driver)?)?;
        let at = seam.at.values("at", mesh.positions.len()).map_err(input)?;
        layer.anchors = draft
            .assemble()
            .and_then(|a| a.anchors(&draft, driver, &seam.id, &at))
            .map_err(input)?;
        if layer.offsets.is_empty()
            && let Some(origin) = seam.origin
        {
            let origin = Vec3::from(origin);
            layer.offsets = mesh
                .positions
                .iter()
                .map(|&p| (Vec3::from(p) - origin).to_array())
                .collect();
        }
    } else if layer.anchors.is_empty() {
        // Pick skin and morph donors on the seated side of a folded sheet.
        // A saved bind instead reconstructs its anchors and offsets first.
        if layer.offsets.is_empty()
            && let Some(initial) = seat.take()
        {
            initial
                .apply(&mut mesh, driver, layer.region.as_deref())
                .map_err(input)?;
        }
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
    if let Some(seat) = seat {
        seat.apply(&mut mesh, driver, layer.region.as_deref()).map_err(input)?;
    }
    Ok((mesh, layer.anchors.clone()))
}

fn bind_skin(mesh: &mut Mesh, driver: &Mesh, anchors: &[Anchor], seam: bool) -> Result<(), Error> {
    mesh.joints = None;
    mesh.weights = None;
    mesh.attributes.remove(DROPPED_WEIGHT);
    if let (Some(joints), Some(weights)) = (&driver.joints, &driver.weights) {
        let skin = anchors
            .iter()
            .map(|&a| {
                // A coincident stitch needs the same accumulation order in
                // every pose. Re-ranking its influences can open a tiny gap.
                if seam && let Some(k) = a.barycentric.iter().position(|&w| w >= 1.) {
                    let i = driver.indices[a.face as usize][k] as usize;
                    return Ok(weights::Weights {
                        joints: joints[i],
                        weights: weights[i],
                        dropped: 0.,
                    });
                }
                weights::transfer(driver, a)
            })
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
    Ok(())
}

fn bake(tree: &mut PartTree, path: &SemanticPath, mut layer: Layer) -> Result<(), Error> {
    let driver = part(tree, layer.driver.as_str())?;
    let (mut mesh, anchors) = if layer.rows.is_empty() {
        surface(tree, path, &mut layer)?
    } else {
        if layer.keep_skin
            || layer.seat.is_some()
            || layer.seam.is_some()
            || !layer.anchors.is_empty()
            || !layer.offsets.is_empty()
            || layer.region.is_some()
        {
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
    if !layer.keep_skin {
        bind_skin(&mut mesh, driver, &anchors, layer.seam.is_some())?;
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
    stamp_layer(&mut mesh, tree.parts.get(path), path, &layer);
    tree.parts.insert(path.clone(), mesh);
    Ok(())
}

// A surface rebind keeps the rest UVs and their editable paint alongside the material.
fn stamp_layer(mesh: &mut Mesh, old: Option<&Mesh>, path: &SemanticPath, layer: &Layer) {
    let mut params = json!({"path":path,"layer":layer});
    if layer.rows.is_empty()
        && let Ok(pattern) = crate::garment::source(mesh)
    {
        params["on"] = json!({"op":crate::garment::DRAPE.name,"params":{"path":path,"pattern":pattern}});
    }
    if let Some(paint) = old
        .and_then(|m| m.source.as_ref()?.params.get("paint"))
        .filter(|p| p.is_object())
    {
        params["paint"] = paint.clone();
    }
    stamp(mesh, BIND.name, params);
}

fn saved(mesh: &Mesh) -> Option<&Value> {
    let source = mesh.source.as_ref()?;
    (source.op == BIND.name).then(|| &source.params["layer"])
}

// Drivers precede their children even when lexical order puts lashes before skin.
pub fn refresh(tree: &mut PartTree) -> Result<(), Error> {
    refresh_layers(tree, None)
}

pub(crate) fn refresh_from(tree: &mut PartTree, driver: &SemanticPath) -> Result<(), Error> {
    refresh_layers(tree, Some(driver))
}

fn refresh_layers(tree: &mut PartTree, root: Option<&SemanticPath>) -> Result<(), Error> {
    let mut changed = std::collections::BTreeSet::from_iter(root.cloned());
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
        let layer = pending.remove(&path).expect("pending layer");
        if root.is_none() || changed.contains(&layer.driver) {
            bake(tree, &path, layer)?;
            changed.insert(path);
        }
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
    stamp_layer(&mut placeholder, tree.parts.get(&key), &key, &layer);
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

fn run_bind(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let layer: Option<Value> = args.json_opt("layer")?;
    bind(args.character("character")?, args.str("path")?, layer.as_ref()).map(crate::Out::edit)
}

pub const DOMAIN: crate::Domain = crate::Domain {
    name: "layer",
    summary: "layers bound along landmark curves or to a driver mesh",
    ops: &[crate::Op::new(BIND, run_bind)],
};
