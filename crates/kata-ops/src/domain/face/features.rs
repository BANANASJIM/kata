//! Editable face recipes compose ordinary edits. Measurements describe the final, guarded geometry.
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use kata_face::paint::{self, Paint};
use kata_kernel::curves::{Graph, Target};
use kata_model::{EDIT_TY, Material, OpSpec, PartTree, SemanticPath, TextureRef, Ty};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::reshape::{self, FieldSpec};
use crate::source::{self, stamp};
use crate::spec::{CHARACTER, op, param};
use crate::{Edit, Error, Receipt, input, part, ranges, with_material};

pub const RECIPE: OpSpec = op(
    "feature_recipe",
    "Apply independent face edits to an annotated or parametric base in order. Run deform (controls, field and solved \
      rest sculpts), expression_bind, layer_bind, materials and planar paint. Omitted sections do nothing. \
      Shape edits are relative to the input base. Inspect steps for subreceipts, \
      measures for actual changes and ranges for advisory bands. See examples/features",
    &[CHARACTER, param("recipe",
        "JSON object (file in CLI). Optional controls and field as in deform. Other sections key by part path: \
          sculpts {path: {iterations, target: one expression_bind control}}, expressions {path: profile}, \
          layers {path: layer}, materials {path: material}, paint {path: {size: [w,h], base: RGBA, strokes: \
          [{name, curves: [landmark prefixes], points: [[t,dy,radius],...], color: RGBA, feather: 0, chord: false}], \
          irises: [{regions, radius: [x,y], offset: [0,0], rim: RGB, rim_width, color: RGB, glow: RGB, \
          pupil: [x,y], power, rays, glints: [{at, radius, color: RGBA}]}]}}. Paint replaces UVs and base texture. \
          Irises precede strokes. t runs from first to last mark in X, or is an X offset on a single mark. \
          Chord follows just the endpoints. Paint keeps the material unless given, otherwise uses core defaults. \
          Iris radii multiply region half extents. Pupil, rim and glints use iris radii. Power 1 diamond, 2 ellipse")
        .of(Ty::Object("FeatureRecipe")).unit("m, px, sRGB bytes, ratios, deform_controls units"),
      ranges::GUIDE.keyword()],
    &["<covered parts>/*", "skeleton/*", "<path>/*", "mapping/expressions", "<dependent layers>/*", "materials/*", "images/*"],
).returns(EDIT_TY).errors(&["invalid_input","unknown_part","unknown_name","bundled_data"])
.examples(&["edit = kata.feature_recipe(character, {'controls': {'eye_tilt': 3, 'mouth_width': -0.1}})\nprint(edit.receipt['ranges']['items']['face.eye.L.tilt'])"]);

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Sculpt {
    iterations: usize,
    target: Target,
}

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Recipe {
    controls: BTreeMap<String, f64>,
    field: Option<FieldSpec>,
    sculpts: BTreeMap<SemanticPath, Sculpt>,
    expressions: BTreeMap<SemanticPath, Value>,
    layers: BTreeMap<SemanticPath, Value>,
    materials: BTreeMap<SemanticPath, Material>,
    paint: BTreeMap<SemanticPath, Paint>,
}

fn shape(tree: &PartTree, recipe: &Recipe) -> Result<Edit, Error> {
    let mut shifts = BTreeMap::new();
    let mut residual = BTreeMap::new();
    for (path, sculpt) in &recipe.sculpts {
        let mesh = part(tree, path.as_str())?;
        let (deltas, error) = Graph::new(mesh).solve(mesh, &sculpt.target, sculpt.iterations)?;
        shifts.insert(path.to_string(), deltas);
        residual.insert(path, error);
    }
    let request = reshape::Request {
        field: recipe.field.as_ref(),
        controls: (!recipe.controls.is_empty()).then_some(&recipe.controls),
        displacements: (!shifts.is_empty()).then_some(&shifts),
        ..Default::default()
    };
    let mut edit = reshape::deform(tree, &request, &reshape::control_set(None)?)?;
    edit.receipt = edit.receipt.with("solver_residual_m", residual);
    Ok(edit)
}

// Leave other users of the old material and texture untouched, including on a second edit.
fn slot(tree: &PartTree, path: &SemanticPath) -> String {
    let mut name = format!("feature.{path}");
    let mut index = 0;
    while tree
        .parts
        .iter()
        .any(|(p, m)| p != path && m.material.as_ref() == Some(&name))
        || tree
            .materials
            .iter()
            .any(|(key, m)| key != &name && m.textures().any(|t| t.image == name))
        || (tree.parts[path].material.as_ref() != Some(&name)
            && (tree.images.contains_key(&name) || tree.materials.contains_key(&name)))
    {
        index += 1;
        name = format!("feature.{path}.{index}");
    }
    name
}

fn appearance(tree: &mut PartTree, recipe: &Recipe, receipt: &mut Receipt) -> Result<(), Error> {
    let paths: BTreeSet<_> = recipe.materials.keys().chain(recipe.paint.keys()).collect();
    for path in paths {
        let mut mesh = part(tree, path.as_str())?.clone();
        let name = slot(tree, path);
        let mut material = recipe
            .materials
            .get(path)
            .or_else(|| tree.materials.get(mesh.material.as_ref()?))
            .cloned()
            .unwrap_or_default();
        if let Some(paint) = recipe.paint.get(path) {
            let (uvs, image) = paint::bake(&mesh, paint).map_err(|e| input(format!("{path}: {e}")))?;
            if mesh.uvs.as_ref().is_some_and(|old| old != &uvs) {
                receipt
                    .losses
                    .push(format!("{path}: replaced UVs with rest XY projection"));
            }
            mesh.uvs = Some(uvs);
            tree.images.insert(name.clone(), image);
            let pbr = material.pbr_metallic_roughness.get_or_insert_default();
            if let Some(old) = pbr.base_color_texture.replace(TextureRef::new(name.clone()))
                && old.image != name
            {
                receipt
                    .losses
                    .push(format!("{path}: replaced base texture {}", old.image));
            }
        }
        *tree = with_material(tree, &name, material)?;
        mesh.material = Some(name);
        tree.parts.insert(path.clone(), mesh);
    }
    Ok(())
}

fn sources(tree: &mut PartTree, recipe: &Recipe) {
    let paths: BTreeSet<_> = recipe.sculpts.keys().chain(recipe.paint.keys()).collect();
    for path in paths {
        let mesh = tree.parts.get_mut(path).expect("edited part");
        let paint = recipe.paint.get(path);
        let sculpt = recipe.sculpts.get(path);
        if let Some(source) = &mut mesh.source
            && source.params.is_object()
            && (source.op == source::LAYER_BIND || (source.op == RECIPE.name && sculpt.is_none()))
        {
            Arc::make_mut(source).params["paint"] = json!(paint);
        } else {
            // Keep driver history reachable by expression_bind and param_tune.
            let params = json!({"path":path,"paint":paint,"sculpt":sculpt,"on":mesh.source});
            stamp(mesh, RECIPE.name, params);
        }
    }
}

pub fn apply(tree: &PartTree, recipe: &Recipe, guide: &ranges::Guide) -> Result<Edit, Error> {
    let mut value = tree.clone();
    let mut steps = Vec::new();
    if !recipe.controls.is_empty() || recipe.field.is_some() || !recipe.sculpts.is_empty() {
        let edit = shape(tree, recipe)?;
        steps.push(edit.receipt);
        value = edit.value;
    }
    for (path, profile) in &recipe.expressions {
        let edit = source::expression::bind(&value, path.as_str(), Some(profile))?;
        steps.push(edit.receipt.with("path", path));
        value = edit.value;
    }
    let mut pending: BTreeMap<_, _> = recipe.layers.iter().map(|(p, l)| (p.as_str(), l)).collect();
    while !pending.is_empty() {
        let (&path, &source) = pending
            .iter()
            .find(|(_, l)| l["driver"].as_str().is_none_or(|p| !pending.contains_key(p)))
            .ok_or_else(|| input(format!("cycle in layer drivers: {:?}", pending.keys())))?;
        let edit = source::layer::bind(&value, path, Some(source))?;
        steps.push(edit.receipt.with("path", path));
        value = edit.value;
        pending.remove(path);
    }
    let mut receipt = Receipt::default();
    appearance(&mut value, recipe, &mut receipt)?;
    sources(&mut value, recipe);
    let before = ranges::ranges(tree, guide)?;
    let after = ranges::ranges(&value, guide)?;
    for (key, item) in after["items"].as_object().expect("range items") {
        let was = &before["items"][key]["value"];
        if *was != item["value"] {
            receipt.measures.insert(key.clone(), json!([was, item["value"]]));
        }
    }
    for step in &steps {
        receipt.losses.extend_from_slice(&step.losses);
        receipt.warnings.extend_from_slice(&step.warnings);
        receipt.defaults.extend_from_slice(&step.defaults);
    }
    receipt.op = RECIPE.name;
    receipt.diff = crate::diff(tree, &value);
    Ok(receipt.with("steps", steps).with("ranges", after).into_edit(value))
}
