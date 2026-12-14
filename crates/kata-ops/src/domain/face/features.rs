//! Editable face recipes compose ordinary edits. Measurements describe the final, guarded geometry.
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use kata_face::paint::Paint;
use kata_kernel::curves::{Graph, Target};
use kata_model::{EDIT_TY, Material, OpSpec, PartTree, SemanticPath, Ty};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::recipe::{self, append};
use crate::reshape::{self, FieldSpec};
use crate::spec::{CHARACTER, op, param};
use crate::{Edit, Error, Receipt, input, part, ranges};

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

fn sources(tree: &mut PartTree, recipe: &Recipe) {
    let paths: BTreeSet<_> = recipe
        .sculpts
        .keys()
        .chain(recipe.paint.keys())
        .chain(recipe.materials.keys())
        .collect();
    for path in paths {
        let mesh = tree.parts.get_mut(path).expect("edited part");
        let paint = recipe.paint.get(path);
        let sculpt = recipe.sculpts.get(path);
        let slot = mesh.material.clone();
        if let Some(top) = mesh.recipe.last_mut()
            && top.params.is_object()
            && (top.op == recipe::LAYER_BIND || (top.op == RECIPE.name && sculpt.is_none()))
        {
            let params = &mut Arc::make_mut(top).params;
            params["paint"] = json!(paint);
            params["paint_slot"] = json!(slot);
        } else {
            // Keep driver history reachable by expression_bind and param_tune.
            append(
                mesh,
                RECIPE.name,
                json!({"path":path,"paint":paint,"paint_slot":slot,"sculpt":sculpt}),
            );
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
        let edit = recipe::expression::bind(&value, path.as_str(), Some(profile))?;
        steps.push(edit.receipt.with("path", path));
        value = edit.value;
    }
    let mut pending: BTreeMap<_, _> = recipe.layers.iter().map(|(p, l)| (p.as_str(), l)).collect();
    while !pending.is_empty() {
        let (&path, &source) = pending
            .iter()
            .find(|(_, l)| l["driver"].as_str().is_none_or(|p| !pending.contains_key(p)))
            .ok_or_else(|| input(format!("cycle in layer drivers: {:?}", pending.keys())))?;
        let edit = recipe::layer::bind(&value, path, Some(source))?;
        steps.push(edit.receipt.with("path", path));
        value = edit.value;
        pending.remove(path);
    }
    let mut receipt = Receipt::default();
    let paths: BTreeSet<_> = recipe.materials.keys().chain(recipe.paint.keys()).collect();
    for path in paths {
        recipe::paint::bake(
            &mut value,
            path,
            recipe.materials.get(path),
            recipe.paint.get(path),
            &mut receipt,
        )?;
    }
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
