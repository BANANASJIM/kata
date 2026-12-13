use std::collections::{BTreeMap, BTreeSet};

use glam::Vec3;
use kata_face::{Measures, Tolerance};
use kata_kernel::Pose;
use kata_model::{EDIT_TY, JSON_TY, MorphBind, POINTS_TY, PartTree, SemanticPath, Ty};
use kata_view::{Recipe, Render, Target, Tile};
use serde_json::{Value, json};

use super::modeling::stamp;
use super::receipt::{Edit, Receipt};
use super::{CHARACTER, Error, Footprint, OpSpec, Overrides, Param, param, parse, view};

pub use kata_face::{Edits, Expression, Rig};

pub const RIG: &str = include_str!("../../../assets/face.json");

const EDITS: Param = param(
    "edits",
    "{control: value}, a JSON file in the CLI; controls, units, typical ranges and the measures each one moves are \
     in face_controls; values outside the typical range are hinted, not refused; 0 leaves a control out",
)
.of(Ty::Map(&Ty::Float))
.unit("per control, as face_controls lists");
const FACE_RIG: Param = param(
    "rig",
    "the face rig: features built from landmarks, correspondences and parts of the character, the controls that move \
     them, and the measures and readback settings; a JSON file in the CLI; None is face_controls",
)
.of(Ty::Object("FaceRig"))
.optional();
const EXPRESSIONS: Param = param(
    "expressions",
    "{name: {expression or morph: weight}}, a JSON file in the CLI; names resolve through the character mapping, \
     then as morphs on every part that has them; None is the rig's expressions",
)
.of(Ty::Map(&Ty::Map(&Ty::Float)))
.unit("expression or morph weight")
.optional();
const VIEWS: Param = param(
    "views",
    "recipe names or values; every view frames the rig's framing features of the unedited, neutral character, so all \
     cells share one camera; inline JSON in the CLI, like '[\"front\"]'; None is the rig's sheet views",
)
.of(Ty::List(&Ty::Union(&[Ty::Str, Ty::Object("Recipe")])))
.optional();
const SIZE: Param = param(
    "size",
    "[width, height] of one image, inline JSON in the CLI; None is the rig's sheet size",
)
.of(Ty::Tuple(&[Ty::Int, Ty::Int]))
.unit("px")
.optional();
const BACKEND: Param = param("backend", "auto or cpu, as for render; None keeps the bundled one")
    .of(Ty::Choice(&["auto", "cpu"]))
    .optional();

pub const CONTROLS: OpSpec = super::op(
    "face_controls",
    "The bundled face rig for the base head: features (from landmarks and correspondences), controls with unit, \
     typical range, falloff and the measures each moves, measured features, expressions and closures",
    &[],
    &[],
)
.returns(JSON_TY)
.errors(&["bundled_data"]);

pub const EDIT: OpSpec = OpSpec::new(
    "face_edit",
    "Fine-tune the face: each control moves, scales or turns its features in their own frame (lateral from first to \
     last point of the first mark, up, their cross product), fully inside falloff[0] extents of the feature and \
     fading smoothly to nothing at falloff[1]. Morph targets go through the same displacement, so points that met in \
     an expression still meet. Also returns a receipt: diff, hints, moved vertices per part, measures before and \
     after, folds (sampling and applied factor), surprises (measures that changed though no edited control declares \
     them) and unclosed (closures left open, as face_measure reports them)",
    &[CHARACTER, EDITS, FACE_RIG],
)
.footprint(Footprint {
    changes: &[
        "<rig parts>/positions",
        "<rig parts>/normals",
        "<rig parts>/morphs",
        "<rig parts>/source",
        "skeleton/translations",
        "skeleton/inverse_binds",
        "skeleton/bind_reference",
    ],
    knock_on: &[
        "morph deltas become displaced target minus displaced rest, so blink closes and lips meet as before",
        "the rig's rigid groups (eyeballs) and their joints move by one similarity (turn, uniform scale, shift) \
         fitted to the field over the group, so they keep their shape and turn about their joint; inverse binds \
         follow so the rest pose holds",
        "authored normals turn with local surface orientation",
    ],
    side_effects: &[
        "per unit, see each control's help and changes in face_controls; local: nothing beyond falloff[1] extents \
         moves, bit for bit",
        "folds reports sampled orientation and any reduction of the edit; the receipt lists closures left open \
         (unclosed); check finds crossings",
    ],
})
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part", "bundled_data"])
.examples(&["edit = kata.face_edit(character, {\"jaw_width\": -0.04})\nprint(edit.receipt.summary())"]);

pub const DISPLACE: OpSpec = super::op(
    "face_displace",
    "Where these points would go under face_edit with these edits, for a part path; calibrate before editing",
    &[
        CHARACTER,
        EDITS,
        param("points", "points (N, 3), a JSON file in the CLI")
            .of(POINTS_TY)
            .unit("m"),
        param(
            "path",
            "the part whose field applies (controls can be limited to parts); None is the rig's part",
        )
        .of(Ty::Str)
        .optional(),
        FACE_RIG,
    ],
    &[],
)
.returns(POINTS_TY)
.errors(&["invalid_input", "unknown_part", "bundled_data"]);

pub const MEASURE: OpSpec = super::op(
    "face_measure",
    "Per expression, each measured feature's center, start and end (the first mark's end points, like the inner and \
     outer eye corners), width, height, tilt in degrees (end above start), and opening (farthest point of the first \
     mark's interior from the second mark's line: the blink gap when closed), plus spans such as the inner eye gap; \
     meters, world space after skinning. unclosed lists closures whose opening is above the rig's gap",
    &[CHARACTER, EXPRESSIONS, FACE_RIG],
    &[],
)
.returns(JSON_TY)
.errors(&["invalid_input", "unknown_name", "bundled_data"]);

pub const SHEET: OpSpec = super::op(
    "face_sheet",
    "Render a PNG grid: one row per expression, one column per (edit, view), all with the same fixed camera. Also \
     returns per cell its origin in the sheet, every rig mark in cell pixels with depth and whether it is visible, \
     iris pixels and the visible fraction of each iris, and the face measures of that cell",
    &[
        CHARACTER,
        param(
            "edits",
            "list of {control: value}, one column group each; a JSON file in the CLI; None is one column without \
             edits",
        )
        .of(Ty::List(&Ty::Map(&Ty::Float)))
        .unit("per control, as face_controls lists")
        .optional(),
        param(
            "rows",
            "expression names from the rig, inline JSON in the CLI; None is the rig's sheet rows",
        )
        .of(Ty::List(&Ty::Str))
        .optional()
        .keyword(),
        VIEWS.keyword(),
        SIZE.keyword(),
        BACKEND.keyword(),
        FACE_RIG.keyword(),
    ],
    &[],
)
.returns(Ty::Tuple(&[Ty::Bytes, JSON_TY]))
.errors(&["invalid_input", "unknown_name", "bundled_data", "render"]);

pub const COMPARE: OpSpec = super::op(
    "face_compare",
    "Compare the face with a reference: given reference pixel positions for landmark names, fit scale and shift (no \
     rotation, so tilt differences stay visible) onto the rendered landmarks and report per landmark the offset in \
     render pixels and meters at its depth, and the RMS. With a reference image, also a side-by-side PNG: the render \
     with its marks and the mapped reference marks, then the reference with its marks",
    &[
        CHARACTER,
        param(
            "reference",
            "{landmark name: [x, y]} in reference image pixels, at least two; a JSON file in the CLI",
        )
        .of(Ty::Map(&Ty::Tuple(&[Ty::Float, Ty::Float])))
        .unit("px"),
        param(
            "view",
            "a recipe name or value (inline JSON in the CLI); None is the rig's first sheet view",
        )
        .of(Ty::Union(&[Ty::Str, Ty::Object("Recipe")]))
        .optional()
        .keyword(),
        param(
            "expression",
            "an expression name from the rig; None is the rig's first sheet row",
        )
        .of(Ty::Str)
        .optional()
        .keyword(),
        param("image", "the reference image (PNG or JPEG bytes; a file in the CLI)")
            .of(Ty::Bytes)
            .optional()
            .keyword(),
        SIZE.keyword(),
        BACKEND.keyword(),
        FACE_RIG.keyword(),
    ],
    &[],
)
.returns(Ty::Tuple(&[Ty::Union(&[Ty::Bytes, Ty::Nothing]), JSON_TY]))
.errors(&["invalid_input", "unknown_name", "bundled_data", "render"]);

fn face<T>(result: Result<T, kata_face::Error>) -> Result<T, Error> {
    result.map_err(|error| Error::Input(error.to_string()))
}

pub fn rig(rig: Option<Rig>) -> Result<Rig, Error> {
    rig.map_or_else(|| super::bundled("bundled face rig", RIG), Ok)
}

pub fn expression(tree: &PartTree, name: &str, weights: &Expression) -> Result<Pose, Error> {
    let mut expressions = BTreeMap::new();
    let mut morphs = Vec::new();
    for (morph, &weight) in weights {
        if tree.mapping.expressions.contains_key(morph) {
            expressions.insert(morph.clone(), weight);
            continue;
        }
        let before = morphs.len();
        morphs.extend(
            tree.parts
                .iter()
                .filter(|(_, mesh)| mesh.morphs.iter().any(|(known, _)| known == morph))
                .map(|(path, _)| MorphBind {
                    part: path.clone(),
                    morph: morph.clone(),
                    weight,
                }),
        );
        if morphs.len() == before {
            return Err(Error::Input(format!("expression {name}: no part has morph {morph}")));
        }
    }
    Ok(Pose {
        name: name.to_owned(),
        expressions,
        morphs,
        ..Pose::default()
    })
}

fn named<'a>(rig: &'a Rig, name: &str) -> Result<&'a Expression, Error> {
    rig.expressions.get(name).ok_or_else(|| {
        let known: Vec<_> = rig.expressions.keys().map(String::as_str).collect();
        let message = format!(
            "no expression {name} in the face rig; expressions: {}",
            known.join(", ")
        );
        Error::unknown("unknown_name", name, known, message)
    })
}

fn measured(tree: &PartTree, rig: &Rig, pose: &Pose) -> Result<Measures, Error> {
    let posed = super::pose(tree, pose, None)?;
    face(kata_face::measure(rig, &posed, &kata_kernel::evaluate(&posed)))
}

fn values(measures: &Measures, tolerance: Tolerance) -> BTreeMap<String, (Vec<f32>, f32)> {
    let mut out = BTreeMap::new();
    for (name, m) in &measures.features {
        let mut put =
            |field: &str, value: Vec<f32>, within: f32| out.insert(format!("{name}.{field}"), (value, within));
        put("center", m.center.to_vec(), tolerance.length);
        put("start", m.start.to_vec(), tolerance.length);
        put("end", m.end.to_vec(), tolerance.length);
        put("width", vec![m.width], tolerance.length);
        put("height", vec![m.height], tolerance.length);
        put("tilt", vec![m.tilt], tolerance.angle);
        if let Some(opening) = m.opening {
            put("opening", vec![opening], tolerance.length);
        }
    }
    out.extend(
        measures
            .spans
            .iter()
            .chain(&measures.widths)
            .map(|(name, &value)| (name.clone(), (vec![value], tolerance.length))),
    );
    out
}

pub fn edit(tree: &PartTree, edits: &Edits, rig: &Rig) -> Result<Edit, Error> {
    let (mut edited, folds) = face(kata_face::edit_with_report(tree, rig, edits))?;
    for (path, mesh) in &mut edited.parts {
        let before = &tree.parts[path];
        if mesh.positions != before.positions || mesh.morphs != before.morphs {
            let on = before.source.as_ref().map(|source| json!(source));
            stamp(mesh, EDIT.name, json!({"edits": edits, "on": on}));
        }
    }
    let neutral = Pose::default();
    let (old, new) = (
        values(&measured(tree, rig, &neutral)?, rig.tolerance),
        values(&measured(&edited, rig, &neutral)?, rig.tolerance),
    );
    let declared: BTreeSet<&String> = edits
        .iter()
        .filter(|(_, value)| **value != 0.0)
        .filter_map(|(name, _)| rig.controls.get(name))
        .flat_map(|control| &control.changes)
        .collect();
    let mut receipt = Receipt::new(EDIT.name, tree, &edited);
    let mut surprises = Vec::new();
    for (name, (was, tolerance)) in &old {
        let now = &new[name].0;
        let moved = was.iter().zip(now).map(|(a, b)| (a - b).powi(2)).sum::<f32>().sqrt();
        if moved > *tolerance {
            receipt.measures.insert(name.clone(), json!([was, now]));
            if !declared
                .iter()
                .any(|d| name == *d || name.strip_prefix(d.as_str()).is_some_and(|rest| rest.starts_with('.')))
            {
                surprises.push(name.clone());
            }
        }
    }
    let hints = rig.hints(edits);
    let unclosed = unclosed(&edited, rig)?;
    receipt.warnings.extend(hints.iter().cloned());
    receipt.warnings.extend(
        surprises
            .iter()
            .map(|name| format!("measure {name} moved though no edited control declares it")),
    );
    receipt
        .warnings
        .extend(unclosed.as_array().into_iter().flatten().map(|open| {
            format!(
                "closure {} of {} left open: {}",
                open["feature"].as_str().unwrap_or_default(),
                open["expression"].as_str().unwrap_or_default(),
                open["opening"]
            )
        }));
    receipt.warnings.extend(super::receipt::folded(&folds));
    let moved = super::deform::moved(tree, &edited)?;
    let receipt = receipt
        .with("folds", folds)
        .with("hints", hints)
        .with("moved", moved)
        .with("surprises", surprises)
        .with("unclosed", unclosed);
    Ok(receipt.into_edit(edited))
}

pub fn displace(
    tree: &PartTree,
    edits: &Edits,
    points: &[[f32; 3]],
    path: Option<&str>,
    rig: &Rig,
) -> Result<Vec<[f32; 3]>, Error> {
    let path = path.map_or_else(|| Ok(rig.part.clone()), parse)?;
    face(kata_face::displace_points(tree, rig, edits, &path, points))
}

fn unclosed(tree: &PartTree, rig: &Rig) -> Result<Value, Error> {
    let closures = rig
        .closures
        .keys()
        .map(|name| Ok((name.clone(), named(rig, name)?.clone())))
        .collect::<Result<BTreeMap<_, _>, Error>>()?;
    Ok(measure(tree, Some(&closures), rig)?["unclosed"].take())
}

pub fn measure(tree: &PartTree, expressions: Option<&BTreeMap<String, Expression>>, rig: &Rig) -> Result<Value, Error> {
    let expressions = expressions.unwrap_or(&rig.expressions);
    let mut out = serde_json::Map::new();
    let mut unclosed = Vec::new();
    for (name, weights) in expressions {
        let measures = measured(tree, rig, &expression(tree, name, weights)?)?;
        for feature in rig.closures.get(name).into_iter().flatten() {
            let opening = measures.features.get(feature).and_then(|m| m.opening);
            if opening.is_none_or(|opening| opening > rig.gap) {
                unclosed.push(json!({"expression": name, "feature": feature, "opening": opening}));
            }
        }
        out.insert(name.clone(), json!(measures));
    }
    Ok(json!({"expressions": out, "unclosed": unclosed, "gap": rig.gap}))
}

fn framed(tree: &PartTree, rig: &Rig, mut recipe: Recipe) -> Result<Recipe, Error> {
    let resolved = face(kata_face::resolve(rig, tree, &kata_kernel::evaluate(tree)))?;
    let points: Vec<Vec3> = rig
        .framing
        .iter()
        .map(|name| {
            resolved
                .get(name)
                .map(|(_, cloud)| cloud.points.clone())
                .ok_or_else(|| Error::Input(format!("the face rig frames feature {name}, which it lacks")))
        })
        .collect::<Result<Vec<_>, _>>()?
        .concat();
    let min = points.iter().copied().fold(Vec3::INFINITY, Vec3::min);
    let max = points.iter().copied().fold(Vec3::NEG_INFINITY, Vec3::max);
    recipe.target = Target::Bounds {
        min: min.to_array(),
        max: max.to_array(),
    };
    Ok(recipe)
}

pub struct Cell {
    pub render: Render,
    pub marks: BTreeMap<String, ([f32; 3], bool)>,
    pub data: Value,
}

fn cell(tree: &PartTree, rig: &Rig, recipe: &Recipe, overrides: &Overrides, pose: &Pose) -> Result<Cell, Error> {
    let posed = super::pose(tree, pose, None)?;
    let render = view(&posed, recipe.clone(), overrides, None)?;
    let positions = kata_kernel::evaluate(&posed);
    let mesh = face(rig.part(&posed))?;
    let names = rig.marks(mesh);
    let world: Vec<[f32; 3]> = names
        .iter()
        .map(|name| kata_face::point(mesh, &positions[&rig.part], mesh.landmarks[name]).to_array())
        .collect();
    let [width, height] = render.size;
    let marks: BTreeMap<String, ([f32; 3], bool)> = names
        .into_iter()
        .zip(render.project(&world))
        .map(|(name, at)| {
            #[allow(
                clippy::cast_possible_truncation,
                clippy::cast_sign_loss,
                clippy::cast_precision_loss
            )]
            let visible = (0.0..width as f32).contains(&at[0])
                && (0.0..height as f32).contains(&at[1])
                && render.depth[at[1] as usize * width as usize + at[0] as usize] + rig.occlusion >= at[2];
            (name, (at, visible))
        })
        .collect();
    let irises: Vec<(&String, &SemanticPath)> = rig
        .features
        .iter()
        .filter_map(|(name, feature)| Some((name, feature.iris.as_ref()?)))
        .collect();
    let alone = PartTree {
        parts: posed
            .parts
            .iter()
            .filter(|(path, _)| irises.iter().any(|(_, iris)| iris == path))
            .map(|(path, mesh)| (path.clone(), mesh.clone()))
            .collect(),
        ..posed.clone()
    };
    let bare = view(&alone, recipe.clone(), overrides, None)?;
    let pixels = |render: &Render, path: &SemanticPath| {
        render
            .parts
            .iter()
            .position(|known| known == path)
            .map_or(0, |index| render.pixels[index])
    };
    let iris: BTreeMap<&String, Value> = irises
        .iter()
        .map(|(name, path)| {
            let (seen, whole) = (pixels(&render, path), pixels(&bare, path));
            #[allow(clippy::cast_precision_loss)]
            let fraction = (whole > 0).then(|| seen as f32 / whole as f32);
            (*name, json!({"pixels": seen, "visible": fraction}))
        })
        .collect();
    let measures = face(kata_face::measure(rig, &posed, &positions))?;
    let data = json!({
        "marks": marks.iter().map(|(name, (at, visible))| (name.clone(), json!({"at": [at[0], at[1]], "depth": at[2], "visible": visible}))).collect::<serde_json::Map<_, _>>(),
        "iris": iris,
        "measures": measures,
    });
    Ok(Cell { render, marks, data })
}

fn overrides(size: Option<[u32; 2]>, backend: Option<kata_view::Backend>, rig: &Rig) -> Overrides {
    Overrides {
        size: Some(size.unwrap_or(rig.sheet.size)),
        backend,
        ..Overrides::default()
    }
}

pub struct Sheet<'a> {
    pub edits: &'a [Edits],
    pub rows: Option<Vec<String>>,
    pub views: Option<&'a [Recipe]>,
    pub size: Option<[u32; 2]>,
    pub backend: Option<kata_view::Backend>,
}

pub fn sheet(tree: &PartTree, request: &Sheet, rig: &Rig) -> Result<(Vec<u8>, Value), Error> {
    let overrides = overrides(request.size, request.backend, rig);
    let bundled = rig
        .sheet
        .views
        .iter()
        .map(|name| super::recipe(name))
        .collect::<Result<Vec<_>, _>>()?;
    let views = request
        .views
        .unwrap_or(&bundled)
        .iter()
        .map(|recipe| framed(tree, rig, recipe.clone()))
        .collect::<Result<Vec<_>, _>>()?;
    let edited = request
        .edits
        .iter()
        .map(|edits| face(kata_face::edit(tree, rig, edits)))
        .collect::<Result<Vec<_>, _>>()?;
    let rows = request.rows.as_deref().unwrap_or(&rig.sheet.rows);
    let columns = request.edits.len() * views.len();
    if columns == 0 || rows.is_empty() {
        return Err(Error::Input(
            "a face sheet needs at least one edit set ([{}] is the character as it is), one view and one row".into(),
        ));
    }
    let mut tiles = Vec::new();
    let mut cells = Vec::new();
    let mut top = 0;
    for name in rows {
        let pose = expression(tree, name, named(rig, name)?)?;
        let mut left = 0;
        let mut tallest = 0;
        for (column, (character, edits)) in edited.iter().zip(request.edits).enumerate() {
            for (index, recipe) in views.iter().enumerate() {
                let Cell {
                    render,
                    marks,
                    mut data,
                } = cell(character, rig, recipe, &overrides, &pose)?;
                data["row"] = json!(name);
                data["edits"] = json!(edits);
                data["view"] = json!(index);
                data["column"] = json!(column * views.len() + index);
                data["origin"] = json!([left, top]);
                let mut tile = Tile::new(render.size, &render.color);
                tile.marks = marks
                    .values()
                    .filter(|(_, visible)| *visible)
                    .map(|(at, _)| ([at[0], at[1]], rig.markers.render))
                    .collect();
                left += render.size[0];
                tallest = tallest.max(render.size[1]);
                tiles.push(tile);
                cells.push(data);
            }
        }
        top += tallest;
    }
    let png = kata_view::sheet(&tiles, columns, rig.markers.size)?;
    Ok((png, json!({"cells": cells, "views": views})))
}

pub struct Comparison<'a> {
    pub reference: &'a BTreeMap<String, [f32; 2]>,
    pub view: Option<Recipe>,
    pub expression: Option<&'a str>,
    pub image: Option<&'a [u8]>,
    pub size: Option<[u32; 2]>,
    pub backend: Option<kata_view::Backend>,
}

fn first<'a>(list: &'a [String], what: &str) -> Result<&'a str, Error> {
    list.first()
        .map(String::as_str)
        .ok_or_else(|| Error::Input(format!("give a {what}; the face rig's sheet lists none")))
}

pub fn compare(tree: &PartTree, request: &Comparison, rig: &Rig) -> Result<(Option<Vec<u8>>, Value), Error> {
    let mesh = face(rig.part(tree))?;
    if let Some(name) = request
        .reference
        .keys()
        .find(|name| !mesh.landmarks.contains_key(*name))
    {
        let known: Vec<_> = mesh.landmarks.keys().map(String::as_str).collect();
        return Err(Error::Input(format!(
            "no landmark {name} on {}; landmarks: {}",
            rig.part,
            known.join(", ")
        )));
    }
    if request.reference.len() < 2 {
        return Err(Error::Input(
            "give at least two reference landmarks to fit scale and shift".into(),
        ));
    }
    let name = request
        .expression
        .map_or_else(|| first(&rig.sheet.rows, "expression"), Ok)?;
    let pose = expression(tree, name, named(rig, name)?)?;
    let recipe = request
        .view
        .clone()
        .map_or_else(|| super::recipe(first(&rig.sheet.views, "view")?), Ok)?;
    let recipe = framed(tree, rig, recipe)?;
    let posed = super::pose(tree, &pose, None)?;
    let render = view(&posed, recipe, &overrides(request.size, request.backend, rig), None)?;
    let positions = kata_kernel::evaluate(&posed);
    let mesh = face(rig.part(&posed))?;
    let names: Vec<&String> = request.reference.keys().collect();
    let world: Vec<[f32; 3]> = names
        .iter()
        .map(|name| kata_face::point(mesh, &positions[&rig.part], mesh.landmarks[*name]).to_array())
        .collect();
    let rendered = render.project(&world);
    let ours: Vec<glam::Vec2> = rendered.iter().map(|p| glam::Vec2::new(p[0], p[1])).collect();
    let theirs: Vec<glam::Vec2> = names.iter().map(|name| request.reference[*name].into()).collect();
    #[allow(clippy::cast_precision_loss)]
    let count = names.len() as f32;
    let (our_mean, their_mean) = (
        ours.iter().sum::<glam::Vec2>() / count,
        theirs.iter().sum::<glam::Vec2>() / count,
    );
    let spread = theirs.iter().map(|t| (*t - their_mean).length_squared()).sum::<f32>();
    if spread == 0.0 {
        return Err(Error::Input(
            "the reference points coincide; give at least two distinct points to fit scale and shift".into(),
        ));
    }
    let scale = ours
        .iter()
        .zip(&theirs)
        .map(|(o, t)| (*o - our_mean).dot(*t - their_mean))
        .sum::<f32>()
        / spread;
    let shift = our_mean - their_mean * scale;
    let mapped: Vec<glam::Vec2> = theirs.iter().map(|t| *t * scale + shift).collect();
    let mut marks = serde_json::Map::new();
    let mut squares = 0.0;
    for (((name, ours), mapped), depth) in names.iter().zip(&ours).zip(&mapped).zip(rendered.iter().map(|p| p[2])) {
        let offset = *mapped - *ours;
        squares += offset.length_squared();
        marks.insert(
            (*name).clone(),
            json!({
                "render": ours.to_array(),
                "reference": mapped.to_array(),
                "offset": offset.to_array(),
                "meters": offset.length() * render.camera.pixel(depth),
            }),
        );
    }
    let report = json!({
        "scale": scale,
        "shift": shift.to_array(),
        "rms": (squares / count).sqrt(),
        "marks": marks,
        "camera": render.camera,
    });
    let png = request
        .image
        .map(|bytes| {
            let mut left = Tile::new(render.size, &render.color);
            left.marks = ours
                .iter()
                .map(|p| (p.to_array(), rig.markers.render))
                .chain(mapped.iter().map(|p| (p.to_array(), rig.markers.reference)))
                .collect();
            let (mut right, factor) = Tile::decode(bytes, render.size[1])?;
            right.marks = theirs
                .iter()
                .map(|p| ((*p * factor).to_array(), rig.markers.reference))
                .collect();
            Ok::<_, Error>(kata_view::sheet(&[left, right], 2, rig.markers.size)?)
        })
        .transpose()?;
    Ok((png, report))
}
