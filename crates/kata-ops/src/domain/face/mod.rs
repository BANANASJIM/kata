use std::collections::BTreeMap;

use glam::Vec3;
use kata_face::Measures;
use kata_kernel::Pose;
use kata_model::{JSON_TY, PartTree, SemanticPath, Ty};
use kata_view::{Camera, Render, Tile};
use serde_json::{Value, json};

use self::available::{available, has_iris};
use crate::core::view::{cameras, points};
use crate::reshape::{ControlSet, Request, SET_PARAM, deform};
use crate::review::unseen;
use crate::spec::{CAMERA_TY, CHARACTER, RECIPE, param};
use crate::{Error, OpSpec, Overrides, Param, Recipe, Subject, View, input, render};

mod available;
mod eyes;
pub mod features;
mod head;

pub use kata_face::{Expression, Rig};

const FACE_RIG: Param = param(
    "rig",
    "the face rig: features built from landmarks and regions of the character, the expressions to read and which \
     must close, and the readback settings; a JSON file in the CLI. None uses the bundled rig and skips unavailable \
     features, reporting missing_features, missing_parts and missing_irises. An explicit rig is strict",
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
    "cameras as for render; [yaw, pitch] frames the rig's framing features of the unedited, \
     neutral character, so all cells share one camera; inline JSON in the CLI, None is the rig's sheet views",
)
.of(Ty::List(&CAMERA_TY))
.unit("degrees")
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

pub const FACE: OpSpec = crate::spec::op(
    "face_rig",
    "The bundled face rig face_measure, face_sheet and face_compare read: its part, features (from landmark chains \
     and regions, framed by their first mark or another feature), measured features, spans, expressions, the \
     closures each must reach, framing and sheet settings. Face shape edits are deform controls (deform_controls)",
    &[],
    &[],
)
.returns(JSON_TY)
.errors(&["bundled_data"]);

pub const MEASURE: OpSpec = crate::spec::op(
    "face_measure",
    "Per expression, each measured feature's center, start and end (the first mark's end points, like the inner and \
     outer eye corners), width, height, tilt in degrees (end above start), and opening (farthest point of the first \
     mark's interior from the second mark's line: the blink gap when closed), plus spans such as the inner eye gap; \
     meters, world space after skinning. unclosed lists closures whose opening is above the rig's closure, a \
     fraction of the feature's neutral opening (ratio); missing lists expressions the character cannot pose. \
     For annotated eye boundaries, eyes \
     reports rest geometry per side in horizontal opening widths, except *_m (meters), corner_recess and \
     ball_depth (fractions of horizontal eye center spacing). sclera_band_down estimates the gap above the iris \
     in opening widths at the configured downward pitch. upper_cover estimates the fraction of iris height \
     above the upper rim at the iris center. far_near_45 is the projected R/L aperture width ratio \
     from +45 degrees before occlusion",
    &[CHARACTER, EXPRESSIONS, FACE_RIG],
    &[],
)
.returns(JSON_TY)
.errors(&["invalid_input", "unknown_name", "bundled_data"]);

pub const SHEET: OpSpec = crate::spec::op(
    "face_sheet",
    "Render a PNG grid: one row per expression, one column per (edit, view), all with the same fixed camera; each \
     edit applies deform with those controls. Also \
     returns per cell its origin in the sheet, every rig mark in cell pixels with depth and whether it is visible, \
     iris pixels and the visible fraction of each iris, and the face measures of that cell. The bundled rig lists \
     rows without morphs in missing and gives a next call for the available rows",
    &[
        CHARACTER,
        param(
            "edits",
            "list of deform control values {control: value}, one column group each; a JSON file in the CLI; None is \
             one column without edits",
        )
        .of(Ty::List(&Ty::Map(&Ty::Float)))
        .unit("per control, as deform_controls lists")
        .optional(),
        param(
            "rows",
            "expression names from the rig, inline JSON in the CLI; None is the rig's sheet rows",
        )
        .of(Ty::List(&Ty::Str))
        .optional()
        .keyword(),
        VIEWS.keyword(),
        RECIPE,
        SIZE.keyword(),
        BACKEND.keyword(),
        FACE_RIG.keyword(),
        SET_PARAM.keyword(),
    ],
    &[],
)
.returns(Ty::Tuple(&[Ty::Bytes, JSON_TY]))
.errors(&["invalid_input", "unknown_name", "bundled_data", "render"]);

pub const COMPARE: OpSpec = crate::spec::op(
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
            "camera",
            "as for render (inline JSON in the CLI); [yaw, pitch] frames the rig's framing features; None is the rig's \
             first sheet view",
        )
        .of(CAMERA_TY)
        .unit("degrees")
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
        RECIPE,
        SIZE.keyword(),
        BACKEND.keyword(),
        FACE_RIG.keyword(),
    ],
    &[],
)
.returns(Ty::Tuple(&[Ty::Union(&[Ty::Bytes, Ty::Nothing]), JSON_TY]))
.errors(&["invalid_input", "unknown_name", "bundled_data", "render"]);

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
    let posed = crate::pose(tree, pose, None)?;
    kata_face::measure(rig, &posed, &kata_kernel::evaluate(&posed)).map_err(input)
}

pub fn measure(
    tree: &PartTree,
    expressions: Option<&BTreeMap<String, Expression>>,
    explicit: Option<Rig>,
) -> Result<Value, Error> {
    let (rig, mut report) = available(tree, explicit)?;
    let expressions = expressions.unwrap_or(&rig.expressions);
    let mut out = serde_json::Map::new();
    let mut unclosed = Vec::new();
    let mut missing = Vec::new();
    let neutral = measured(tree, &rig, &Pose::default())?;
    for (name, weights) in expressions {
        let Ok(pose) = crate::expression_pose(tree, name, weights) else {
            missing.push(name);
            continue;
        };
        let measures = measured(tree, &rig, &pose)?;
        for feature in rig.closures.get(name).into_iter().flatten() {
            let opening = measures.features.get(feature).and_then(|m| m.opening);
            let open = neutral.features.get(feature).and_then(|m| m.opening);
            let ratio = opening.zip(open).map(|(closed, open)| closed / open);
            if ratio.is_none_or(|ratio| ratio > rig.closure) {
                unclosed.push(json!({"expression": name, "feature": feature, "opening": opening, "ratio": ratio}));
            }
        }
        out.insert(name.clone(), json!(measures));
    }
    report["expressions"] = Value::Object(out);
    report["unclosed"] = Value::Array(unclosed);
    report["missing"] = json!(missing);
    report["closure"] = json!(rig.closure);
    eyes::measure::append(&mut report, tree, &rig)?;
    Ok(report)
}

/// What `[yaw, pitch]` frames: the rig's framing features of the unedited, neutral character.
fn features(tree: &PartTree, rig: &Rig) -> Result<Subject, Error> {
    if rig.framing.is_empty() {
        return Err(input(
            "no face features to frame; give a rig with framing features present on the face",
        ));
    }
    let resolved = kata_face::resolve(rig, tree, &kata_kernel::evaluate(tree)).map_err(input)?;
    let held = rig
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
    let held: Vec<_> = held.iter().map(|point: &Vec3| point.as_dvec3()).collect();
    let around = points(&kata_kernel::evaluate(tree), |_| true);
    Subject::part(&held, around)
}

pub struct Cell {
    pub render: Render,
    pub marks: BTreeMap<String, ([f32; 3], bool)>,
    pub data: Value,
}

fn cell(
    tree: &PartTree,
    rig: &Rig,
    camera: &Camera,
    (recipe, overrides): (&Recipe, &Overrides),
    pose: &Pose,
) -> Result<Cell, Error> {
    let posed = crate::pose(tree, pose, None)?;
    let render = render(&posed, &(*camera).into(), recipe.clone(), overrides, None)?;
    let positions = kata_kernel::evaluate(&posed);
    let mesh = rig.part(&posed).map_err(input)?;
    let names = rig.marks(mesh);
    let world: Vec<[f32; 3]> = names
        .iter()
        .map(|name| kata_kernel::spec::point(mesh, &positions[&rig.part], mesh.landmarks[name]).to_array())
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
    let iris = iris_visibility(&posed, rig, overrides, &render)?;
    let measures = kata_face::measure(rig, &posed, &positions).map_err(input)?;
    let data = json!({
        "marks": marks.iter().map(|(name, (at, visible))| (name.clone(), json!({"at": [at[0], at[1]], "depth": at[2], "visible": visible}))).collect::<serde_json::Map<_, _>>(),
        "iris": iris,
        "measures": measures,
    });
    Ok(Cell { render, marks, data })
}

fn iris_visibility(
    posed: &PartTree,
    rig: &Rig,
    overrides: &Overrides,
    shown: &Render,
) -> Result<BTreeMap<String, Value>, Error> {
    let irises: Vec<_> = rig
        .features
        .iter()
        .filter_map(|(name, feature)| Some((name, feature.iris.as_ref()?)))
        .collect();
    if irises.is_empty() {
        return Ok(BTreeMap::new());
    }
    let alone = PartTree {
        parts: posed
            .parts
            .iter()
            .filter(|(path, mesh)| irises.iter().any(|(_, iris)| has_iris(path, mesh, iris)))
            .map(|(path, mesh)| (path.clone(), mesh.clone()))
            .collect(),
        ..posed.clone()
    };
    let bare = render(&alone, &shown.camera.into(), Recipe::default(), overrides, None)?;
    let pixels = |render: &Render, path: &SemanticPath| {
        kata_view::mask(render, &[path.to_string()])
            .into_iter()
            .filter(|seen| *seen)
            .count()
    };
    Ok(irises
        .into_iter()
        .map(|(name, path)| {
            let (seen, whole) = (pixels(shown, path), pixels(&bare, path));
            #[allow(clippy::cast_precision_loss)]
            let fraction = (whole > 0).then(|| seen as f32 / whole as f32);
            (name.clone(), json!({"pixels": seen, "visible": fraction}))
        })
        .collect())
}

fn overrides(size: Option<[u32; 2]>, backend: Option<kata_view::Backend>, rig: &Rig) -> Overrides {
    Overrides {
        size: Some(size.unwrap_or(rig.sheet.size)),
        backend,
        ..Overrides::default()
    }
}

pub struct Sheet<'a> {
    pub edits: &'a [BTreeMap<String, f64>],
    pub set: Option<ControlSet>,
    pub rows: Option<Vec<String>>,
    pub views: Option<&'a [View]>,
    pub recipe: Recipe,
    pub size: Option<[u32; 2]>,
    pub backend: Option<kata_view::Backend>,
}

fn variants(tree: &PartTree, request: &Sheet) -> Result<Vec<PartTree>, Error> {
    let set = match &request.set {
        Some(set) => set,
        None => &crate::reshape::control_set(None)?,
    };
    request
        .edits
        .iter()
        .map(|edits| {
            let controls = Request {
                controls: Some(edits),
                ..Request::default()
            };
            Ok(deform(tree, &controls, set)?.value)
        })
        .collect()
}

pub fn sheet(tree: &PartTree, request: &Sheet, explicit: Option<Rig>) -> Result<(Vec<u8>, Value), Error> {
    let skip_missing = explicit.is_none();
    let (ref rig, mut report) = available(tree, explicit)?;
    let overrides = overrides(request.size, request.backend, rig);
    let bundled: Vec<View> = rig.sheet.views.iter().copied().map(View::side).collect();
    let size = request.size.unwrap_or(rig.sheet.size);
    let views = cameras(request.views.unwrap_or(&bundled), || features(tree, rig), size)?;
    let edited = variants(tree, request)?;
    let rows = request.rows.as_deref().unwrap_or(&rig.sheet.rows);
    let columns = request.edits.len() * views.len();
    if columns == 0 || rows.is_empty() {
        return Err(Error::Input(
            "a face sheet needs at least one edit set ([{}] is the character as it is), one view and one row".into(),
        ));
    }
    let mut tiles = Vec::new();
    let mut cells = Vec::new();
    let mut missing = Vec::new();
    let mut warnings = Vec::new();
    let mut drawn = Vec::new();
    let mut top = 0;
    for name in rows {
        let pose = match crate::expression_pose(tree, name, named(rig, name)?) {
            Ok(pose) => pose,
            Err(_) if skip_missing => {
                missing.push(name);
                continue;
            }
            Err(error) => return Err(error),
        };
        drawn.push(name);
        let mut left = 0;
        let mut tallest = 0;
        for (column, (character, edits)) in edited.iter().zip(request.edits).enumerate() {
            for (index, camera) in views.iter().enumerate() {
                let Cell {
                    render,
                    marks,
                    mut data,
                } = cell(character, rig, camera, (&request.recipe, &overrides), &pose)?;
                warnings.extend(unseen([(format!("row {name}, view {index}"), &render)]));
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
    if drawn.is_empty() {
        let first = first(&rig.sheet.rows, "row")?;
        return Err(input(format!(
            "no morphs for requested face rows {missing:?}; give rows=[{first:?}]"
        )));
    }
    if !missing.is_empty() {
        report["next"] = json!({"op": SHEET.name, "args": {
            "rows": drawn, "views": request.views.is_some().then_some(&views), "size": request.size, "backend": request.backend,
            "edits": request.edits, "recipe": request.recipe, "control_set": request.set
        }});
    }
    report["missing"] = json!(missing);
    report["cells"] = Value::Array(cells);
    report["views"] = json!(views);
    report["warnings"] = json!(warnings);
    let png = kata_view::sheet(&tiles, columns, rig.markers.size)?;
    Ok((png, report))
}

pub struct Comparison<'a> {
    pub reference: &'a BTreeMap<String, [f32; 2]>,
    pub camera: Option<View>,
    pub recipe: Recipe,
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

fn check_reference(tree: &PartTree, request: &Comparison, rig: &Rig) -> Result<(), Error> {
    let mesh = rig.part(tree).map_err(input)?;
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
    Ok(())
}

pub fn compare(
    tree: &PartTree,
    request: &Comparison,
    explicit: Option<Rig>,
) -> Result<(Option<Vec<u8>>, Value), Error> {
    let (ref rig, mut report) = available(tree, explicit)?;
    check_reference(tree, request, rig)?;
    let name = request
        .expression
        .map_or_else(|| first(&rig.sheet.rows, "expression"), Ok)?;
    let pose = crate::expression_pose(tree, name, named(rig, name)?)?;
    let first = || rig.sheet.views.first().copied().map(View::side);
    let view = request.camera.or_else(first);
    let view = view.ok_or_else(|| Error::Input("give a camera; the face rig's sheet lists no view".into()))?;
    let size = request.size.unwrap_or(rig.sheet.size);
    let camera = cameras(&[view], || features(tree, rig), size)?[0];
    let posed = crate::pose(tree, &pose, None)?;
    let overrides = overrides(request.size, request.backend, rig);
    let render = render(&posed, &camera.into(), request.recipe.clone(), &overrides, None)?;
    let positions = kata_kernel::evaluate(&posed);
    let mesh = rig.part(&posed).map_err(input)?;
    let names: Vec<&String> = request.reference.keys().collect();
    let world: Vec<[f32; 3]> = names
        .iter()
        .map(|name| kata_kernel::spec::point(mesh, &positions[&rig.part], mesh.landmarks[*name]).to_array())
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
                "meters": offset.length() * render.scale(depth),
            }),
        );
    }
    report["scale"] = json!(scale);
    report["shift"] = json!(shift.to_array());
    report["rms"] = json!((squares / count).sqrt());
    report["marks"] = Value::Object(marks);
    report["camera"] = json!(render.camera);
    report["warnings"] = json!(render.unseen.as_slice());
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

fn run_recipe(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let guide = args.json_opt("guide")?.unwrap_or_default();
    features::apply(args.character("character")?, &args.json("recipe")?, &guide).map(crate::Out::edit)
}

fn run_measure(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let expressions: Option<BTreeMap<String, Expression>> = args.json_opt("expressions")?;
    measure(
        args.character("character")?,
        expressions.as_ref(),
        args.json_opt("rig")?,
    )
    .map(|report| crate::Out::json(&report))
}

fn run_sheet(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let edits: Vec<BTreeMap<String, f64>> = args.json_opt("edits")?.unwrap_or_else(|| vec![BTreeMap::new()]);
    let views = crate::args::views(args, "views")?;
    let request = Sheet {
        edits: &edits,
        set: args.json_opt("control_set")?,
        rows: args.json_opt("rows")?,
        views: views.as_deref(),
        recipe: crate::args::recipe(args)?,
        size: args.json_opt("size")?,
        backend: crate::args::backend(args)?,
    };
    sheet(args.character("character")?, &request, args.json_opt("rig")?).map(crate::Out::picture)
}

fn run_compare(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let reference: BTreeMap<String, [f32; 2]> = args.json("reference")?;
    let request = Comparison {
        reference: &reference,
        camera: crate::args::view(args, "camera")?,
        recipe: crate::args::recipe(args)?,
        expression: args.str_opt("expression")?,
        image: args.bytes_opt("image")?,
        size: args.json_opt("size")?,
        backend: crate::args::backend(args)?,
    };
    let (png, report) = compare(args.character("character")?, &request, args.json_opt("rig")?)?;
    Ok(crate::Out::Tuple(vec![
        png.map_or(crate::Out::None, crate::Out::Bytes),
        crate::Out::json(&report),
    ]))
}

pub const DOMAIN: crate::Domain = crate::Domain {
    name: "face",
    summary: "build a head from sections, edit, measure and compare facial features",
    replays: &[
        crate::recipe::replay::Replay::new(head::SHAPE.name, crate::recipe::replay::call)
            .start()
            .parameters(head::parameters),
        crate::recipe::replay::Replay::new(features::RECIPE.name, |tree, path, _| {
            Ok(tree.parts[path].clone().into())
        })
        .apply(crate::recipe::paint::replay),
        eyes::RIG_REPLAY,
        eyes::REPLAY,
    ],
    ops: &[
        crate::Op::new(head::SPEC, head::run_spec),
        crate::Op::new(head::SHAPE, head::run_surface),
        crate::Op::new(eyes::FIT, eyes::run_fit),
        crate::Op::new(eyes::RIG, eyes::run_rig),
        crate::Op::new(eyes::GAZE, eyes::run_gaze),
        crate::Op::new(eyes::SPEC, eyes::run),
        crate::Op::new(features::RECIPE, run_recipe),
        crate::Op::new(FACE, |_| Ok(crate::Out::Json(crate::measure::RIG.to_owned()))),
        crate::Op::new(MEASURE, run_measure),
        crate::Op::new(SHEET, run_sheet),
        crate::Op::new(COMPARE, run_compare),
    ],
};
