use std::collections::BTreeMap;

use kata_face::Measures;
use kata_kernel::Pose;
use kata_model::{JSON_TY, PartTree, Ty};
use serde_json::{Value, json};

use self::available::available;
use crate::spec::{CHARACTER, param};
use crate::{Error, OpSpec, Param, input};

mod available;
mod eyes;
pub mod features;
mod head;

pub use kata_face::{Expression, Rig};

const FACE_RIG: Param = param(
    "rig",
    "the face rig: features built from landmarks and regions of the character, the expressions to read and which \
     must close. None uses the bundled rig and skips unavailable \
     features, reporting missing_features, missing_parts and missing_irises. An explicit rig is strict",
)
.of(Ty::Object("FaceRig"))
.optional();
const EXPRESSIONS: Param = param(
    "expressions",
    "{name: {expression or morph: weight}}; names resolve through the character mapping, \
     then as morphs on every part that has them; None is the rig's expressions",
)
.of(Ty::Map(&Ty::Map(&Ty::Float)))
.unit("expression or morph weight")
.optional();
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
     in opening widths at the configured downward pitch. Measure iris_travel on a rigged eye at rest. It gives world-space [x, y, z] \
     center displacement in opening widths for left (+X), right, up and down at the reported degrees. \
     upper_cover estimates the fraction of iris height \
     above the upper rim at the iris center. far_near_45 is the projected R/L aperture width ratio \
     from +45 degrees before occlusion",
    &[CHARACTER, EXPRESSIONS, FACE_RIG],
    &[],
)
.returns(JSON_TY)
.errors(&["invalid_input", "unknown_name", "bundled_data"]);

fn measured(tree: &PartTree, rig: &Rig, pose: &Pose) -> Result<Measures, Error> {
    let posed = crate::pose(tree, pose, None)?;
    kata_face::measure(rig, &posed, &kata_kernel::evaluate(&posed)?).map_err(input)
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

fn run_recipe(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    features::apply(args.character("character")?, &args.json("recipe")?).map(crate::Out::edit)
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

pub const DOMAIN: crate::Domain = crate::Domain {
    name: "face",
    summary: "build a head from sections, edit and measure facial features",
    replays: &[
        crate::recipe::replay::Replay::new(head::SHAPE.name, crate::recipe::replay::call)
            .start()
            .parameters(head::parameters),
        crate::recipe::replay::Replay::new(features::RECIPE.name, |tree, path, _| {
            Ok(tree.parts[path].clone().into())
        })
        .takes(&["paint"])
        .apply(crate::recipe::paint::replay),
        eyes::RIG_REPLAY,
        eyes::REPLAY,
    ],
    ops: &[
        crate::Op::new(head::SHAPE, head::run_surface),
        crate::Op::new(eyes::FIT, eyes::run_fit),
        crate::Op::new(eyes::RIG, eyes::run_rig),
        crate::Op::new(eyes::GAZE, eyes::run_gaze),
        crate::Op::new(eyes::SPEC, eyes::run),
        crate::Op::new(features::RECIPE, run_recipe),
        crate::Op::new(MEASURE, run_measure),
    ],
    data: &[
        crate::Data {
            name: "head_surface",
            summary: "The head version, control defaults, skull sections, volume centers and spreads \
                      [u,v,sigma_u,sigma_v], aperture counts, radial spline grids and cage layout in design mm, as \
                      head_surface reads them. Use relief and ears.relief with surface_relief",
            read: head::spec,
        },
        crate::Data {
            name: "head_presets",
            summary: "Head presets by name. Each has an integer version for its content and a design.version for the \
                      head construction. Pass design to head_surface and each desired mouth entry to layer_bind. \
                      Set driver to your head path if it differs from head.face",
            read: head::presets,
        },
        crate::Data {
            name: "eye_presets",
            summary: "Eye presets by name, each {description, design}. A preset is data: pass its design, edited or \
                      whole, to eye_rig, eye_layers or eye_fit",
            read: eyes::presets,
        },
        crate::Data {
            name: "face_rig",
            summary: "The face rig face_measure reads: its part, features (from landmark chains and regions, framed \
                      by their first mark or another feature), measured features, spans, expressions, the closures \
                      each must reach. Face shape edits are deform controls (data('deform_controls'))",
            read: || Ok(crate::Out::Json(crate::measure::RIG.to_owned())),
        },
    ],
};
