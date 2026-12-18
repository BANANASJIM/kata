use crate::spec::{CHARACTER, PATH, op, param};
use kata_model::{EDIT_TY, Footprint, OpSpec, Param, Ty};

const SELECTION: Param = param(
    "selection",
    "One of {anchor: {face, barycentric}, extent} from pick, {at: POINT, extent} as in deform (landmark, region, \
     joint, point or mix), {region: NAME}, {faces: [indices]} or {} for the whole part. A region or face set takes \
     its vertices at full weight and optionally feathers out by extent in meters along the surface. For at or \
     anchor, extent is meters or [POINT, POINT], with optional shape [1,1,1], frame (world), mirror (false, \
     reflects across X=0 including the grab vector), geodesic (true, false for straight-line distance). \
     Supply selection to add or reselect a layer. Omit to keep its weights. \
     falloff [full, none] defaults to [0,1] in multiples of extent. Exact position seams share weights",
)
.of(Ty::Object("Selection"))
.defaults(|| crate::recipe::defaults::<super::Selection>(&serde_json::json!({})))
.unit("m, falloff and shape in ratios");

pub const SELECT: OpSpec = op(
    "soft_select",
    "Preview weights for a new sculpt on path after enabled pins, one per vertex in [0,1]. \
     Unused vertices and unreachable islands in a geodesic selection have weight zero",
    &[CHARACTER, PATH, SELECTION], &[],
).returns(Ty::Array("float32", &["N"])).errors(&["invalid_input", "unknown_part"])
.examples(&["weights = kata.soft_select(character, 'head.face', {'at': {'landmark': ['head.face', 'nose.tip']}, 'extent': 0.012})"]);

pub const LAYERS: OpSpec = op(
    "sculpt_layers",
    "List a part's ordered detail layers with name, brush, selection recipe, enabled, scale and selected vertex count. \
     The frozen sparse mask and exact rest rows live in the part's sculpt step",
    &[CHARACTER, PATH],
    &[],
)
.returns(Ty::List(&Ty::Object("DetailLayer")))
.errors(&["invalid_input", "unknown_part"]);

pub const SCULPT: OpSpec = op(
    crate::recipe::SCULPT,
    "Add or revise one named detail layer. Freeze its selection at material vertices. On a soft part the layers \
     move its rest shape too. Replay brushes in order \
     after deform changes, then carry morphs by surface and refresh expressions and bound layers. \
     See sculpt_layers for names and soft_select for a preview. Reports moved, bound, measures, folds and unclosed",
    &[
        CHARACTER, PATH,
        param("name", "layer name on this part. An existing name updates in place").of(Ty::Str),
        param("brush",
            "{grab: [dx,dy,dz]} in model axes, {inflate: signed distance} along geometric normals, \
             {smooth: {iterations, strength}} for normal-only Laplacian relaxation, {flatten: {}} toward the \
             weighted mean plane (optional normal and through vectors), or 'pin' to protect these vertices from \
             later brushes on this part. Omit to keep an existing brush")
             .of(Ty::Union(&[Ty::Object("Brush"), Ty::Choice(&["pin"])]))
             .unit("m, smooth strength in ratios per iteration").optional(),
        SELECTION.optional(),
        param("scale", "absolute multiplier, initially 1. Pin coverage is clamped to [0,1]").of(Ty::Float)
            .unit("ratio").keyword().optional(),
        param("enabled", "initially true. Turning off preserves scale").of(Ty::Bool).keyword().optional(),
        param("remove", "delete this layer and replay the rest").of(Ty::Bool).keyword().or("False"),
    ], &[],
).footprint(Footprint {
    changes: &["<path>/positions", "<path>/normals", "<path>/attributes/soft_rest_m", "<path>/morphs", "<path>/recipe", "<bound layers>/*", "mapping/expressions"],
    knock_on: &["joints and attached parts stay put. Inspect transport by part and bind a part with layer_bind to make it follow"],
    side_effects: &["folds report the requested result without reducing layer strength. Later brushes see earlier changes"],
}).returns(EDIT_TY).errors(&["invalid_input", "unknown_name", "unknown_part", "bundled_data"])
.examples(&["edit = kata.sculpt(character, hit['path'], 'tuck', {'grab': [0, 0.002, -0.001]}, {'anchor': hit['anchor'], 'extent': 0.03})\nsofter = kata.sculpt(edit, hit['path'], 'tuck', scale=0.5)"]);
