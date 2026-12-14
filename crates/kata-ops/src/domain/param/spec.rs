use crate::spec::{CHARACTER, op, param};
use kata_model::{EDIT_TY, Footprint, OpSpec, Param, Ty};

const TEMPLATE: Param = param(
    "template",
    "local Kata GLB with a param_template driver, as in default_standard()['parametric']. Recipes keep the template fingerprint. Supply the file again to tune or refit",
)
.of(Ty::File);
const PARAMS: Param = param(
    "params",
    "absolute control values by name, inline JSON or a file in the CLI. Omitted keys keep their current values",
)
.of(Ty::Map(&Ty::Float))
.unit("per control in param_spec")
.optional();
const DETAIL: Param = param("detail", "include the residual D when present")
    .of(Ty::Bool)
    .keyword()
    .or("True");
const POSES: Param = param(
    "poses",
    "additional pose samples [{name, expressions, morphs, bones, joints}] as for pose, including in-betweens and combinations. \
     The guard tests each after skinning. Unresolved poses are skipped and make a clean result unknown. \
     None tests rest only. JSON file in the CLI",
).of(Ty::List(&Ty::Object("Pose"))).keyword().optional();

pub const LAYERS: OpSpec = op(
    "layer_check",
    "Check strict triangle crossings between different layer labels at rest and in additional poses. Returns status, \
     pairs, missing parts, sampled and skipped poses, and crossings with part paths and face pairs",
    &[
        CHARACTER,
        param("layers", "part path to layer label, a JSON file in the CLI").of(Ty::Map(&Ty::Str)),
        POSES,
    ],
    &[],
)
.returns(Ty::Object("EyeCheck"))
.errors(&["invalid_input"]);

const READ: &[&str] = &["invalid_input", "io", "gltf"];
const EDIT: &[&str] = &[
    "invalid_input",
    "unknown_name",
    "unknown_part",
    "io",
    "gltf",
    "bundled_data",
];
const SHAPE: Footprint = Footprint {
    changes: &[
        "<driver>/recipe",
        "<sculpted parts>/recipe",
        "<driver>/landmarks (fit fills missing anchors)",
        "<basis parts>/positions",
        "<basis parts>/normals",
        "<basis parts>/morphs",
        "<expression drivers>/morphs",
        "<bound layers>/*",
        "skeleton/translations",
        "skeleton/inverse_binds",
        "skeleton/bind_reference",
    ],
    knock_on: &[
        "keeps native deltas, replays sculpt layers, expression profiles and bound layers. Templates with joint_anchors refit pivots as in rig_refit and report world shifts under joints",
    ],
    side_effects: &[
        "eye check covers declared layer pairs at rest and the supplied poses. Unsampled combinations can still cross",
    ],
};

pub const SPEC: OpSpec = op(
    "param_spec",
    "Read a head or body template's driver, affected parts, units, defaults, suggested ranges, fitting policy, \
     measures, optional joint_anchors and eye layers. With a character, read its saved params and detail state",
    &[TEMPLATE, CHARACTER.optional()],
    &[],
)
.returns(Ty::Object("ParamSpec"))
.errors(&["invalid_input", "unknown_part", "io", "gltf"])
.examples(&["print(kata.param_spec('head.glb')['controls']['jaw.width'])"]);

pub const GENERATE: OpSpec = op(
    "param_generate",
    "Generate a head or body from template defaults and absolute overrides. Apply P plus optional D in meters. \
     Optional joint_anchors refit pivots as in rig_refit. Reports world shifts under joints, params, measures, range warnings and eye crossings",
    &[TEMPLATE, PARAMS, DETAIL, POSES],
    &[
        "<template parts>/*",
        "materials/*",
        "images/*",
        "skeleton/*",
        "mapping/*",
        "relations/*",
        "standard",
    ],
)
.returns(EDIT_TY)
.errors(EDIT)
.examples(&["head = kata.param_generate('head.glb', {'jaw.width': 0.01})"]);

pub const FIT: OpSpec = op(
    "param_fit",
    "Fit P to the same named skin part of an aligned target. Uses vertex correspondence on matching indices, \
     robust closest-surface registration otherwise. Fill missing driver landmarks. Keep D by default or if removal \
     introduces eye crossings. Reports P error in meters, support per control, reconstruction error and eye checks",
    &[CHARACTER, TEMPLATE, DETAIL, POSES],
    &[],
)
.footprint(SHAPE)
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part", "io", "gltf"])
.examples(&["fit = kata.param_fit(character, 'body.glb')\nprint(fit.receipt['fit'])"]);

pub const TUNE: OpSpec = op(
    "param_tune",
    "Edit a generated or fitted head or body. Set absolute params then add delta, retaining D. Ranges are hints. \
     If an edit introduces eye crossings, shorten the step and report the applied params",
    &[
        CHARACTER,
        TEMPLATE,
        PARAMS,
        param("delta", "increments by control name, inline JSON or a file in the CLI")
            .of(Ty::Map(&Ty::Float))
            .unit("per control in param_spec")
            .optional()
            .keyword(),
        POSES,
    ],
    &[],
)
.footprint(SHAPE)
.returns(EDIT_TY)
.errors(EDIT)
.examples(&["edit = kata.param_tune(character, 'body.glb', delta={'clavicle': 0.1})"]);

pub const CHECK: OpSpec = op(
    "param_check",
    "Check each declared eye layer against the driver and every different layer at rest and supplied poses, with zero touch depth. \
     Returns status (pass, fail, unknown), pairs tested, missing parts and crossing face pairs",
    &[CHARACTER, TEMPLATE, POSES],
    &[],
)
.returns(Ty::Object("EyeCheck"))
.errors(READ);
