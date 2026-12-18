//! A bound layer is ordinary geometry. Compile its anchors to skin and morph targets.

use kata_model::{EDIT_TY, OpSpec, Ty};
use serde_json::Value;

use crate::Error;
use crate::recipe::layer::bind;
use crate::spec::{CHARACTER, PATH, op, param};

pub const BIND: OpSpec = op(
    crate::recipe::LAYER_BIND,
    "Bind a UV strip along landmark curves or bind an existing mesh to a driver surface. Keeps material and layer. \
     Replaces skin by default, morphs and expression binds on path. Rebuilds from the saved recipe when its driver changes",
    &[CHARACTER, PATH, param("layer",
        "JSON object: {driver: PATH, rows: [{curve: landmark chain prefix, offsets: [[x,y,z],...], v}], \
         responses: {expression: [[dx,dy,dz],...]}}. At least two rows, one offset per mark or one for all. \
         Omit rows to bind the existing part by nearest triangle (optional region), or give anchors [{face,barycentric}] \
         and offsets per vertex. On a garment driver, seam: {id, at, origin} follows a seam (first side) or interface, \
         at is normalized material arc length (scalar or per vertex). Keep existing offsets or give offsets or an origin \
         to place there. Optional seat: {axis: outward XYZ, clearance in m} slides the complete mesh as a unit to first contact \
         with the driver or its region on every bind. Inside seat, base selects a trim face region. pins maps names to trim vertex rows. \
         Tilt fits the supported pins before seating. receipt.pins reports axial gap and floating beyond clearance plus tolerance in m. Recomputes anchors after drape. Responses add a local morph per expression, one delta per vertex or one for all. \
         On existing geometry, keep_skin: true preserves authored joints and weights through all rebinds. \
         Optional morphs lists driver targets to inherit, default all. None replays the layer_bind step in part.recipe")
        .of(Ty::Object("Layer")).unit("offsets and deltas in model-space m, v in UV units").optional()],
    &["<path>/*","mapping/expressions","<dependent layers>/*"],
).returns(EDIT_TY).errors(&["invalid_input","unknown_part"])
.examples(&["edit = kata.layer_bind(character, 'makeup', {'driver': 'head.face'})"]);

fn run_bind(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let layer: Option<Value> = args.json_opt("layer")?;
    bind(args.character("character")?, args.str("path")?, layer.as_ref()).map(crate::Out::edit)
}

pub const DOMAIN: crate::Domain = crate::Domain {
    name: "layer",
    summary: "layers bound along landmark curves or to a driver mesh",
    replays: &[
        crate::recipe::replay::Replay::new(crate::recipe::LAYER_BIND, crate::recipe::layer::run)
            .start()
            .takes(&["layer", "paint"])
            .apply(crate::recipe::paint::replay)
            .reads(|step| crate::recipe::replay::named(step, "/layer/driver")),
    ],
    ops: &[crate::Op::new(BIND, run_bind)],
    data: &[],
};
