use crate::spec::{CHARACTER, op, param};
use crate::{Error, Receipt, input, parse, part, recipe::append};
use kata_anatomy::structure::{self as st, Landmarks, Layout};
use kata_model::{EDIT_TY, OpSpec, PartTree, Ty};
use serde_json::json;

const LAYOUT: crate::Param = param(
    "layout",
    "{landmarks: source-frame {name: XYZ}, rules: {landmark: {joint: target joint} | {carry: segment} | {similar: \
     [a, b]}}, segments: ordered [{name, axis: [start, end], side: XYZ or [a, b], kind: rigid|long, optional \
     twist: [a, b], pin: landmark, parts: bone part paths}], body: {from: segment names, passes}, ends: \
     unstretched fraction at each long-bone end, muscles: {part path: {segments, optional attachment_bones: \
     [bone part, bone part], belly_scale, moves: {attachment bone part: {slide_m, turn_deg}}}}, falloff_m, \
     touch_m, limit_m, fit: {rigid: segment names, chains: [[long segment names, each starting where the last \
     ends]], clearance_m: {segment: m}, target_m, turn_deg, hinge_m, stride, rounds, iterations}, \
     joint_m}. Landmark names `mid:a,b` are midpoints",
)
.of(Ty::Object("StructureLayout"))
.unit("m");

const JOINTS: crate::Param = param("joints", "target joint positions {name: XYZ} in the character's frame")
    .of(Ty::Map(&Ty::Tuple(&[Ty::Float, Ty::Float, Ty::Float])))
    .unit("m");

const SKIN: crate::Param = param(
    "skin",
    "the closed, outward-wound skin part path the bones settle under",
)
.of(Ty::Str);

pub const ALIGN: OpSpec = op(
    "structure_align",
    "Settle an anatomical atlas's bone parts under the skin, the target joints as hints, and carry its muscle \
     parts with them. Segments are first placed on their landmarks: rigid segments (ribcage, pelvis, vertebrae, \
     scapula, hand, foot) rotate and scale uniformly by their axis ratio; long bones keep their ends at the body \
     size and stretch only the shaft, and one whose ends leave no shaft is invalid_input. Then each fit.rigid \
     segment is refit by one rotation, uniform scale and shift: its axis landmarks' placed targets and a small \
     turn are soft, and its bones keep clearance_m inside the skin. The refit carries its axis landmarks unless \
     an earlier refit or chain placed them. Each fit.chains chain of long bones keeps its first joint and moves \
     the others from their targets so its bones keep their clearance. The cost scales are target_m, turn_deg and \
     hinge_m; every stride-th vertex is fitted, then vertices still too close join for up to rounds rounds. \
     Muscles blend the transforms of their segments by distance to the segments' bones. Each muscle attaches to \
     two bones: its attachment_bones, whose contacts then follow only their own segment, else the two touched \
     bones farthest apart along it. moves, keyed by attachment bone, slide an attachment along or turn it around \
     its segment axis, seated on the bone; slides clamp to limit_m. belly_scale scales the belly's radius at \
     mid-path. The receipt gives body_size, per-segment scales (uniform, joint_to_joint, shaft, twist_deg, \
     pin_offset_m: how far a pin moved the segment), targets_m, offsets_m (how far each joint-ruled landmark \
     settled from its joint), bones (per bone part clearance_m: least distance inside the skin, negative when \
     out, and outside: vertices out), joints (bones of different segments within joint_m in the source: gap_m \
     [source, aligned], negative when they overlap, and each side's segment scale), each muscle's ends and \
     clamped slides {part: {bone: {requested_m, applied_m}}}. Not replayable: to tune, edit layout or joints and \
     rerun on the original character",
    &[CHARACTER, LAYOUT, JOINTS, SKIN],
    &["<parts>/positions", "<parts>/normals", "<parts>/recipe"],
)
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part"]);

pub fn align(tree: &PartTree, layout: &Layout, joints: &Landmarks, skin_path: &str) -> Result<crate::Edit, Error> {
    let parts = layout
        .segments
        .iter()
        .flat_map(|s| &s.parts)
        .chain(layout.muscles.keys())
        .map(|path| Ok((path.clone(), part(tree, path)?.clone())))
        .collect::<Result<_, Error>>()?;
    let (placed, report) = st::place(&parts, layout, joints, part(tree, skin_path)?).map_err(input)?;
    let mut value = tree.clone();
    for (path, mut mesh) in placed {
        crate::recipe::edit::checkpoint(&mut mesh.recipe, part(tree, &path)?);
        append(&mut mesh, ALIGN.name, json!({"path":path}));
        value.parts.insert(parse(&path)?, mesh);
    }
    let mut receipt = Receipt::new(ALIGN.name, tree, &value);
    receipt.repeat_with(json!({"layout": layout, "joints": joints, "skin": skin_path}));
    for (key, item) in &report {
        receipt = receipt.with(key, item);
    }
    Ok(receipt.into_edit(value))
}

pub fn run_align(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    align(
        args.character("character")?,
        &args.json("layout")?,
        &args.json("joints")?,
        args.str("skin")?,
    )
    .map(crate::Out::edit)
}
