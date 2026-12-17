use std::collections::BTreeMap;

use kata_model::{EDIT_TY, Footprint, JSON_TY, Mapping, OpSpec, POINTS_TY, Param, Ty};

use crate::Error;
use crate::reshape::record;
use crate::reshape::{ControlSet, Displacements, FieldSpec, Request, SET, SET_PARAM, control_set, deform, displace};
use crate::spec::{CHARACTER, MAPPING, PATH, param};

const FIELD: Param = param(
    "field",
    "{terms: [TERM], parts: [PATH] (None: every part), joints: [JOINT] (None: every joint), rigid: [{joint, parts}] \
     (omitted uses rigid attachments grouped by joint), changes: [intended measures]}, a JSON file in the CLI. TERM \
     is {at: POINT, frame: world | {joint: JOINT} | {along: {from: POINT, to: POINT, up}} | {axes: [x, y, z]}, \
     space: a frame for the motion (None: frame), extent: meters | [POINT, POINT], shape: [x, y, z] (multiplies \
     extent per frame axis), falloff: [full, none] in reaches, pivot: [x, y, z] in space from at, move: [x, y, z] \
     meters in space, scale: [x, y, z] fractions about pivot, turn: {axis in space, degrees} about pivot, parts: \
     [PATH], geodesic: [PATH], seeds: [PATH, REGION] (where geodesic distance starts; None: at's region), mirror: \
     bool, group: NAME}. POINT is {landmark: [PATH, NAME]} (a name, or the prefix of names one segment longer, \
     averaged), {center: PATH} (mean of referenced vertices), {region: [PATH, NAME]} (mean of its vertices), {joint: JOINT}, {point: [x, y, z]} or {mix: [[POINT, \
     weight], ...]} (weights summing to 1; negative ones extrapolate). An along frame \
     uses the direction from the first point to the second, orthogonalized up and their cross product. Explicit axes \
     must be orthonormal and right-handed. Joint names resolve through the mapping, then by literal name. A group \
     blends terms smoothly by weight. Groups add. Mirror reflects a term across the midplane. Geodesic uses triangle \
     chords from the seed region, else the nearest referenced vertex, on each listed part. Unreachable components get \
     zero weight",
)
.of(Ty::Object("FieldSpec"))
.unit("meters; turns in degrees")
.optional();
const CONTROLS: Param = param(
    "controls",
    "{control: value} from the control set (deform_controls), a JSON file in the CLI; each adds its terms times the \
     value to the field, lets its joints move (all when one of them names none; a field's joints decide when \
     given) and declares its changes; values outside the typical range are hinted",
)
.of(Ty::Map(&Ty::Float))
.unit("per control, as deform_controls lists")
.optional();

pub const DEFORM: OpSpec = OpSpec::new(
    crate::recipe::DEFORM,
    "Reshape the rest shape of an assembled character with a field (and controls) or per-vertex displacements. Each \
     term moves, scales or turns points about its pivot in its frame, fully within falloff[0] reaches of at and \
     fading smoothly to nothing at falloff[1], where reach is extent times shape. Morph targets go through the same \
     field, rigid groups move by one fitted similarity, joints move with nearby skin and inverse binds follow. \
     Returns the character and a receipt: diff, hints, defaults, moved vertices per part, bound (largest move), \
     joints (world moves), joint_skin_mismatch (distance in meters above tolerance), unreachable (fraction of \
     referenced rows per geodesic term), folds (inverted and collapsed triangle counts, and faces: their indices per \
     part, then rest or morph target), measures (before, after) of the control set, unmeasured (declared changes it \
     could not measure), undeclared_measures (measures that moved though no change names them or a prefix of them, \
     like eye.L for eye.L.width), unclosed (points that met a surface within gap in a morph target and moved more \
     than gap away from it) and, with displacements, transport (what the policy did not carry). Single-part steps replay \
     fields and controls, and displacements on matching topology. Use joints=[] in a field to record a shared static transform. \
     Optional fixed paths stay still only in this step. Inspect selection.driver and selection.step to revise the field. \
     Other coupled changes to several parts or the skeleton \
     keeps its output. See blocked and next to rerun on the pre-deform character",
    &[
        CHARACTER,
        FIELD,
        CONTROLS,
        param(
            "displacements",
            "{path: (N, 3)} meters per vertex, a JSON file in the CLI; applied after the field",
        )
        .of(Ty::Map(&POINTS_TY))
        .unit("m")
        .optional(),
        param(
            "transport",
            "how displacements reach morph targets: surface (a target takes the displacement at its closest point on \
             the part's rest surface, so a blink that lands on the lower lid stays on it) or vertex (a target keeps \
             its vertex's displacement); None is surface",
        )
        .of(Ty::Choice(&["surface", "vertex"]))
        .optional(),
        SET_PARAM,
        MAPPING.optional(),
        crate::core::connections::PREVIEW,
    ],
)
.footprint(Footprint {
    changes: &[
        "<covered parts>/positions",
        "<covered parts>/normals",
        "<covered parts>/morphs",
        "<covered parts>/recipe",
        "<bound layers>/*",
        "mapping/expressions",
        "skeleton/translations",
        "skeleton/inverse_binds",
        "skeleton/bind_reference",
    ],
    knock_on: &[
        "sculpt brushes replay on the changed rest shape with the saved vertex weights",
        "expression profiles solve again. Bound layers follow their driver. Explicitly targeting a bound part in deform detaches it",
        "morph deltas store displaced target minus displaced rest. Check intermediate blends separately",
        "joints follow nearby skinned vertices of the field's parts under its geodesic weights; a term's parts limit \
         what it moves, not the skin joints follow. Rigid group joints follow the fitted similarity. Inverse binds \
         retain the original rest transform",
        "hair and garments in parts follow by the same field; for large edits leave them out and bind them to the \
         surface with layer_bind first, then clearance and transfer_weights. layer_bind drops a part's own morphs and \
         keeps its offsets in model space, so on a large turn carry the offsets with the surface as the README shows. \
         Bind again after clearance",
        "displacements move only their parts: joints, rigid groups and attached parts are not carried and are listed \
         under transport",
    ],
    side_effects: &[
        "rigid groups can carry vertices beyond the falloff. Authored normals turn with the surface",
        "applies the edit as asked, folds included, and lists the folded faces under folds. Surfaces that cross are \
         not looked for",
    ],
})
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part", "bundled_data"])
.examples(&["edit = kata.deform(character, controls={\"waist_width\": -0.02})\nprint(edit.receipt.summary())"]);

pub const DISPLACE: OpSpec = crate::spec::op(
    "deform_displace",
    "Where these points would go under deform with this field and controls; with path, that part's masks, rigid \
     group and geodesic distance (interpolated on the rest surface) apply, so the part's own positions come back as \
     deform would move them; None applies every term",
    &[
        CHARACTER,
        param("points", "points (N, 3), a JSON file in the CLI")
            .of(POINTS_TY)
            .unit("m"),
        FIELD,
        CONTROLS,
        PATH.optional(),
        SET_PARAM,
        MAPPING.optional(),
    ],
    &[],
)
.returns(POINTS_TY)
.errors(&["invalid_input", "unknown_part", "bundled_data"]);

pub const CONTROL_SET: OpSpec = crate::spec::op(
    "deform_controls",
    "The bundled control set, body and face: controls (help, unit, typical range, terms per unit, the joints each may \
     move with its skin (None: any), the measures each changes), measures (span between two points, height of a point, tilt in degrees of the line from one point to \
     another, width of a part or region in a band at a point), gap for unclosed, tolerance for measures and joint \
     motion, folds for telling collapsed and already squashed triangles. Face controls anchor on the standard landmarks annotate finds \
     (eye corners and lid chains, mouth corners and lip chains, nose tip) and on brow regions",
    &[],
    &[],
)
.returns(JSON_TY)
.errors(&["bundled_data"]);

/// The field, controls, control set and mapping deform and `deform_displace` share.
struct Shared {
    field: Option<FieldSpec>,
    controls: Option<BTreeMap<String, f64>>,
    set: ControlSet,
    mapping: Option<Mapping>,
}

impl Shared {
    fn read(args: &crate::Args<'_>) -> Result<Self, Error> {
        Ok(Self {
            field: args.json_opt("field")?,
            controls: args.json_opt("controls")?,
            set: control_set(args.json_opt("control_set")?)?,
            mapping: args.json_opt("mapping")?,
        })
    }

    fn request(&self) -> Request<'_> {
        Request {
            field: self.field.as_ref(),
            controls: self.controls.as_ref(),
            mapping: self.mapping.as_ref(),
            ..Request::default()
        }
    }
}

fn displacements(args: &crate::Args<'_>) -> Result<Option<Displacements>, Error> {
    match args.get("displacements") {
        crate::Arg::Map(entries) => entries
            .iter()
            .map(|(path, rows)| match rows {
                crate::Arg::F32(rows) => Ok((
                    path.clone(),
                    rows.rows::<3>(&format!("displacements[{path}]"))?.to_vec(),
                )),
                _ => Err(Error::Input(format!("displacements[{path}] needs a float32 array"))),
            })
            .collect::<Result<_, _>>()
            .map(Some),
        _ => args.json_opt("displacements"),
    }
}

fn run_deform(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let shared = Shared::read(args)?;
    let displacements = displacements(args)?;
    let request = Request {
        displacements: displacements.as_ref(),
        transport: args.json_opt("transport")?,
        ..shared.request()
    };
    let tree = args.character("character")?;
    let mut edit = deform(tree, &request, &shared.set)?;
    let dry = args.json("dry_run")?;
    if crate::core::connections::preview(&dry)? {
        edit.value = tree.clone();
        edit.receipt.mode = crate::Mode::Exact;
        edit.receipt.preview = serde_json::Value::Null;
        edit.receipt.next = edit.receipt.repeat.clone();
        edit.receipt.repeat["args"]["dry_run"] = dry;
    }
    Ok(crate::Out::edit(edit))
}

fn run_displace(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let shared = Shared::read(args)?;
    let points = args.f32("points")?.rows::<3>("points")?;
    let moved = displace(
        args.character("character")?,
        points,
        &shared.request(),
        args.str_opt("path")?,
        &shared.set,
    )?;
    Ok(crate::Out::rows(&moved))
}

pub const DOMAIN: crate::Domain = crate::Domain {
    name: "deform",
    summary: "reshape the rest shape with fields and controls",
    replays: &[record::REPLAY],
    ops: &[
        crate::Op::new(DEFORM, run_deform).recovery(record::recover),
        crate::Op::new(DISPLACE, run_displace),
        crate::Op::new(CONTROL_SET, |_| Ok(crate::Out::Json(SET.to_owned()))),
    ],
};
