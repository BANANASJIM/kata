//! Every combination of the given states from every given view: what shows, what is covered and what passes through
//! what. Reads geometry and the base texture's alpha only.
mod cross;
mod group;
mod report;
mod scan;
mod spot;
mod stage;

use kata_model::{JSON_TY, OpSpec, Param, Ty};

use crate::review::{BACKEND, SIZE, VIEWS};
use crate::spec::{CAMERA_TY, CHARACTER, MAPPING, TOUCH, op, param};
use crate::{Args, Error, Out};

const SWEEP: &str = include_str!("../../../../../../assets/sweep.json");

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Bundle {
    size: [u32; 2],
    views: Vec<[f64; 2]>,
    shading: String,
    /// Cosine to the viewing ray below which a face is edge-on and neither side shows.
    facing_min: f32,
    top: usize,
    layers: usize,
    stacks: usize,
    tile: u32,
    tile_min_px: u32,
    columns: usize,
    /// Half the size of the cross on a crossing's deepest point.
    marker: u32,
    mark: [u8; 3],
    /// How much a finding may differ from its mark, as a share and in millimeters.
    mark_slack: f64,
    mark_slack_mm: f64,
    /// Most pictures one call draws.
    pictures: usize,
    /// What an empty report does not rule out.
    unchecked: Vec<String>,
}

const STATES: Param = param(
    "states",
    "a list of axes, each a list of POSE as in pose; every combination of one pose per axis is a state. Axes apply in \
     order: turns of one joint follow each other, morph weights add up. A pose that is only a name is the rest. \
     Inline JSON in the CLI",
)
.of(Ty::List(&Ty::List(&Ty::Object("Pose"))));
const AT: Param = param(
    "at",
    "[x, y, z] of a place to look for crossings in; needs radius, and those outside the sphere are left out. The \
     cameras stay where they are",
)
.of(Ty::Tuple(&[Ty::Float, Ty::Float, Ty::Float]))
.unit("m")
.keyword()
.optional();
const RADIUS: Param = param("radius", "meters around at")
    .of(Ty::Float)
    .unit("m")
    .keyword()
    .optional();

pub const POSE_SWEEP: OpSpec = op(
    "pose_sweep",
    "Combine states, look from every view and report facts, never a verdict: hole (background with surface all \
     around it), exposed (a part seen where expect says covered), hidden (a part covered where expect says seen), \
     inside (the back of a face), pierce (surfaces through each other, depth_mm deep). Sightings \
     of one place join into one item over states and views, the largest first. A place whose faces change much between \
     poses can appear as several items. Holes go by ends, the share of their edge where a surface \
     stops rather than turns away: near 1 a gap in or between sheets, near 0 the space beside a limb. ends_px counts \
     those steps, as a tear can open into such a space. Crossings whose \
     faces show go before the rest, and culled backs before double-sided ones. An item has its parts, size (area_mm2, \
     depth_mm, or share of the part hidden), the pose names it occurs with per axis, how many states (in), views, and \
     at worst the state, view, pixel, point (m) and layers nearest first with part, face, side and distance behind the \
     first. A layer marked cut is removed there by the base texture's alpha, and from says whether geometry or \
     texture makes the finding. Shading plays no part. A hole lists the surfaces on its edge as layers. A camera \
     stays put over all states, [yaw, pitch] frames all of them at once, and views holds the cameras, ready for \
     render. A gap thinner than a pixel can be missed, so go closer with frame(character, direction, at=..., \
     radius=...). A tear that reaches the outline in a view is open background there and \
     no hole, so add views that show it closed. Surfaces that meet exactly edge on edge are no pierce. unchecked \
     repeats these three in the report, as an empty list does not rule them out. Returns a picture with one tile per item, plain beside marked, and the \
     report. not_seen_from lists the sides of the character no view looks at. Ask pose_sweep_at about a pixel",
    &[
        CHARACTER,
        STATES,
        VIEWS.with_help(
            "cameras as for render; None frames all states from the front, 45 and 90 degrees to both sides. Inline JSON in \
             the CLI",
        ),
        AT,
        RADIUS,
        param(
            "expect",
            "[{part: pattern, show: covered | seen, when: [pose names that must all be in the state, default none]}], \
             a pattern naming parts as render's hide does, or their regions. Inline JSON in the CLI",
        )
        .of(Ty::List(&Ty::Object("Expectation")))
        .keyword()
        .optional(),
        param(
            "intended",
            "findings to leave out and only count: [{kind (default any), parts: patterns that together match all its \
             parts, at, reach_mm, up_to, ends_px}], with parts or at. An item's mark covers that finding alone, at its \
             place and size, with the same states and size. A larger one comes back. With marks, pass \
             list(report['views'].values()) of the report they came from as views: [yaw, pitch] frames the character \
             anew, and a small edit elsewhere then brings many marked holes back. up_to bounds the size, in the \
             item's unit. \
             The character's allowed_contacts (with_relations) also silence pierce. Inline JSON in the CLI",
        )
        .of(Ty::List(&Ty::Object("IntendedFinding")))
        .keyword()
        .optional(),
        param("parts", "part patterns; None reports on every part, else a finding needs one of them")
            .of(Ty::List(&Ty::Str))
            .keyword()
            .optional(),
        TOUCH.keyword(),
        param("top", "items to list per kind, all for 0; None is the bundled number. omitted counts the rest")
            .of(Ty::Int)
            .unit("items")
            .keyword()
            .optional(),
        SIZE.with_help("[width, height] of one view; None is the bundled sweep size"),
        BACKEND,
        MAPPING.optional().keyword(),
    ],
    &[],
)
.returns(Ty::Tuple(&[Ty::Bytes, JSON_TY]))
.errors(&["invalid_input", "unknown_name", "bundled_data", "render"])
.examples(&["turns = [{\"name\": \"rest\"}, {\"name\": \"bent\", \"joints\": {\"knee\": {\"axis\": [1, 0, 0], \"degrees\": 60}}}]\n\
     png, report = kata.pose_sweep(character, [turns], expect=[{\"part\": \"body\", \"show\": \"covered\"}])\n\
     kata.pose_sweep(character, [turns], intended=[report[\"pierce\"][0][\"mark\"], {\"parts\": [\"belt\", \"skirt\"]}])"]);

pub const POSE_SWEEP_AT: OpSpec = op(
    "pose_sweep_at",
    "What lies under a pixel or small area of one pose_sweep view, over all states: each stack of layers, nearest \
     first, with part, side, distance behind the first as a range in mm and a face of each, the states that show it \
     and its share of the area there. Give the same states and size for the same pixels. Layers \
     marked cut are removed by the base texture's alpha. An empty stack is background",
    &[
        CHARACTER,
        STATES,
        param("camera", "as for render, or one of the report's views")
            .of(CAMERA_TY)
            .unit("degrees"),
        param("rect", "[x, y, width, height]; width and height 1 for a pixel")
            .of(Ty::Tuple(&[Ty::Int, Ty::Int, Ty::Int, Ty::Int]))
            .unit("px"),
        param("layers", "surfaces to follow along the ray; None is the bundled number")
            .of(Ty::Int)
            .unit("layers")
            .keyword()
            .optional(),
        param(
            "top",
            "stacks to list, all for 0; None is the bundled number. omitted counts the rest",
        )
        .of(Ty::Int)
        .unit("stacks")
        .keyword()
        .optional(),
        SIZE.with_help("[width, height] of one view; None is the bundled sweep size"),
        BACKEND,
        MAPPING.optional().keyword(),
    ],
    &[],
)
.returns(JSON_TY)
.errors(&["invalid_input", "unknown_name", "bundled_data", "render"])
.examples(&["item = report[\"hole\"][0][\"worst\"]\n\
     kata.pose_sweep_at(character, [turns], report[\"views\"][item[\"view\"]], [*item[\"pixel\"], 1, 1])"]);

pub(super) fn run_sweep(args: &Args<'_>) -> Result<Out, Error> {
    let stage = stage::Stage::new(args, crate::args::views(args, "views")?)?;
    let ask = report::Ask {
        expect: args.json_opt("expect")?.unwrap_or_default(),
        intended: args.json_opt("intended")?.unwrap_or_default(),
        parts: args.json_opt("parts")?,
        touch: args.json_opt("touch")?,
        top: args.json_opt("top")?,
    };
    report::sweep(&stage, &ask).map(Out::picture)
}

pub(super) fn run_at(args: &Args<'_>) -> Result<Out, Error> {
    let camera = crate::View::read(&args.json("camera")?)?;
    let stage = stage::Stage::new(args, Some(vec![camera]))?;
    let found = spot::at(
        &stage,
        args.json("rect")?,
        args.json_opt("layers")?,
        args.json_opt("top")?,
    )?;
    Ok(Out::json(&found))
}
