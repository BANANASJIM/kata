mod address;
mod camera;
mod gap;
pub mod pick;
mod study;
pub mod video;

use kata_model::{CHARACTER_TY, JSON_TY, OpSpec, Param, Ty};

use crate::Error;
use crate::spec::{CAMERA_TY, CHARACTER, MAPPING, RECIPE, op, param};

const VIDEO_CHARACTER: Param = CHARACTER
    .with_help(
        "a character, or a list of cells (Python: each a Character, a (label, Character) or (label, \
         Character, camera) tuple, or {label, character, camera, recipe}; CLI: FILE plus --variants, a list of \
         {label, file, camera, recipe}); a cell is labeled by its label or its index and may carry its own camera and \
         recipe, like a front, side and back view of one character in one synchronized grid",
    )
    .of(Ty::Union(&[
        CHARACTER_TY,
        Ty::List(&Ty::Union(&[
            CHARACTER_TY,
            Ty::Tuple(&[Ty::Str, CHARACTER_TY]),
            Ty::Tuple(&[Ty::Str, CHARACTER_TY, CAMERA_TY]),
            Ty::Object("Cell"),
        ])),
    ]))
    .unit("degrees");
const VIDEO_FPS: Param = param("fps", "frames per second; None keeps the bundled one")
    .of(Ty::Int)
    .unit("frames per second")
    .optional()
    .keyword();
const VIDEO_SIZE: Param = param(
    "size",
    "[width, height] of one cell, in pixels; the canvas of an mp4 must come out even; None keeps the \
                 bundled size",
)
.of(Ty::Tuple(&[Ty::Int, Ty::Int]))
.unit("px")
.optional()
.keyword();
const VIDEO_BACKEND: Param = param(
    "backend",
    "auto (a GPU if there is one) or cpu (a software Vulkan adapter); None keeps the bundled one",
)
.of(Ty::Choice(&["auto", "cpu"]))
.optional()
.keyword();
const VIDEO_MAPPING: Param = MAPPING.optional().keyword();
const VIDEO_CHANNEL: Param = param("channel", "color, depth, normal or id, drawn as video; None is color")
    .of(Ty::Choice(&["color", "depth", "normal", "id"]))
    .optional()
    .keyword();
const VIDEO_LABEL: Param = param(
    "label",
    "draw the frame index and value, and the variant label on each cell of a grid; None keeps the \
                 bundled one",
)
.of(Ty::Bool)
.optional()
.keyword();
const VIDEO_COLUMNS: Param = param(
    "columns",
    "cells per row; None is the square root of the cell count, rounded up",
)
.of(Ty::Int)
.unit("cells")
.optional()
.keyword();

pub const RENDER: OpSpec = op(
    "render",
    "Draw a character from a camera into color (RGBA), depth (meters along the view direction), normal \
     (world space, unflipped, smooth where the part has normals) and ID channels; ID is (index into parts, face \
     index), -1 outside any part. Deterministic per backend: the same input gives the same bytes; across \
     backends only within tolerance. Returns a Render: any channel by name, like .color or .position, channels, \
     camera, parts, summary, project(points), png(channel) and save(file, channel='color'). The summary lists the camera, recipe, options, defaults used, \
     adapter used, and what the renderer ignored",
    &[
        CHARACTER,
        param(
            "camera",
            "a camera from camera or frame, a render, to look through its camera, or [yaw, pitch] in degrees, which \
             frames the whole character: [0, 0] is its front, yaw turns toward +X and pitch rises. None is the front. In \
             the CLI, the JSON a camera prints as",
        )
        .of(CAMERA_TY)
        .unit("degrees")
        .optional(),
        param(
            "recipe",
            "how to draw, whatever the camera: {hide: [PATH or glob like hair.* to leave out, with everything under \
             it], only: [the same, to draw alone], highlight: [{kind: intersection | contact | touch | detached, a: {path, faces: \
             [[first, last], ...]}, b: the same, optional} to colour by kind, with a legend], \
             shading: the name of a built-in program as for the shading argument, lighting: as the lighting argument, \
             outline: {unit: screen_ratio | world_mm, scale}, how outline widths scale, msaa: true for four colour \
             samples and filtered steps, shadows: {resolution: texels per side, default 2048, set 0 to disable, \
             fringe_follow: blend from head forward toward key, default 0.38}, present: {exposure in stops, tint: RGB \
             multipliers, bloom: {threshold in linear RGB, sigma in px, strength, redistribute: subtract the spread \
             energy from the source, strength 0..1}}}. Fields left out keep default_recipe()[\"recipe\"]",
        )
        .of(Ty::Object("Recipe"))
        .unit("as each field says")
        .optional()
        .keyword(),
        param("pose", "a pose to apply first, as for pose")
            .of(Ty::Object("Pose"))
            .optional()
            .keyword(),
        param("size", "[width, height] of the picture; None keeps the bundled size")
            .of(Ty::Tuple(&[Ty::Int, Ty::Int]))
            .unit("px")
            .optional()
            .keyword(),
        param(
            "backend",
            "auto (a GPU if there is one) or cpu (a software Vulkan adapter); None keeps the bundled one",
        )
        .of(Ty::Choice(&["auto", "cpu"]))
        .optional()
        .keyword(),
        MAPPING.optional().keyword(),
        param(
            "channels",
            "color, linear, depth, normal, id, and on request position (the world point in meters, NaN on background) \
             and present (display transform) in Python, None for the first five. color is the \
             8-bit sRGB preview of linear, the float32 linear RGBA the lights give, before any tone mapping; \
             the CLI writes one PNG, chosen with --channel",
        )
        .of(Ty::List(&Ty::Choice(&["color", "linear", "depth", "position", "normal", "id", "present"])))
        .optional()
        .keyword(),
        param(
            "lighting",
            "a name from default_recipe()[\"options\"][\"lighting\"], or a value {lights: [{frame: head | body \
             | camera, direction: [x, y, z] | {yaw, pitch} in degrees, color: linear RGB, intensity}], ambient: \
             {color, intensity}, rim: {color, intensity, power} (optional, a Fresnel rim), time, seed, cool (optional cool ramp mix)}; a light \
             turns with its frame: head and body follow the joints default_recipe()[\"options\"][\"frames\"] \
             names in the posed character, with right, up and forward its rest-pose +X, +Y and +Z; camera has \
             right, up and forward toward the viewer; yaw turns toward right and pitch toward up; a missing \
             head falls back to body, then camera, and the summary's defaults say so; hybrid casts from the first light for shadow.receive materials; \
             None keeps the recipe's, or the bundled one; the summary's lighting gives each light's world \
             direction",
        )
        .of(Ty::Union(&[Ty::Str, Ty::Object("Lighting")]))
        .optional()
        .keyword(),
        param(
            "shading",
            "the shading program: a built-in name from default_shading() (hybrid, the default, cel, pbr, mtoon, debug.<input semantic or effect>, toon: a two-tone \
             ramp; clay: one matte colour for judging the surface; flat: the base colour unlit), or a program \
             from load_shading; None keeps the recipe's, or the bundled one. The summary's program gives its \
             name and reads, and coverage per material the data it leaves unread (losses) and the defaults its \
             inputs take (value and source: class, manifest or registry)",
        )
        .of(Ty::Union(&[Ty::Str, crate::spec::PROGRAM_TY]))
        .optional()
        .keyword(),
    ],
    &[],
)
.returns(Ty::Value("Render"))
.errors(&[
    "invalid_input",
    "unknown_part",
    "unknown_name",
    "bundled_data",
    "render",
])
.examples(&[
    "kata.render(character, [30, -20]).save(\"picture.png\")",
    "image = kata.render(character, kata.frame(character, bone=\"head\", fov=25))\ncloser = kata.render(character, \
     image.camera.replace(crop=[0.3, 0.4, 0.3, 0.3]))",
]);

pub const REVIEW_HEAD: OpSpec = op(
    "review_head",
    "Render synchronized head orbits with Kata shading, each cell framed on its own head by anatomy. \
     +Z front, +Y up. Each frame gives yaw, pitch, camera vectors and visible pixels by part in cell order \
     (zero counts omitted). Use index / fps to seek. A single view can be saved as PNG.",
    &[
        VIDEO_CHARACTER,
        param("out", "MP4 file to write, or a .png for a one-frame sequence").of(Ty::File),
        param(
            "orbit",
            "steps per full yaw ring (72), pitches in degrees ([0,30,60,90,-30,-60,-90]). \
               Each pole holds half a second. Optional views [[yaw,pitch],...] replace all rings.",
        )
        .of(Ty::Object("Orbit"))
        .optional()
        .keyword(),
        param(
            "camera",
            "a camera to turn about its look_at instead, like one from frame",
        )
        .of(CAMERA_TY)
        .unit("degrees")
        .optional()
        .keyword(),
        RECIPE,
        VIDEO_FPS,
        VIDEO_SIZE,
        VIDEO_BACKEND,
        VIDEO_MAPPING,
        VIDEO_CHANNEL,
        VIDEO_LABEL,
        VIDEO_COLUMNS,
    ],
    &[],
)
.returns(Ty::Object("VideoSummary"))
.errors(&["invalid_input", "bundled_data", "render", "io"])
.examples(&["kata.review_head(character, 'head.mp4')"]);

pub const RENDER_VIDEO: OpSpec = op(
    "render_video",
    "Render a sequence of frames of one or more characters into an H.264 MP4 (yuv420p) for an agent that can \
     watch video; a .png out takes a one-frame sequence and writes the comparison sheet. Several characters are \
     laid out as a grid of cells, every cell drawn from the same camera and the same sequence frame, labeled \
     with its variant. The camera is held still across the whole sequence; [yaw, pitch] frames every pose of \
     every cell at once. Deterministic per backend: the same input \
     gives the same bytes. The summary lists the resolved sequence, per cell its placement, camera and recipe, per \
     frame its label, values and hold, the encoder with the ffmpeg and x264 build, defaults used, adapter used, \
     and what the renderer ignored",
    &[
        VIDEO_CHARACTER,
        param(
            "sequence",
            "one of {head: orbit} (see review_head); {turntable: {frames, degrees, start, pose}} (frame i at start + degrees * i / frames about \
             +Y, positive counter-clockwise seen from above); {poses: {set: POSE SET, between, hold}} (each \
             pose, held hold seconds, with between interpolated frames toward the next, each turn along its \
             shortest arc, so 350 to 10 degrees is 20 degrees); {sweep: {expression: NAME | morph: {part, \
             morph}, from, to, frames}} (weights from to, ends included); {frames: [{label, pose, camera, hold}]} (hold in seconds, default bundled, so a sampler at 1 frame a second sees every one); \
             {still: {pose, hold}}; absent fields take the bundled values, which the summary lists; a JSON file \
             in the CLI",
        )
        .of(Ty::Object("Sequence")),
        param("out", "MP4 file to write, or a .png for a one-frame sequence").of(Ty::File),
        param(
            "camera",
            "as for render; a turntable turns it about its look_at; None is the bundled side",
        )
        .of(CAMERA_TY)
        .unit("degrees")
        .optional()
        .keyword(),
        RECIPE,
        VIDEO_FPS,
        VIDEO_SIZE,
        VIDEO_BACKEND,
        VIDEO_MAPPING,
        VIDEO_CHANNEL,
        VIDEO_LABEL,
        VIDEO_COLUMNS,
    ],
    &[],
)
.returns(Ty::Object("VideoSummary"))
.errors(&["invalid_input", "bundled_data", "render", "io"]);

pub const DEFAULT_VIDEO: OpSpec = op(
    "default_video",
    "The bundled values render_video uses where the sequence or arguments give none: fps, cell size, camera, \
     hold, turntable, sweep, label overlay, id palette and encoder settings",
    &[],
    &[],
)
.returns(JSON_TY)
.errors(&["bundled_data"]);

pub const DEFAULT_RECIPE: OpSpec = op(
    "default_recipe",
    "What render uses unless told: recipe, how a character is drawn, and options (size, backend, shading, lighting, \
     frames), as plain values to read, change and pass back",
    &[],
    &[],
)
.returns(JSON_TY)
.errors(&["bundled_data"]);

fn run_pick(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let pixels: Vec<[u32; 2]> = args.json_opt("pixels")?.unwrap_or_default();
    pick::pick(args.render("render")?, &pixels, args.json_opt("rect")?).map(|picked| crate::Out::json(&picked))
}

fn area<'a>(args: &'a crate::Args, [w, h]: [u32; 2]) -> Result<pick::Area<'a>, Error> {
    let mask = match args.get("mask") {
        crate::Arg::None => None,
        crate::Arg::Bools(array) if array.shape == [h as usize, w as usize] => Some(array.values.as_slice()),
        _ => return Err(crate::input(format!("give mask shape [{h},{w}]"))),
    };
    Ok(pick::Area {
        rect: args.json_opt("rect")?,
        mask,
    })
}

fn run_explain(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let frame = args.frame("render")?;
    let pixels: Vec<[u32; 2]> = args.json_opt("pixels")?.unwrap_or_default();
    let query = pick::Query {
        sample: args.json_opt("sample")?,
        pixels: &pixels,
        area: area(args, frame.render.size)?,
        behind: args.json_opt("behind")?.unwrap_or(3),
        delta: args.json_opt("delta")?,
    };
    Ok(crate::Out::json(&pick::explain(frame, &query)?))
}

fn run_preview(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let frame = args.frame("render")?;
    let (after, report) = pick::preview(frame, args.character("character")?, area(args, frame.render.size)?)?;
    Ok(crate::Out::Tuple(vec![
        crate::Out::Render(Box::new(after)),
        crate::Out::json(&report),
    ]))
}

pub const DOMAIN: crate::Domain = crate::Domain {
    name: "view",
    summary: "place cameras, render images and videos through them, and read renders back",
    replays: &[],
    ops: &[
        crate::Op::new(camera::CAMERA, camera::run_camera),
        crate::Op::new(camera::FRAME, camera::run_frame),
        crate::Op::new(study::REVIEW, study::run_review),
        crate::Op::new(study::COMPARE, study::run_compare),
        crate::Op::new(study::FRAME, study::run_frame),
        crate::Op::new(gap::FACE_GAP, gap::run_face_gap),
        crate::Op::new(address::ADDRESS, address::run_address),
        crate::Op::new(pick::PICK, run_pick),
        crate::Op::new(pick::EXPLAIN, run_explain),
        crate::Op::new(pick::PREVIEW, run_preview),
        crate::Op::contract(RENDER),
        crate::Op::contract(REVIEW_HEAD),
        crate::Op::contract(RENDER_VIDEO),
        crate::Op::new(DEFAULT_VIDEO, |_| Ok(crate::Out::Json(video::VIDEO.to_owned()))),
        crate::Op::new(DEFAULT_RECIPE, |_| Ok(crate::Out::json(&crate::render::defaults()?))),
    ],
};
