mod address;
mod camera;
pub mod pick;
mod picture;
mod sheet;
mod study;
mod video;

use kata_model::{JSON_TY, OpSpec, Ty};

use crate::Error;
use crate::spec::{CAMERA_TY, CHARACTER, MAPPING, op, param};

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
             shading: as the shading argument, lighting: as the lighting argument, \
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
    summary: "place cameras, render through them, read renders back, and lay pictures into sheets and videos",
    replays: &[],
    ops: &[
        crate::Op::new(camera::CAMERA, camera::run_camera),
        crate::Op::new(camera::FRAME, camera::run_frame),
        crate::Op::new(study::REVIEW, study::run_review),
        crate::Op::new(study::COMPARE, study::run_compare),
        crate::Op::new(study::FRAME, study::run_frame),
        crate::Op::new(address::ADDRESS, address::run_address),
        crate::Op::new(pick::PICK, run_pick),
        crate::Op::new(pick::EXPLAIN, run_explain),
        crate::Op::new(pick::PREVIEW, run_preview),
        crate::Op::contract(RENDER),
        crate::Op::new(sheet::SHEET, sheet::run_sheet),
        crate::Op::new(video::VIDEO, video::run_video),
        crate::Op::new(DEFAULT_RECIPE, |_| Ok(crate::Out::json(&crate::render::defaults()?))),
    ],
};
