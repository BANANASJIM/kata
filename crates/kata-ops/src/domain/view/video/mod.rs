//! Pictures as the frames of a video.
mod encode;

use kata_model::{OpSpec, Ty};
use serde::Serialize;

pub use encode::Settings;
use encode::{Build, Encoder};

use super::picture::{CHANNEL, PICTURE_TY, PICTURE_UNIT, PICTURES_HELP, Pictures, bundled, ends_in};
use crate::spec::{op, param};
use crate::{Args, Error, Out, input};

pub const VIDEO: OpSpec = op(
    "video",
    "Write pictures, in order, as the frames of an H.264 MP4 (yuv420p) for an agent that can watch video: renders \
     drawn by channel, image arrays as they are, like sheet. Every frame has the same even width and height. Give a \
     picture several times to hold it. The same frames give the same bytes. Renders keep all their channels, so for a \
     long video give sheets or arrays. Returns a summary: out, size, fps, frame_count, duration_seconds, the encoder \
     with the ffmpeg and x264 build, warnings (frames whose render shows nothing or has part of the model behind the \
     camera) and defaults used",
    &[
        param("frames", PICTURES_HELP).of(Ty::List(&PICTURE_TY)).unit(PICTURE_UNIT),
        param("out", "the .mp4 to write").of(Ty::File),
        param("fps", "frames per second; None keeps the bundled one, which defaults names")
            .of(Ty::Int)
            .unit("frames per second")
            .optional()
            .keyword(),
        CHANNEL,
    ],
    &[],
)
.returns(Ty::Object("VideoSummary"))
.errors(&["invalid_input", "bundled_data", "render", "io"])
.examples(&[
    "cam = kata.frame(character, part=\"head.face\")\nframes = [kata.render(character, cam.replace(orbit=[yaw, 0])) for yaw \
     in range(0, 360, 10)]\nkata.video(frames, \"turn.mp4\", fps=12)",
]);

#[derive(Serialize)]
struct EncoderInfo {
    #[serde(flatten)]
    settings: Settings,
    #[serde(flatten)]
    build: Build,
}

#[derive(Serialize)]
struct Summary {
    out: String,
    size: [usize; 2],
    fps: u32,
    frame_count: usize,
    duration_seconds: f64,
    encoder: EncoderInfo,
    warnings: Vec<String>,
    defaults: Vec<String>,
}

pub fn run_video(args: &Args<'_>) -> Result<Out, Error> {
    let bundled = bundled()?;
    let pictures = Pictures::read(args, "frames", bundled.palette)?;
    let out = args.file("out")?;
    if !ends_in(out, "mp4") {
        return Err(input(format!(
            "out {}: video writes an .mp4; write one picture with sheet(out=...) or Render.save",
            out.display()
        )));
    }
    let mut defaults = Vec::new();
    let fps = match args.json_opt::<u32>("fps")? {
        Some(0) => return Err(input("fps must be positive")),
        Some(fps) => fps,
        None => {
            defaults.push(format!("fps: {} (bundled)", bundled.fps));
            bundled.fps
        }
    };
    let size = pictures.size(0, "frames")?;
    if size.iter().any(|side| side % 2 == 1) {
        return Err(input(format!(
            "frames are {}x{}; an mp4 needs an even width and height, so render at an even size",
            size[0], size[1]
        )));
    }
    for index in 1..pictures.items.len() {
        let other = pictures.size(index, "frames")?;
        if other != size {
            return Err(input(format!(
                "frames[{index}] is {}x{} and frames[0] {}x{}; give frames of one size",
                other[0], other[1], size[0], size[1]
            )));
        }
    }
    let pixels = size.map(|side| u32::try_from(side).expect("a picture side fits"));
    let mut encoder = Encoder::start(out, pixels, fps, &bundled.encoder, &[])?;
    for index in 0..pictures.items.len() {
        encoder.write(&pictures.rgb(index))?;
    }
    let build = encoder.finish()?;
    let count = pictures.items.len();
    Ok(Out::json(&Summary {
        out: out.display().to_string(),
        size,
        fps,
        frame_count: count,
        duration_seconds: f64::from(u32::try_from(count).unwrap_or(u32::MAX)) / f64::from(fps),
        encoder: EncoderInfo {
            settings: bundled.encoder,
            build,
        },
        warnings: pictures.unseen("frame"),
        defaults,
    }))
}
