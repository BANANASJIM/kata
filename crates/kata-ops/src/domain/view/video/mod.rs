mod encode;
mod head;
use head::Head;
pub use head::Orbit;
mod sequence;

use std::collections::BTreeSet;
use std::fmt::Debug;
use std::path::Path;

use kata_model::{Mapping, PartTree};
use kata_view::{Adapter, Camera, Canvas, Channel, Overlay};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub use sequence::Sequence;

use crate::core::view::{MARGIN, points};
use crate::{Backend, Error, Overrides, Recipe, Subject, View, render};
use encode::{Build, Encoder, Settings};
use sequence::{Bundled, Frame, PoseDefaults, Resolved, SweepDefaults, Turntable};

pub const VIDEO: &str = include_str!("../../../../../../assets/video.json");

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Defaults {
    fps: u32,
    size: [u32; 2],
    direction: [f64; 2],
    head: Head,
    label: bool,
    hold: f32,
    turntable: Turntable,
    poses: PoseDefaults,
    sweep: SweepDefaults,
    overlay: Overlay,
    palette: Vec<[u8; 3]>,
    encoder: Settings,
}

pub(super) fn palette() -> Result<Vec<[u8; 3]>, Error> {
    Ok(crate::bundled::<Defaults>("bundled video", VIDEO)?.palette)
}

pub struct Cell<'a> {
    pub label: String,
    pub tree: &'a PartTree,
    pub camera: Option<View>,
    pub recipe: Option<Recipe>,
}

#[derive(Default)]
pub struct Options {
    pub camera: Option<View>,
    pub recipe: Recipe,
    pub fps: Option<u32>,
    pub size: Option<[u32; 2]>,
    pub backend: Option<Backend>,
    pub mapping: Option<Mapping>,
    pub channel: Option<Channel>,
    pub label: Option<bool>,
    pub columns: Option<u32>,
}

#[derive(Serialize)]
pub struct Placement {
    pub index: usize,
    pub label: String,
    pub row: usize,
    pub column: usize,
    pub camera: Camera,
    pub recipe: Recipe,
}

#[derive(Serialize)]
pub struct EncoderInfo {
    #[serde(flatten)]
    pub settings: Settings,
    #[serde(flatten)]
    pub build: Build,
}

#[derive(Serialize)]
pub struct Summary {
    pub out: String,
    pub size: [u32; 2],
    pub cell_size: [u32; 2],
    pub columns: usize,
    pub rows: usize,
    pub fps: u32,
    pub frame_count: usize,
    pub duration_seconds: f64,
    pub channel: &'static str,
    pub label: bool,
    pub adapter: Adapter,
    pub sequence: Value,
    pub cells: Vec<Placement>,
    pub frames: Vec<Frame>,
    pub encoder: Option<EncoderInfo>,
    pub defaults: Vec<String>,
    pub losses: Vec<String>,
}

fn require(ok: bool, message: &str) -> Result<(), Error> {
    ok.then_some(()).ok_or_else(|| Error::Input(message.to_owned()))
}

fn pick<T: Debug>(given: Option<T>, bundled: T, name: &str, defaults: &mut Vec<String>) -> T {
    given.unwrap_or_else(|| {
        defaults.push(format!("{name}: {bundled:?} (bundled)"));
        bundled
    })
}

/// The camera of one frame: its own, or a cell's turned as the frame asks.
fn frame_camera(base: &Camera, frame: &Frame, subject: &Subject, size: [u32; 2]) -> Result<Camera, Error> {
    if let Some(view) = &frame.camera {
        return view.round(subject, size);
    }
    let mut turn = serde_json::json!({"direction": frame.side});
    if frame.angle != 0. {
        turn["orbit"] = serde_json::json!([frame.angle, 0.]);
    }
    Ok(base.about(subject.center()).replace(&turn)?)
}

struct Plan {
    fps: u32,
    cell_size: [u32; 2],
    canvas_size: [u32; 2],
    columns: usize,
    rows: usize,
    views: Vec<View>,
    label: bool,
    channel: Channel,
    png: bool,
    head: bool,
    resolved: Resolved,
}

fn plan(
    cells: &[Cell],
    sequence: &Sequence,
    options: &Options,
    bundled: &Defaults,
    out: &Path,
    defaults: &mut Vec<String>,
) -> Result<Plan, Error> {
    require(!cells.is_empty(), "give at least one character")?;
    let fps = pick(options.fps, bundled.fps, "fps", defaults);
    require(fps > 0, "fps must be positive")?;
    let cell_size = pick(options.size, bundled.size, "size per cell", defaults);
    require(cell_size.iter().all(|&side| side > 0), "size must be positive")?;
    let head = matches!(sequence, Sequence::Head(_));
    let base = options.camera.unwrap_or_else(|| {
        defaults.push(format!("camera: {:?} (bundled)", bundled.direction));
        View::side(bundled.direction)
    });
    let views = cells.iter().map(|cell| cell.camera.unwrap_or(base)).collect();
    let mut resolved = sequence.resolve(
        &Bundled {
            hold: bundled.hold,
            fps,
            turntable: &bundled.turntable,
            poses: &bundled.poses,
            sweep: &bundled.sweep,
        },
        defaults,
    )?;
    let png = out
        .extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("png"));
    require(
        !png || resolved.frames.len() == 1,
        "a .png out takes a one-frame sequence, like still; give an .mp4 out for several frames",
    )?;
    if png {
        resolved.frames[0].hold = 1;
    }
    let count = cells.len();
    let square = (1..=count).find(|side| side * side >= count).unwrap_or(1);
    let columns = options.columns.map_or_else(
        || {
            defaults.push(format!("columns: {square} (derived from {count} cells)"));
            square
        },
        |columns| columns as usize,
    );
    require(columns > 0, "columns must be positive")?;
    let rows = count.div_ceil(columns);
    let scale = |count: usize, side: u32| u32::try_from(count).ok().and_then(|count| count.checked_mul(side));
    let (Some(width), Some(height)) = (scale(columns, cell_size[0]), scale(rows, cell_size[1])) else {
        return Err(Error::Input("the grid is too large".into()));
    };
    let canvas_size = [width, height];
    require(
        png || canvas_size.iter().all(|side| side % 2 == 0),
        "an mp4 needs an even width and height; choose a size whose columns x rows canvas is even",
    )?;
    let channel = pick(options.channel.map(Channel::name), "color", "channel", defaults);
    defaults.push(format!(
        "encoder: {} (bundled; the summary lists it)",
        bundled.encoder.codec
    ));
    Ok(Plan {
        fps,
        cell_size,
        canvas_size,
        columns,
        rows,
        views,
        label: pick(options.label, bundled.label, "label", defaults),
        channel: channel.parse()?,
        png,
        head,
        resolved,
    })
}

fn overrides(options: &Options, size: [u32; 2]) -> Overrides {
    Overrides {
        size: Some(size),
        backend: options.backend,
        mapping: options.mapping.clone(),
        ..Overrides::default()
    }
}

/// The room that keeps label bands clear of what a side frames.
fn margin(plan: &Plan, overlay: &Overlay) -> Result<f64, Error> {
    if !plan.label {
        return Ok(MARGIN);
    }
    #[allow(clippy::cast_precision_loss)]
    let fraction = 2.0 * overlay.band() as f64 / f64::from(plan.cell_size[1]);
    require(
        fraction < 1.0,
        "the cell is too small for its label bands; give a larger size or label=false",
    )?;
    Ok(MARGIN.max(1.0 / (1.0 - fraction) - 1.0))
}

/// What `[yaw, pitch]` frames: every pose of every cell at once, so nothing moves but the character and all cells
/// share one scale. A head orbit frames each cell's own head. A camera without a point to turn about turns about this.
fn subjects(cells: &[Cell], plan: &Plan, options: &Options, head: &Head) -> Result<Vec<Subject>, Error> {
    if plan.head {
        let subject = |(cell, view): (&Cell, &View)| match view {
            View::Camera(camera) if camera.turns_about().is_some() => {
                Subject::whole(points(&kata_kernel::evaluate(cell.tree), |_| true))
            }
            _ => head.subject(cell),
        };
        return cells.iter().zip(&plan.views).map(subject).collect();
    }
    let mut all = Vec::new();
    let mut last = None;
    for frame in &plan.resolved.frames {
        if last == Some(&frame.pose) {
            continue;
        }
        last = Some(&frame.pose);
        for cell in cells {
            let pose = frame.pose.as_ref();
            let posed = pose
                .map(|pose| crate::pose(cell.tree, pose, options.mapping.as_ref()))
                .transpose()?;
            let positions = kata_kernel::evaluate(posed.as_ref().unwrap_or(cell.tree));
            all.extend(points(&positions, |_| true));
        }
    }
    let subject = Subject::whole(all)?;
    Ok(vec![subject; cells.len()])
}

struct Drawn {
    adapter: Adapter,
    losses: BTreeSet<String>,
    build: Option<Build>,
}

fn draw(
    cells: &[Cell],
    plan: &mut Plan,
    options: &Options,
    cameras: &[Camera],
    subjects: &[Subject],
    bundled: &Defaults,
    out: &Path,
) -> Result<Drawn, Error> {
    let mut encoder = if plan.png {
        None
    } else {
        Some(Encoder::start(out, plan.canvas_size, plan.fps, &bundled.encoder, &[])?)
    };
    let cell = plan.cell_size.map(|side| side as usize);
    let overlay = &bundled.overlay;
    let frames = &mut plan.resolved.frames;
    let background = crate::render::options()?.shading.background;
    let total = frames.len();
    let whole = [0, 0, plan.canvas_size[0] as usize, plan.canvas_size[1] as usize];
    let mut adapter = None;
    let mut losses = BTreeSet::new();
    let mut last = None;
    for (index, frame) in frames.iter_mut().enumerate() {
        let mut visible = Vec::new();
        let mut canvas = Canvas::new(plan.canvas_size, background);
        for (position, member) in cells.iter().enumerate() {
            let camera = frame_camera(&cameras[position], frame, &subjects[position], plan.cell_size)?;
            let render = render(
                member.tree,
                &camera.into(),
                member.recipe.clone().unwrap_or_else(|| options.recipe.clone()),
                &overrides(options, plan.cell_size),
                frame.pose.as_ref(),
            )?;
            if plan.head {
                visible.push(
                    render
                        .parts
                        .iter()
                        .zip(&render.pixels)
                        .filter(|(_, count)| **count > 0)
                        .map(|(part, count)| (part.to_string(), serde_json::json!(count)))
                        .collect::<serde_json::Map<_, _>>(),
                );
            }
            adapter.get_or_insert_with(|| render.adapter.clone());
            losses.extend(render.losses.iter().cloned());
            let at = [(position % plan.columns) * cell[0], (position / plan.columns) * cell[1]];
            canvas.place(&render.rgb(plan.channel, &bundled.palette), cell, at);
            if plan.label && cells.len() > 1 {
                let corner = [at[0] + overlay.margin, at[1] + overlay.margin];
                canvas.text(&member.label, corner, overlay, [at[0], at[1], cell[0], cell[1]]);
            }
        }
        if plan.head {
            frame.values.insert("visible_pixels".into(), serde_json::json!(visible));
        }
        if plan.label {
            let text = format!("{}/{} {}", index + 1, total, frame.label);
            let bottom = canvas.size[1].saturating_sub(overlay.band());
            canvas.text(&text, [overlay.margin, bottom], overlay, whole);
        }
        if let Some(encoder) = &mut encoder {
            for _ in 0..frame.hold {
                encoder.write(&canvas.rgb)?;
            }
        } else {
            last = Some(canvas);
        }
    }
    let build = match (encoder, last) {
        (Some(encoder), _) => Some(encoder.finish()?),
        (None, Some(canvas)) => {
            let io = |source| Error::Io {
                file: out.display().to_string(),
                source,
            };
            std::fs::write(out, canvas.png()?).map_err(io)?;
            None
        }
        (None, None) => None,
    };
    Ok(Drawn {
        adapter: adapter.expect("a plan has frames and cells"),
        losses,
        build,
    })
}

pub fn render_video(cells: &[Cell], sequence: &Sequence, options: &Options, out: &Path) -> Result<Summary, Error> {
    let bundled: Defaults = crate::bundled("bundled video", VIDEO)?;
    let mut defaults = Vec::new();
    let mut plan = plan(cells, sequence, options, &bundled, out, &mut defaults)?;
    let subjects = subjects(cells, &plan, options, &bundled.head)?;
    let margin = margin(&plan, &bundled.overlay)?;
    let aspect = f64::from(plan.cell_size[0]) / f64::from(plan.cell_size[1]);
    let place = |(view, subject): (&View, &Subject)| match *view {
        View::Camera(camera) => Ok(camera),
        View::Side(side) => subject.frame(side, None, margin, aspect),
    };
    let cameras = plan
        .views
        .iter()
        .zip(&subjects)
        .map(place)
        .collect::<Result<Vec<_>, _>>()?;
    let drawn = draw(cells, &mut plan, options, &cameras, &subjects, &bundled, out)?;
    let count: usize = plan.resolved.frames.iter().map(|frame| frame.hold as usize).sum();
    Ok(Summary {
        out: out.display().to_string(),
        size: plan.canvas_size,
        cell_size: plan.cell_size,
        columns: plan.columns,
        rows: plan.rows,
        fps: plan.fps,
        frame_count: count,
        duration_seconds: f64::from(u32::try_from(count).unwrap_or(u32::MAX)) / f64::from(plan.fps),
        channel: plan.channel.name(),
        label: plan.label,
        adapter: drawn.adapter,
        sequence: plan.resolved.sequence,
        cells: cells
            .iter()
            .zip(cameras)
            .enumerate()
            .map(|(index, (cell, camera))| Placement {
                index,
                label: cell.label.clone(),
                row: index / plan.columns,
                column: index % plan.columns,
                camera,
                recipe: cell.recipe.clone().unwrap_or_else(|| options.recipe.clone()),
            })
            .collect(),
        frames: plan.resolved.frames,
        encoder: drawn.build.map(|build| EncoderInfo {
            settings: bundled.encoder,
            build,
        }),
        defaults,
        losses: drawn.losses.into_iter().collect(),
    })
}
