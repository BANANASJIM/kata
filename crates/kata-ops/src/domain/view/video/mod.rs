mod encode;
mod head;
pub use head::Orbit;
mod sequence;

use std::collections::BTreeSet;
use std::fmt::Debug;
use std::path::Path;

use glam::{Quat, Vec3};
use kata_model::{Mapping, PartTree};
use kata_view::{Adapter, Canvas, Channel, Overlay, Target};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub use sequence::Sequence;

use crate::{Backend, Error, Overrides, Recipe, recipe, render_recipe};
use encode::{Build, Encoder, Settings};
use sequence::{Bundled, Frame, PoseDefaults, Resolved, SweepDefaults, Turntable};

const PROBE: [u32; 2] = [2, 2];

pub const VIDEO: &str = include_str!("../../../../../../assets/video.json");

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Defaults {
    fps: u32,
    size: [u32; 2],
    recipe: String,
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
    pub recipe: Option<Recipe>,
}

#[derive(Default)]
pub struct Options {
    pub recipe: Option<Recipe>,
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

fn frame_recipe(base: &Recipe, frame: &Frame) -> Result<Recipe, Error> {
    let mut recipe = base.clone();
    if let Some(camera) = &base.camera {
        let mut changes = serde_json::json!({"direction": frame.direction, "up": frame.up});
        if frame.angle != 0. {
            changes["orbit"] = serde_json::json!([frame.angle, 0.]);
        }
        recipe.camera = Some(camera.replace(&changes)?);
        return Ok(recipe);
    }
    recipe.direction = frame.direction.unwrap_or(recipe.direction);
    recipe.up = frame.up.unwrap_or(recipe.up);
    let turn = Quat::from_rotation_y(frame.angle.to_radians());
    recipe.direction = (turn * Vec3::from(recipe.direction)).to_array();
    recipe.up = (turn * Vec3::from(recipe.up)).to_array();
    Ok(recipe)
}

/// Let a camera from matrices turn about the middle of its character.
fn center(cells: &[Cell], recipes: &mut [Recipe]) {
    for (cell, recipe) in cells.iter().zip(recipes) {
        if let Some(camera) = &mut recipe.camera {
            let points = crate::evaluate(cell.tree);
            let [low, high] = kata_model::bounds(points.values().flat_map(|rows| rows.iter().copied()));
            *camera = camera.about(((Vec3::from(low) + Vec3::from(high)) * 0.5).as_dvec3());
        }
    }
}

struct Plan {
    fps: u32,
    cell_size: [u32; 2],
    canvas_size: [u32; 2],
    columns: usize,
    rows: usize,
    recipes: Vec<Recipe>,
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
    let base = if let Some(recipe) = options.recipe.clone() {
        recipe
    } else if head {
        defaults.push("recipe: front (head orbit)".into());
        recipe("front")?
    } else {
        defaults.push(format!("recipe: {:?} (bundled)", bundled.recipe));
        recipe(&bundled.recipe)?
    };
    let mut recipes: Vec<Recipe> = cells
        .iter()
        .map(|cell| cell.recipe.clone().unwrap_or_else(|| base.clone()))
        .collect();
    require(
        recipes.iter().all(|recipe| !recipe.isolate),
        "isolate frames a part per frame and cannot hold the camera still; use a recipe without isolate",
    )?;
    if let Sequence::Head(orbit) = sequence {
        orbit.register(cells, &mut recipes)?;
    }
    center(cells, &mut recipes);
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
    for frame in &resolved.frames {
        for recipe in &recipes {
            require(
                frame_recipe(recipe, frame)?.axes().is_ok(),
                &format!(
                    "frame {} ({}) has a direction and up that are zero or parallel; change up, like [0, 1, 0]",
                    frame.index, frame.label
                ),
            )?;
        }
    }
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
        recipes,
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

fn clear_band(recipe: &mut Recipe, band: usize, side: u32) -> Result<(), Error> {
    #[allow(clippy::cast_precision_loss)]
    let fraction = 2.0 * band as f32 / side as f32;
    require(
        fraction < 1.0,
        "the cell is too small for its label bands; give a larger size or label=false",
    )?;
    recipe.margin = recipe.margin.max(1.0 / (1.0 - fraction) - 1.0);
    Ok(())
}

fn union(bounds: Option<[[f32; 3]; 2]>, probed: [[f32; 3]; 2]) -> [[f32; 3]; 2] {
    kata_model::bounds(bounds.into_iter().flatten().chain(probed))
}

fn fixed_framing(
    cells: &[Cell],
    plan: &Plan,
    options: &Options,
    overlay: &Overlay,
) -> Result<(Vec<Recipe>, [f32; 3]), Error> {
    let frames = &plan.resolved.frames;
    let mut recipes = plan.recipes.clone();
    if plan.label {
        for recipe in &mut recipes {
            clear_band(recipe, overlay.band(), plan.cell_size[1])?;
        }
    }
    if plan.head {
        // Independent metric targets. A union across characters would reintroduce stature differences.
        let probe = render_recipe(cells[0].tree, recipes[0].clone(), &overrides(options, PROBE), None)?;
        return Ok((recipes, probe.options.shading.background));
    }
    let leader: Vec<usize> = (0..recipes.len())
        .map(|index| {
            (0..index)
                .find(|&earlier| recipes[earlier] == recipes[index])
                .unwrap_or(index)
        })
        .collect();
    let mut bounds: Vec<Option<[[f32; 3]; 2]>> = vec![None; cells.len()];
    let mut background = [0.0; 3];
    for (index, frame) in frames.iter().enumerate() {
        if index > 0 && frame.pose == frames[index - 1].pose {
            continue;
        }
        for (at, cell) in cells.iter().enumerate() {
            let probed = render_recipe(
                cell.tree,
                recipes[at].clone(),
                &overrides(options, PROBE),
                frame.pose.as_ref(),
            )?;
            background = probed.options.shading.background;
            bounds[leader[at]] = Some(union(bounds[leader[at]], probed.bounds));
        }
    }
    for (at, recipe) in recipes.iter_mut().enumerate() {
        let [min, max] = bounds[leader[at]].expect("a plan has frames and cells");
        recipe.target = if plan.resolved.orbits {
            let (low, high) = (Vec3::from(min), Vec3::from(max));
            Target::Point {
                at: ((low + high) * 0.5).to_array(),
                radius: (high - low).length() * 0.5,
            }
        } else {
            Target::Bounds { min, max }
        };
    }
    Ok((recipes, background))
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
    (recipes, background): &(Vec<Recipe>, [f32; 3]),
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
    let total = frames.len();
    let whole = [0, 0, plan.canvas_size[0] as usize, plan.canvas_size[1] as usize];
    let mut adapter = None;
    let mut losses = BTreeSet::new();
    let mut last = None;
    for (index, frame) in frames.iter_mut().enumerate() {
        let mut visible = Vec::new();
        let mut canvas = Canvas::new(plan.canvas_size, *background);
        for (position, member) in cells.iter().enumerate() {
            let render = render_recipe(
                member.tree,
                frame_recipe(&recipes[position], frame)?,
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
    let framing = fixed_framing(cells, &plan, options, &bundled.overlay)?;
    let drawn = draw(cells, &mut plan, options, &framing, &bundled, out)?;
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
            .zip(framing.0)
            .enumerate()
            .map(|(index, (cell, recipe))| Placement {
                index,
                label: cell.label.clone(),
                row: index / plan.columns,
                column: index % plan.columns,
                recipe,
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
