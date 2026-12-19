//! Headless rendering: color, depth, normal and ID readback through any camera, with agent-written shading.
mod bind;
mod camera;
mod canvas;
mod diagnostic;
mod draw;
mod gpu;
mod highlight;
mod image;
mod light;
mod pick;
mod program;
mod recipe;
mod review;
mod scene;
mod sheet;
mod structured;
mod vertices;
pub use vertices::smooth_normals;

use std::collections::BTreeMap;
use std::str::FromStr;

use kata_model::{Column, Material, PartTree, SemanticPath};
use serde::Serialize;

pub use bind::{Coverage, Defaulted, Loss, Source};
pub use camera::{Camera, Derived, FIELDS as CAMERA_FIELDS, Hold, Lens, Values, aim, side};
pub use diagnostic::{curvature, heat, zebra};
pub use gpu::{Adapter, TextureData};
pub use light::{Basis, Frames, LIGHTS, Lit, LitLight};
pub use pick::{Crossing, SurfaceHit};
pub use program::{
    ABI, ABI_SOURCE, DEBUG, Input, Manifest, Param, Pass, Program, ProgramValue, Reads, ShadingChoice, builtins,
};
pub use recipe::{
    Aim, Backend, Bloom, Frame, Glow, Highlight, Light, Lighting, LightingChoice, Mark, Options, OutlineScale, Present,
    Recipe, Rim, Shading, Shadows, Site,
};

pub use canvas::{Canvas, Overlay};
pub use highlight::Tally;
pub use image::{byte, encode, png_rgba};
pub use review::{
    Difference, FeatureReport, RampStop, Settings as ReviewSettings, mask, measure, overlay, ramp, relief,
    selected_faces,
};
pub use scene::{PartInput, selects};
pub use sheet::{Tile, sheet};

use scene::Scene;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Material(String),
    #[error("{pattern:?} matches no part; * matches any text; parts: {known}")]
    Pattern { pattern: String, known: String },
    #[error("highlight kind {kind:?} has no colour; options.highlight.colors names: {known}")]
    Highlight { kind: String, known: String },
    #[error("{count} lights are more than the renderer holds, {max}")]
    Lights { count: usize, max: usize },
    #[error("no lighting {name}; options.lighting names: {known}; or give a lighting value")]
    Lighting { name: String, known: String },
    #[error("{0}")]
    Camera(String),
    #[error("size {0:?} must be at least one pixel each way")]
    Size([u32; 2]),
    #[error("unknown channel {0}; use {names}", names = Channel::ALL.map(Channel::name).join(", "))]
    Channel(String),
    #[error("{0}")]
    Png(#[from] ::png::EncodingError),
    #[error("channel {0} holds unbounded floats and has no PNG; read it as an array, or write color")]
    NoPng(&'static str),
    #[error("{0}")]
    Gpu(String),
    #[error("no shading program {name}; built-in: {known}; or give a program value")]
    Shading { name: String, known: String },
    #[error("manifest {0}")]
    Manifest(String),
    #[error("{0}")]
    Wgsl(String),
    #[error("program {0}")]
    Pipeline(String),
    #[error("{0}")]
    Review(String),
    #[error("image: {0}")]
    Image(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Channel {
    Color,
    Present,
    Linear,
    Depth,
    Position,
    Normal,
    Id,
}

impl Channel {
    pub const ALL: [Self; 7] = [
        Self::Color,
        Self::Linear,
        Self::Depth,
        Self::Position,
        Self::Normal,
        Self::Id,
        Self::Present,
    ];
    pub const DEFAULT: [Self; 5] = [Self::Color, Self::Linear, Self::Depth, Self::Normal, Self::Id];

    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::Color => "color",
            Self::Present => "present",
            Self::Linear => "linear",
            Self::Depth => "depth",
            Self::Position => "position",
            Self::Normal => "normal",
            Self::Id => "id",
        }
    }
}

impl FromStr for Channel {
    type Err = Error;

    fn from_str(name: &str) -> Result<Self, Error> {
        Self::ALL
            .into_iter()
            .find(|channel| channel.name() == name)
            .ok_or_else(|| Error::Channel(name.to_owned()))
    }
}

/// Plain-data scene input for value-based rendering, with no `PartTree` or `SemanticPath`.
pub struct SceneInput<'a> {
    pub parts: Vec<PartInput<'a>>,
    pub materials: &'a BTreeMap<String, serde_json::Value>,
    pub images: &'a BTreeMap<String, TextureData>,
}

/// Output of value-based rendering: channels, exact camera, drawn slot names and diagnostics.
#[derive(Clone, Debug)]
pub struct Output {
    pub missing: Vec<String>,
    pub size: [u32; 2],
    pub camera: Camera,
    pub recipe: Recipe,
    pub options: Options,
    pub parts: Vec<String>,
    pub hidden: Vec<String>,
    pub warnings: Vec<String>,
    pub defaults: Vec<String>,
    pub losses: Vec<String>,
    pub color: Vec<[u8; 4]>,
    pub linear: Vec<[f32; 4]>,
    pub depth: Vec<f32>,
    pub normal: Vec<[f32; 3]>,
    pub id: Vec<[i32; 2]>,
}

#[derive(Clone, Debug)]
pub struct Geometry {
    pub positions: Column<[f32; 3]>,
    pub normals: Option<Column<[f32; 3]>>,
}

#[derive(Clone, Debug)]
pub struct Render {
    pub pending: Vec<SemanticPath>,
    pub warnings: Vec<String>,
    pub size: [u32; 2],
    /// The camera of this picture, widened to its shape.
    pub camera: Camera,
    pub recipe: Recipe,
    pub options: Options,
    pub adapter: Adapter,
    pub parts: Vec<SemanticPath>,
    surfaces: Vec<pick::Surface>,
    regions: Vec<BTreeMap<String, Column<u32>>>,
    pub hidden: Vec<SemanticPath>,
    pub highlights: Vec<Tally>,
    pub lit: Lit,
    pub program: ProgramSummary,
    pub coverage: Vec<Coverage>,
    pub pixels: Vec<usize>,
    pub losses: Vec<String>,
    /// What the camera leaves out that a reader of the picture would not expect; also one of the losses.
    pub unseen: Option<String>,
    pub defaults: Vec<String>,
    pub color: Vec<[u8; 4]>,
    pub linear: Vec<[f32; 4]>,
    pub depth: Vec<f32>,
    pub normal: Vec<[f32; 3]>,
    pub id: Vec<[i32; 2]>,
}

/// The program a render drew with.
#[derive(Clone, Debug, Serialize)]
pub struct ProgramSummary {
    pub name: String,
    pub abi: String,
    pub reads: Reads,
}

fn check_display(recipe: &Recipe) -> Result<(), Error> {
    if let Some(bloom) = recipe.present.and_then(|p| p.bloom)
        && (!bloom.sigma.is_normal()
            || bloom.sigma <= 0.
            || bloom.threshold < 0.
            || bloom.strength < 0.
            || (bloom.redistribute && bloom.strength > 1.))
    {
        return Err(Error::Review(
            "present.bloom needs positive sigma in pixels and nonnegative strength and threshold, strength at most 1 with redistribute".into(),
        ));
    }
    Ok(())
}

/// The 8-bit picture of linear colour over the background, whose coverage is spent here.
fn display(linear: &mut [[f32; 4]], background: [f32; 3]) -> Vec<[u8; 4]> {
    let [br, bg, bb] = background.map(image::byte);
    linear
        .iter_mut()
        .map(|pixel| {
            let [lr, lg, lb, coverage] = *pixel;
            pixel[3] = 1.;
            if coverage == 0. {
                return [br, bg, bb, 255];
            }
            let [red, green, blue] = [lr, lg, lb].map(|channel| image::byte(image::encode(channel)));
            [red, green, blue, u8::MAX]
        })
        .collect()
}

/// What a perspective camera stands too near to show.
fn behind(scene: &Scene, camera: &Camera) -> Option<String> {
    let parts: Vec<(&str, f64)> = scene
        .shown
        .iter()
        .filter_map(|part| {
            let depths = part.points.iter().filter_map(|&point| camera.behind(point));
            Some((part.name, depths.reduce(f64::max)?))
        })
        .collect();
    let &(farthest, depth) = parts.iter().max_by(|a, b| a.1.total_cmp(&b.1))?;
    Some(format!(
        "camera: {} of {} parts reach behind it, up to {depth:.3} m in {farthest}, and are cut there; move position \
         back or, to keep the size, give height, which looks through from any distance",
        parts.len(),
        scene.shown.len()
    ))
}

struct DrawnCore {
    size: [u32; 2],
    camera: Camera,
    parts: Vec<String>,
    hidden: Vec<String>,
    surfaces: Vec<pick::Surface>,
    regions: Vec<BTreeMap<String, Column<u32>>>,
    highlights: Vec<Tally>,
    lit: Lit,
    program: ProgramSummary,
    coverage: Vec<Coverage>,
    pixels: Vec<usize>,
    losses: Vec<String>,
    unseen: Option<String>,
    defaults: Vec<String>,
    warnings: Vec<String>,
    adapter: Adapter,
    color: Vec<[u8; 4]>,
    linear: Vec<[f32; 4]>,
    depth: Vec<f32>,
    normal: Vec<[f32; 3]>,
    id: Vec<[i32; 2]>,
}

fn render_core(
    (scene, batches): (&Scene, Option<&Scene>),
    materials: &BTreeMap<String, Material>,
    images: &BTreeMap<String, TextureData>,
    given: &Camera,
    recipe: &Recipe,
    options: &Options,
    frames: &Frames,
) -> Result<DrawnCore, Error> {
    let size = options.size;
    let camera = given.fill(size);
    let lit = light::resolve(recipe, options, frames, &camera)?;
    let program = &recipe
        .shading
        .as_ref()
        .map_or_else(|| Program::builtin(&options.shading.program), Program::choose)?;
    let view = gpu::View {
        camera: &camera,
        lit: &lit,
        head: light::head(frames, &camera),
        outline: recipe.outline,
        shadows: recipe.shadows,
        msaa: recipe.msaa && !program.manifest.raw,
        program,
        size,
        matrix: camera.drawing(scene.shown.iter().flat_map(|part| part.points.iter().copied())),
    };
    let visible = batches.unwrap_or(scene);
    let mut drawn = gpu::draw(materials, images, visible, &view, options)?;
    if let Some(batches) = batches {
        batches.remap(&mut drawn.id);
    }
    if camera.mirrored() {
        drawn.mirror(size);
    }
    let mut defaults = lit.fallbacks();
    if camera != *given {
        defaults.push(format!(
            "camera: shows more on two sides to fill a picture of {size:?}; its own shape is {:.4} wide to 1 high",
            given.values().aspect
        ));
    }
    let mut color = display(&mut drawn.linear, options.shading.background);
    let parts: Vec<String> = scene.shown.iter().map(|part| part.name.to_owned()).collect();
    let highlights = highlight::apply(&mut color, &drawn.id, size, &parts, recipe, options)?;
    let mut losses = visible.losses(materials, program);
    let coverage: Vec<_> = visible.coverage(materials, program, options.shading.base);
    let mut pixels = vec![0; scene.shown.len()];
    for [part, _] in drawn.id.iter().filter(|[part, _]| *part != u32::MAX) {
        pixels[*part as usize] += 1;
    }
    let unseen = if pixels.iter().all(|&count| count == 0) && !scene.shown.is_empty() {
        Some(camera.missing(scene.shown.iter().flat_map(|part| part.points.iter().copied())))
    } else {
        behind(scene, &camera)
    };
    losses.extend(unseen.clone());
    let surfaces = pick::surfaces(scene);
    let id: Vec<_> = drawn.id.iter().map(|id| id.map(u32::cast_signed)).collect();
    let depth = pick::depths(&camera, size, &surfaces, &id);
    Ok(DrawnCore {
        size,
        camera,
        parts,
        hidden: scene.hidden.clone(),
        surfaces,
        regions: scene.shown.iter().map(|part| part.mesh.regions.clone()).collect(),
        highlights,
        lit,
        program: ProgramSummary {
            name: program.manifest.name.clone(),
            abi: program.manifest.abi.clone(),
            reads: program.reads.clone(),
        },
        coverage,
        pixels,
        losses,
        unseen,
        defaults,
        warnings: drawn
            .fallback
            .iter()
            .map(|why| {
                format!(
                    "drawn on the software adapter {} because the GPU was not available: {why}",
                    drawn.adapter.name
                )
            })
            .collect(),
        adapter: drawn.adapter,
        color,
        linear: drawn.linear,
        depth,
        normal: drawn.surface.iter().map(|&[x, y, z, _]| [x, y, z]).collect(),
        id,
    })
}

/// Draw plain scene values from a JSON camera (`null`, `[yaw, pitch]`, direction vector, or camera fields).
pub fn render_values(
    input: &SceneInput<'_>,
    camera: &serde_json::Value,
    recipe: &Recipe,
    options: &Options,
    frames: &Frames,
) -> Result<Output, Error> {
    if options.size.contains(&0) {
        return Err(Error::Size(options.size));
    }
    check_display(recipe)?;
    let scene = Scene::from_parts(&input.parts, recipe)?;
    let points: Vec<[f32; 3]> = if camera.is_object() {
        Vec::new()
    } else {
        scene
            .shown
            .iter()
            .flat_map(|part| part.points.iter().copied())
            .collect()
    };
    let given = Camera::from_value(camera, &points, options.size)?;
    let batches = scene.batches()?;
    let mut prepared = structured::prepare(input, &batches, options.shading.base)?;
    let core = render_core(
        (&scene, Some(&batches)),
        &prepared.materials,
        &prepared.images,
        &given,
        recipe,
        options,
        frames,
    )?;

    for entry in &core.coverage {
        prepared.losses.extend(
            entry
                .losses
                .iter()
                .map(|loss| format!("{}: {} {}", entry.material, loss.semantic, loss.reason)),
        );
    }
    prepared.losses.extend(core.losses);
    Ok(Output {
        size: core.size,
        camera: core.camera,
        recipe: recipe.clone(),
        options: options.clone(),
        parts: core.parts,
        missing: prepared.missing.into_iter().collect(),
        hidden: core.hidden,
        warnings: core.warnings,
        defaults: core.defaults,
        losses: prepared.losses,
        color: core.color,
        linear: core.linear,
        depth: core.depth,
        normal: core.normal,
        id: core.id,
    })
}

pub fn render(
    tree: &PartTree,
    geometry: &BTreeMap<SemanticPath, Geometry>,
    given: &Camera,
    recipe: &Recipe,
    options: &Options,
    frames: &Frames,
) -> Result<Render, Error> {
    if options.size.contains(&0) {
        return Err(Error::Size(options.size));
    }
    check_display(recipe)?;
    let parts: Vec<PartInput<'_>> = tree
        .parts
        .iter()
        .map(|(path, mesh)| {
            let posed = &geometry[path];
            PartInput {
                name: path.as_str(),
                slots: &[],
                assignments: &[],
                mesh,
                positions: &posed.positions,
                normals: posed.normals.clone(),
            }
        })
        .collect();
    let images: BTreeMap<String, TextureData> = tree
        .images
        .iter()
        .map(|(name, image)| (name.clone(), TextureData::Encoded(image.data.clone())))
        .collect();
    let scene = Scene::from_parts(&parts, recipe)?;
    let core = render_core((&scene, None), &tree.materials, &images, given, recipe, options, frames)?;
    let parse = |name: String| name.parse::<SemanticPath>().expect("part name came from PartTree");
    Ok(Render {
        pending: Vec::new(),
        warnings: core.warnings,
        size: core.size,
        camera: core.camera,
        recipe: recipe.clone(),
        options: options.clone(),
        adapter: core.adapter,
        parts: core.parts.into_iter().map(parse).collect(),
        surfaces: core.surfaces,
        regions: core.regions,
        hidden: core.hidden.into_iter().map(parse).collect(),
        highlights: core.highlights,
        lit: core.lit,
        program: core.program,
        coverage: core.coverage,
        pixels: core.pixels,
        losses: core.losses,
        unseen: core.unseen,
        defaults: core.defaults,
        color: core.color,
        linear: core.linear,
        depth: core.depth,
        normal: core.normal,
        id: core.id,
    })
}

#[derive(Debug, Serialize)]
pub struct Summary<'a> {
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    pub pending: &'a [SemanticPath],
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    pub warnings: &'a [String],
    pub size: [u32; 2],
    pub adapter: &'a Adapter,
    pub recipe: &'a Recipe,
    pub options: &'a Options,
    pub camera: &'a Camera,
    /// The nearest and farthest depth in the picture, which the depth PNG spans.
    pub depth: [f32; 2],
    pub parts: Vec<PartPixels<'a>>,
    pub hidden: &'a [SemanticPath],
    pub highlights: &'a [Tally],
    pub lighting: &'a Lit,
    pub program: &'a ProgramSummary,
    pub coverage: &'a [Coverage],
    pub defaults: &'a [String],
    pub losses: &'a [String],
}

#[derive(Debug, Serialize)]
pub struct PartPixels<'a> {
    pub path: &'a SemanticPath,
    pub pixels: usize,
}

impl Render {
    #[must_use]
    pub fn summary(&self) -> Summary<'_> {
        Summary {
            pending: &self.pending,
            warnings: &self.warnings,
            size: self.size,
            adapter: &self.adapter,
            recipe: &self.recipe,
            options: &self.options,
            camera: &self.camera,
            depth: self.depths(),
            parts: self
                .parts
                .iter()
                .zip(&self.pixels)
                .map(|(path, &pixels)| PartPixels { path, pixels })
                .collect(),
            hidden: &self.hidden,
            highlights: &self.highlights,
            lighting: &self.lit,
            program: &self.program,
            coverage: &self.coverage,
            defaults: &self.defaults,
            losses: &self.losses,
        }
    }

    #[must_use]
    pub fn project(&self, points: &[[f32; 3]]) -> Vec<[f32; 3]> {
        self.camera.project(self.size, points)
    }

    /// The side of a pixel at a depth, in metres.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn scale(&self, depth: f32) -> f32 {
        self.camera.pixel(self.size, f64::from(depth)) as f32
    }
}
