mod bind;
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
pub mod threshold;
mod vertices;
pub use vertices::smooth_normals;

use std::collections::BTreeMap;
use std::str::FromStr;

use kata_model::{Column, PartTree, SemanticPath};
use serde::Serialize;

pub use bind::{Coverage, Defaulted, Loss, Source};
pub use diagnostic::{curvature, heat, zebra};
pub use gpu::Adapter;
pub use light::{Basis, Frames, LIGHTS, Lit, LitLight};
pub use pick::{Crossing, SAME, SurfaceHit, beside, patches};
pub use program::{
    ABI, ABI_SOURCE, DEBUG, Input, Manifest, Param, Pass, Program, ProgramValue, Reads, ShadingChoice, builtins,
};
pub use recipe::{
    Aim, Backend, Bloom, Camera, Frame, Glow, Highlight, Lens, Light, Lighting, LightingChoice, Mark, Options,
    OutlineScale, Present, Projection, Recipe, Rim, Shading, Shadows, Shape, Site, Target,
};

pub use canvas::{Canvas, Overlay};
pub use highlight::Tally;
pub use review::{
    Difference, FeatureReport, RampStop, Settings as ReviewSettings, mask, measure, overlay, ramp, relief,
    selected_faces,
};
pub use scene::hides as selects;
pub use sheet::{Tile, sheet};

use scene::Scene;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("target {target:?} matches no part; parts: {known}")]
    Target { target: String, known: String },
    #[error("hide {pattern:?} matches no part; * matches any text; parts: {known}")]
    Hide { pattern: String, known: String },
    #[error("highlight kind {kind:?} has no colour; options.highlight.colors names: {known}")]
    Highlight { kind: String, known: String },
    #[error("{count} lights are more than the renderer holds, {max}")]
    Lights { count: usize, max: usize },
    #[error("no lighting {name}; options.lighting names: {known}; or give a lighting value")]
    Lighting { name: String, known: String },
    #[error("target bone {0} was not resolved to bounds; the caller resolves bones through the skeleton")]
    Unresolved(String),
    #[error(
        "direction and up must be non-zero and not parallel; change up, like [0, 1, 0] for a side view or [0, 0, 1] for a top view"
    )]
    Direction,
    #[error("size {0:?} and crop {1:?} must give a non-empty window inside the frame")]
    Window([u32; 2], Option<[u32; 4]>),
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
    Normal,
    Id,
}

impl Channel {
    pub const ALL: [Self; 6] = [
        Self::Color,
        Self::Linear,
        Self::Depth,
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
    pub camera: Camera,
    pub bounds: [[f32; 3]; 2],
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
    pub defaults: Vec<String>,
    pub color: Vec<[u8; 4]>,
    pub linear: Vec<[f32; 4]>,
    pub depth: Vec<f32>,
    pub normal: Vec<[f32; 3]>,
    pub id: Vec<[i32; 2]>,
}

pub fn render(
    tree: &PartTree,
    geometry: &BTreeMap<SemanticPath, Geometry>,
    recipe: &Recipe,
    options: &Options,
) -> Result<Render, Error> {
    render_through(tree, geometry, recipe, options, &Setup::default())
}

/// What the caller resolves beyond the recipe.
#[derive(Clone, Debug, Default)]
pub struct Setup<'a> {
    /// Draw from this camera, so two renders compare pixel for pixel; its far plane follows the scene.
    pub camera: Option<&'a Camera>,
    pub frames: Frames,
    /// Draw with this program instead of the recipe's.
    pub program: Option<&'a Program>,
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

/// Like [`render`], with what [`Setup`] gives.
pub fn render_through(
    tree: &PartTree,
    geometry: &BTreeMap<SemanticPath, Geometry>,
    recipe: &Recipe,
    options: &Options,
    setup: &Setup,
) -> Result<Render, Error> {
    let [width, height] = options.size;
    let window = options.crop.unwrap_or([0, 0, width, height]);
    let [x, y, crop_width, crop_height] = window;
    let fits = |start: u32, length: u32, frame: u32| start.checked_add(length).is_some_and(|end| end <= frame);
    if crop_width == 0 || crop_height == 0 || !fits(x, crop_width, width) || !fits(y, crop_height, height) {
        return Err(Error::Window(options.size, options.crop));
    }
    check_display(recipe)?;
    let scene = Scene::new(tree, geometry, recipe)?;
    let mut camera = match setup.camera {
        Some(camera) => *camera,
        None => scene.camera(recipe, options.size, window)?,
    };
    scene.clip(&mut camera, recipe);
    let lit = light::resolve(recipe, options, &setup.frames, &camera)?;
    let named;
    let program = if let Some(program) = setup.program {
        program
    } else {
        named = Program::builtin(recipe.shading.as_ref().unwrap_or(&options.shading.program))?;
        &named
    };
    let view = gpu::View {
        camera: &camera,
        lit: &lit,
        head: light::head(&setup.frames, &camera),
        outline: recipe.outline,
        shadows: recipe.shadows,
        msaa: recipe.msaa && !program.manifest.raw,
        program,
        size: [crop_width, crop_height],
    };
    let mut drawn = gpu::draw(tree, &scene, &view, options)?;
    let defaults = lit.fallbacks();
    let mut color = preview(&mut drawn.linear, options);
    let parts: Vec<SemanticPath> = scene.shown.iter().map(|part| part.path.clone()).collect();
    let highlights = highlight::apply(
        &mut color,
        &drawn.id,
        [crop_width, crop_height],
        &parts,
        recipe,
        options,
    )?;
    let losses = scene.losses(tree, program, &camera, recipe);
    let coverage = scene.coverage(tree, program, options.shading.base);
    let mut pixels = vec![0; scene.shown.len()];
    for [part, _] in drawn.id.iter().filter(|[part, _]| *part != u32::MAX) {
        pixels[*part as usize] += 1;
    }
    Ok(Render {
        pending: Vec::new(),
        warnings: Vec::new(),
        size: [crop_width, crop_height],
        camera,
        bounds: scene.shape.bounds(),
        recipe: recipe.clone(),
        options: options.clone(),
        adapter: drawn.adapter,
        parts,
        surfaces: pick::surfaces(&scene),
        regions: scene.shown.iter().map(|part| part.mesh.regions.clone()).collect(),
        hidden: scene.hidden,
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
        defaults,
        color,
        linear: drawn.linear,
        depth: drawn
            .surface
            .iter()
            .zip(&drawn.id)
            .map(
                |(surface, id)| {
                    if id[0] == u32::MAX { f32::INFINITY } else { surface[3] }
                },
            )
            .collect(),
        normal: drawn.surface.iter().map(|&[x, y, z, _]| [x, y, z]).collect(),
        id: drawn.id.iter().map(|id| id.map(u32::cast_signed)).collect(),
    })
}

fn preview(linear: &mut [[f32; 4]], options: &Options) -> Vec<[u8; 4]> {
    let [br, bg, bb] = options.shading.background.map(image::byte);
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
        self.camera.project(points)
    }
}
