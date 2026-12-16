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
pub mod threshold;
mod vertices;
pub use vertices::smooth_normals;

use std::collections::BTreeMap;
use std::str::FromStr;

use kata_model::{Column, PartTree, SemanticPath};
use serde::Serialize;

pub use bind::{Coverage, Defaulted, Loss, Source};
pub use camera::{Camera, Derived, FIELDS as CAMERA_FIELDS, Hold, Lens, Values, aim, side};
pub use diagnostic::{curvature, heat, zebra};
pub use gpu::Adapter;
pub use light::{Basis, Frames, LIGHTS, Lit, LitLight};
pub use pick::{Crossing, SAME, SurfaceHit, beside, patches};
pub use program::{
    ABI, ABI_SOURCE, DEBUG, Input, Manifest, Param, Pass, Program, ProgramValue, Reads, ShadingChoice, builtins,
};
pub use recipe::{
    Aim, Backend, Bloom, Frame, Glow, Highlight, Light, Lighting, LightingChoice, Mark, Options, OutlineScale, Present,
    Projection, Recipe, Rim, Shading, Shadows, Shape, Site, Target,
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
    /// Draw from this camera, so two renders compare pixel for pixel.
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
            Some((part.path.as_str(), depths.reduce(f64::max)?))
        })
        .collect();
    let &(farthest, depth) = parts.iter().max_by(|a, b| a.1.total_cmp(&b.1))?;
    Some(format!(
        "camera: {} of {} parts reach behind it and are cut there, {farthest} {depth:.3} m behind; move position back \
         or, to keep the size, give height, which looks through from any distance",
        parts.len(),
        scene.shown.len()
    ))
}

/// Like [`render`], with what [`Setup`] gives.
pub fn render_through(
    tree: &PartTree,
    geometry: &BTreeMap<SemanticPath, Geometry>,
    recipe: &Recipe,
    options: &Options,
    setup: &Setup,
) -> Result<Render, Error> {
    let size = options.size;
    if size.contains(&0) {
        return Err(Error::Size(size));
    }
    check_display(recipe)?;
    let scene = Scene::new(tree, geometry, recipe)?;
    let given = match setup.camera.or(recipe.camera.as_ref()) {
        Some(camera) => *camera,
        None => scene.camera(recipe, size)?,
    };
    let camera = given.fill(size);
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
        size,
        matrix: camera.drawing(geometry.values().flat_map(|posed| posed.positions.iter().copied())),
    };
    let mut drawn = gpu::draw(tree, &scene, &view, options)?;
    if camera.mirrored() {
        drawn.mirror(size);
    }
    let mut defaults = lit.fallbacks();
    if camera != given {
        defaults.push(format!(
            "camera: shows more on two sides to fill a picture of {size:?}; its own shape is {:.4} wide to 1 high",
            given.values().aspect
        ));
    }
    let mut color = display(&mut drawn.linear, options.shading.background);
    let parts: Vec<SemanticPath> = scene.shown.iter().map(|part| part.path.clone()).collect();
    let highlights = highlight::apply(&mut color, &drawn.id, size, &parts, recipe, options)?;
    let mut losses = scene.losses(tree, program);
    let coverage = scene.coverage(tree, program, options.shading.base);
    let mut pixels = vec![0; scene.shown.len()];
    for [part, _] in drawn.id.iter().filter(|[part, _]| *part != u32::MAX) {
        pixels[*part as usize] += 1;
    }
    if pixels.iter().all(|&count| count == 0) && !scene.shown.is_empty() {
        losses.push(camera.missing(scene.shown.iter().flat_map(|part| part.points.iter().copied())));
    } else {
        losses.extend(behind(&scene, &camera));
    }
    let surfaces = pick::surfaces(&scene);
    let id: Vec<_> = drawn.id.iter().map(|id| id.map(u32::cast_signed)).collect();
    let depth = pick::depths(&camera, size, &surfaces, &id);
    Ok(Render {
        pending: Vec::new(),
        warnings: Vec::new(),
        size,
        camera,
        bounds: scene.shape.bounds(),
        recipe: recipe.clone(),
        options: options.clone(),
        adapter: drawn.adapter,
        parts,
        surfaces,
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
        depth,
        normal: drawn.surface.iter().map(|&[x, y, z, _]| [x, y, z]).collect(),
        id,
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
