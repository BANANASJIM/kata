//! Headless rendering: color, depth, normal and ID readback through any camera, with agent-written shading.
mod camera;
mod clip;
mod draw;
mod gpu;
mod image;
mod light;
mod material;
#[cfg(test)]
mod material_tests;
mod pick;
mod program;
mod recipe;
mod scene;
mod vertices;

use std::collections::BTreeMap;

use serde::Serialize;

pub use camera::{Camera, Derived, Hold, Lens, Values, aim, side};
pub use clip::clipped_points;
pub use gpu::{Adapter, TextureData};
pub use light::{Basis, CAMERA, Frames, LIGHTS, Lit, LitLight};
pub use material::{
    BlendMode, ChannelType, CompareOp, Component, Coverage, CullMode, Defaulted, Encoding, Loss, Sampling,
    ShadowReceiveMode, Source, StencilOp, TangentAxis,
};
pub use program::{
    ABI, ABI_SOURCE, CullFace, DEBUG, Input, Manifest, Param, Pass, PassPhase, PassRequire, PassStencil, Program,
    ProgramValue, Reads, ShadingChoice, VertexMode, builtins,
};
pub use recipe::{
    Aim, Backend, Bloom, Glow, Light, Lighting, LightingChoice, MAX_SHADOW_LAYERS, Normals, Options, OutlineScale,
    OutlineUnit, Present, Recipe, Rim, Shading, ShadowLayer, Shadows, ToneMap,
};

pub use image::png_rgba;
pub use scene::PartInput;

use scene::Scene;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("{0}")]
    Geometry(String),
    #[error("{0}")]
    Material(String),
    #[error("{pattern:?} matches no part; * matches any text; parts: {known}")]
    Pattern { pattern: String, known: String },
    #[error("{count} lights are more than the renderer holds, {max}")]
    Lights { count: usize, max: usize },
    #[error("{0}")]
    Light(String),
    #[error("{0}")]
    Frame(String),
    #[error("no lighting {name}; options.lighting names: {known}; or give a lighting value")]
    Lighting { name: String, known: String },
    #[error("{0}")]
    Camera(String),
    #[error("size {0:?} must be at least one pixel each way")]
    Size([u32; 2]),
    #[error("{0}")]
    Png(String),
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
    #[error("image: {0}")]
    Image(String),
}

/// Geometry, material slots and images for a single scene.
pub struct SceneInput<'a> {
    pub parts: Vec<PartInput<'a>>,
    pub materials: &'a BTreeMap<String, serde_json::Value>,
    pub images: &'a BTreeMap<String, TextureData>,
}

/// Output of value-based rendering: channels, exact camera, drawn slot names and diagnostics.
#[derive(Clone, Debug)]
pub struct Output {
    pub missing: Vec<String>,
    pub warnings: Vec<String>,
    pub size: [u32; 2],
    /// The camera of this picture, widened to its shape.
    pub camera: Camera,
    pub recipe: Recipe,
    pub options: Options,
    pub adapter: Adapter,
    pub parts: Vec<String>,
    pub hidden: Vec<String>,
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
        return Err(Error::Image(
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

/// Every light, drawn shadow layer and drawn material that names a frame the caller did not give.
fn frame_fallbacks(view: &gpu::View, materials: &BTreeMap<String, material::StructuredMaterial>) -> Vec<String> {
    let lights = view.lit.lights.iter().enumerate();
    let lights = lights.map(|(index, light)| (format!("lighting.lights[{index}].frame"), light.asked.as_str()));
    let reads = &view.program.reads.material;
    let shadowed = view.shadows.resolution > 0 && !view.lit.lights.is_empty() && reads.contains("shadows");
    let layers = view.shadows.layers.iter().enumerate().filter(|_| shadowed);
    let layers =
        layers.filter_map(|(index, layer)| Some((format!("shadows.layers[{index}].frame"), layer.frame.as_deref()?)));
    let read = reads.contains("reference_frame");
    let materials = materials.iter().filter(|_| read).filter_map(|(name, material)| {
        Some((
            format!("{name}: kata_toon.reference_frame"),
            material.reference_frame.as_deref()?,
        ))
    });
    lights
        .chain(layers)
        .chain(materials)
        .filter_map(|(path, name)| light::fallback(view.frames, &path, name))
        .collect()
}

fn collect_defaults(scene: &Scene, camera: &Camera, given: &Camera, options: &Options) -> Vec<String> {
    let mut defaults = Vec::new();
    if camera != given {
        defaults.push(format!(
            "camera: shows more on two sides to fill a picture of {:?}; its own shape is {:.4} wide to 1 high",
            options.size,
            given.values().aspect
        ));
    }
    for part in &scene.shown {
        if part.is_curves() && part.mesh.column(kata_model::Level::Point, "curve_width").is_none() {
            defaults.push(format!(
                "curve_width: {} has no point['curve_width']; using default {:.4} m",
                part.name, options.shading.curve_width
            ));
        }
    }
    defaults
}

/// Every part whose faces turn away from its own normals.
fn inside_out<'a>(scene: &Scene, shaped: impl Iterator<Item = &'a kata_model::ShapeNormals>) -> Vec<String> {
    let against = scene.shown.iter().zip(shaped).filter(|(_, shape)| shape.against);
    against
        .map(|(part, _)| {
            format!(
                "{}: its faces are wound against its stored normals, so it is lit from inside",
                part.name
            )
        })
        .collect()
}

/// Every closed part whose faces turn inward. Drawn from both sides it looks right, so nothing else tells.
fn turned_inward(scene: &Scene) -> impl Iterator<Item = String> {
    let closed = |part: &&scene::Shown| kata_model::closed_inside_out(part.points, &part.mesh.indices);
    scene.shown.iter().filter(closed).map(|part| {
        format!(
            "{}: it is closed and its faces turn inward, so an outline, cull or an engine that hides back faces shows \
             its inside; turn them with mesh.flip_faces",
            part.name
        )
    })
}

fn render_core(
    scene: &Scene,
    input: &SceneInput,
    program: &Program,
    given: &Camera,
    recipe: &Recipe,
    options: &Options,
    frames: &Frames,
) -> Result<Output, Error> {
    let visible = &scene.batches()?;
    let prepared = material::prepare(input, visible, options.shading.base)?;
    let size = options.size;
    let camera = given.fill(size);
    let lit = light::resolve(recipe, options, frames, &camera)?;
    let normals = recipe.normals.unwrap_or(program.manifest.normals);
    let shaped = (normals == Normals::Shape).then(|| scene.shape_normals(options.shading.hard_edge_deg));
    let mut warnings = inside_out(scene, shaped.iter().flatten());
    warnings.extend(turned_inward(scene));
    let view = gpu::View {
        camera: &camera,
        lit: &lit,
        frames,
        outline: recipe.outline,
        cull: recipe.cull,
        clip: recipe.clip,
        shadows: &recipe.shadows,
        msaa: recipe.msaa && !program.manifest.raw,
        program,
        size,
        matrix: camera.drawing(scene.shown.iter().flat_map(|part| part.points.iter().copied())),
        normals: shaped.map(|parts| parts.into_iter().map(|part| part.normals).collect()),
    };

    let materials = &prepared.materials;
    let mut drawn = gpu::draw(materials, input.images, visible, &view, options)?;
    visible.remap(&mut drawn.id);
    if camera.mirrored() {
        drawn.mirror(size);
    }
    let mut defaults = frame_fallbacks(&view, materials);
    defaults.extend(collect_defaults(scene, &camera, given, options));
    if recipe.normals.is_none() && normals == Normals::Shape {
        defaults.push(format!(
            "normals: {} shades the shape the points form; give normals \"stored\" to see the meshes' own",
            program.manifest.name
        ));
    }
    warnings.extend(drawn.fallback.iter().map(|why| {
        format!(
            "drawn on the software adapter {} because the GPU was not available: {why}",
            drawn.adapter.name
        )
    }));
    let color = display(&mut drawn.linear, options.shading.background);
    let parts: Vec<String> = scene.shown.iter().map(|part| part.name.to_owned()).collect();

    let coverage: Vec<_> = visible.coverage(materials, program);
    let mut losses = prepared.losses;
    for entry in &coverage {
        losses.extend(
            entry
                .losses
                .iter()
                .map(|loss| format!("{}: {} {}", entry.material, loss.semantic, loss.reason)),
        );
    }
    losses.extend(visible.losses(materials, program));
    let mut pixels = vec![0; scene.shown.len()];
    for [part, _] in drawn.id.iter().filter(|[part, _]| *part != u32::MAX) {
        pixels[*part as usize] += 1;
    }
    let unseen = if pixels.iter().all(|&count| count == 0) && !scene.shown.is_empty() {
        Some(if recipe.clip.is_some() {
            "no surface visible with this clip plane and camera. Check the normal points to the side to keep".into()
        } else {
            camera.missing(scene.shown.iter().flat_map(|part| part.points.iter().copied()))
        })
    } else {
        behind(scene, &camera)
    };
    losses.extend(unseen.clone());
    let id: Vec<_> = drawn.id.iter().map(|id| id.map(u32::cast_signed)).collect();
    let depth = pick::depths(&camera, size, scene, &id, options.shading.curve_width);
    Ok(Output {
        missing: prepared.missing.into_iter().collect(),
        recipe: recipe.clone(),
        options: options.clone(),
        size,
        camera,
        parts,
        hidden: scene.hidden.clone(),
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
        warnings,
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
    light::validate_frames(frames)?;
    light::validate_layers(&recipe.shadows)?;
    if options.size.contains(&0) {
        return Err(Error::Size(options.size));
    }
    check_display(recipe)?;
    let mut scene = Scene::from_parts(&input.parts, recipe)?;
    let (program, uv_set) = recipe.program(options)?;
    if let Some(set) = uv_set {
        for part in &mut scene.shown {
            part.checker = Some(scene::Checker::new(part.mesh, set)?);
        }
    }
    let points: Vec<[f32; 3]> = if camera.is_object() {
        Vec::new()
    } else {
        let mut pts = Vec::new();
        for part in &scene.shown {
            let start = pts.len();
            if let Some(plane) = recipe.clip {
                let kept = if part.is_curves() {
                    clipped_points(part.points, part.edges, plane)?
                } else {
                    clipped_points(part.points, &part.mesh.indices, plane)?
                };
                pts.extend(kept);
            } else {
                pts.extend(part.points.iter().copied());
            }
            if part.is_curves() && pts.len() > start {
                let max_hw = 0.5
                    * vertices::curve_widths(part.mesh, options.shading.curve_width)
                        .into_iter()
                        .fold(0.0f32, f32::max);
                if max_hw > 0.0 {
                    let [lo, hi] = kata_model::bounds(pts[start..].iter().copied());
                    pts.push([lo[0] - max_hw, lo[1] - max_hw, lo[2] - max_hw]);
                    pts.push([hi[0] + max_hw, hi[1] + max_hw, hi[2] + max_hw]);
                }
            }
        }
        pts
    };
    let given = Camera::from_value(camera, &points, options.size)?;
    render_core(&scene, input, &program, &given, recipe, options, frames)
}

impl Output {
    #[must_use]
    pub fn project(&self, points: &[[f32; 3]]) -> Vec<[f32; 3]> {
        self.camera.project(self.size, points)
    }
}
