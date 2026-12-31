mod context;
mod groups;
mod layout;
mod pass;
mod pipeline;
mod readback;
mod shadows;
mod textures;
mod uniforms;

use std::collections::BTreeMap;
use std::ops::Range;

use kata_model::Column;
use wgpu::util::{BufferInitDescriptor, DeviceExt};

use context::{Context, with_context};
use groups::material_groups;
use layout::input_layout;
use pass::{Buffers, run_pass};
use pipeline::pipelines;
use readback::read_images;
use textures::{load_images, texture_descriptor};
use uniforms::{camera_group, camera_group_with_depth};

use crate::draw::{Draw, PipelineKey, VertexEntry, schedule};
use crate::light::{Frames, Lit};
use crate::material::StructuredMaterial;
use crate::program::{CullFace, Program};
use crate::recipe::Options;
use crate::scene::Scene;
use crate::vertices::{self, Vertex};
use crate::{Camera, Error};

pub use context::Adapter;
pub use readback::Drawn;
pub use textures::TextureData;

const LINEAR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const ID: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Uint;
const SURFACE: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;
const ZBUFFER: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const STENCIL: wgpu::TextureFormat = wgpu::TextureFormat::Depth24PlusStencil8;

pub struct View<'a> {
    pub camera: &'a Camera,
    pub lit: &'a Lit,
    pub frames: &'a Frames,
    pub program: &'a Program,
    pub size: [u32; 2],
    /// The camera's matrix with the depth range to draw in.
    pub matrix: glam::Mat4,
    pub outline: Option<crate::OutlineScale>,
    /// The side of faces to leave out of every pass but the shadows.
    pub cull: Option<CullFace>,
    pub clip: Option<[f32; 4]>,
    pub shadows: &'a crate::Shadows,
    pub msaa: bool,
    /// Per part of the scene before batches, the normals to shade by in place of the mesh's own.
    pub normals: Option<Vec<Column<[f32; 3]>>>,
}

pub fn draw(
    materials: &BTreeMap<String, StructuredMaterial>,
    images: &BTreeMap<String, TextureData>,
    scene: &Scene,
    view: &View,
    options: &Options,
) -> Result<Drawn, Error> {
    with_context(options.backend, |context| {
        draw_with(context, materials, images, scene, view, options)
    })
}

fn cutout_overrides(program: &Program, materials: &[Option<&StructuredMaterial>]) -> Vec<Option<StructuredMaterial>> {
    match program.manifest.name.as_str() {
        "clay" | "polygroup" => materials
            .iter()
            .map(|m| m.map(StructuredMaterial::cutout_only))
            .collect(),
        "backface" => materials
            .iter()
            .map(|m| {
                m.map(|mat| {
                    let mut cut = mat.cutout_only();
                    cut.draw.double_sided = true;
                    cut
                })
            })
            .collect(),
        _ => Vec::new(),
    }
}

fn draw_with(
    context: &Context,
    materials: &BTreeMap<String, StructuredMaterial>,
    images: &BTreeMap<String, TextureData>,
    scene: &Scene,
    view: &View,
    options: &Options,
) -> Result<Drawn, Error> {
    let View {
        camera, size, program, ..
    } = *view;
    let device = &context.device;
    let materials: Vec<Option<&StructuredMaterial>> = scene
        .shown
        .iter()
        .map(|part| part.material.and_then(|name| materials.get(name)))
        .collect();
    let (plan, layouts) = input_layout(device, program, &materials)?;
    let cutout_materials = cutout_overrides(program, &materials);
    let surface =
        (!cutout_materials.is_empty()).then(|| cutout_materials.iter().map(Option::as_ref).collect::<Vec<_>>());
    let appearance = surface.as_ref().unwrap_or(&materials);
    let commands = schedule(scene, camera, appearance, program, view.cull);
    let blend = commands
        .iter()
        .any(|d| matches!(d.pipeline, PipelineKey::Shader(key) if key.blend.is_some()));
    let format = if program.manifest.raw && !blend {
        SURFACE
    } else {
        LINEAR
    };
    let samples = if view.msaa { 4 } else { 1 };
    let pipelines = pipelines(device, &layouts, view, &plan, &commands, format, samples)?;
    let camera_group = camera_group(device, &layouts.camera, view, view.matrix);
    let views = load_images(context, images, scene, &materials, program, &plan.active)?;
    let smooth = scene.shown.iter().map(|part| part.mesh.smooth_grazing == Some(true));
    let bind = |values: &[Option<&StructuredMaterial>]| {
        let parts = smooth.clone().zip(values.iter().copied());
        material_groups(context, &layouts, &views, parts, view, options, &plan)
    };
    let clay_groups = surface.as_deref().map(bind);
    let groups = bind(&materials);
    let appearance_groups = clay_groups.as_ref().unwrap_or(&groups);
    let needs_extrude = commands
        .iter()
        .any(|d| matches!(d.pipeline, PipelineKey::Shader(key) if key.vertex == VertexEntry::Extrude));
    let (vertices, indices, draws) = geometry(device, scene, view, needs_extrude, options.shading.curve_width);
    let attachment = |format| {
        device.create_texture(&texture_descriptor(
            size,
            format,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        ))
    };
    let textures = [attachment(ID), attachment(SURFACE), attachment(format)];
    let [id, surface, linear] = textures
        .each_ref()
        .map(|texture| texture.create_view(&wgpu::TextureViewDescriptor::default()));
    let [r, g, b] = options
        .shading
        .background
        .map(|channel| f64::from(crate::image::decode(channel)));
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let (geometry, id_clear) = measurement_pass(scene, view.cull);
    let geom_depth = depth_binding_view(device, size);
    let color_camera = camera_group_with_depth(device, &layouts.camera, view, view.matrix, &geom_depth);
    let mut scene_buffers = Buffers {
        shadows: None,
        vertices: &vertices,
        indices: &indices,
        draws: &draws,
        camera: &camera_group,
        groups: appearance_groups,
        pipelines: &pipelines,
    };
    let maps = layouts
        .shadows
        .as_ref()
        .map(|layout| shadows::Maps::new(device, layout, view, scene, appearance))
        .transpose()?;
    if let Some(maps) = &maps {
        maps.draw(device, &layouts.camera, view, &mut encoder, &scene_buffers);
        scene_buffers.shadows = Some(&maps.group);
    }
    scene_buffers.groups = &groups;
    run_pass(
        &mut encoder,
        &geometry,
        &[(&id, id_clear), (&surface, wgpu::Color::TRANSPARENT)],
        &geom_depth,
        &scene_buffers,
        None,
    );
    scene_buffers.groups = appearance_groups;
    scene_buffers.camera = &color_camera;
    let aa = view.msaa.then(|| attachment_view(device, size, format, samples));
    let stencil_depth = attachment_view(device, size, STENCIL, if view.msaa { samples } else { 1 });
    run_pass(
        &mut encoder,
        &commands,
        &[(&linear, wgpu::Color { r, g, b, a: 0.0 })],
        &stencil_depth,
        &scene_buffers,
        aa.as_ref(),
    );
    read_images(context, encoder, &textures, size)
}

fn depth_binding_view(device: &wgpu::Device, size: [u32; 2]) -> wgpu::TextureView {
    device
        .create_texture(&texture_descriptor(
            size,
            ZBUFFER,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        ))
        .create_view(&wgpu::TextureViewDescriptor::default())
}

fn attachment_view(
    device: &wgpu::Device,
    size: [u32; 2],
    format: wgpu::TextureFormat,
    samples: u32,
) -> wgpu::TextureView {
    let mut desc = texture_descriptor(size, format, wgpu::TextureUsages::RENDER_ATTACHMENT);
    desc.sample_count = samples;
    device
        .create_texture(&desc)
        .create_view(&wgpu::TextureViewDescriptor::default())
}

fn geometry(
    device: &wgpu::Device,
    scene: &Scene,
    view: &View,
    extrude: bool,
    default_curve_width: f32,
) -> (wgpu::Buffer, wgpu::Buffer, Vec<(Range<u32>, i32)>) {
    let mut vertices: Vec<Vertex> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut draws = Vec::new();
    let mut offsets = BTreeMap::new();
    for part in &scene.shown {
        let normals = view.normals.as_ref().map(|normals| &normals[part.original]);
        if part.is_curves() {
            let base_vertex = i32::try_from(vertices.len()).expect("vertices fit");
            let first = u32::try_from(indices.len()).expect("indices fit");
            vertices::append_ribbon(&mut vertices, &mut indices, part, default_curve_width);
            draws.push((first..u32::try_from(indices.len()).expect("indices fit"), base_vertex));
        } else if !part.triangle_colors.is_empty() {
            let base_vertex = i32::try_from(vertices.len()).expect("vertices fit");
            let first = u32::try_from(indices.len()).expect("indices fit");
            vertices::append_colored_triangles(&mut vertices, &mut indices, part, normals, extrude);
            draws.push((first..u32::try_from(indices.len()).expect("indices fit"), base_vertex));
        } else {
            let base_vertex = *offsets.entry(part.original).or_insert_with(|| {
                let offset = i32::try_from(vertices.len()).expect("vertices fit");
                vertices::append(&mut vertices, part, normals, extrude);
                offset
            });
            let first = u32::try_from(indices.len()).expect("indices fit");
            if part.triangles.is_empty() {
                indices.extend(part.mesh.indices.as_flattened());
            } else {
                indices.extend(part.triangles.iter().flat_map(|&i| part.mesh.indices[i]));
            }
            draws.push((first..u32::try_from(indices.len()).expect("indices fit"), base_vertex));
        }
    }
    let buffer = |contents: &[u8], usage| {
        device.create_buffer_init(&BufferInitDescriptor {
            label: None,
            contents,
            usage,
        })
    };
    (
        buffer(bytemuck::cast_slice(&vertices), wgpu::BufferUsages::VERTEX),
        buffer(bytemuck::cast_slice(&indices), wgpu::BufferUsages::INDEX),
        draws,
    )
}

fn measurement_pass(scene: &Scene, cull: Option<CullFace>) -> (Vec<Draw>, wgpu::Color) {
    let id_clear = wgpu::Color {
        r: f64::from(u32::MAX),
        g: f64::from(u32::MAX),
        b: 0.0,
        a: 0.0,
    };
    let geometry: Vec<_> = scene
        .shown
        .iter()
        .enumerate()
        .map(|(part, shown)| Draw {
            part,
            pipeline: PipelineKey::Geometry {
                ribbon: shown.is_curves(),
                cull,
            },
            reference: 0,
        })
        .collect();
    (geometry, id_clear)
}
