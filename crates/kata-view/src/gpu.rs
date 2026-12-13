use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::ops::Range;
use std::sync::{Mutex, PoisonError};

use bytemuck::Pod;
use glam::Vec3;
use kata_model::{
    AlphaMode, ColorSpace, Encoding, MagFilter, Material, MinFilter, PartTree, Sampling, TextureRef, Toon, Wrap,
    registry,
};
use serde::Serialize;
use wgpu::util::{BufferInitDescriptor, DeviceExt, TextureDataOrder};

use crate::Error;
use crate::light::{LIGHTS, Lit};
use crate::recipe::{Backend, Camera, Lens, Options};
use crate::scene::Scene;

const LINEAR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const ID: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Uint;
const SURFACE: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;
const ZBUFFER: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const ATTACHMENT_BYTES: [u32; 3] = [8, 16, 8];

#[derive(Clone, Debug, Serialize)]
pub struct Adapter {
    pub name: String,
    pub driver: String,
    pub kind: String,
    pub backend: String,
}

pub struct Drawn {
    pub adapter: Adapter,
    pub id: Vec<[u32; 2]>,
    pub surface: Vec<[f32; 4]>,
    pub linear: Vec<[f32; 4]>,
}

struct Context {
    device: wgpu::Device,
    queue: wgpu::Queue,
    adapter: Adapter,
}

fn gpu<T, E: std::fmt::Display>(result: Result<T, E>) -> Result<T, Error> {
    result.map_err(|error| Error::Gpu(error.to_string()))
}

fn context(backend: Backend) -> Result<Context, Error> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = gpu(pollster::block_on(instance.request_adapter(
        &wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: backend == Backend::Cpu,
            compatible_surface: None,
            apply_limit_buckets: false,
        },
    )))?;
    let info = adapter.get_info();
    let (device, queue) = gpu(pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::PRIMITIVE_INDEX,
        ..Default::default()
    })))?;
    Ok(Context {
        device,
        queue,
        adapter: Adapter {
            name: info.name,
            driver: format!("{} {}", info.driver, info.driver_info).trim().to_owned(),
            kind: format!("{:?}", info.device_type),
            backend: format!("{:?}", info.backend),
        },
    })
}

static CONTEXTS: Mutex<BTreeMap<Backend, Context>> = Mutex::new(BTreeMap::new());

pub struct View<'a> {
    pub camera: &'a Camera,
    pub lit: &'a Lit,
    pub size: [u32; 2],
}

pub fn draw(tree: &PartTree, scene: &Scene, view: &View, options: &Options) -> Result<Drawn, Error> {
    with_context(options.backend, |context| {
        draw_with(context, tree, scene, view, options)
    })
}

fn with_context<T>(backend: Backend, run: impl FnOnce(&Context) -> Result<T, Error>) -> Result<T, Error> {
    let mut contexts = CONTEXTS.lock().unwrap_or_else(PoisonError::into_inner);
    let context = match contexts.entry(backend) {
        Entry::Occupied(entry) => entry.into_mut(),
        Entry::Vacant(entry) => entry.insert(context(backend)?),
    };
    let result = run(context);
    drop(contexts);
    result
}

fn draw_with(
    context: &Context,
    tree: &PartTree,
    scene: &Scene,
    view: &View,
    options: &Options,
) -> Result<Drawn, Error> {
    let View { camera, lit, size } = *view;
    let device = &context.device;
    let layouts = Layouts::new(device);
    let module = module(device);
    let geometry_pipeline = pipeline(device, &layouts, &module, "geometry_main", &[ID, SURFACE], false);
    let color_pipeline = pipeline(device, &layouts, &module, "color_main", &[LINEAR], false);
    let blend_pipeline = pipeline(device, &layouts, &module, "color_main", &[LINEAR], true);
    let blended: Vec<bool> = scene
        .shown
        .iter()
        .map(|part| {
            part.mesh
                .material
                .as_ref()
                .and_then(|name| tree.materials.get(name))
                .is_some_and(|material| material.alpha_mode == Some(AlphaMode::Blend))
        })
        .collect();
    let everything: Vec<usize> = (0..blended.len()).collect();
    let solid: Vec<usize> = everything.iter().copied().filter(|&part| !blended[part]).collect();
    let layered = blend_order(scene, camera, &blended);
    let camera_group = camera_group(device, &layouts.camera, camera, lit);
    let materials = material_groups(context, &layouts.material, tree, scene, options)?;
    let (vertices, indices, draws) = geometry(device, scene);
    let [width, height] = size;
    let attachment = |format| {
        device.create_texture(&texture_descriptor(
            size,
            format,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::COPY_SRC,
        ))
    };
    let textures = [attachment(ID), attachment(SURFACE), attachment(LINEAR)];
    let [id, surface, linear] = textures
        .each_ref()
        .map(|texture| texture.create_view(&wgpu::TextureViewDescriptor::default()));
    let [r, g, b] = options
        .shading
        .background
        .map(|channel| f64::from(crate::image::decode(channel)));
    let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
    let id_clear = wgpu::Color {
        r: f64::from(u32::MAX),
        g: f64::from(u32::MAX),
        b: 0.0,
        a: 0.0,
    };
    let passes = [
        (
            vec![(&geometry_pipeline, &everything)],
            vec![(&id, id_clear), (&surface, wgpu::Color::TRANSPARENT)],
        ),
        (
            vec![(&color_pipeline, &solid), (&blend_pipeline, &layered)],
            vec![(&linear, wgpu::Color { r, g, b, a: 1.0 })],
        ),
    ];
    let scene_buffers = Buffers {
        vertices: &vertices,
        indices: &indices,
        draws: &draws,
        camera: &camera_group,
        materials: &materials,
    };
    for (steps, targets) in passes {
        let zbuffer = attachment(ZBUFFER).create_view(&wgpu::TextureViewDescriptor::default());
        run_pass(&mut encoder, &steps, &targets, &zbuffer, &scene_buffers);
    }
    let readbacks = ATTACHMENT_BYTES.map(|bytes| readback(device, width, height, bytes));
    for (texture, (buffer, row)) in textures.iter().zip(&readbacks) {
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(*row),
                    rows_per_image: None,
                },
            },
            extent(size),
        );
    }
    context.queue.submit([encoder.finish()]);
    let [id, surface, linear] = &readbacks;
    Ok(Drawn {
        id: collect(device, id, size)?,
        surface: collect(device, surface, size)?,
        linear: collect::<[u16; 4]>(device, linear, size)?
            .into_iter()
            .map(|texel| texel.map(|bits| half::f16::from_bits(bits).to_f32()))
            .collect(),
        adapter: context.adapter.clone(),
    })
}

struct Buffers<'a> {
    vertices: &'a wgpu::Buffer,
    indices: &'a wgpu::Buffer,
    draws: &'a [(Range<u32>, i32)],
    camera: &'a wgpu::BindGroup,
    materials: &'a [wgpu::BindGroup],
}

fn run_pass(
    encoder: &mut wgpu::CommandEncoder,
    steps: &[(&wgpu::RenderPipeline, &Vec<usize>)],
    targets: &[(&wgpu::TextureView, wgpu::Color)],
    zbuffer: &wgpu::TextureView,
    buffers: &Buffers,
) {
    let attachments: Vec<_> = targets
        .iter()
        .map(|(view, clear)| {
            Some(wgpu::RenderPassColorAttachment {
                view,
                depth_slice: None,
                resolve_target: None,
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(*clear),
                    store: wgpu::StoreOp::Store,
                },
            })
        })
        .collect();
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: None,
        color_attachments: &attachments,
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: zbuffer,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(1.0),
                store: wgpu::StoreOp::Discard,
            }),
            stencil_ops: None,
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_bind_group(0, buffers.camera, &[]);
    pass.set_vertex_buffer(0, buffers.vertices.slice(..));
    pass.set_index_buffer(buffers.indices.slice(..), wgpu::IndexFormat::Uint32);
    for (pipeline, parts) in steps {
        pass.set_pipeline(pipeline);
        for &part in *parts {
            let (range, base_vertex) = &buffers.draws[part];
            pass.set_bind_group(1, &buffers.materials[part], &[]);
            let instance = u32::try_from(part).expect("parts fit");
            pass.draw_indexed(range.clone(), *base_vertex, instance..instance + 1);
        }
    }
}

/// The blended parts, far to near by the depth of the centre of their bounds. One order per part, not per
/// triangle: layers that interleave or cross inside one part, or parts whose centres order the other way
/// from their surfaces, composite wrongly.
fn blend_order(scene: &Scene, camera: &Camera, blended: &[bool]) -> Vec<usize> {
    let (eye, forward) = (Vec3::from(camera.eye), Vec3::from(camera.forward));
    let depth = |part: usize| {
        let [low, high] = kata_model::bounds(scene.shown[part].points.iter().copied());
        ((Vec3::from(low) + Vec3::from(high)) * 0.5 - eye).dot(forward)
    };
    let mut order: Vec<usize> = (0..blended.len()).filter(|&part| blended[part]).collect();
    order.sort_by(|&a, &b| depth(b).total_cmp(&depth(a)));
    order
}

struct Layouts {
    camera: wgpu::BindGroupLayout,
    material: wgpu::BindGroupLayout,
}

impl Layouts {
    fn new(device: &wgpu::Device) -> Self {
        let uniform = |binding, visibility| wgpu::BindGroupLayoutEntry {
            binding,
            visibility,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        };
        let texture = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let sampler = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        };
        let layout = |entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries })
        };
        Self {
            camera: layout(&[uniform(0, wgpu::ShaderStages::VERTEX_FRAGMENT)]),
            material: layout(&[
                uniform(0, wgpu::ShaderStages::FRAGMENT),
                texture(1),
                texture(2),
                sampler(3),
                sampler(4),
            ]),
        }
    }
}

fn module(device: &wgpu::Device) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(
            include_str!("shader.wgsl")
                .replace("LIGHTS", &LIGHTS.to_string())
                .into(),
        ),
    })
}

fn pipeline(
    device: &wgpu::Device,
    layouts: &Layouts,
    module: &wgpu::ShaderModule,
    fragment: &str,
    formats: &[wgpu::TextureFormat],
    blended: bool,
) -> wgpu::RenderPipeline {
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &[Some(&layouts.camera), Some(&layouts.material)],
        immediate_size: 0,
    });
    let targets: Vec<_> = formats
        .iter()
        .map(|&format| {
            Some(wgpu::ColorTargetState {
                format,
                blend: blended.then_some(wgpu::BlendState::ALPHA_BLENDING),
                write_mask: wgpu::ColorWrites::ALL,
            })
        })
        .collect();
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some("vertex_main"),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: 32,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2],
            })],
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(fragment),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &targets,
        }),
        primitive: wgpu::PrimitiveState::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: ZBUFFER,
            depth_write_enabled: Some(!blended),
            depth_compare: Some(wgpu::CompareFunction::Less),
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview_mask: None,
        cache: None,
    })
}

fn uniform(device: &wgpu::Device, values: &[f32]) -> wgpu::Buffer {
    device.create_buffer_init(&BufferInitDescriptor {
        label: None,
        contents: bytemuck::cast_slice(values),
        usage: wgpu::BufferUsages::UNIFORM,
    })
}

fn camera_group(device: &wgpu::Device, layout: &wgpu::BindGroupLayout, camera: &Camera, lit: &Lit) -> wgpu::BindGroup {
    let perspective = matches!(camera.lens, Lens::Perspective { .. });
    let mut values = camera.matrix().to_cols_array().to_vec();
    for vector in [camera.eye, camera.forward] {
        values.extend([vector[0], vector[1], vector[2], 0.0]);
    }
    for slot in 0..LIGHTS {
        values.extend(lit.lights.get(slot).map_or([0.0; 4], |light| {
            let [x, y, z] = light.direction;
            [x, y, z, light.intensity]
        }));
    }
    for slot in 0..LIGHTS {
        let [r, g, b] = lit.lights.get(slot).map_or([0.0; 3], |light| light.color);
        values.extend([r, g, b, 0.0]);
    }
    let ambient = lit.ambient.color.map(|channel| channel * lit.ambient.intensity);
    values.extend([ambient[0], ambient[1], ambient[2], 0.0]);
    values.extend(lit.rim.map_or([0.0, 0.0, 0.0, 1.0], |rim| {
        let [r, g, b] = rim.color.map(|channel| channel * rim.intensity);
        [r, g, b, rim.power]
    }));
    values.extend([0.0, f32::from(u8::from(perspective)), camera.near, camera.far]);
    let buffer = uniform(device, &values);
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: buffer.as_entire_binding(),
        }],
    })
}

fn base_texture(material: &Material) -> Option<&TextureRef> {
    material.pbr_metallic_roughness.as_ref()?.base_color_texture.as_ref()
}

fn shade_texture(material: &Material) -> Option<&TextureRef> {
    material.toon.as_ref()?.channels.get("shade")?.texture.as_ref()
}

/// The shade colour and where the ramp starts and ends, resolved against the registry.
fn toon_values(toon: &Toon, base: [f32; 3]) -> ([f32; 3], [f32; 2]) {
    let registry = registry();
    let shade = registry.resolve(toon, "shade").expect("shade has a default").channel;
    let color = shade.base_tint.map_or_else(
        || serde_json::from_value(shade.value.expect("a shade without a tint has a value")).expect("a colour"),
        |tint| std::array::from_fn(|axis| base[axis] * tint[axis]),
    );
    let [first, .., last] = &registry.ramp(toon).0.stops[..] else {
        unreachable!("a ramp has two stops")
    };
    (color, [first.at, last.at])
}

fn material_values(material: Option<&Material>, options: &Options, clay: bool) -> [f32; 16] {
    let shading = &options.shading;
    let pbr = material.and_then(|material| material.pbr_metallic_roughness.as_ref());
    let [r, g, b, a] =
        pbr.and_then(|pbr| pbr.base_color_factor)
            .unwrap_or([shading.base[0], shading.base[1], shading.base[2], 1.0]);
    let [r, g, b] = if clay { shading.clay } else { [r, g, b] };
    let toon = material.and_then(|material| material.toon.as_ref()).filter(|_| !clay);
    let ([sr, sg, sb], [start, end]) = toon.map_or_default(|toon| toon_values(toon, [r, g, b]));
    let mode = material.and_then(|material| material.alpha_mode.clone());
    let cutoff = material.and_then(|material| material.alpha_cutoff);
    [
        r,
        g,
        b,
        a,
        sr,
        sg,
        sb,
        f32::from(u8::from(toon.is_some())),
        start,
        end,
        f32::from(u8::from(clay)),
        match mode {
            None | Some(AlphaMode::Opaque) => 0.0,
            Some(AlphaMode::Mask) => 1.0,
            Some(AlphaMode::Blend) => 2.0,
        },
        cutoff.unwrap_or_else(|| {
            registry()
                .core
                .alpha_cutoff
                .expect("the registry states the mask cutoff")
        }),
        shading.blend_pick,
        0.0,
        0.0,
    ]
}

const fn texture_format(space: ColorSpace) -> wgpu::TextureFormat {
    match space {
        ColorSpace::Srgb => wgpu::TextureFormat::Rgba8UnormSrgb,
        ColorSpace::Linear => wgpu::TextureFormat::Rgba8Unorm,
    }
}

fn upload(context: &Context, size: [u32; 2], format: wgpu::TextureFormat, rgba: &[u8]) -> wgpu::TextureView {
    context
        .device
        .create_texture_with_data(
            &context.queue,
            &texture_descriptor(size, format, wgpu::TextureUsages::TEXTURE_BINDING),
            TextureDataOrder::LayerMajor,
            rgba,
        )
        .create_view(&wgpu::TextureViewDescriptor::default())
}

const fn address(wrap: Option<Wrap>) -> wgpu::AddressMode {
    match wrap {
        Some(Wrap::ClampToEdge) => wgpu::AddressMode::ClampToEdge,
        Some(Wrap::MirroredRepeat) => wgpu::AddressMode::MirrorRepeat,
        Some(Wrap::Repeat) | None => wgpu::AddressMode::Repeat,
    }
}

/// The sampler a texture asks for; a channel that must not be interpolated is nearest whatever it asks.
fn sampler_descriptor(texture: Option<&TextureRef>, encoding: Encoding) -> wgpu::SamplerDescriptor<'static> {
    let asked = texture.and_then(|texture| texture.sampler).unwrap_or_default();
    let filter = |nearest: bool| {
        if nearest || encoding.sampling == Sampling::Nearest {
            wgpu::FilterMode::Nearest
        } else {
            wgpu::FilterMode::Linear
        }
    };
    wgpu::SamplerDescriptor {
        address_mode_u: address(asked.wrap_s),
        address_mode_v: address(asked.wrap_t),
        mag_filter: filter(asked.mag_filter == Some(MagFilter::Nearest)),
        min_filter: filter(matches!(
            asked.min_filter,
            Some(MinFilter::Nearest | MinFilter::NearestMipmapNearest | MinFilter::NearestMipmapLinear)
        )),
        ..Default::default()
    }
}

fn material_groups(
    context: &Context,
    layout: &wgpu::BindGroupLayout,
    tree: &PartTree,
    scene: &Scene,
    options: &Options,
) -> Result<Vec<wgpu::BindGroup>, Error> {
    let device = &context.device;
    let registry = registry();
    let fallback = upload(context, [1, 1], texture_format(ColorSpace::Linear), &[u8::MAX; 4]);
    let materials: Vec<Option<&Material>> = scene
        .shown
        .iter()
        .map(|part| part.mesh.material.as_ref().and_then(|name| tree.materials.get(name)))
        .collect();
    let mut views: BTreeMap<(String, ColorSpace), wgpu::TextureView> = BTreeMap::new();
    for (channel, texture) in materials.iter().flatten().flat_map(|material| {
        [("base", base_texture(material)), ("shade", shade_texture(material))]
            .into_iter()
            .filter_map(|(channel, texture)| Some((channel, texture?)))
    }) {
        let name = texture.image.as_str();
        let space = registry.encoding(channel).color_space;
        let image = tree
            .images
            .get(name)
            .ok_or_else(|| Error::Gpu(format!("no image {name}")))?;
        if let Entry::Vacant(slot) = views.entry((name.to_owned(), space)) {
            let pixels = gpu(image::load_from_memory(&image.data))?.to_rgba8();
            slot.insert(upload(
                context,
                [pixels.width(), pixels.height()],
                texture_format(space),
                pixels.as_raw(),
            ));
        }
    }
    let pick = |texture: Option<&TextureRef>, channel: &str| {
        texture
            .and_then(|texture| views.get(&(texture.image.clone(), registry.encoding(channel).color_space)))
            .unwrap_or(&fallback)
    };
    Ok(materials
        .iter()
        .map(|material| {
            let values = uniform(device, &material_values(*material, options, scene.clay));
            let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
            let base = material.and_then(base_texture);
            let shade = material.and_then(shade_texture);
            let samplers = [(base, "base"), (shade, "shade")].map(|(texture, channel)| {
                device.create_sampler(&sampler_descriptor(texture, registry.encoding(channel)))
            });
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: None,
                layout,
                entries: &[
                    entry(0, values.as_entire_binding()),
                    entry(1, wgpu::BindingResource::TextureView(pick(base, "base"))),
                    entry(2, wgpu::BindingResource::TextureView(pick(shade, "shade"))),
                    entry(3, wgpu::BindingResource::Sampler(&samplers[0])),
                    entry(4, wgpu::BindingResource::Sampler(&samplers[1])),
                ],
            })
        })
        .collect())
}

fn geometry(device: &wgpu::Device, scene: &Scene) -> (wgpu::Buffer, wgpu::Buffer, Vec<(Range<u32>, i32)>) {
    let mut vertices: Vec<[f32; 8]> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut draws = Vec::new();
    for part in &scene.shown {
        let base_vertex = i32::try_from(vertices.len()).expect("vertices fit");
        let first = u32::try_from(indices.len()).expect("indices fit");
        vertices.extend(
            part.points
                .iter()
                .zip(part.normals.iter())
                .enumerate()
                .map(|(vertex, (p, n))| {
                    let [u, v] = part.mesh.uvs.as_ref().map_or([0.0; 2], |uvs| uvs[vertex]);
                    [p[0], p[1], p[2], n[0], n[1], n[2], u, v]
                }),
        );
        indices.extend(part.mesh.indices.as_flattened());
        draws.push((first..u32::try_from(indices.len()).expect("indices fit"), base_vertex));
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

const fn extent([width, height]: [u32; 2]) -> wgpu::Extent3d {
    wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    }
}

const fn texture_descriptor(
    size: [u32; 2],
    format: wgpu::TextureFormat,
    usage: wgpu::TextureUsages,
) -> wgpu::TextureDescriptor<'static> {
    wgpu::TextureDescriptor {
        label: None,
        size: extent(size),
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format,
        usage,
        view_formats: &[],
        texture_binding_view_dimension: None,
    }
}

fn readback(device: &wgpu::Device, width: u32, height: u32, bytes: u32) -> (wgpu::Buffer, u32) {
    let alignment = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let row = (width * bytes).div_ceil(alignment) * alignment;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(row) * u64::from(height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    (buffer, row)
}

fn collect<T: Pod>(
    device: &wgpu::Device,
    (buffer, row): &(wgpu::Buffer, u32),
    [width, height]: [u32; 2],
) -> Result<Vec<T>, Error> {
    buffer.slice(..).map_async(wgpu::MapMode::Read, |_| ());
    gpu(device.poll(wgpu::PollType::wait_indefinitely()))?;
    let data = gpu(buffer.slice(..).get_mapped_range())?;
    let size = std::mem::size_of::<T>();
    let used = width as usize * size;
    Ok((0..height as usize)
        .flat_map(|y| {
            data[y * *row as usize..][..used]
                .chunks_exact(size)
                .map(bytemuck::pod_read_unaligned)
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use kata_model::{Sampler, registry};

    use super::*;

    #[test]
    fn a_texture_is_decoded_by_what_it_means() {
        let registry = registry();
        let format = |channel: &str| texture_format(registry.encoding(channel).color_space);
        assert_eq!(format("base"), wgpu::TextureFormat::Rgba8UnormSrgb);
        assert_eq!(format("shade"), wgpu::TextureFormat::Rgba8UnormSrgb);
        for linear in [
            "normal",
            "metallic_roughness",
            "shadow_bias",
            "face.threshold",
            "class_id",
            "studio.mine",
        ] {
            assert_eq!(format(linear), wgpu::TextureFormat::Rgba8Unorm, "{linear}");
        }
    }

    #[test]
    fn ids_are_never_interpolated_and_a_texture_may_ask_for_its_wrapping_and_filter() {
        let registry = registry();
        let smooth = TextureRef {
            sampler: Some(Sampler {
                mag_filter: Some(MagFilter::Linear),
                wrap_s: Some(Wrap::ClampToEdge),
                ..Sampler::default()
            }),
            ..TextureRef::new("a".into())
        };
        let id = sampler_descriptor(Some(&smooth), registry.encoding("class_id"));
        assert_eq!(
            (id.mag_filter, id.min_filter),
            (wgpu::FilterMode::Nearest, wgpu::FilterMode::Nearest)
        );
        let base = sampler_descriptor(Some(&smooth), registry.encoding("base"));
        assert_eq!(
            (base.mag_filter, base.address_mode_u),
            (wgpu::FilterMode::Linear, wgpu::AddressMode::ClampToEdge)
        );
        assert_eq!(base.address_mode_v, wgpu::AddressMode::Repeat);
    }
}
