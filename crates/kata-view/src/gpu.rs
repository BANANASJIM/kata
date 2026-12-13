mod shadows;

use std::collections::btree_map::Entry;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::sync::{Mutex, PoisonError};

use bytemuck::Pod;

use kata_model::{
    AlphaMode, ColorSpace, Encoding, MagFilter, Material, MinFilter, PartTree, Sampling, TextureRef, Wrap, registry,
};
use serde::Serialize;
use wgpu::util::{BufferInitDescriptor, DeviceExt, TextureDataOrder};

use crate::Error;
use crate::bind::{Source, base_factor, bind, ramp, rows};
use crate::draw::{Draw, Mode, crown, schedule};
use crate::light::{Basis, LIGHTS, Lit};
use crate::program::{self, Program};
use crate::recipe::{Backend, Camera, Lens, Options};
use crate::scene::Scene;
use crate::vertices::{self, Vertex};

const LINEAR: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const ID: wgpu::TextureFormat = wgpu::TextureFormat::Rg32Uint;
const SURFACE: wgpu::TextureFormat = wgpu::TextureFormat::Rgba32Float;
const ZBUFFER: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
const STENCIL: wgpu::TextureFormat = wgpu::TextureFormat::Depth24PlusStencil8;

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
        required_features: wgpu::Features::PRIMITIVE_INDEX
            | (adapter.features() & wgpu::Features::TEXTURE_FORMAT_16BIT_NORM),
        required_limits: wgpu::Limits {
            max_sampled_textures_per_shader_stage: adapter.limits().max_sampled_textures_per_shader_stage,
            max_samplers_per_shader_stage: adapter.limits().max_samplers_per_shader_stage,
            ..Default::default()
        },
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
    pub head: Basis,
    pub program: &'a Program,
    pub size: [u32; 2],
    pub outline: Option<crate::OutlineScale>,
    pub shadows: crate::Shadows,
    pub msaa: bool,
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

fn input_layout(
    device: &wgpu::Device,
    program: &Program,
    materials: &[Option<&Material>],
    fallback: [f32; 3],
) -> Result<(BTreeSet<String>, Layouts), Error> {
    let active: BTreeSet<_> = program
        .manifest
        .inputs
        .values()
        .filter(|input| {
            materials
                .iter()
                .any(|m| bind(input, *m, base_factor(*m, fallback)).texture.is_some())
        })
        .map(|input| input.semantic.clone())
        .collect();
    let count = program
        .manifest
        .inputs
        .values()
        .filter(|i| active.contains(&i.semantic))
        .count();
    let limits = device.limits();
    let shadows = program.reads.material.contains("shadows");
    let total = count + 1 + usize::from(shadows);
    if total
        > limits
            .max_sampled_textures_per_shader_stage
            .min(limits.max_samplers_per_shader_stage) as usize
    {
        return Err(Error::Pipeline(format!("{total} textures exceed device limits")));
    }
    let layouts = Layouts::new(device, count, shadows);
    Ok((active, layouts))
}

fn draw_with(
    context: &Context,
    tree: &PartTree,
    scene: &Scene,
    view: &View,
    options: &Options,
) -> Result<Drawn, Error> {
    let View {
        camera, size, program, ..
    } = *view;
    let device = &context.device;
    let materials: Vec<Option<&Material>> = scene
        .shown
        .iter()
        .map(|part| part.mesh.material.as_ref().and_then(|name| tree.materials.get(name)))
        .collect();
    let (active, layouts) = input_layout(device, program, &materials, options.shading.base)?;
    let commands = schedule(scene, camera, &materials, program);
    let format = if program.manifest.raw { SURFACE } else { LINEAR };
    let samples = if view.msaa { 4 } else { 1 };
    let pipelines = pipelines(device, &layouts, program, &active, &commands, format, samples)?;
    let camera_group = camera_group(
        device,
        &layouts.camera,
        view,
        crown(scene, &materials, view.head),
        camera.matrix(),
    );
    let views = load_images(context, tree, scene, &materials, program, options, &active)?;
    let paths = scene.shown.iter().map(|part| part.path.as_str());
    let parts = paths.zip(materials.iter().copied());
    let groups = material_groups(context, &layouts, &views, parts, view, options, &active);
    let (vertices, indices, draws) = geometry(device, scene, pipelines.contains_key(&Mode::Hull));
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
    let id_clear = wgpu::Color {
        r: f64::from(u32::MAX),
        g: f64::from(u32::MAX),
        b: 0.0,
        a: 0.0,
    };
    let geometry: Vec<_> = (0..materials.len())
        .map(|part| Draw {
            part,
            mode: Mode::Geometry,
            reference: 0,
        })
        .collect();
    let passes = [
        (
            geometry,
            vec![(&id, id_clear), (&surface, wgpu::Color::TRANSPARENT)],
            ZBUFFER,
        ),
        (commands, vec![(&linear, wgpu::Color { r, g, b, a: 0.0 })], STENCIL),
    ];
    let mut scene_buffers = Buffers {
        shadows: None,
        vertices: &vertices,
        indices: &indices,
        draws: &draws,
        camera: &camera_group,
        groups: &groups,
        pipelines: &pipelines,
    };
    let maps = layouts
        .shadows
        .as_ref()
        .map(|layout| shadows::Maps::new(device, layout, view, scene, &materials))
        .transpose()?;
    if let Some(maps) = &maps {
        maps.draw(device, &layouts.camera, view, &mut encoder, &scene_buffers);
        scene_buffers.shadows = Some(&maps.group);
    }
    for (steps, targets, depth) in passes {
        let multisample = depth == STENCIL && view.msaa;
        let target = |format| attachment_view(device, size, format, if multisample { samples } else { 1 });
        let aa = multisample.then(|| target(format));
        run_pass(
            &mut encoder,
            &steps,
            &targets,
            &target(depth),
            &scene_buffers,
            aa.as_ref(),
        );
    }
    read_images(context, encoder, &textures, size)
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

fn read_images(
    context: &Context,
    mut encoder: wgpu::CommandEncoder,
    textures: &[wgpu::Texture; 3],
    size: [u32; 2],
) -> Result<Drawn, Error> {
    let [width, height] = size;
    let device = &context.device;
    let format = textures[2].format();
    let readbacks = [8, 16, if format == SURFACE { 16 } else { 8 }].map(|bytes| readback(device, width, height, bytes));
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
        linear: if format == SURFACE {
            collect(device, linear, size)?
        } else {
            collect::<[u16; 4]>(device, linear, size)?
                .into_iter()
                .map(|texel| texel.map(|bits| half::f16::from_bits(bits).to_f32()))
                .collect()
        },
        adapter: context.adapter.clone(),
    })
}

/// The geometry pass, then the program's colour pass for opaque and for blended parts; a program the device
/// refuses is an error, not a panic.
fn pipelines(
    device: &wgpu::Device,
    layouts: &Layouts,
    program: &Program,
    active: &BTreeSet<String>,
    commands: &[Draw],
    format: wgpu::TextureFormat,
    samples: u32,
) -> Result<BTreeMap<Mode, wgpu::RenderPipeline>, Error> {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let geometry = pipeline(
        device,
        &[&layouts.camera, &layouts.material],
        &module(device, &program::geometry_module()),
        &[ID, SURFACE],
        Mode::Geometry,
        1,
    );
    let mut result = BTreeMap::from([(Mode::Geometry, geometry)]);
    let mut groups = vec![&layouts.camera, &layouts.material, &layouts.inputs];
    if let Some(layout) = &layouts.shadows {
        groups.push(layout);
        result.insert(
            Mode::Shadow,
            pipeline(
                device,
                &groups[..2],
                &module(device, &program::geometry_module()),
                &[],
                Mode::Shadow,
                1,
            ),
        );
    }
    let shader = module(device, &program.module(active));
    for command in commands {
        result
            .entry(command.mode)
            .or_insert_with(|| pipeline(device, &groups, &shader, &[format], command.mode, samples));
    }
    if let Some(error) = pollster::block_on(scope.pop()) {
        return Err(Error::Pipeline(format!("{}: {error}", program.manifest.name)));
    }
    Ok(result)
}

struct Buffers<'a> {
    pipelines: &'a BTreeMap<Mode, wgpu::RenderPipeline>,
    vertices: &'a wgpu::Buffer,
    indices: &'a wgpu::Buffer,
    draws: &'a [(Range<u32>, i32)],
    camera: &'a wgpu::BindGroup,
    shadows: Option<&'a wgpu::BindGroup>,
    /// Per part its material group and its program inputs group.
    groups: &'a [[wgpu::BindGroup; 2]],
}

fn run_pass(
    encoder: &mut wgpu::CommandEncoder,
    steps: &[Draw],
    targets: &[(&wgpu::TextureView, wgpu::Color)],
    zbuffer: &wgpu::TextureView,
    buffers: &Buffers,
    aa: Option<&wgpu::TextureView>,
) {
    let attachments: Vec<_> = targets
        .iter()
        .map(|(view, clear)| {
            Some(wgpu::RenderPassColorAttachment {
                view: aa.unwrap_or(view),
                depth_slice: None,
                resolve_target: aa.map(|_| *view),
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
                store: if targets.is_empty() {
                    wgpu::StoreOp::Store
                } else {
                    wgpu::StoreOp::Discard
                },
            }),
            stencil_ops: (targets.len() == 1).then_some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(0),
                store: wgpu::StoreOp::Discard,
            }),
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_bind_group(0, buffers.camera, &[]);
    if targets.len() == 1
        && let Some(group) = buffers.shadows
    {
        pass.set_bind_group(3, group, &[]);
    }
    pass.set_vertex_buffer(0, buffers.vertices.slice(..));
    pass.set_index_buffer(buffers.indices.slice(..), wgpu::IndexFormat::Uint32);
    for &Draw { part, mode, reference } in steps {
        pass.set_pipeline(&buffers.pipelines[&mode]);
        pass.set_stencil_reference(reference);
        let (range, base_vertex) = &buffers.draws[part];
        let [material, own] = &buffers.groups[part];
        pass.set_bind_group(1, material, &[]);
        if !matches!(mode, Mode::Geometry | Mode::Shadow) {
            pass.set_bind_group(2, own, &[]);
        }
        let instance = u32::try_from(part).expect("parts fit");
        pass.draw_indexed(range.clone(), *base_vertex, instance..instance + 1);
    }
}

struct Layouts {
    camera: wgpu::BindGroupLayout,
    material: wgpu::BindGroupLayout,
    inputs: wgpu::BindGroupLayout,
    shadows: Option<wgpu::BindGroupLayout>,
}

impl Layouts {
    fn new(device: &wgpu::Device, inputs: usize, shadows: bool) -> Self {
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
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::D2,
                multisampled: false,
            },
            count: None,
        };
        let sampler = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
            ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
            count: None,
        };
        let layout = |entries: &[wgpu::BindGroupLayoutEntry]| {
            device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor { label: None, entries })
        };
        let mut own = vec![uniform(0, wgpu::ShaderStages::VERTEX_FRAGMENT)];
        for index in 0..u32::try_from(inputs).expect("inputs fit") {
            own.extend([texture(1 + 2 * index), sampler(2 + 2 * index)]);
        }
        Self {
            camera: layout(&[uniform(0, wgpu::ShaderStages::VERTEX_FRAGMENT)]),
            material: layout(&[
                uniform(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                texture(1),
                sampler(2),
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ]),
            inputs: layout(&own),
            shadows: shadows.then(|| shadows::layout(device)),
        }
    }
}

fn module(device: &wgpu::Device, source: &str) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    })
}

fn pipeline(
    device: &wgpu::Device,
    layouts: &[&wgpu::BindGroupLayout],
    module: &wgpu::ShaderModule,
    formats: &[wgpu::TextureFormat],
    mode: Mode,
    samples: u32,
) -> wgpu::RenderPipeline {
    let layouts: Vec<_> = layouts.iter().copied().map(Some).collect();
    let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
        label: None,
        bind_group_layouts: &layouts,
        immediate_size: 0,
    });
    let targets: Vec<_> = formats
        .iter()
        .map(|&format| {
            Some(wgpu::ColorTargetState {
                format,
                blend: mode.blend(),
                write_mask: wgpu::ColorWrites::ALL,
            })
        })
        .collect();
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some(if mode == Mode::Hull { "kata_extrude" } else { "kata_vertex" }),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: size_of::<Vertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2,3=>Float32x3,4=>Float32x3,5=>Float32x2,6=>Float32x2,7=>Float32x3,8=>Float32x2],
            })],
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(mode.entry()),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &targets,
        }),
        primitive: wgpu::PrimitiveState {
            cull_mode: (mode == Mode::Hull).then_some(wgpu::Face::Front),
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: if matches!(mode, Mode::Geometry | Mode::Shadow) { ZBUFFER } else { STENCIL },
            depth_write_enabled: Some(mode.writes()),
            depth_compare: Some(mode.depth()),
            stencil: mode.stencil(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState { count: samples, ..Default::default() },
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

fn camera_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    view: &View,
    crown: [f32; 4],
    matrix: glam::Mat4,
) -> wgpu::BindGroup {
    let View { camera, lit, head, .. } = *view;
    let perspective = matches!(camera.lens, Lens::Perspective { .. });
    let mut values = matrix.to_cols_array().to_vec();
    let mut vector = |[x, y, z]: [f32; 3], w: f32| values.extend([x, y, z, w]);
    vector(camera.eye, 0.0);
    vector(camera.forward, 0.0);
    for slot in 0..LIGHTS {
        let (direction, intensity) = lit
            .lights
            .get(slot)
            .map_or(([0.0; 3], 0.0), |light| (light.direction, light.intensity));
        vector(direction, intensity);
    }
    for slot in 0..LIGHTS {
        vector(lit.lights.get(slot).map_or([0.0; 3], |light| light.color), 0.0);
    }
    vector(lit.ambient.color.map(|channel| channel * lit.ambient.intensity), 0.0);
    let (rim, power) = lit.rim.map_or(([0.0; 3], 1.0), |rim| {
        (rim.color.map(|channel| channel * rim.intensity), rim.power)
    });
    vector(rim, power);
    for axis in head {
        vector(axis, 0.0);
    }
    vector(camera.right, camera.pixel(1.));
    vector(camera.up, 0.);
    let axes = values.split_off(values.len() - 8);
    #[allow(clippy::cast_precision_loss)]
    let count = lit.lights.len() as f32;
    #[allow(clippy::cast_precision_loss)]
    let seed = lit.seed as f32;
    values.extend([count, f32::from(u8::from(perspective)), camera.near, camera.far]);
    values.extend([lit.time, seed, lit.cool, f32::from(u8::from(view.msaa))]);
    values.extend(axes);
    #[allow(clippy::cast_precision_loss)]
    values.extend([camera.frame[0], camera.frame[1], camera.window[0], camera.window[1]].map(|x| x as f32));
    values.extend(crown);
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

fn material_values(material: Option<&Material>, options: &Options, view: &View, path: &str) -> Vec<f32> {
    let [r, g, b, a] = base_factor(material, options.shading.base);
    let pbr = material.and_then(|material| material.pbr_metallic_roughness.as_ref());
    let core = registry()
        .core
        .pbr_metallic_roughness
        .as_ref()
        .expect("the registry states core PBR");
    let [metallic, roughness] = [
        pbr.and_then(|pbr| pbr.metallic_factor).or(core.metallic_factor),
        pbr.and_then(|pbr| pbr.roughness_factor).or(core.roughness_factor),
    ]
    .map(|factor| factor.expect("the registry states the factors"));
    let [start, end] = ramp(material);
    let [er, eg, eb] = material
        .and_then(|material| material.emissive_factor)
        .unwrap_or_default();
    let toon = material.is_some_and(|material| material.toon.is_some());
    let mode = material.and_then(|material| material.alpha_mode.clone());
    let cutoff = material.and_then(|material| material.alpha_cutoff);
    let mut data = vec![
        r,
        g,
        b,
        a,
        metallic,
        roughness,
        start,
        end,
        er,
        eg,
        eb,
        f32::from(u8::from(toon)),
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
        options.shading.blend_pick,
        f32::from(u8::from(
            crate::draw::choice(material.and_then(|m| m.toon.as_ref()), "eye.blend") == 1,
        )),
    ];
    data.extend(crate::draw::width(material, view));
    data.extend(transform(pbr.and_then(|p| p.base_color_texture.as_ref()), toon));
    let face_skin = ["head.face", "head.scalp"]
        .iter()
        .any(|root| crate::scene::matches_name(root, path));
    // Keep the per-part flag separate from eye blending, and pad the uniform to 16 bytes.
    data.extend([f32::from(u8::from(face_skin)), 0., 0., 0.]);
    data
}

fn transform(texture: Option<&TextureRef>, present: bool) -> [f32; 8] {
    let t = texture.and_then(|t| t.extensions.as_ref()?.get("KHR_texture_transform"));
    let field = |key: &str| t.and_then(|t| t.get(key)).cloned().unwrap_or_default();
    let [sx, sy] = serde_json::from_value(field("scale")).unwrap_or([1.0; 2]);
    let [x, y] = serde_json::from_value(field("offset")).unwrap_or([0.0; 2]);
    let (sin, cos) = serde_json::from_value::<f32>(field("rotation"))
        .unwrap_or_default()
        .sin_cos();
    let coord = field("texCoord")
        .as_u64()
        .or_else(|| Some(u64::from(texture?.tex_coord?)));
    [
        sx,
        sy,
        x,
        y,
        cos,
        sin,
        f32::from(u8::from(coord == Some(1))),
        f32::from(u8::from(present)),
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

/// Every texture a part samples: its base colour, then each program input, with the encoding it decodes by.
fn textures<'a>(
    material: Option<&'a Material>,
    program: &Program,
    options: &Options,
    active: &BTreeSet<String>,
) -> Vec<(Option<&'a TextureRef>, Encoding, String)> {
    let base = material.and_then(|material| material.pbr_metallic_roughness.as_ref()?.base_color_texture.as_ref());
    let factor = base_factor(material, options.shading.base);
    let mut textures = vec![(
        base,
        registry().encoding("base"),
        "/pbrMetallicRoughness/baseColorTexture".to_owned(),
    )];
    textures.extend(
        program
            .manifest
            .inputs
            .values()
            .filter(|i| active.contains(&i.semantic))
            .map(|input| {
                (
                    bind(input, material, factor).texture,
                    Program::encoding(input),
                    format!("/toon/channels/{}/texture", input.semantic),
                )
            }),
    );
    textures
}

type Images = BTreeMap<(String, ColorSpace), wgpu::TextureView>;

fn load_images(
    context: &Context,
    tree: &PartTree,
    scene: &Scene,
    materials: &[Option<&Material>],
    program: &Program,
    options: &Options,
    active: &BTreeSet<String>,
) -> Result<Images, Error> {
    let device = &context.device;
    let mut views: BTreeMap<(String, ColorSpace), wgpu::TextureView> = BTreeMap::new();
    for (part, material) in scene.shown.iter().zip(materials) {
        for (texture, encoding, pointer) in textures(*material, program, options, active) {
            let Some(texture) = texture else { continue };
            let name = texture.image.as_str();
            let image = tree.images.get(name).ok_or_else(|| {
                Error::Image(format!(
                    "material {}: {pointer}: no image {name}; images: {}",
                    part.mesh.material.as_deref().unwrap_or_default(),
                    tree.images.keys().cloned().collect::<Vec<_>>().join(", ")
                ))
            })?;
            if let Entry::Vacant(slot) = views.entry((name.to_owned(), encoding.color_space)) {
                let pixels = gpu(image::load_from_memory(&image.data))?;
                if encoding.color_space == ColorSpace::Linear
                    && pixels.color().bits_per_pixel() > u16::from(pixels.color().channel_count()) * 8
                {
                    if !device.features().contains(wgpu::Features::TEXTURE_FORMAT_16BIT_NORM) {
                        return Err(Error::Gpu(
                            "16-bit linear maps require TEXTURE_FORMAT_16BIT_NORM".into(),
                        ));
                    }
                    let rgba = pixels.to_rgba16();
                    slot.insert(upload(
                        context,
                        [rgba.width(), rgba.height()],
                        wgpu::TextureFormat::Rgba16Unorm,
                        bytemuck::cast_slice(rgba.as_raw()),
                    ));
                    continue;
                }
                let pixels = pixels.to_rgba8();
                slot.insert(upload(
                    context,
                    [pixels.width(), pixels.height()],
                    texture_format(encoding.color_space),
                    pixels.as_raw(),
                ));
            }
        }
    }
    Ok(views)
}

fn material_groups<'a>(
    context: &Context,
    layouts: &Layouts,
    views: &Images,
    parts: impl Iterator<Item = (&'a str, Option<&'a Material>)>,
    view: &View,
    options: &Options,
    active: &BTreeSet<String>,
) -> Vec<[wgpu::BindGroup; 2]> {
    let device = &context.device;
    let program = view.program;
    let fallback = upload(context, [1, 1], texture_format(ColorSpace::Linear), &[u8::MAX; 4]);
    let count = program.manifest.inputs.len().max(1);
    parts
        .map(|(path, material)| {
            let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
            let textures = textures(material, program, options, active);
            let samplers: Vec<wgpu::Sampler> = textures
                .iter()
                .map(|(texture, encoding, _)| device.create_sampler(&sampler_descriptor(*texture, *encoding)))
                .collect();
            let bound: Vec<&wgpu::TextureView> = textures
                .iter()
                .map(|(texture, encoding, _)| {
                    texture
                        .and_then(|texture| views.get(&(texture.image.clone(), encoding.color_space)))
                        .unwrap_or(&fallback)
                })
                .collect();
            let values = uniform(device, &material_values(material, options, view, path));
            let ramp = device.create_buffer_init(&BufferInitDescriptor {
                label: None,
                contents: bytemuck::cast_slice(&rows(material)),
                usage: wgpu::BufferUsages::STORAGE,
            });
            let own_entries = [
                entry(3, ramp.as_entire_binding()),
                entry(0, values.as_entire_binding()),
                entry(1, wgpu::BindingResource::TextureView(bound[0])),
                entry(2, wgpu::BindingResource::Sampler(&samplers[0])),
            ];
            let factor = base_factor(material, options.shading.base);
            let mut constants = vec![[0.0f32; 4]; 4 * count];
            for (index, input) in program.manifest.inputs.values().enumerate() {
                let bound = bind(input, material, factor);
                constants[index] = bound.values;
                constants[count + index] = bound.decode;
                let [uv, tr] = *transform(bound.texture, matches!(bound.source, Source::Material | Source::Class))
                    .as_chunks::<4>()
                    .0
                    .first_chunk::<2>()
                    .expect("transform");
                constants[2 * count + index] = uv;
                constants[3 * count + index] = tr;
            }
            let constants = uniform(device, constants.as_flattened());
            let mut input_entries = vec![entry(0, constants.as_entire_binding())];
            for (index, (view, sampler)) in bound.iter().zip(&samplers).enumerate().skip(1) {
                let binding = u32::try_from(2 * index - 1).expect("inputs fit");
                input_entries.extend([
                    entry(binding, wgpu::BindingResource::TextureView(view)),
                    entry(binding + 1, wgpu::BindingResource::Sampler(sampler)),
                ]);
            }
            let group = |layout, entries: &[wgpu::BindGroupEntry]| {
                device.create_bind_group(&wgpu::BindGroupDescriptor {
                    label: None,
                    layout,
                    entries,
                })
            };
            [
                group(&layouts.material, &own_entries),
                group(&layouts.inputs, &input_entries),
            ]
        })
        .collect()
}

fn geometry(device: &wgpu::Device, scene: &Scene, hull: bool) -> (wgpu::Buffer, wgpu::Buffer, Vec<(Range<u32>, i32)>) {
    let mut vertices: Vec<Vertex> = Vec::new();
    let mut indices: Vec<u32> = Vec::new();
    let mut draws = Vec::new();
    for part in &scene.shown {
        let base_vertex = i32::try_from(vertices.len()).expect("vertices fit");
        let first = u32::try_from(indices.len()).expect("indices fit");
        vertices::append(&mut vertices, part, hull);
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
