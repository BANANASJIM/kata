use std::collections::BTreeMap;

use super::layout::{InputPlan, Layouts};
use super::{ID, STENCIL, SURFACE, View, ZBUFFER};
use crate::Error;
use crate::draw::{Draw, PipelineKey, ShaderPipelineKey};
use crate::material::{BlendMode, CompareOp, StencilKey, StencilOp};
use crate::program::{self, CullFace};
use crate::vertices::Vertex;

/// Build pipelines for the geometry pass, optional shadow pass, and every unique GPU state needed by `commands`.
pub(super) fn pipelines(
    device: &wgpu::Device,
    layouts: &Layouts,
    view: &View,
    plan: &InputPlan,
    commands: &[Draw],
    format: wgpu::TextureFormat,
    samples: u32,
) -> Result<BTreeMap<PipelineKey, wgpu::RenderPipeline>, Error> {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let geom_module = module(device, &program::geometry_module());
    let mut result = BTreeMap::new();
    for ribbon in [false, true] {
        let key = PipelineKey::Geometry {
            ribbon,
            cull: view.cull,
        };
        result.insert(
            key,
            pipeline(
                device,
                &[&layouts.camera, &layouts.material],
                &geom_module,
                &[ID, SURFACE],
                key,
                1,
            ),
        );
    }
    let mut groups = vec![&layouts.camera, &layouts.material, &layouts.inputs];
    if let Some(layout) = &layouts.shadows {
        groups.push(layout);
        for ribbon in [false, true] {
            let key = PipelineKey::Shadow { ribbon };
            result.insert(key, pipeline(device, &groups[..2], &geom_module, &[], key, 1));
        }
    }
    let shader = module(
        device,
        &view.program.module(&plan.active, plan.pool.len(), &plan.input_samplers),
    );
    for command in commands {
        result
            .entry(command.pipeline)
            .or_insert_with(|| pipeline(device, &groups, &shader, &[format], command.pipeline, samples));
    }
    if let Some(error) = kata_gpu::block_on(scope.pop()) {
        return Err(Error::Pipeline(format!("{}: {error}", view.program.manifest.name)));
    }
    Ok(result)
}

pub(super) fn module(device: &wgpu::Device, source: &str) -> wgpu::ShaderModule {
    device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: None,
        source: wgpu::ShaderSource::Wgsl(source.into()),
    })
}

pub(super) fn pipeline(
    device: &wgpu::Device,
    layouts: &[&wgpu::BindGroupLayout],
    module: &wgpu::ShaderModule,
    formats: &[wgpu::TextureFormat],
    key: PipelineKey,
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
                blend: blend(key),
                write_mask: wgpu::ColorWrites::ALL,
            })
        })
        .collect();
    let fragment_entry = key.fragment_entry();
    let constants = match key {
        PipelineKey::Shader(key) => vec![
            (program::PASS_OPACITY, f64::from(f32::from_bits(key.opacity))),
            (program::PASS_BLEND, f64::from(pass_blend_code(key.blend))),
        ],
        PipelineKey::Geometry { .. } | PipelineKey::Shadow { .. } => Vec::new(),
    };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: None,
        layout: Some(&layout),
        vertex: wgpu::VertexState {
            module,
            entry_point: Some(key.vertex_entry()),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            buffers: &[Some(wgpu::VertexBufferLayout {
                array_stride: size_of::<Vertex>() as u64,
                step_mode: wgpu::VertexStepMode::Vertex,
                attributes: &wgpu::vertex_attr_array![
                    0 => Float32x3,
                    1 => Float32x3,
                    2 => Float32x2,
                    3 => Float32x3,
                    4 => Float32x3,
                    5 => Float32x2,
                    6 => Float32x2,
                    7 => Float32x4,
                    8 => Float32x2,
                    9 => Float32x4,
                    10 => Float32
                ],
            })],
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(&fragment_entry),
            compilation_options: wgpu::PipelineCompilationOptions {
                constants: &constants,
                ..Default::default()
            },
            targets: &targets,
        }),
        primitive: wgpu::PrimitiveState {
            cull_mode: cull_mode(key),
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: if matches!(key, PipelineKey::Geometry { .. } | PipelineKey::Shadow { .. }) {
                ZBUFFER
            } else {
                STENCIL
            },
            depth_write_enabled: Some(key.depth_write()),
            depth_compare: Some(depth_compare(key)),
            stencil: stencil(key),
            bias: depth_bias(key),
        }),
        multisample: wgpu::MultisampleState {
            count: samples,
            alpha_to_coverage_enabled: samples > 1 && key.alpha_to_coverage(),
            ..Default::default()
        },
        multiview_mask: None,
        cache: None,
    })
}

const fn compare_op(op: CompareOp) -> wgpu::CompareFunction {
    match op {
        CompareOp::Never => wgpu::CompareFunction::Never,
        CompareOp::Less => wgpu::CompareFunction::Less,
        CompareOp::Equal => wgpu::CompareFunction::Equal,
        CompareOp::LessEqual => wgpu::CompareFunction::LessEqual,
        CompareOp::Greater => wgpu::CompareFunction::Greater,
        CompareOp::NotEqual => wgpu::CompareFunction::NotEqual,
        CompareOp::GreaterEqual => wgpu::CompareFunction::GreaterEqual,
        CompareOp::Always => wgpu::CompareFunction::Always,
    }
}

const fn stencil_op(op: StencilOp) -> wgpu::StencilOperation {
    match op {
        StencilOp::Keep => wgpu::StencilOperation::Keep,
        StencilOp::Zero => wgpu::StencilOperation::Zero,
        StencilOp::Replace => wgpu::StencilOperation::Replace,
        StencilOp::Invert => wgpu::StencilOperation::Invert,
        StencilOp::IncrementClamp => wgpu::StencilOperation::IncrementClamp,
        StencilOp::DecrementClamp => wgpu::StencilOperation::DecrementClamp,
        StencilOp::IncrementWrap => wgpu::StencilOperation::IncrementWrap,
        StencilOp::DecrementWrap => wgpu::StencilOperation::DecrementWrap,
    }
}

const fn stencil_state(key: StencilKey) -> wgpu::StencilState {
    let face = wgpu::StencilFaceState {
        compare: compare_op(key.compare),
        fail_op: stencil_op(key.fail_op),
        depth_fail_op: stencil_op(key.depth_fail_op),
        pass_op: stencil_op(key.pass_op),
    };
    wgpu::StencilState {
        front: face,
        back: face,
        read_mask: key.read_mask,
        write_mask: key.write_mask,
    }
}

const fn depth_compare(key: PipelineKey) -> wgpu::CompareFunction {
    match key {
        PipelineKey::Geometry { .. } | PipelineKey::Shadow { .. } => wgpu::CompareFunction::Less,
        PipelineKey::Shader(key) => compare_op(key.depth_compare),
    }
}

const fn cull_mode(key: PipelineKey) -> Option<wgpu::Face> {
    match key {
        PipelineKey::Geometry { ribbon: false, cull } | PipelineKey::Shader(ShaderPipelineKey { cull, .. }) => {
            match cull {
                None => None,
                Some(CullFace::Front) => Some(wgpu::Face::Front),
                Some(CullFace::Back) => Some(wgpu::Face::Back),
            }
        }
        PipelineKey::Geometry { ribbon: true, .. } | PipelineKey::Shadow { .. } => None,
    }
}

const fn stencil(key: PipelineKey) -> wgpu::StencilState {
    match key {
        PipelineKey::Geometry { .. } | PipelineKey::Shadow { .. } => wgpu::StencilState {
            front: wgpu::StencilFaceState::IGNORE,
            back: wgpu::StencilFaceState::IGNORE,
            read_mask: 0,
            write_mask: 0,
        },
        PipelineKey::Shader(key) => stencil_state(key.stencil),
    }
}

const fn pass_blend_code(blend: Option<BlendMode>) -> u32 {
    match blend {
        None => 0,
        Some(BlendMode::Alpha) => 1,
        Some(BlendMode::Multiply) => 2,
        Some(BlendMode::Add) => 3,
        Some(BlendMode::Premultiplied) => 4,
    }
}

const fn depth_bias(key: PipelineKey) -> wgpu::DepthBiasState {
    match key {
        PipelineKey::Shadow { .. } => wgpu::DepthBiasState {
            constant: 2,
            slope_scale: 2.0,
            clamp: 0.01,
        },
        PipelineKey::Geometry { .. } | PipelineKey::Shader(_) => wgpu::DepthBiasState {
            constant: 0,
            slope_scale: 0.0,
            clamp: 0.0,
        },
    }
}

const fn blend(key: PipelineKey) -> Option<wgpu::BlendState> {
    let PipelineKey::Shader(ShaderPipelineKey { blend: Some(mode), .. }) = key else {
        return None;
    };
    let mut state = wgpu::BlendState::ALPHA_BLENDING;
    match mode {
        BlendMode::Alpha => {}
        BlendMode::Multiply => {
            state.color.src_factor = wgpu::BlendFactor::Dst;
            state.color.dst_factor = wgpu::BlendFactor::OneMinusSrcAlpha;
        }
        BlendMode::Add => {
            state.color.src_factor = wgpu::BlendFactor::SrcAlpha;
            state.color.dst_factor = wgpu::BlendFactor::One;
        }
        BlendMode::Premultiplied => {
            state = wgpu::BlendState::PREMULTIPLIED_ALPHA_BLENDING;
        }
    }
    Some(state)
}
