use std::collections::{BTreeMap, BTreeSet};

use super::layout::Layouts;
use super::{ID, STENCIL, SURFACE, ZBUFFER};
use crate::Error;
use crate::draw::{Draw, PipelineKey};
use crate::program::{self, Program};
use crate::vertices::Vertex;

/// Build pipelines for the geometry pass, optional shadow pass, and every unique GPU state needed by `commands`.
pub(super) fn pipelines(
    device: &wgpu::Device,
    layouts: &Layouts,
    program: &Program,
    active: &BTreeSet<String>,
    commands: &[Draw],
    format: wgpu::TextureFormat,
    samples: u32,
) -> Result<BTreeMap<PipelineKey, wgpu::RenderPipeline>, Error> {
    let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
    let geom_module = module(device, &program::geometry_module());
    let geometry = pipeline(
        device,
        &[&layouts.camera, &layouts.material],
        &geom_module,
        &[ID, SURFACE],
        PipelineKey::Geometry,
        1,
    );
    let mut result = BTreeMap::from([(PipelineKey::Geometry, geometry)]);
    let mut groups = vec![&layouts.camera, &layouts.material, &layouts.inputs];
    if let Some(layout) = &layouts.shadows {
        groups.push(layout);
        result.insert(
            PipelineKey::Shadow,
            pipeline(device, &groups[..2], &geom_module, &[], PipelineKey::Shadow, 1),
        );
    }
    let shader = module(device, &program.module(active));
    for command in commands {
        result
            .entry(command.pipeline)
            .or_insert_with(|| pipeline(device, &groups, &shader, &[format], command.pipeline, samples));
    }
    if let Some(error) = pollster::block_on(scope.pop()) {
        return Err(Error::Pipeline(format!("{}: {error}", program.manifest.name)));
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
                blend: key.blend(),
                write_mask: wgpu::ColorWrites::ALL,
            })
        })
        .collect();
    let fragment_entry = key.fragment_entry();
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
                    8 => Float32x2
                ],
            })],
        },
        fragment: Some(wgpu::FragmentState {
            module,
            entry_point: Some(&fragment_entry),
            compilation_options: wgpu::PipelineCompilationOptions::default(),
            targets: &targets,
        }),
        primitive: wgpu::PrimitiveState {
            cull_mode: key.cull_mode(),
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: if matches!(key, PipelineKey::Geometry | PipelineKey::Shadow) {
                ZBUFFER
            } else {
                STENCIL
            },
            depth_write_enabled: Some(key.depth_write()),
            depth_compare: Some(key.depth_compare()),
            stencil: key.stencil(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState {
            count: samples,
            ..Default::default()
        },
        multiview_mask: None,
        cache: None,
    })
}
