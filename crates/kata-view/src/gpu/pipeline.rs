use std::collections::{BTreeMap, BTreeSet};

use super::layout::Layouts;
use super::{ID, STENCIL, SURFACE, ZBUFFER};
use crate::Error;
use crate::draw::{Draw, Mode};
use crate::program::{self, Program};
use crate::vertices::Vertex;

/// The geometry pass, then the program's colour pass for opaque and for blended parts; a program the device
/// refuses is an error, not a panic.
pub(super) fn pipelines(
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
            cull_mode: match mode {
                Mode::Hull => Some(wgpu::Face::Front),
                Mode::Solid { cull: true, .. } | Mode::Layer { cull: true, .. } => Some(wgpu::Face::Back),
                _ => None,
            },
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
