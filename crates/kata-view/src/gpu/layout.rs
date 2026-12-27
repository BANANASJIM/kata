use std::collections::BTreeSet;

use super::shadows;
use crate::Error;
use crate::material::{StructuredMaterial, bind};
use crate::program::Program;

pub(super) fn input_layout(
    device: &wgpu::Device,
    program: &Program,
    materials: &[Option<&StructuredMaterial>],
) -> Result<(BTreeSet<String>, Layouts), Error> {
    let active: BTreeSet<String> = program
        .manifest
        .inputs
        .iter()
        .filter(|(_, input)| materials.iter().any(|m| bind(input, *m).texture.is_some()))
        .map(|(name, _)| name.clone())
        .collect();
    let count = active.len();
    let limits = device.limits();
    let shadows = program.reads.material.contains("shadows");
    let total_textures = count + 3 + usize::from(shadows);
    let total_samplers = count + 2 + usize::from(shadows);
    if total_textures > limits.max_sampled_textures_per_shader_stage as usize
        || total_samplers > limits.max_samplers_per_shader_stage as usize
    {
        return Err(Error::Pipeline(format!(
            "{total_textures} textures exceed device limits"
        )));
    }
    let layouts = Layouts::new(device, count, shadows);
    Ok((active, layouts))
}

pub(super) struct Layouts {
    pub(super) camera: wgpu::BindGroupLayout,
    pub(super) material: wgpu::BindGroupLayout,
    pub(super) inputs: wgpu::BindGroupLayout,
    pub(super) shadows: Option<wgpu::BindGroupLayout>,
}

impl Layouts {
    pub(super) fn new(device: &wgpu::Device, inputs: usize, shadows: bool) -> Self {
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
            camera: layout(&[
                uniform(0, wgpu::ShaderStages::VERTEX_FRAGMENT),
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ]),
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
                texture(4),
                sampler(5),
            ]),
            inputs: layout(&own),
            shadows: shadows.then(|| shadows::layout(device)),
        }
    }
}
