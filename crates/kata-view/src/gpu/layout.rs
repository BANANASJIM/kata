use std::collections::BTreeSet;

use kata_model::Material;

use super::shadows;
use crate::Error;
use crate::bind::{base_factor, bind};
use crate::program::Program;

pub(super) fn input_layout(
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
