use std::collections::BTreeSet;

use kata_model::ColorSpace;
use wgpu::util::{BufferInitDescriptor, DeviceExt};

use super::View;
use super::context::Context;
use super::layout::Layouts;
use super::textures::{Images, sampler_descriptor, texture_format, textures, upload, wants_mipmaps};
use super::uniforms::{KataMaterial, Transform, uniform};
use crate::material::{Source, StructuredMaterial, bind, rows};
use crate::recipe::Options;

pub(super) fn material_groups<'a>(
    context: &Context,
    layouts: &Layouts,
    views: &Images,
    parts: impl Iterator<Item = (bool, Option<&'a StructuredMaterial>)>,
    view: &View,
    options: &Options,
    active: &BTreeSet<String>,
) -> Vec<[wgpu::BindGroup; 2]> {
    let device = &context.device;
    let program = view.program;
    let fallback = upload(context, [1, 1], texture_format(ColorSpace::Linear), &[u8::MAX; 4]);
    let count = program.manifest.inputs.len().max(1);
    parts
        .map(|(smooth_grazing, material)| {
            let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
            let textures = textures(material, program, active);
            let samplers: Vec<wgpu::Sampler> = textures
                .iter()
                .map(|(texture, encoding, _)| device.create_sampler(&sampler_descriptor(*texture, *encoding)))
                .collect();
            let bound: Vec<&wgpu::TextureView> = textures
                .iter()
                .map(|(texture, encoding, _)| {
                    texture
                        .and_then(|texture| {
                            let mipmapped = wants_mipmaps(Some(texture), *encoding);
                            views.get(&(texture.image.clone(), encoding.color_space, mipmapped))
                        })
                        .unwrap_or(&fallback)
                })
                .collect();
            let values = uniform(
                device,
                bytemuck::bytes_of(&KataMaterial::new(material, options, view, smooth_grazing)),
            );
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
                entry(4, wgpu::BindingResource::TextureView(bound[1])),
                entry(5, wgpu::BindingResource::Sampler(&samplers[1])),
            ];
            let mut constants = vec![[0.0f32; 4]; 4 * count];
            for (index, input) in program.manifest.inputs.values().enumerate() {
                let bound = bind(input, material);
                constants[index] = bound.values;
                constants[count + index] = bound.decode;
                let Transform { uv, transform } = Transform::new(bound.texture, bound.source == Source::Material);
                constants[2 * count + index] = uv;
                constants[3 * count + index] = transform;
            }
            let constants = uniform(device, bytemuck::cast_slice(&constants));
            let mut input_entries = vec![entry(0, constants.as_entire_binding())];
            for (index, (view, sampler)) in bound.iter().zip(&samplers).skip(2).enumerate() {
                let binding = u32::try_from(2 * index + 1).expect("inputs fit");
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
