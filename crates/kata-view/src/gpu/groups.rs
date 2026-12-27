use kata_model::ColorSpace;
use wgpu::util::{BufferInitDescriptor, DeviceExt};

use super::View;
use super::context::Context;
use super::layout::{InputPlan, Layouts};
use super::textures::{Images, sampler_descriptor, sampler_key, texture_format, textures, upload, wants_mipmaps};
use super::uniforms::{KataMaterial, Transform, uniform};
use crate::material::{Source, StructuredMaterial, bind, rows};
use crate::program::Program;
use crate::recipe::Options;

#[allow(clippy::cast_precision_loss)]
pub(super) fn material_groups<'a>(
    context: &Context,
    layouts: &Layouts,
    views: &Images,
    parts: impl Iterator<Item = (bool, Option<&'a StructuredMaterial>)>,
    view: &View,
    options: &Options,
    plan: &InputPlan,
) -> Vec<[wgpu::BindGroup; 2]> {
    let device = &context.device;
    let program = view.program;
    let fallback = upload(context, [1, 1], texture_format(ColorSpace::Linear), &[u8::MAX; 4]);
    let pool_samplers: Vec<wgpu::Sampler> = plan
        .pool
        .iter()
        .map(|key| device.create_sampler(&key.descriptor()))
        .collect();
    let pool_count = u32::try_from(pool_samplers.len()).expect("sampler pool fits");
    let count = program.manifest.inputs.len().max(1);
    parts
        .map(|(smooth_grazing, material)| {
            let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
            let textures = textures(material, program, &plan.active);
            let base_sampler = device.create_sampler(&sampler_descriptor(textures[0].0, textures[0].1));
            let opacity_sampler = device.create_sampler(&sampler_descriptor(textures[1].0, textures[1].1));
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
                entry(2, wgpu::BindingResource::Sampler(&base_sampler)),
                entry(4, wgpu::BindingResource::TextureView(bound[1])),
                entry(5, wgpu::BindingResource::Sampler(&opacity_sampler)),
            ];
            let mut constants = vec![[0.0f32; 4]; 5 * count];
            for (index, (name, input)) in program.manifest.inputs.iter().enumerate() {
                let bound = bind(input, material);
                constants[index] = bound.values;
                constants[count + index] = bound.decode;
                let Transform { uv, transform } = Transform::new(bound.texture, bound.source == Source::Material);
                constants[2 * count + index] = uv;
                constants[3 * count + index] = transform;
                let sampler_slot = plan.input_samplers.get(name).map_or(0, |slots| {
                    bound
                        .texture
                        .and_then(|tex| plan.slot_of(sampler_key(Some(tex), Program::encoding(input))))
                        .unwrap_or(slots[0])
                });
                constants[4 * count + index] = [sampler_slot as f32, 0.0, 0.0, 0.0];
            }
            let constants = uniform(device, bytemuck::cast_slice(&constants));
            let mut input_entries = vec![entry(0, constants.as_entire_binding())];
            for (slot, sampler) in pool_samplers.iter().enumerate() {
                let binding = 1 + u32::try_from(slot).expect("sampler slot fits");
                input_entries.push(entry(binding, wgpu::BindingResource::Sampler(sampler)));
            }
            for (index, view) in bound.iter().skip(2).enumerate() {
                let binding = 1 + pool_count + u32::try_from(index).expect("inputs fit");
                input_entries.push(entry(binding, wgpu::BindingResource::TextureView(view)));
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
