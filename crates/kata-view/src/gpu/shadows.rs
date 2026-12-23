//! Generic directional depth shadow map layers (up to `MAX_SHADOW_LAYERS`), selected by material bitmasks.
use glam::{Mat4, Vec3};

use super::pass::{Buffers, run_pass};
use super::textures::texture_descriptor;
use super::uniforms::{camera_group, uniform};
use super::{Draw, Error, PipelineKey, Scene, StructuredMaterial, View, ZBUFFER};
use crate::light;
use crate::recipe::{MAX_SHADOW_LAYERS, ShadowLayer};

pub(super) fn layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let entry = |binding, ty| wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty,
        count: None,
    };
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("character shadows"),
        entries: &[
            entry(
                0,
                wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
            ),
            entry(
                1,
                wgpu::BindingType::Texture {
                    sample_type: wgpu::TextureSampleType::Depth,
                    view_dimension: wgpu::TextureViewDimension::D2Array,
                    multisampled: false,
                },
            ),
            entry(2, wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison)),
        ],
    })
}

struct Layer {
    clip: Mat4,
    // World metres per texel, reciprocal depth span, world filter bias, enabled.
    scale: [f32; 4],
    draws: Vec<Draw>,
}

impl Layer {
    const fn empty() -> Self {
        Self {
            clip: Mat4::IDENTITY,
            scale: [0.0; 4],
            draws: Vec::new(),
        }
    }

    fn fit(
        scene: &Scene,
        materials: &[Option<&StructuredMaterial>],
        light_dir: Vec3,
        mask: u32,
        fit_casters: bool,
        size: u16,
    ) -> Self {
        let draws: Vec<_> = materials
            .iter()
            .enumerate()
            .filter_map(|(part, material)| {
                let cast_mask = material.map_or(1, |m| m.draw.cast_shadow);
                (size > 0 && (cast_mask & mask) != 0).then_some(Draw {
                    part,
                    pipeline: PipelineKey::Shadow {
                        ribbon: scene.shown[part].is_curves(),
                    },
                    reference: 0,
                })
            })
            .collect();
        if draws.is_empty() {
            return Self::empty();
        }
        let x = if light_dir.y.abs() > 0.99 {
            Vec3::X
        } else {
            Vec3::Y.cross(light_dir)
        }
        .reject_from_normalized(light_dir)
        .normalize();
        let y = light_dir.cross(x);
        let axes = [x, y, -light_dir];
        let project = |p: &[f32; 3]| axes.map(|axis| axis.dot((*p).into()));
        // Receivers may be behind the last caster. Keep the depth range common to both.
        let [lo, hi] =
            kata_model::bounds(scene.shown.iter().flat_map(|s| s.points.iter().map(project))).map(Vec3::from);
        let mut center = (lo + hi) * 0.5;
        let extent = if fit_casters {
            let [a, b] = kata_model::bounds(
                draws
                    .iter()
                    .flat_map(|d| scene.shown[d.part].points.iter().map(project)),
            )
            .map(Vec3::from);
            center.x = f32::midpoint(a.x, b.x);
            center.y = f32::midpoint(a.y, b.y);
            (b - a).truncate().max_element()
        } else {
            (hi - lo).truncate().max_element()
        };
        let extent = extent.max(1e-4) * 1.02;
        let depth = (hi.z - lo.z).max(extent * 0.01) * 1.02;
        let texel = extent / f32::from(size);
        let clip = Mat4::from_cols(
            x.extend(-center.x) * (2.0 / extent),
            y.extend(-center.y) * (2.0 / extent),
            (-light_dir).extend(depth.mul_add(0.5, -center.z)) / depth,
            glam::Vec4::W,
        )
        .transpose();
        Self {
            clip,
            scale: [texel, depth.recip(), texel * 0.75, 1.0],
            draws,
        }
    }
}

pub(super) struct Maps {
    layers: [Layer; MAX_SHADOW_LAYERS],
    depth: wgpu::Texture,
    pub group: wgpu::BindGroup,
}

impl Maps {
    pub fn new(
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        view: &View,
        scene: &Scene,
        materials: &[Option<&StructuredMaterial>],
    ) -> Result<Self, Error> {
        let settings = view.shadows;
        if settings.layers.len() > MAX_SHADOW_LAYERS {
            return Err(Error::Pipeline(format!(
                "shadows.layers has {} layers; maximum is {MAX_SHADOW_LAYERS}",
                settings.layers.len()
            )));
        }
        let mut size = settings.resolution;
        if u32::from(size) > device.limits().max_texture_dimension_2d {
            return Err(Error::Pipeline(format!(
                "shadows.resolution {size} exceeds device limit {}",
                device.limits().max_texture_dimension_2d
            )));
        }
        let key = view.lit.lights.first().map_or_else(
            || {
                size = 0;
                Vec3::Z
            },
            |l| Vec3::from(l.direction),
        );
        let default_layers = [ShadowLayer::default()];
        let specs = if settings.layers.is_empty() {
            &default_layers[..]
        } else {
            settings.layers.as_slice()
        };
        let layers: [Layer; MAX_SHADOW_LAYERS] = std::array::from_fn(|index| {
            let Some(spec) = specs.get(index) else {
                return Layer::empty();
            };
            let mask = spec.caster_mask.unwrap_or(1u32 << index);
            let direction = spec.frame.as_deref().map_or(key, |frame| {
                let forward = Vec3::from(light::frame_basis(view.frames, frame, view.camera)[2]);
                forward
                    .lerp(key, spec.follow.clamp(0.0, 1.0))
                    .try_normalize()
                    .unwrap_or(forward)
            });
            Layer::fit(scene, materials, direction, mask, spec.fit_casters, size)
        });
        let mut desc = texture_descriptor(
            [u32::from(size.max(1)); 2],
            ZBUFFER,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        desc.size.depth_or_array_layers = u32::try_from(MAX_SHADOW_LAYERS).expect("layer count fits u32");
        let depth = device.create_texture(&desc);
        let maps = depth.create_view(&wgpu::TextureViewDescriptor::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            compare: Some(wgpu::CompareFunction::LessEqual),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let mut values = Vec::with_capacity(MAX_SHADOW_LAYERS * 20);
        for layer in &layers {
            values.extend(layer.clip.to_cols_array());
            values.extend(layer.scale);
        }
        let buffer = uniform(device, bytemuck::cast_slice(&values));
        let entry = |binding, resource| wgpu::BindGroupEntry { binding, resource };
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("character shadows"),
            layout,
            entries: &[
                entry(0, buffer.as_entire_binding()),
                entry(1, wgpu::BindingResource::TextureView(&maps)),
                entry(2, wgpu::BindingResource::Sampler(&sampler)),
            ],
        });
        Ok(Self { layers, depth, group })
    }

    pub fn draw(
        &self,
        device: &wgpu::Device,
        layout: &wgpu::BindGroupLayout,
        view: &View,
        encoder: &mut wgpu::CommandEncoder,
        buffers: &Buffers,
    ) {
        for (index, layer) in (0..).zip(&self.layers) {
            if layer.draws.is_empty() {
                continue;
            }
            let attachment = self.depth.create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: index,
                array_layer_count: Some(1),
                ..Default::default()
            });
            let camera = camera_group(device, layout, view, layer.clip);
            let pass = Buffers {
                camera: &camera,
                ..*buffers
            };
            run_pass(encoder, &layer.draws, &[], &attachment, &pass, None);
        }
    }
}
