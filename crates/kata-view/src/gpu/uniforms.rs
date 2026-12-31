use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use kata_model::AlphaMode;
use wgpu::util::{BufferInitDescriptor, DeviceExt};

use super::textures::texture_descriptor;
use super::{View, ZBUFFER};
use crate::draw;
use crate::light::{CAMERA, LIGHTS, frame_basis};
use crate::material::{
    BlendMode, Component, CoreSurface, DrawState, MatcapBlend, StructuredMaterial, TextureBinding, base_factor,
    ramp_bounds,
};
use crate::recipe::Options;

pub(super) fn uniform(device: &wgpu::Device, contents: &[u8]) -> wgpu::Buffer {
    device.create_buffer_init(&BufferInitDescriptor {
        label: None,
        contents,
        usage: wgpu::BufferUsages::UNIFORM,
    })
}

const fn xyz([x, y, z]: [f32; 3], w: f32) -> [f32; 4] {
    [x, y, z, w]
}

const fn flag(on: bool) -> f32 {
    if on { 1.0 } else { 0.0 }
}

/// `KataHost` in `host.wgsl`.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct KataHost {
    view_proj: [[f32; 4]; 4],
    eye: [f32; 4],
    forward: [f32; 4],
    lights: [[f32; 4]; LIGHTS],
    colors: [[f32; 4]; LIGHTS],
    ambient: [f32; 4],
    rim: [f32; 4],
    params: [f32; 4],
    clock: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    viewport: [f32; 4],
    planes: [[f32; 4]; 2],
    clip: [f32; 4],
}

impl KataHost {
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    pub(super) fn new(view: &View, matrix: Mat4) -> Self {
        let View { camera, lit, size, .. } = *view;
        let [right, up, forward] = camera.basis().map(|axis| axis.to_array());
        let light = |slot| lit.lights.get(slot);
        let (rim, power) = lit.rim.map_or(([0.0; 3], 1.0), |rim| {
            (rim.color.map(|channel| channel * rim.intensity), rim.power)
        });
        Self {
            view_proj: matrix.to_cols_array_2d(),
            eye: xyz(camera.eye().as_vec3().to_array(), 0.0),
            forward: xyz(forward, 0.0),
            lights: std::array::from_fn(|slot| light(slot).map_or([0.0; 4], |l| xyz(l.direction, l.intensity))),
            colors: std::array::from_fn(|slot| light(slot).map_or([0.0; 4], |l| xyz(l.color, 0.0))),
            ambient: xyz(lit.ambient.color.map(|channel| channel * lit.ambient.intensity), 0.0),
            rim: xyz(rim, power),
            params: [lit.lights.len() as f32, flag(camera.is_perspective()), 0.0, 0.0],
            clock: [lit.time, lit.seed as f32, lit.cool, flag(view.msaa)],
            right: xyz(right, camera.pixel(size, 1.0) as f32),
            up: xyz(up, 0.0),
            viewport: [size[0] as f32, size[1] as f32, 0.0, 0.0],
            planes: camera.planes().map(|plane| plane.to_array()),
            clip: view.clip.unwrap_or_default(),
        }
    }
}

pub(super) fn camera_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    view: &View,
    matrix: Mat4,
) -> wgpu::BindGroup {
    let dummy = device
        .create_texture(&texture_descriptor(
            [1, 1],
            ZBUFFER,
            wgpu::TextureUsages::TEXTURE_BINDING,
        ))
        .create_view(&wgpu::TextureViewDescriptor::default());
    camera_group_with_depth(device, layout, view, matrix, &dummy)
}

pub(super) fn camera_group_with_depth(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    view: &View,
    matrix: Mat4,
    depth: &wgpu::TextureView,
) -> wgpu::BindGroup {
    let buffer = uniform(device, bytemuck::bytes_of(&KataHost::new(view, matrix)));
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(depth),
            },
        ],
    })
}

/// `KataMaterial` in `host.wgsl`. Every field is 16-byte aligned.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct KataMaterial {
    base: [f32; 4],
    pbr: [f32; 4],
    emissive: [f32; 4],
    alpha: [f32; 4],
    outline: [f32; 4],
    uv: [f32; 4],
    transform: [f32; 4],
    shadow: [f32; 4],
    specular: [f32; 4],
    coat: [f32; 4],
    fuzz: [f32; 4],
    subsurface: [f32; 4],
    extras: [f32; 4],
    frame: [[f32; 4]; 3],
    opacity_uv: [f32; 4],
    opacity_transform: [f32; 4],
    opacity_decode: [f32; 4],
    outline_clamp: [f32; 4],
}

impl KataMaterial {
    #[allow(clippy::cast_precision_loss)]
    pub(super) fn new(
        material: Option<&StructuredMaterial>,
        options: &Options,
        view: &View,
        smooth_grazing: bool,
    ) -> Self {
        let default_surface = CoreSurface::with_base(options.shading.base);
        let default_draw = DrawState::default();
        let surface = material.map_or(&default_surface, |m| &m.surface);
        let draw_state = material.map_or(&default_draw, |m| &m.draw);
        let base = base_factor(material, options.shading.base);
        let [start, end] = ramp_bounds(material);
        let has_toon = material.is_some_and(|m| m.has_toon);
        let base_tex = surface.base_color_texture.as_ref();
        let texture = Transform::new(base_tex, base_tex.is_some());
        let opacity_tex = surface.opacity_texture.as_ref();
        let opacity_tr = Transform::new(opacity_tex, opacity_tex.is_some());
        let opacity_decode = opacity_tex.map_or([1.0, 0.0, 0.0, 0.0], |binding| {
            [
                binding.scale.unwrap_or(1.0),
                binding.offset.unwrap_or(0.0),
                f32::from(binding.component.unwrap_or(Component::R) as u8),
                0.0,
            ]
        });
        let recv = draw_state.receive_shadow;
        let has_ref_frame = material.is_some_and(|m| m.reference_frame.is_some());
        let frame = material.and_then(|m| m.reference_frame.as_deref()).unwrap_or(CAMERA);
        let [frame_r, frame_u, frame_f] = frame_basis(view.frames, frame, view.camera);
        Self {
            base,
            pbr: [surface.metalness, surface.roughness, start, end],
            emissive: xyz(surface.emission, flag(has_toon)),
            alpha: [
                match draw_state.alpha_mode {
                    AlphaMode::Opaque => 0.0,
                    AlphaMode::Mask => 1.0,
                    AlphaMode::Blend => 2.0,
                },
                draw_state.alpha_cutoff,
                options.shading.blend_pick,
                flag(draw_state.blend_mode == BlendMode::Multiply),
            ],
            outline: draw::width(material, view),
            uv: texture.uv,
            transform: texture.transform,
            shadow: [recv.layer as f32, recv.weight, recv.radius, recv.bias],
            specular: xyz(surface.specular_color, surface.specular_weight),
            coat: [
                surface.coat_weight,
                surface.coat_roughness,
                surface.specular_ior,
                surface.normal_scale,
            ],
            fuzz: xyz(surface.fuzz_color, surface.fuzz_weight),
            subsurface: xyz(surface.subsurface_color, surface.subsurface_weight),
            extras: [
                surface.fuzz_roughness,
                flag(smooth_grazing),
                f32::from(material.map_or(MatcapBlend::Add, |m| m.matcap_blend) as u8),
                f32::from(recv.mode as u8),
            ],
            frame: [xyz(frame_r, flag(has_ref_frame)), xyz(frame_u, 0.0), xyz(frame_f, 0.0)],
            opacity_uv: opacity_tr.uv,
            opacity_transform: opacity_tr.transform,
            opacity_decode,
            outline_clamp: draw::outline_clamp(material),
        }
    }
}

/// A texture's UV transform (`KHR_texture_transform`): scale and offset, then rotation, UV set and presence.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct Transform {
    pub uv: [f32; 4],
    pub transform: [f32; 4],
}

impl Transform {
    pub(super) fn new(texture: Option<&TextureBinding>, present: bool) -> Self {
        let t = texture.and_then(|t| t.transform.as_ref());
        let field = |key: &str| t.and_then(|t| t.get(key)).cloned().unwrap_or_default();
        let [sx, sy] = serde_json::from_value(field("scale")).unwrap_or([1.0; 2]);
        let [x, y] = serde_json::from_value(field("offset")).unwrap_or([0.0; 2]);
        let (sin, cos) = serde_json::from_value::<f32>(field("rotation"))
            .unwrap_or_default()
            .sin_cos();
        let coord = field("texCoord")
            .as_u64()
            .or_else(|| Some(u64::from(texture?.tex_coord)));
        Self {
            uv: [sx, sy, x, y],
            transform: [cos, sin, flag(coord == Some(1)), flag(present)],
        }
    }
}
