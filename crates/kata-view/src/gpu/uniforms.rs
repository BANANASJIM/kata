use bytemuck::{Pod, Zeroable};
use glam::Mat4;
use kata_model::{AlphaMode, Material, TextureRef, registry};
use wgpu::util::{BufferInitDescriptor, DeviceExt};

use super::View;
use crate::bind::{base_factor, ramp};
use crate::draw;
use crate::light::LIGHTS;
use crate::recipe::Options;
use crate::scene::matches_name;

const FACE_SKIN: [&str; 2] = ["head.face", "head.scalp"];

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
    head: [[f32; 4]; 3],
    params: [f32; 4],
    clock: [f32; 4],
    right: [f32; 4],
    up: [f32; 4],
    viewport: [f32; 4],
    crown: [f32; 4],
    planes: [[f32; 4]; 2],
}

impl KataHost {
    #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
    pub(super) fn new(view: &View, crown: [f32; 4], matrix: Mat4) -> Self {
        let View {
            camera,
            lit,
            head,
            size,
            ..
        } = *view;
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
            head: head.map(|axis| xyz(axis, 0.0)),
            params: [lit.lights.len() as f32, flag(camera.is_perspective()), 0.0, 0.0],
            clock: [lit.time, lit.seed as f32, lit.cool, flag(view.msaa)],
            right: xyz(right, camera.pixel(size, 1.) as f32),
            up: xyz(up, 0.0),
            viewport: [size[0] as f32, size[1] as f32, 0.0, 0.0],
            crown,
            planes: camera.planes().map(|plane| plane.to_array()),
        }
    }
}

pub(super) fn camera_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    view: &View,
    crown: [f32; 4],
    matrix: Mat4,
) -> wgpu::BindGroup {
    let buffer = uniform(device, bytemuck::bytes_of(&KataHost::new(view, crown, matrix)));
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: None,
        layout,
        entries: &[wgpu::BindGroupEntry {
            binding: 0,
            resource: buffer.as_entire_binding(),
        }],
    })
}

/// `KataMaterial` in `host.wgsl`; the trailing padding fills the struct to 16 bytes.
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
    face_skin: f32,
    pad: [f32; 3],
}

impl KataMaterial {
    pub(super) fn new(material: Option<&Material>, options: &Options, view: &View, path: &str) -> Self {
        let base = base_factor(material, options.shading.base);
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
        let toon = material.is_some_and(|material| material.toon.is_some());
        let mode = material.and_then(|material| material.alpha_mode.clone());
        let cutoff = material.and_then(|material| material.alpha_cutoff);
        let texture = Transform::new(pbr.and_then(|p| p.base_color_texture.as_ref()), toon);
        Self {
            base,
            pbr: [metallic, roughness, start, end],
            emissive: xyz(
                material
                    .and_then(|material| material.emissive_factor)
                    .unwrap_or_default(),
                flag(toon),
            ),
            alpha: [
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
                flag(draw::choice(material.and_then(|m| m.toon.as_ref()), "eye.blend") == 1),
            ],
            outline: draw::width(material, view),
            uv: texture.uv,
            transform: texture.transform,
            face_skin: flag(FACE_SKIN.iter().any(|root| matches_name(root, path))),
            pad: [0.0; 3],
        }
    }
}

/// A texture's `KHR_texture_transform`: scale and offset, then rotation, texture coordinate set and presence.
#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct Transform {
    pub uv: [f32; 4],
    pub transform: [f32; 4],
}

impl Transform {
    pub(super) fn new(texture: Option<&TextureRef>, present: bool) -> Self {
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
        Self {
            uv: [sx, sy, x, y],
            transform: [cos, sin, flag(coord == Some(1)), flag(present)],
        }
    }
}
