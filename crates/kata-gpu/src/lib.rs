//! The one Vulkan device every Kata crate computes and renders on, made on first use and shared by all.
use std::sync::OnceLock;

/// A device and its queue, with the adapter they came from.
pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter: wgpu::AdapterInfo,
}

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct Error(pub String);

/// The hardware GPU. Kata does not run its compute on a software adapter.
pub fn hardware() -> Result<&'static Gpu, Error> {
    static GPU: OnceLock<Result<Gpu, Error>> = OnceLock::new();
    GPU.get_or_init(|| open(false)).as_ref().map_err(Clone::clone)
}

/// The software adapter (lavapipe), for renders asked to run on the CPU.
pub fn software() -> Result<&'static Gpu, Error> {
    static GPU: OnceLock<Result<Gpu, Error>> = OnceLock::new();
    GPU.get_or_init(|| open(true)).as_ref().map_err(Clone::clone)
}

fn open(software: bool) -> Result<Gpu, Error> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        force_fallback_adapter: software,
        ..Default::default()
    }))
    .map_err(|error| Error(format!("no Vulkan adapter ({error}); Kata needs a Vulkan GPU")))?;
    let info = adapter.get_info();
    if !software && info.device_type == wgpu::DeviceType::Cpu {
        return Err(Error(format!(
            "only the software adapter {} was found; Kata needs a hardware Vulkan GPU",
            info.name
        )));
    }
    let limits = adapter.limits();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::PRIMITIVE_INDEX
            | (adapter.features() & wgpu::Features::TEXTURE_FORMAT_16BIT_NORM),
        required_limits: wgpu::Limits {
            max_storage_buffers_per_shader_stage: limits.max_storage_buffers_per_shader_stage,
            max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
            max_buffer_size: limits.max_buffer_size,
            max_sampled_textures_per_shader_stage: limits.max_sampled_textures_per_shader_stage,
            max_samplers_per_shader_stage: limits.max_samplers_per_shader_stage,
            ..Default::default()
        },
        ..Default::default()
    }))
    .map_err(|error| Error(format!("{}: {error}", info.name)))?;
    Ok(Gpu {
        device,
        queue,
        adapter: info,
    })
}
