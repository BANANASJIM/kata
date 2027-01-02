//! The one Vulkan device every Kata crate computes and renders on, made on first use and shared by all.
pub mod compute;
pub mod wgsl;

use std::future::Future;
use std::sync::{Mutex, OnceLock, PoisonError};

pub use wgsl::validate as validate_wgsl;

/// Block the current thread on a GPU future.
pub fn block_on<F: Future>(future: F) -> F::Output {
    pollster::block_on(future)
}

/// A device and its queue, with the adapter they came from.
pub struct Gpu {
    pub device: wgpu::Device,
    pub queue: wgpu::Queue,
    pub adapter: wgpu::AdapterInfo,
}

#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
#[error("{0}")]
pub struct Error(pub String);

/// What `cache` holds, made by `make` on first success. A failure is not kept, so the next call tries again:
/// what is built on the device should not outlive a device the driver refused for a moment.
pub fn kept<T, E>(cache: &'static OnceLock<T>, make: impl FnOnce() -> Result<T, E>) -> Result<&'static T, E> {
    if let Some(value) = cache.get() {
        return Ok(value);
    }
    let value = make()?;
    Ok(cache.get_or_init(|| value))
}

/// What is known about one kind of device: made, or refused for the life of the process.
type Known = Mutex<Option<Result<&'static Gpu, Error>>>;

/// The hardware GPU, excluding software adapters.
pub fn hardware() -> Result<&'static Gpu, Error> {
    static KNOWN: Known = Mutex::new(None);
    shared(&KNOWN, false)
}

/// The software Vulkan adapter (Lavapipe).
pub fn software() -> Result<&'static Gpu, Error> {
    static KNOWN: Known = Mutex::new(None);
    shared(&KNOWN, true)
}

/// Prefer hardware, reporting why the software adapter was selected.
pub fn auto() -> Result<(&'static Gpu, Option<String>), Error> {
    match hardware() {
        Ok(gpu) => Ok((gpu, None)),
        Err(hardware) => match software() {
            Ok(gpu) => Ok((gpu, Some(hardware.0))),
            Err(software) if software == hardware => Err(hardware),
            Err(software) => Err(Error(format!(
                "{hardware}; the software adapter failed too: {software}"
            ))),
        },
    }
}

/// The device is made inside the lock and used outside it; once known, the answer never changes. A missing or
/// software-only adapter stays known; a device the driver refused (it may be short of memory) is asked for again.
fn shared(known: &Known, software: bool) -> Result<&'static Gpu, Error> {
    let mut held = known.lock().unwrap_or_else(PoisonError::into_inner);
    if let Some(answer) = &*held {
        return answer.clone();
    }
    kata_system::vulkan::check().map_err(Error)?;
    let adapter = adapter(software).inspect_err(|refused| *held = Some(Err(refused.clone())))?;
    let gpu: &'static Gpu = Box::leak(Box::new(device(&adapter)?));
    *held = Some(Ok(gpu));
    drop(held);
    Ok(gpu)
}

fn adapter(software: bool) -> Result<wgpu::Adapter, Error> {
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
    if !adapter.features().contains(wgpu::Features::PRIMITIVE_INDEX) {
        return Err(Error(format!(
            "{} lacks the primitive index feature that Kata's renderer needs",
            info.name
        )));
    }
    Ok(adapter)
}

fn device(adapter: &wgpu::Adapter) -> Result<Gpu, Error> {
    let info = adapter.get_info();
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
    .map_err(|error| {
        Error(format!(
            "{} refused a device ({error}); try again when it has memory free",
            info.name
        ))
    })?;
    Ok(Gpu {
        device,
        queue,
        adapter: info,
    })
}
