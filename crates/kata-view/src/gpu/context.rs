use std::collections::BTreeMap;
use std::collections::btree_map::Entry;
use std::sync::{Arc, Mutex, PoisonError};

use serde::Serialize;

use crate::Error;
use crate::recipe::Backend;

#[derive(Clone, Debug, Serialize)]
pub struct Adapter {
    pub name: String,
    pub driver: String,
    pub kind: String,
    pub backend: String,
}

pub(super) struct Context {
    pub(super) device: wgpu::Device,
    pub(super) queue: wgpu::Queue,
    pub(super) adapter: Adapter,
}

pub(super) fn gpu<T, E: std::fmt::Display>(result: Result<T, E>) -> Result<T, Error> {
    result.map_err(|error| Error::Gpu(error.to_string()))
}

pub(super) fn context(backend: Backend) -> Result<Context, Error> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = gpu(pollster::block_on(instance.request_adapter(
        &wgpu::RequestAdapterOptions {
            power_preference: wgpu::PowerPreference::HighPerformance,
            force_fallback_adapter: backend == Backend::Cpu,
            compatible_surface: None,
            apply_limit_buckets: false,
        },
    )))?;
    let info = adapter.get_info();
    let (device, queue) = gpu(pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_features: wgpu::Features::PRIMITIVE_INDEX
            | (adapter.features() & wgpu::Features::TEXTURE_FORMAT_16BIT_NORM),
        required_limits: wgpu::Limits {
            max_sampled_textures_per_shader_stage: adapter.limits().max_sampled_textures_per_shader_stage,
            max_samplers_per_shader_stage: adapter.limits().max_samplers_per_shader_stage,
            ..Default::default()
        },
        ..Default::default()
    })))?;
    Ok(Context {
        device,
        queue,
        adapter: Adapter {
            name: info.name,
            driver: format!("{} {}", info.driver, info.driver_info).trim().to_owned(),
            kind: format!("{:?}", info.device_type),
            backend: format!("{:?}", info.backend),
        },
    })
}

pub(super) static CONTEXTS: Mutex<BTreeMap<Backend, Arc<Context>>> = Mutex::new(BTreeMap::new());

/// The lock covers only finding or making the context; renders on other threads run alongside.
pub(super) fn with_context<T>(backend: Backend, run: impl FnOnce(&Context) -> Result<T, Error>) -> Result<T, Error> {
    let context = {
        let mut contexts = CONTEXTS.lock().unwrap_or_else(PoisonError::into_inner);
        match contexts.entry(backend) {
            Entry::Occupied(entry) => Arc::clone(entry.get()),
            Entry::Vacant(entry) => Arc::clone(entry.insert(Arc::new(context(backend)?))),
        }
    };
    run(&context)
}
