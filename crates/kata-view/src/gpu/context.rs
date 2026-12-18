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
    /// Why an automatic backend is drawing on the software adapter instead of the GPU.
    pub(super) fallback: Option<String>,
}

pub(super) fn gpu<T, E: std::fmt::Display>(result: Result<T, E>) -> Result<T, Error> {
    result.map_err(|error| Error::Gpu(error.to_string()))
}

/// The shared hardware GPU, or the software adapter when the recipe asks for the CPU or there is no GPU.
pub(super) fn with_context<T>(backend: Backend, run: impl FnOnce(&Context) -> Result<T, Error>) -> Result<T, Error> {
    let (shared, fallback) = match backend {
        Backend::Cpu => (kata_gpu::software(), None),
        Backend::Auto => match kata_gpu::hardware() {
            Ok(gpu) => (Ok(gpu), None),
            Err(hardware) => {
                let software = kata_gpu::software().map_err(|software| {
                    if software == hardware {
                        software
                    } else {
                        kata_gpu::Error(format!("{hardware}; the software adapter failed too: {software}"))
                    }
                });
                (software, Some(hardware.0))
            }
        },
    };
    let shared = gpu(shared)?;
    let info = &shared.adapter;
    run(&Context {
        device: shared.device.clone(),
        queue: shared.queue.clone(),
        adapter: Adapter {
            name: info.name.clone(),
            driver: format!("{} {}", info.driver, info.driver_info).trim().to_owned(),
            kind: format!("{:?}", info.device_type),
            backend: format!("{:?}", info.backend),
        },
        fallback,
    })
}
