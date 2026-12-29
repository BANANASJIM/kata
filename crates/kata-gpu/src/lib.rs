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
    #[cfg(target_os = "linux")]
    check_runtime_dir()?;
    let adapter = adapter(software).inspect_err(|refused| *held = Some(Err(refused.clone())))?;
    let gpu: &'static Gpu = Box::leak(Box::new(device(&adapter)?));
    *held = Some(Ok(gpu));
    drop(held);
    Ok(gpu)
}

#[cfg(target_os = "linux")]
fn check_runtime_dir_path(label: &str, dir: &std::path::Path) -> Result<(), Error> {
    use std::sync::atomic::{AtomicUsize, Ordering};

    const MAX_PROBE_ATTEMPTS: usize = 64;
    static PROBE_SEQ: AtomicUsize = AtomicUsize::new(0);
    let pid = std::process::id();
    let mut last_err = None;
    for _ in 0..MAX_PROBE_ATTEMPTS {
        let seq = PROBE_SEQ.fetch_add(1, Ordering::Relaxed);
        let probe = dir.join(format!(".kata-gpu-probe-{pid}-{seq}"));
        match std::fs::OpenOptions::new().write(true).create_new(true).open(&probe) {
            Ok(_) => {
                let _ = std::fs::remove_file(&probe);
                return Ok(());
            }
            Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => {
                last_err = Some(err);
            }
            Err(err) => {
                last_err = Some(err);
                break;
            }
        }
    }
    let err = last_err.expect("MAX_PROBE_ATTEMPTS > 0");
    Err(Error(format!(
        "{label} ({}) is not writable ({err}); set XDG_RUNTIME_DIR to a writable directory for Vulkan initialization",
        dir.display()
    )))
}

#[cfg(target_os = "linux")]
fn check_runtime_dir() -> Result<(), Error> {
    // Mesa's anonymous shared-memory allocator segfaults during Vulkan adapter enumeration if XDG_RUNTIME_DIR
    // (or its /tmp fallback when unset) cannot create temporary files.
    let (label, dir) = std::env::var_os("XDG_RUNTIME_DIR")
        .filter(|value| !value.is_empty())
        .map_or_else(
            || {
                (
                    "/tmp (fallback while XDG_RUNTIME_DIR is unset)",
                    std::path::PathBuf::from("/tmp"),
                )
            },
            |value| ("XDG_RUNTIME_DIR", std::path::PathBuf::from(value)),
        );
    check_runtime_dir_path(label, &dir)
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

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use std::path::Path;

    use super::check_runtime_dir_path;

    #[test]
    fn runtime_dir_probe_accepts_writable_dir_and_rejects_missing_dir() {
        let dir = std::env::temp_dir();
        assert!(check_runtime_dir_path("XDG_RUNTIME_DIR", &dir).is_ok());

        // Pre-seed colliding probe files to verify retry past stale files from a SIGKILLed same-PID run.
        let pid = std::process::id();
        let subdir = dir.join(format!("kata-gpu-probe-collision-{pid}"));
        let _ = std::fs::remove_dir_all(&subdir);
        std::fs::create_dir_all(&subdir).expect("create test subdir");
        for seq in 0..8 {
            let stale = subdir.join(format!(".kata-gpu-probe-{pid}-{seq}"));
            std::fs::write(&stale, b"").expect("seed stale probe");
        }
        assert!(check_runtime_dir_path("XDG_RUNTIME_DIR", &subdir).is_ok());
        let _ = std::fs::remove_dir_all(&subdir);

        let missing = Path::new("/nonexistent/kata-gpu-runtime-dir");
        let err = check_runtime_dir_path("XDG_RUNTIME_DIR", missing).expect_err("missing dir must fail");
        assert!(err.0.contains("XDG_RUNTIME_DIR"));
        assert!(err.0.contains("not writable"));
    }
}
