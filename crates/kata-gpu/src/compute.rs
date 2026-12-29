//! Shared Vulkan compute queue for fitting, projection, posing, and measurement.
use std::{collections::BTreeMap, sync::OnceLock};

use wgpu::{BufferUsages as Usage, util::DeviceExt};

pub const LANES: u32 = 64;

/// Opaque GPU storage buffer allocated on the shared compute device.
pub struct Buffer(wgpu::Buffer);

#[must_use]
pub fn index(n: usize) -> u32 {
    u32::try_from(n).expect("index in a GPU storage buffer")
}

#[derive(Clone, Copy)]
pub struct Context {
    pub name: &'static str,
    device: &'static wgpu::Device,
    queue: &'static wgpu::Queue,
}

pub fn context() -> Result<Context, String> {
    // Cached programs and their buffers must stay on the same device even if hardware recovers.
    static COMPUTE: OnceLock<Context> = OnceLock::new();
    crate::kept(&COMPUTE, || {
        let (gpu, _) = crate::auto().map_err(|error| error.to_string())?;
        Ok(Context {
            name: &gpu.adapter.name,
            device: &gpu.device,
            queue: &gpu.queue,
        })
    })
    .copied()
}

/// For kernels with a native CPU implementation faster than software Vulkan.
pub fn hardware_context() -> Result<Context, String> {
    let hardware = crate::hardware().map_err(|error| error.to_string())?;
    let ctx = context()?;
    if ctx.device != &hardware.device {
        return Err(format!("compute is already using the software adapter {}", ctx.name));
    }
    Ok(ctx)
}

pub struct Program {
    context: Context,
    kernels: BTreeMap<&'static str, wgpu::ComputePipeline>,
}

pub struct Dispatch {
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    grid: [u32; 2],
}

/// A program's full WGSL: the shared helpers in `compute.wgsl`, then `source`.
#[must_use]
pub fn wgsl(source: &[&str]) -> String {
    format!(
        "const LANES = {LANES}u;\n{}\n{}",
        include_str!("compute.wgsl"),
        source.join("\n")
    )
}

impl Program {
    /// The program kept in `cache`, compiled on first success.
    pub fn shared(
        cache: &'static OnceLock<Self>,
        source: impl FnOnce() -> String,
        names: &[&'static str],
    ) -> Result<&'static Self, String> {
        crate::kept(cache, || Self::new(&source(), names))
    }

    pub fn new(source: &str, names: &[&'static str]) -> Result<Self, String> {
        let context = context()?;
        let device = context.device;
        let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: names.first().copied(),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let kernels = names
            .iter()
            .map(|&name| {
                (
                    name,
                    device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some(name),
                        layout: None,
                        module: &module,
                        entry_point: Some(name),
                        compilation_options: wgpu::PipelineCompilationOptions::default(),
                        cache: None,
                    }),
                )
            })
            .collect();
        Ok(Self { context, kernels })
    }

    #[must_use]
    pub fn bind(&self, name: &str, count: usize, bindings: &[(u32, &Buffer)]) -> Dispatch {
        let device = self.context.device;
        let pipeline = self.kernels[name].clone();
        let entries: Vec<_> = bindings
            .iter()
            .map(|&(binding, b)| wgpu::BindGroupEntry {
                binding,
                resource: b.0.as_entire_binding(),
            })
            .collect();
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(name),
            layout: &pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let limit = device.limits().max_compute_workgroups_per_dimension;
        let n = index(count).div_ceil(LANES);
        Dispatch {
            pipeline,
            group,
            grid: [n.min(limit), n.div_ceil(limit)],
        }
    }
}

impl Context {
    pub fn write<T: bytemuck::Pod>(&self, buffer: &Buffer, value: &T) {
        self.queue.write_buffer(&buffer.0, 0, bytemuck::bytes_of(value));
    }

    fn check(&self, size: u64) -> Result<(), String> {
        let limits = self.device.limits();
        if size > limits.max_storage_buffer_binding_size.min(limits.max_buffer_size) {
            return Err(format!("{} cannot bind a {size} byte storage buffer", self.name));
        }
        Ok(())
    }

    pub fn upload<T: bytemuck::Pod>(&self, data: &[T]) -> Result<Buffer, String> {
        let bytes = bytemuck::cast_slice(data);
        self.check(bytes.len() as u64)?;
        Ok(Buffer(self.device.create_buffer_init(
            &wgpu::util::BufferInitDescriptor {
                label: None,
                contents: if bytes.is_empty() { &[0; 64] } else { bytes },
                usage: Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
            },
        )))
    }

    pub fn array<T: bytemuck::Pod>(&self, len: usize) -> Result<Buffer, String> {
        let size = (std::mem::size_of::<T>() * len.max(1)) as u64;
        self.check(size)?;
        Ok(Buffer(self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
            mapped_at_creation: false,
        })))
    }

    pub fn run(&self, jobs: &[Dispatch], repeat: usize) {
        let mut commands = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = commands.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            for _ in 0..repeat {
                for job in jobs {
                    if job.grid[0] > 0 {
                        pass.set_pipeline(&job.pipeline);
                        pass.set_bind_group(0, &job.group, &[]);
                        pass.dispatch_workgroups(job.grid[0], job.grid[1], 1);
                    }
                }
            }
        }
        self.queue.submit([commands.finish()]);
    }

    pub fn read<T: bytemuck::Pod>(&self, buffer: &Buffer) -> Result<Vec<T>, String> {
        let size = buffer.0.size();
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: Usage::COPY_DST | Usage::MAP_READ,
            mapped_at_creation: false,
        });
        let mut commands = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        commands.copy_buffer_to_buffer(&buffer.0, 0, &staging, 0, size);
        self.queue.submit([commands.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        staging.slice(..).map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| e.to_string())?;
        rx.recv().map_err(|e| e.to_string())?.map_err(|e| e.to_string())?;
        let view = staging.slice(..).get_mapped_range().map_err(|e| e.to_string())?;
        Ok(bytemuck::cast_slice(&view).to_vec())
    }
}
