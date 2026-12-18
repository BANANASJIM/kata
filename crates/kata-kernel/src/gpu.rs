//! Shared Vulkan compute queue for fitting, pose evaluation and measurement.
use std::{collections::BTreeMap, sync::OnceLock};
pub use wgpu::Buffer;
use wgpu::{BufferUsages as Usage, util::DeviceExt};

pub const LANES: u32 = 64;

#[must_use]
pub fn index(n: usize) -> u32 {
    u32::try_from(n).expect("index in a GPU storage buffer")
}

pub struct Context {
    pub name: String,
    device: wgpu::Device,
    queue: wgpu::Queue,
}

fn init() -> Result<Context, String> {
    let instance = wgpu::Instance::new(wgpu::InstanceDescriptor {
        backends: wgpu::Backends::VULKAN,
        ..wgpu::InstanceDescriptor::new_without_display_handle()
    });
    let adapter = pollster::block_on(instance.request_adapter(&wgpu::RequestAdapterOptions {
        power_preference: wgpu::PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .map_err(|e| e.to_string())?;
    if adapter.get_info().device_type == wgpu::DeviceType::Cpu {
        return Err("Vulkan skinning requires a hardware GPU".into());
    }
    let limits = adapter.limits();
    let (device, queue) = pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor {
        required_limits: wgpu::Limits {
            max_storage_buffers_per_shader_stage: limits.max_storage_buffers_per_shader_stage,
            max_storage_buffer_binding_size: limits.max_storage_buffer_binding_size,
            max_buffer_size: limits.max_buffer_size,
            ..Default::default()
        },
        ..Default::default()
    }))
    .map_err(|e| e.to_string())?;
    Ok(Context {
        name: adapter.get_info().name,
        device,
        queue,
    })
}

pub fn context() -> Result<&'static Context, String> {
    static GPU: OnceLock<Result<Context, String>> = OnceLock::new();
    GPU.get_or_init(init).as_ref().map_err(Clone::clone)
}

pub struct Program {
    context: &'static Context,
    kernels: BTreeMap<&'static str, wgpu::ComputePipeline>,
}

pub struct Dispatch {
    pipeline: wgpu::ComputePipeline,
    group: wgpu::BindGroup,
    grid: [u32; 2],
}

/// Parse and validate WGSL with naga, without a device.
pub fn validate(source: &str) -> Result<(), String> {
    let module = naga::front::wgsl::parse_str(source).map_err(|e| e.emit_to_string(source))?;
    naga::valid::Validator::new(
        naga::valid::ValidationFlags::all(),
        naga::valid::Capabilities::default(),
    )
    .validate(&module)
    .map_err(|e| e.emit_to_string(source))?;
    Ok(())
}

/// A program's full WGSL: the shared helpers in `gpu.wgsl`, then `source`.
#[must_use]
pub fn wgsl(source: &[&str]) -> String {
    format!(
        "const LANES = {LANES}u;\n{}\n{}",
        include_str!("gpu.wgsl"),
        source.join("\n")
    )
}

impl Program {
    pub fn new(source: &str, names: &[&'static str]) -> Result<Self, String> {
        let context = context()?;
        let device = &context.device;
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
        let device = &self.context.device;
        let pipeline = self.kernels[name].clone();
        let entries: Vec<_> = bindings
            .iter()
            .map(|&(binding, b)| wgpu::BindGroupEntry {
                binding,
                resource: b.as_entire_binding(),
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
        self.queue.write_buffer(buffer, 0, bytemuck::bytes_of(value));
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
        Ok(self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: if bytes.is_empty() { &[0; 64] } else { bytes },
            usage: Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
        }))
    }

    pub fn array<T: bytemuck::Pod>(&self, len: usize) -> Result<Buffer, String> {
        let size = (std::mem::size_of::<T>() * len.max(1)) as u64;
        self.check(size)?;
        Ok(self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage: Usage::STORAGE | Usage::COPY_SRC | Usage::COPY_DST,
            mapped_at_creation: false,
        }))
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
        let staging = self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: buffer.size(),
            usage: Usage::COPY_DST | Usage::MAP_READ,
            mapped_at_creation: false,
        });
        let mut commands = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        commands.copy_buffer_to_buffer(buffer, 0, &staging, 0, buffer.size());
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
