//! Stream the snapshot and contact planes once per implicit step. Keep
//! topology and colour batches resident across all nonlinear sweeps.
use super::{Cloth, Limit, Node, Vec3};
use serde::{Deserialize, Serialize};
use std::sync::OnceLock;
use wgpu::{BufferUsages as Usage, util::DeviceExt};

#[derive(Default, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub(super) enum Backend {
    #[default]
    Auto,
    Cpu,
    Gpu,
}

struct Context {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    adapter: wgpu::AdapterInfo,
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
    let (device, queue) =
        pollster::block_on(adapter.request_device(&wgpu::DeviceDescriptor::default())).map_err(|e| e.to_string())?;
    let module = device.create_shader_module(wgpu::ShaderModuleDescriptor {
        label: Some("cloth VBD"),
        source: wgpu::ShaderSource::Wgsl(include_str!("vbd.wgsl").into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("sweep"),
        compilation_options: wgpu::PipelineCompilationOptions::default(),
        cache: None,
    });
    Ok(Context {
        device,
        queue,
        pipeline,
        adapter: adapter.get_info(),
    })
}

pub(super) struct Solver {
    context: &'static Context,
    positions: wgpu::Buffer,
    read: wgpu::Buffer,
    terms: wgpu::Buffer,
    batches: Vec<(wgpu::Buffer, u32)>,
}

fn index(i: usize) -> f32 {
    f32::from_bits(u32::try_from(i).expect("within storage buffer limit"))
}

impl Context {
    fn upload<T: bytemuck::Pod>(&self, data: &[T], usage: Usage) -> Result<wgpu::Buffer, String> {
        let contents = bytemuck::cast_slice(data);
        if contents.len() as u64 > self.device.limits().max_storage_buffer_binding_size {
            return Err("cloth buffer exceeds adapter limit, use cpu or split panels".into());
        }
        Ok(self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents,
            usage: usage | Usage::STORAGE,
        }))
    }
}

impl Solver {
    pub fn new(backend: Backend, nodes: &[Node], groups: &[Vec<usize>]) -> Result<Option<Self>, String> {
        static GPU: OnceLock<Result<Context, String>> = OnceLock::new();
        if backend == Backend::Cpu || groups.is_empty() {
            return Ok(None);
        }
        let context = GPU.get_or_init(init).as_ref().map_err(Clone::clone)?;
        if backend == Backend::Auto && context.adapter.device_type == wgpu::DeviceType::Cpu {
            return Ok(None);
        }
        let mut terms = vec![[0.; 4]; nodes.len()];
        for (i, n) in nodes.iter().enumerate() {
            let start = index(terms.len());
            terms.extend(n.links.iter().map(|&(j, length, k)| [index(j), length, k, 0.]));
            let bends = index(terms.len());
            terms.extend(n.bends.iter().map(|&(j, w)| [index(j), w, 0., 0.]));
            terms[i] = [start, bends, index(terms.len()), n.mass + n.guide + n.diagonal];
        }
        let positions = context.upload(&vec![[0_f32; 4]; nodes.len()], Usage::COPY_SRC | Usage::COPY_DST)?;
        let read = context.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size: positions.size(),
            usage: Usage::COPY_DST | Usage::MAP_READ,
            mapped_at_creation: false,
        });
        let batches = groups
            .iter()
            .map(|ids| {
                let tasks = ids
                    .iter()
                    .copied()
                    .map(u32::try_from)
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|e| e.to_string())?;
                let count = u32::try_from(tasks.len()).map_err(|e| e.to_string())?.div_ceil(64);
                if count > context.device.limits().max_compute_workgroups_per_dimension {
                    return Err("cloth dispatch too large for adapter".into());
                }
                Ok((context.upload(&tasks, Usage::empty())?, count))
            })
            .collect::<Result<_, String>>()?;
        Ok(Some(Self {
            context,
            positions,
            read,
            terms: context.upload(&terms, Usage::empty())?,
            batches,
        }))
    }

    pub fn name(&self) -> String {
        format!(
            "vulkan: {} ({:?})",
            self.context.adapter.name, self.context.adapter.device_type
        )
    }

    pub fn sweep(&self, x: &mut [Vec3], load: &[Vec3], limits: &[Limit], cloth: &Cloth) -> Result<(), String> {
        let Context {
            device,
            queue,
            pipeline,
            ..
        } = self.context;
        let positions: Vec<_> = x.iter().map(|v| v.extend(0.).to_array()).collect();
        queue.write_buffer(&self.positions, 0, bytemuck::cast_slice(&positions));
        let mut frame = vec![[0.; 4]; 3 * x.len()];
        for (i, limit) in limits.iter().enumerate() {
            let start = index(frame.len());
            frame.extend(limit.planes.iter().map(|p| p.normal.extend(p.offset).to_array()));
            let end = index(frame.len());
            frame.extend(
                limit
                    .presses
                    .iter()
                    .map(|&(normal, offset)| normal.extend(offset).to_array()),
            );
            frame[3 * i] = x[i].extend(limit.radius).to_array();
            frame[3 * i + 1] = load[i].extend(cloth.relaxation).to_array();
            frame[3 * i + 2] = [start, end, cloth.contact, index(frame.len())];
        }
        let dynamic = self.context.upload(&frame, Usage::empty())?;
        let layout = pipeline.get_bind_group_layout(0);
        let groups: Vec<_> = self
            .batches
            .iter()
            .map(|(tasks, count)| {
                let buffers = [&self.positions, &self.terms, &dynamic, tasks];
                let entries: [_; 4] = std::array::from_fn(|i| wgpu::BindGroupEntry {
                    binding: u32::try_from(i).expect("four buffers"),
                    resource: buffers[i].as_entire_binding(),
                });
                (
                    device.create_bind_group(&wgpu::BindGroupDescriptor {
                        label: None,
                        layout: &layout,
                        entries: &entries,
                    }),
                    count,
                )
            })
            .collect();
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(pipeline);
            for iter in 0..cloth.iterations {
                for i in 0..groups.len() {
                    let (group, count) = &groups[super::order(iter, i, groups.len())];
                    pass.set_bind_group(0, group, &[]);
                    pass.dispatch_workgroups(**count, 1, 1);
                }
            }
        }
        encoder.copy_buffer_to_buffer(&self.positions, 0, &self.read, 0, self.positions.size());
        queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        self.read.slice(..).map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| e.to_string())?;
        rx.recv().map_err(|e| e.to_string())?.map_err(|e| e.to_string())?;
        {
            let bytes = self.read.slice(..).get_mapped_range().map_err(|e| e.to_string())?;
            for (p, v) in x.iter_mut().zip(bytemuck::cast_slice::<_, [f32; 4]>(&bytes)) {
                *p = Vec3::from_slice(v);
            }
        }
        self.read.unmap();
        Ok(())
    }
}
