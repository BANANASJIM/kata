//! Fixed topology and one command stream per bake. In particular, neither
//! broad phase sizes nor convergence require a host-visible counter per step.
use super::shared::{CONTACT_SHARE, WORKGROUP, prelude};
use super::{Cloth, Collider, Node, Vec3, press::Hinge};
use crate::fit::Side;
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, sync::OnceLock};
use wgpu::{Buffer, BufferUsages as Usage, util::DeviceExt};

#[derive(Default, Clone, Copy, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "lowercase")]
pub(super) enum Backend {
    #[default]
    Auto,
    Cpu,
    Gpu,
}

struct Kernel {
    pipeline: wgpu::ComputePipeline,
    slots: &'static [usize],
}

struct Context {
    device: wgpu::Device,
    queue: wgpu::Queue,
    kernels: BTreeMap<&'static str, Kernel>,
    adapter: wgpu::AdapterInfo,
}

fn source() -> String {
    [
        &prelude(),
        include_str!("state.wgsl"),
        include_str!("geometry.wgsl"),
        include_str!("contact.wgsl"),
        include_str!("vbd.wgsl"),
        include_str!("motion.wgsl"),
    ]
    .concat()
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
        source: wgpu::ShaderSource::Wgsl(source().into()),
    });
    // Only bind storage actually used by each entry point (WebGPU limit 8).
    let entries: &[(&str, &'static [usize])] = &[
        ("swept", &[0, 1, 2, 3, 4, 5, 6, 9]),
        ("resetProjection", &[0, 1, 2, 3]),
        ("correct", &[0, 1, 2, 3, 4]),
        ("refit", &[0, 1, 2, 5, 6, 9]),
        ("place", &[0, 1, 2, 5, 6, 7]),
        ("beginStep", &[0, 1, 2, 3, 11]),
        ("contacts", &[0, 2, 3, 4, 5, 6, 7]),
        ("press", &[0, 2, 3, 4, 10]),
        ("sortPlanes", &[0, 3, 4]),
        ("sweep", &[0, 1, 2, 3, 4, 8, 9]),
        ("velocity", &[0, 1, 2]),
        ("project", &[0, 1, 2, 3, 4, 5, 6, 7]),
        ("finishStep", &[0, 1, 2, 3]),
        ("filterDisplacement", &[0, 1, 2, 3, 8]),
    ];
    let kernels = entries
        .iter()
        .map(|&(name, slots)| {
            let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                label: Some(name),
                layout: None,
                module: &module,
                entry_point: Some(name),
                compilation_options: wgpu::PipelineCompilationOptions::default(),
                cache: None,
            });
            (name, Kernel { pipeline, slots })
        })
        .collect();
    Ok(Context {
        device,
        queue,
        kernels,
        adapter: adapter.get_info(),
    })
}

pub(super) struct Scene<'a> {
    pub nodes: &'a [Node],
    pub groups: &'a [Vec<usize>],
    pub faces: &'a [[u32; 3]],
    pub creases: &'a [Hinge],
    pub cloth: &'a Cloth,
    pub colliders: &'a [Collider<'a>],
    pub motion: Option<Motion<'a>>,
}

#[derive(Clone, Copy)]
pub(super) struct Motion<'a> {
    pub points: &'a [[f32; 3]],
    pub faces: &'a [[u32; 3]],
    pub vertices: usize,
    pub pins: &'a [usize],
    pub substeps: u32,
    pub clearance: f32,
    pub passes: u32,
    pub sample_every: u32,
}

pub(super) struct Bake {
    pub name: String,
    pub frames: Vec<Vec3>,
    pub residual: f32,
    pub lower: [f32; 2],
}

fn num(i: usize) -> u32 {
    u32::try_from(i).expect("within storage buffer limit")
}

fn index(i: usize) -> f32 {
    f32::from_bits(num(i))
}

struct Dispatch<'a> {
    kernel: &'a Kernel,
    group: wgpu::BindGroup,
    count: u32,
}

impl Dispatch<'_> {
    fn run(&self, pass: &mut wgpu::ComputePass<'_>) {
        if self.count > 0 {
            pass.set_pipeline(&self.kernel.pipeline);
            pass.set_bind_group(0, &self.group, &[]);
            pass.dispatch_workgroups(self.count, 1, 1);
        }
    }
}

impl Context {
    fn upload<T: bytemuck::Pod>(&self, data: &[T], usage: Usage) -> Result<Buffer, String> {
        let contents = bytemuck::cast_slice(data);
        if contents.len() as u64 > self.device.limits().max_storage_buffer_binding_size {
            return Err("cloth buffer exceeds adapter limit, use cpu or split panels".into());
        }
        Ok(self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents: if contents.is_empty() { &[0; 32] } else { contents },
            usage: if usage == Usage::UNIFORM {
                usage
            } else {
                usage | Usage::STORAGE
            },
        }))
    }

    fn allocate(&self, size: u64, usage: Usage) -> Result<Buffer, String> {
        let limits = self.device.limits();
        if size > limits.max_buffer_size
            || (usage.contains(Usage::STORAGE) && size > limits.max_storage_buffer_binding_size)
        {
            return Err("cloth cache exceeds adapter limit, reduce resolution or clip length".into());
        }
        Ok(self.device.create_buffer(&wgpu::BufferDescriptor {
            label: None,
            size,
            usage,
            mapped_at_creation: false,
        }))
    }

    fn dispatch(&self, name: &str, count: usize, jobs: &[u32], buffers: &[Buffer]) -> Result<Dispatch<'_>, String> {
        let count = num(count).div_ceil(WORKGROUP);
        if count > self.device.limits().max_compute_workgroups_per_dimension {
            return Err("cloth dispatch too large for adapter".into());
        }
        let kernel = &self.kernels[name];
        let tasks = if jobs.is_empty() {
            None
        } else {
            Some(self.upload(jobs, Usage::STORAGE)?)
        };
        let entries = kernel
            .slots
            .iter()
            .map(|&slot| {
                let buffer = if slot == 9 {
                    tasks.as_ref().expect("dispatch jobs")
                } else {
                    &buffers[slot]
                };
                wgpu::BindGroupEntry {
                    binding: num(slot),
                    resource: buffer.as_entire_binding(),
                }
            })
            .collect::<Vec<_>>();
        let group = self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(name),
            layout: &kernel.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        Ok(Dispatch { kernel, group, count })
    }

    fn read(&self, read: &Buffer, n: usize) -> Result<Bake, String> {
        let (tx, rx) = std::sync::mpsc::channel();
        read.slice(..).map_async(wgpu::MapMode::Read, move |result| {
            let _ = tx.send(result);
        });
        self.device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| e.to_string())?;
        rx.recv().map_err(|e| e.to_string())?.map_err(|e| e.to_string())?;
        let bytes = read.slice(..).get_mapped_range().map_err(|e| e.to_string())?;
        let result = self.decode(&bytes, n);
        drop(bytes);
        result
    }

    fn decode(&self, bytes: &[u8], n: usize) -> Result<Bake, String> {
        let (status, data) = bytes.split_at(32);
        let flags = bytemuck::cast_slice::<_, u32>(status);
        if flags[1] & 1 != 0 {
            return Err("cloth contact storage exhausted, reduce the contact gap or split the scene".into());
        }
        if flags[1] & 2 != 0 {
            return Err("non-finite GPU solve, check scale and stiffness".into());
        }
        if flags[3] != 0 {
            return Err(format!(
                "unresolved swept contact at substep {}, increase substeps or projection passes, check initial separation",
                u32::MAX - flags[3] + 1
            ));
        }
        let points = bytemuck::cast_slice::<_, [f32; 4]>(data);
        if points.iter().flatten().any(|v| !v.is_finite()) {
            return Err("non-finite GPU cache, check scale and stiffness".into());
        }
        let residual = points[points.len() - n..].iter().map(|p| p[3]).fold(0., f32::max);
        let lower = [flags[4], flags[5]].map(|bits| {
            if bits == 0 {
                f32::INFINITY
            } else {
                f32::from_bits(!bits)
            }
        });
        Ok(Bake {
            lower,
            name: format!("vulkan: {} ({:?})", self.adapter.name, self.adapter.device_type),
            frames: points.iter().map(|p| Vec3::from_slice(p)).collect(),
            residual,
        })
    }
}

// Median splits give a balanced, stackless hierarchy without requiring a
// device sort. Only the permutation is static, all bounds are device data.
fn partition(faces: &mut [[u32; 4]], xyz: &[[f32; 4]]) {
    if faces.len() < 2 {
        return;
    }
    let center = |f: &[u32; 4]| {
        let p = |i: u32| Vec3::from_slice(&xyz[i as usize]);
        p(f[0]) + p(f[1]) + p(f[2])
    };
    let (lo, hi) = faces
        .iter()
        .map(center)
        .fold((Vec3::MAX, Vec3::MIN), |(a, b), p| (a.min(p), b.max(p)));
    let axis = (hi - lo).max_position();
    let mid = faces.len() / 2;
    faces.select_nth_unstable_by(mid, |a, b| center(a)[axis].total_cmp(&center(b)[axis]));
    let (left, right) = faces.split_at_mut(mid);
    partition(left, xyz);
    partition(right, xyz);
}

struct Data {
    xyz: Vec<[f32; 4]>,
    faces: Vec<[u32; 4]>,
    rules: Vec<[u32; 5]>,
}

impl Data {
    fn obstacle(&mut self, positions: &[[f32; 3]], faces: &[[u32; 3]], mode: u32, gap: f32, reach: f32) {
        let offset = num(self.xyz.len());
        self.xyz.extend(positions.iter().map(|&[x, y, z]| [x, y, z, 0.]));
        let start = self.faces.len();
        let rule = num(self.rules.len());
        self.faces.extend(
            faces
                .iter()
                .map(|&[i, j, k]| [i + offset, j + offset, k + offset, rule]),
        );
        partition(&mut self.faces[start..], &self.xyz);
        self.rules
            .push([num(start), num(self.faces.len()), mode, gap.to_bits(), reach.to_bits()]);
    }
}

impl Scene<'_> {
    fn data(&self, x: &[Vec3]) -> Data {
        let mut data = Data {
            xyz: x.iter().map(|p| p.extend(0.).to_array()).collect(),
            faces: self
                .faces
                .iter()
                .enumerate()
                .map(|(k, &[a, b, c])| [a, b, c, num(k)])
                .collect(),
            rules: vec![],
        };
        partition(&mut data.faces, &data.xyz);
        for c in self.colliders {
            let mode = match c.rule.side {
                Side::Normal => 1,
                Side::Reverse => 2,
                Side::Unsigned => 3,
                Side::Closed if c.closed() => 4,
                Side::Closed => 0,
            };
            data.obstacle(
                &c.mesh.positions,
                &c.faces(),
                mode,
                c.rule.clearance,
                c.rule.reach.unwrap_or(1e15),
            );
        }
        if let Some(m) = self.motion {
            data.obstacle(&m.points[..m.vertices], m.faces, 0, m.clearance, 0.);
        }
        data
    }

    fn topology(&self, x: &[Vec3], count: usize) -> (Vec<[f32; 4]>, Vec<[[f32; 4]; 6]>) {
        let mut terms = vec![[0.; 4]; self.nodes.len()];
        let mut vertices = vec![[[0.; 4]; 6]; count];
        for (i, n) in self.nodes.iter().enumerate() {
            let start = index(terms.len());
            terms.extend(
                n.links
                    .iter()
                    .map(|link| [index(link.other), link.rest, link.k, link.payout.unwrap_or(-1.)]),
            );
            let bends = index(terms.len());
            terms.extend(n.bends.iter().map(|&(j, w)| [index(j), w, 0., 0.]));
            terms[i] = [start, bends, index(terms.len()), n.mass + n.guide + n.diagonal];
            vertices[i][0] = x[i].extend(0.).to_array();
            vertices[i][1] = n.bias.extend(n.mass).to_array();
            vertices[i][2] = [n.guide, n.surface.radius, n.surface.friction, 0.];
        }
        for &i in self.groups.iter().flatten() {
            vertices[i][0][3] = index(1);
        }
        if let Some(m) = self.motion {
            for (k, &i) in m.pins.iter().enumerate() {
                vertices[i][3][3] = index(m.vertices + k + 1);
            }
        }
        (terms, vertices)
    }

    pub fn run(&self, x: &[Vec3]) -> Result<Option<Bake>, String> {
        static GPU: OnceLock<Result<Context, String>> = OnceLock::new();
        let backend = self.cloth.backend;
        if backend == Backend::Cpu {
            return Ok(None);
        }
        let context = match GPU.get_or_init(init) {
            Ok(context) => context,
            Err(_) if backend == Backend::Auto => return Ok(None),
            Err(e) => return Err(e.clone()),
        };
        if backend == Backend::Auto && context.adapter.device_type == wgpu::DeviceType::Cpu {
            return Ok(None);
        }
        self.record(context, x).map(Some)
    }

    fn buffers(&self, ctx: &Context, x: &[Vec3], data: &Data, leaves: usize) -> Result<[Buffer; 12], String> {
        let n = x.len();
        let c = self.cloth;
        let (terms, vertices) = self.topology(x, data.xyz.len());
        let active = c.self_gap.is_some() || !data.rules.is_empty();
        let search = c.search + self.nodes.iter().map(|n| 2. * n.surface.radius).fold(0., f32::max);
        let radius = if active && self.motion.is_none() {
            CONTACT_SHARE * search
        } else {
            f32::MAX
        };
        let params = [
            [
                index(n),
                index(self.faces.len()),
                index(leaves),
                index(self.colliders.len()),
            ],
            (Vec3::from(c.gravity) * c.dt.powi(2)).extend(c.damping).to_array(),
            [c.relaxation, c.contact, search, c.self_gap.unwrap_or(-1.)],
            [
                radius,
                self.motion.map_or(0., |m| m.clearance),
                f32::from_bits(self.motion.map_or(0, |m| m.substeps)),
                index(self.creases.len()),
            ],
            [
                f32::from_bits(c.steps),
                index(self.motion.map_or(0, |m| m.vertices + m.pins.len())),
                0.,
                0.,
            ],
        ];
        let hinges = self
            .creases
            .iter()
            .map(|h| {
                [
                    index(h.ids[0]),
                    index(h.ids[1]),
                    index(h.ids[2]),
                    index(h.ids[3]),
                    h.rest,
                    h.weight,
                    h.release,
                    0.,
                ]
            })
            .collect::<Vec<_>>();
        let motion = self.motion.map_or_else(Vec::new, |m| {
            m.points.iter().map(|&[x, y, z]| [x, y, z, 0.]).collect::<Vec<_>>()
        });
        let storage = Usage::STORAGE;
        let capacity = if active {
            (n * 24).max(65536)
        } else {
            4 * self.creases.len() + 1
        };
        let plane_bytes = (capacity as u64 * 64).min(ctx.device.limits().max_storage_buffer_binding_size);
        Ok([
            ctx.upload(&params, Usage::UNIFORM)?,
            ctx.upload(&data.xyz, Usage::COPY_SRC)?,
            ctx.upload(&vertices, storage)?,
            ctx.allocate(16 * (n as u64 + 2), storage | Usage::COPY_SRC)?,
            ctx.allocate(plane_bytes, storage)?,
            ctx.upload(&data.faces, storage)?,
            ctx.allocate(64 * leaves as u64, storage)?,
            ctx.upload(&data.rules, storage)?,
            ctx.upload(&terms, storage)?,
            ctx.upload(&[0u32], storage)?,
            ctx.upload(&hinges, storage)?,
            ctx.upload(&motion, storage)?,
        ])
    }

    fn recording(&self, ctx: &Context, n: usize) -> Result<(wgpu::CommandEncoder, Buffer, u64), String> {
        let frames = self.motion.map_or(1, |m| self.cloth.steps / m.sample_every);
        let stride = 16 * n as u64;
        let read = ctx.allocate(32 + stride * u64::from(frames), Usage::MAP_READ | Usage::COPY_DST)?;
        let encoder = ctx
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        Ok((encoder, read, stride))
    }

    fn record(&self, ctx: &Context, x: &[Vec3]) -> Result<Bake, String> {
        let c = self.cloth;
        let n = x.len();
        let data = self.data(x);
        let leaves = data.faces.len().next_power_of_two();
        let active = c.self_gap.is_some() || !data.rules.is_empty();
        let buffers = self.buffers(ctx, x, &data, leaves)?;
        let dispatch = |name: &str, count: usize, jobs: &[u32]| ctx.dispatch(name, count, jobs, &buffers);
        let levels = (0..=leaves.ilog2())
            .map(|k| dispatch("refit", leaves >> k, &[num(leaves >> k)]))
            .collect::<Result<Vec<_>, _>>()?;
        let batches = self
            .groups
            .iter()
            .map(|ids| dispatch("sweep", ids.len(), &ids.iter().copied().map(num).collect::<Vec<_>>()))
            .collect::<Result<Vec<_>, _>>()?;
        let refit = |pass: &mut wgpu::ComputePass| {
            for level in &levels {
                level.run(pass);
            }
        };
        let begin = dispatch("beginStep", data.xyz.len(), &[])?;
        let contacts = dispatch("contacts", self.faces.len(), &[])?;
        let place = dispatch("place", n, &[])?;
        let press = dispatch("press", self.creases.len(), &[])?;
        let sort = dispatch("sortPlanes", n, &[])?;
        let velocity = dispatch("velocity", n, &[])?;
        let project = dispatch("project", n, &[])?;
        let swept = dispatch("swept", self.faces.len(), &[0])?;
        let verify = dispatch("swept", self.faces.len(), &[1])?;
        let reset = dispatch("resetProjection", data.xyz.len(), &[])?;
        let correct = dispatch("correct", n, &[])?;
        let finish = dispatch("finishStep", n, &[])?;
        let smooth = dispatch("filterDisplacement", n, &[])?;
        let (mut encoder, read, stride) = self.recording(ctx, n)?;
        let steps = c.steps.checked_add(c.smooth).ok_or("too many smoothing steps")?;
        for tick in 0..steps {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            if tick == 0 && !self.colliders.is_empty() {
                refit(&mut pass);
                place.run(&mut pass);
            }
            begin.run(&mut pass);
            if active && self.motion.is_none() {
                refit(&mut pass);
                contacts.run(&mut pass);
            }
            if tick >= c.steps {
                smooth.run(&mut pass);
                continue;
            }
            press.run(&mut pass);
            if (active && self.motion.is_none()) || !self.creases.is_empty() {
                sort.run(&mut pass);
            }
            for iter in 0..c.iterations {
                for k in 0..batches.len() {
                    batches[super::order(iter, k, batches.len())].run(&mut pass);
                }
            }
            if active && self.motion.is_none() {
                velocity.run(&mut pass);
                project.run(&mut pass);
            }
            if let Some(m) = self.motion {
                for _ in 0..m.passes {
                    reset.run(&mut pass);
                    refit(&mut pass);
                    swept.run(&mut pass);
                    correct.run(&mut pass);
                }
                refit(&mut pass);
                verify.run(&mut pass);
            }
            finish.run(&mut pass);
            drop(pass);
            if let Some(m) = self.motion
                && (tick + 1).is_multiple_of(m.sample_every)
            {
                let offset = 32 + stride * u64::from(tick / m.sample_every);
                encoder.copy_buffer_to_buffer(&buffers[1], 0, &read, offset, stride);
            }
        }
        if self.motion.is_none() {
            encoder.copy_buffer_to_buffer(&buffers[1], 0, &read, 32, stride);
        }
        encoder.copy_buffer_to_buffer(&buffers[3], stride, &read, 0, 32);
        ctx.queue.submit([encoder.finish()]);
        ctx.read(&read, n)
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn wgsl_is_valid() {
        kata_kernel::gpu::validate(&super::source()).expect("WGSL validates");
    }
}
