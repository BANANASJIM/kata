//! Batched closest points on static, optionally overlapping target regions.
//! Trees and triangles stay resident for the whole fit. The report uses the
//! independent CPU projector even when correspondences were found on GPU.
use std::sync::OnceLock;

use glam::Vec3;
use kata_model::Mesh;
use wgpu::{Buffer, BufferUsages as Usage, util::DeviceExt};

use super::Projector;

const THREADS: u32 = 64;

struct Context {
    device: wgpu::Device,
    queue: wgpu::Queue,
    pipeline: wgpu::ComputePipeline,
    adapter: wgpu::AdapterInfo,
}

fn source() -> String {
    [super::TRIANGLE_WGSL, include_str!("nearest.wgsl")].concat()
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
        label: Some("region projection"),
        source: wgpu::ShaderSource::Wgsl(source().into()),
    });
    let pipeline = device.create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
        label: None,
        layout: None,
        module: &module,
        entry_point: Some("project"),
        compilation_options: wgpu::PipelineCompilationOptions {
            constants: &[("threads", f64::from(THREADS))],
            ..Default::default()
        },
        cache: None,
    });
    Ok(Context {
        device,
        queue,
        pipeline,
        adapter: adapter.get_info(),
    })
}

type Packed = [f32; 4];
type Triangle = [Packed; 3];

const fn pack([x, y, z]: [f32; 3], index: u32) -> Packed {
    [x, y, z, f32::from_bits(index)]
}

fn node(tris: &[Triangle], ids: &mut [u32], tree: &mut Vec<[Packed; 2]>) -> Result<u32, String> {
    let index = u32::try_from(tree.len()).map_err(|e| e.to_string())?;
    let at = tree.len();
    tree.push([[0.; 4]; 2]);
    let mut lo = Vec3::INFINITY;
    let mut hi = Vec3::NEG_INFINITY;
    for &i in ids.iter() {
        for p in tris[i as usize] {
            let v = Vec3::from_slice(&p);
            lo = lo.min(v);
            hi = hi.max(v);
        }
    }
    let (a, b) = if ids.len() == 1 {
        (ids[0], ids[0])
    } else {
        let axis = (hi - lo).max_position();
        let mid = ids.len() / 2;
        let key = |&id: &u32| tris[id as usize].iter().map(|v| v[axis]).sum::<f32>();
        ids.select_nth_unstable_by(mid, |i, j| key(i).total_cmp(&key(j)).then(i.cmp(j)));
        let (left, right) = ids.split_at_mut(mid);
        (node(tris, left, tree)?, node(tris, right, tree)?)
    };
    tree[at] = [pack(lo.to_array(), a), pack(hi.to_array(), b)];
    Ok(index)
}

pub struct Batch {
    ctx: &'static Context,
    trees: Buffer,
    triangles: Buffer,
    normals: Vec<Vec3>,
    roots: Vec<u32>,
}

impl Context {
    fn upload<T: bytemuck::Pod>(&self, data: &[T]) -> Result<Buffer, String> {
        let contents = bytemuck::cast_slice(data);
        if contents.len() as u64 > self.device.limits().max_storage_buffer_binding_size {
            return Err("projection buffer exceeds GPU limit, split target or use cpu".into());
        }
        Ok(self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: None,
            contents,
            usage: Usage::STORAGE,
        }))
    }
}

impl Batch {
    pub(crate) fn new(mesh: &Mesh, targets: &[Projector], auto: bool) -> Result<Self, String> {
        static CTX: OnceLock<Result<Context, String>> = OnceLock::new();
        let ctx = CTX.get_or_init(init).as_ref().map_err(Clone::clone)?;
        if auto && ctx.adapter.device_type == wgpu::DeviceType::Cpu {
            return Err("software adapter".into());
        }
        let tris: Vec<_> = mesh
            .indices
            .iter()
            .map(|face| face.map(|i| pack(mesh.positions[i as usize], 0)))
            .collect();
        let normals = tris
            .iter()
            .map(|tri| {
                let [a, b, c] = tri.map(|v| Vec3::from_slice(&v));
                (b - a).cross(c - a).normalize_or_zero()
            })
            .collect();
        let mut tree = Vec::new();
        let mut roots = Vec::new();
        for t in targets {
            let mut ids = t
                .faces
                .as_ref()
                .map_or_else(|| (0_u32..).take(tris.len()).collect(), |ids| ids.to_vec());
            if ids.is_empty() {
                return Err("target region has no triangles".into());
            }
            roots.push(node(&tris, &mut ids, &mut tree)?);
        }
        Ok(Self {
            ctx,
            trees: ctx.upload(&tree)?,
            triangles: ctx.upload(&tris)?,
            normals,
            roots,
        })
    }

    pub(crate) fn name(&self) -> &str {
        &self.ctx.adapter.name
    }

    pub(crate) fn project(
        &self,
        queries: impl Iterator<Item = ([f32; 3], usize)>,
    ) -> Result<Vec<([f32; 3], Vec3, usize)>, String> {
        let data: Vec<_> = queries.map(|(p, i)| pack(p, self.roots[i])).collect();
        let ctx = self.ctx;
        let device = &ctx.device;
        let count = u32::try_from(data.len()).map_err(|e| e.to_string())?.div_ceil(THREADS);
        if count > device.limits().max_compute_workgroups_per_dimension {
            return Err("too many samples for GPU dispatch".into());
        }
        let input = ctx.upload(&data)?;
        let buffer = |usage| {
            device.create_buffer(&wgpu::BufferDescriptor {
                label: None,
                size: input.size(),
                usage,
                mapped_at_creation: false,
            })
        };
        let output = buffer(Usage::STORAGE | Usage::COPY_SRC);
        let read = buffer(Usage::MAP_READ | Usage::COPY_DST);
        let entries: Vec<_> = (0..)
            .zip([&self.trees, &self.triangles, &input, &output])
            .map(|(binding, b)| wgpu::BindGroupEntry {
                binding,
                resource: b.as_entire_binding(),
            })
            .collect();
        let group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: None,
            layout: &ctx.pipeline.get_bind_group_layout(0),
            entries: &entries,
        });
        let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor::default());
        {
            let mut pass = encoder.begin_compute_pass(&wgpu::ComputePassDescriptor::default());
            pass.set_pipeline(&ctx.pipeline);
            pass.set_bind_group(0, &group, &[]);
            pass.dispatch_workgroups(count, 1, 1);
        }
        encoder.copy_buffer_to_buffer(&output, 0, &read, 0, input.size());
        ctx.queue.submit([encoder.finish()]);
        let (tx, rx) = std::sync::mpsc::channel();
        read.slice(..).map_async(wgpu::MapMode::Read, move |r| {
            let _ = tx.send(r);
        });
        device
            .poll(wgpu::PollType::wait_indefinitely())
            .map_err(|e| e.to_string())?;
        rx.recv().map_err(|e| e.to_string())?.map_err(|e| e.to_string())?;
        let bytes = read.slice(..).get_mapped_range().map_err(|e| e.to_string())?;
        bytemuck::cast_slice::<_, Packed>(&bytes)
            .iter()
            .map(|&[x, y, z, id]| {
                let i = id.to_bits() as usize;
                let n = self.normals.get(i).ok_or("GPU projection missed target")?;
                Ok(([x, y, z], *n, i))
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    #[test]
    fn wgsl_is_valid() {
        let module = naga::front::wgsl::parse_str(&super::source()).expect("WGSL parses");
        naga::valid::Validator::new(
            naga::valid::ValidationFlags::all(),
            naga::valid::Capabilities::default(),
        )
        .validate(&module)
        .expect("WGSL validates");
    }
}
