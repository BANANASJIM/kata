use bytemuck::Pod;

use super::SURFACE;
use super::context::{Adapter, Context, gpu};
use super::textures::extent;
use crate::Error;

pub struct Drawn {
    pub adapter: Adapter,
    pub fallback: Option<String>,
    pub id: Vec<[u32; 2]>,
    pub surface: Vec<[f32; 4]>,
    pub linear: Vec<[f32; 4]>,
}

impl Drawn {
    /// Swap left and right. A mirrored camera is drawn the other way round, so that every face keeps its front.
    pub fn mirror(&mut self, [width, _]: [u32; 2]) {
        let width = width as usize;
        self.id.chunks_exact_mut(width).for_each(<[_]>::reverse);
        self.surface.chunks_exact_mut(width).for_each(<[_]>::reverse);
        self.linear.chunks_exact_mut(width).for_each(<[_]>::reverse);
    }
}

pub(super) fn read_images(
    context: &Context,
    mut encoder: wgpu::CommandEncoder,
    textures: &[wgpu::Texture; 3],
    size: [u32; 2],
) -> Result<Drawn, Error> {
    let [width, height] = size;
    let device = &context.device;
    let format = textures[2].format();
    let readbacks = [8, 16, if format == SURFACE { 16 } else { 8 }].map(|bytes| readback(device, width, height, bytes));
    for (texture, (buffer, row)) in textures.iter().zip(&readbacks) {
        encoder.copy_texture_to_buffer(
            texture.as_image_copy(),
            wgpu::TexelCopyBufferInfo {
                buffer,
                layout: wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(*row),
                    rows_per_image: None,
                },
            },
            extent(size),
        );
    }
    context.queue.submit([encoder.finish()]);
    let [id, surface, linear] = &readbacks;
    Ok(Drawn {
        id: collect(device, id, size)?,
        surface: collect(device, surface, size)?,
        linear: if format == SURFACE {
            collect(device, linear, size)?
        } else {
            collect::<[u16; 4]>(device, linear, size)?
                .into_iter()
                .map(|texel| texel.map(|bits| half::f16::from_bits(bits).to_f32()))
                .collect()
        },
        adapter: context.adapter.clone(),
        fallback: context.fallback.clone(),
    })
}

pub(super) fn readback(device: &wgpu::Device, width: u32, height: u32, bytes: u32) -> (wgpu::Buffer, u32) {
    let alignment = wgpu::COPY_BYTES_PER_ROW_ALIGNMENT;
    let row = (width * bytes).div_ceil(alignment) * alignment;
    let buffer = device.create_buffer(&wgpu::BufferDescriptor {
        label: None,
        size: u64::from(row) * u64::from(height),
        usage: wgpu::BufferUsages::COPY_DST | wgpu::BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    (buffer, row)
}

pub(super) fn collect<T: Pod>(
    device: &wgpu::Device,
    (buffer, row): &(wgpu::Buffer, u32),
    [width, height]: [u32; 2],
) -> Result<Vec<T>, Error> {
    buffer.slice(..).map_async(wgpu::MapMode::Read, |_| ());
    gpu(device.poll(wgpu::PollType::wait_indefinitely()))?;
    let data = gpu(buffer.slice(..).get_mapped_range())?;
    let size = std::mem::size_of::<T>();
    let used = width as usize * size;
    Ok((0..height as usize)
        .flat_map(|y| {
            data[y * *row as usize..][..used]
                .chunks_exact(size)
                .map(bytemuck::pod_read_unaligned)
        })
        .collect())
}
