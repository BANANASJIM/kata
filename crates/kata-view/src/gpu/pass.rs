use std::collections::BTreeMap;
use std::ops::Range;

use crate::draw::{Draw, PipelineKey};

pub(super) struct Buffers<'a> {
    pub(super) pipelines: &'a BTreeMap<PipelineKey, wgpu::RenderPipeline>,
    pub(super) vertices: &'a wgpu::Buffer,
    pub(super) indices: &'a wgpu::Buffer,
    pub(super) draws: &'a [(Range<u32>, i32)],
    pub(super) camera: &'a wgpu::BindGroup,
    pub(super) shadows: Option<&'a wgpu::BindGroup>,
    /// Per part its material group and its program inputs group.
    pub(super) groups: &'a [[wgpu::BindGroup; 2]],
}

pub(super) fn run_pass(
    encoder: &mut wgpu::CommandEncoder,
    steps: &[Draw],
    targets: &[(&wgpu::TextureView, wgpu::Color)],
    zbuffer: &wgpu::TextureView,
    buffers: &Buffers,
    aa: Option<&wgpu::TextureView>,
) {
    let attachments: Vec<_> = targets
        .iter()
        .map(|(view, clear)| {
            Some(wgpu::RenderPassColorAttachment {
                view: aa.unwrap_or(view),
                depth_slice: None,
                resolve_target: aa.map(|_| *view),
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(*clear),
                    store: wgpu::StoreOp::Store,
                },
            })
        })
        .collect();
    let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
        label: None,
        color_attachments: &attachments,
        depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
            view: zbuffer,
            depth_ops: Some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(1.0),
                store: if targets.is_empty() {
                    wgpu::StoreOp::Store
                } else {
                    wgpu::StoreOp::Discard
                },
            }),
            stencil_ops: (targets.len() == 1).then_some(wgpu::Operations {
                load: wgpu::LoadOp::Clear(0),
                store: wgpu::StoreOp::Discard,
            }),
        }),
        timestamp_writes: None,
        occlusion_query_set: None,
        multiview_mask: None,
    });
    pass.set_bind_group(0, buffers.camera, &[]);
    if targets.len() == 1
        && let Some(group) = buffers.shadows
    {
        pass.set_bind_group(3, group, &[]);
    }
    pass.set_vertex_buffer(0, buffers.vertices.slice(..));
    pass.set_index_buffer(buffers.indices.slice(..), wgpu::IndexFormat::Uint32);
    for &Draw {
        part,
        pipeline,
        reference,
    } in steps
    {
        pass.set_pipeline(&buffers.pipelines[&pipeline]);
        pass.set_stencil_reference(reference);
        let (range, base_vertex) = &buffers.draws[part];
        let [material, own] = &buffers.groups[part];
        pass.set_bind_group(1, material, &[]);
        if !matches!(pipeline, PipelineKey::Geometry { .. } | PipelineKey::Shadow { .. }) {
            pass.set_bind_group(2, own, &[]);
        }
        let instance = u32::try_from(part).expect("parts fit");
        pass.draw_indexed(range.clone(), *base_vertex, instance..instance + 1);
    }
}
