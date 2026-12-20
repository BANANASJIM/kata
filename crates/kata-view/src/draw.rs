//! Generic GPU-state pipeline keys and deterministic 4-phase pass scheduler.

use glam::Vec3;
use kata_model::{AlphaMode, MM_PER_M};
use wgpu::{BlendFactor, BlendState, CompareFunction, Face, StencilState};

use crate::Camera;
use crate::gpu::View;
use crate::material::{BlendMode, CompareOp, OutlineMode, StencilKey, StructuredMaterial};
use crate::program::{CullFace, Pass, PassPhase, PassRequire, Program, VertexMode};
use crate::recipe::OutlineUnit;
use crate::scene::Scene;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PipelineKey {
    Geometry,
    Shadow,
    Shader(ShaderPipelineKey),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ShaderPipelineKey {
    pub pass_index: usize,
    pub vertex_extrude: bool,
    pub cull: Option<CullFace>,
    pub blend: Option<BlendMode>,
    pub depth_write: bool,
    pub depth_compare: CompareOp,
    pub stencil: StencilKey,
}

impl PipelineKey {
    #[must_use]
    pub fn fragment_entry(self) -> String {
        match self {
            Self::Geometry => "kata_geometry".to_owned(),
            Self::Shadow => "kata_shadow".to_owned(),
            Self::Shader(key) => format!("kata_pass_{}", key.pass_index),
        }
    }

    #[must_use]
    pub const fn vertex_entry(self) -> &'static str {
        match self {
            Self::Shader(ShaderPipelineKey {
                vertex_extrude: true, ..
            }) => "kata_extrude",
            _ => "kata_vertex",
        }
    }

    #[must_use]
    pub const fn depth_write(self) -> bool {
        match self {
            Self::Geometry | Self::Shadow => true,
            Self::Shader(key) => key.depth_write,
        }
    }

    #[must_use]
    pub const fn depth_compare(self) -> CompareFunction {
        match self {
            Self::Geometry | Self::Shadow => CompareFunction::Less,
            Self::Shader(key) => key.depth_compare.to_wgpu(),
        }
    }

    #[must_use]
    pub const fn cull_mode(self) -> Option<Face> {
        match self {
            Self::Geometry | Self::Shadow | Self::Shader(ShaderPipelineKey { cull: None, .. }) => None,
            Self::Shader(ShaderPipelineKey {
                cull: Some(CullFace::Front),
                ..
            }) => Some(Face::Front),
            Self::Shader(ShaderPipelineKey {
                cull: Some(CullFace::Back),
                ..
            }) => Some(Face::Back),
        }
    }

    #[must_use]
    pub const fn stencil(self) -> StencilState {
        match self {
            Self::Geometry | Self::Shadow => StencilState {
                front: wgpu::StencilFaceState::IGNORE,
                back: wgpu::StencilFaceState::IGNORE,
                read_mask: 0,
                write_mask: 0,
            },
            Self::Shader(key) => key.stencil.to_wgpu(),
        }
    }

    #[must_use]
    pub const fn blend(self) -> Option<BlendState> {
        let Self::Shader(ShaderPipelineKey { blend: Some(mode), .. }) = self else {
            return None;
        };
        let mut state = BlendState::ALPHA_BLENDING;
        match mode {
            BlendMode::Alpha => {}
            BlendMode::Multiply => {
                state.color.src_factor = BlendFactor::Dst;
                state.color.dst_factor = BlendFactor::OneMinusSrcAlpha;
            }
            BlendMode::Add => {
                state.color.src_factor = BlendFactor::SrcAlpha;
                state.color.dst_factor = BlendFactor::One;
            }
            BlendMode::Premultiplied => {
                state = BlendState::PREMULTIPLIED_ALPHA_BLENDING;
            }
        }
        Some(state)
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Draw {
    pub part: usize,
    pub pipeline: PipelineKey,
    pub reference: u32,
}

fn part_cull(material: Option<&StructuredMaterial>) -> Option<CullFace> {
    let mat = material?;
    if mat.draw.double_sided {
        None
    } else {
        Some(CullFace::Back)
    }
}

fn extra_pass_draw(part: usize, pass_index: usize, pass: &Pass, material: Option<&StructuredMaterial>) -> Option<Draw> {
    let pass_stencil = material
        .and_then(|m| m.draw.stencil.as_ref())
        .and_then(|s| s.passes.get(&pass.id));
    let included = match pass.require {
        PassRequire::Outline => material
            .and_then(|m| m.outline.as_ref())
            .is_some_and(|outline| outline.mode == OutlineMode::Hull),
        PassRequire::StencilOptIn => pass_stencil.is_some_and(|cfg| cfg.enabled),
        PassRequire::None => pass_stencil.is_none_or(|cfg| cfg.enabled),
    };
    if !included {
        return None;
    }
    let (base_stencil, base_ref) = pass
        .stencil
        .map_or_else(|| (StencilKey::default(), 0), |ps| (ps.key(), ps.reference));
    let (stencil, reference) = pass_stencil.map_or((base_stencil, base_ref), |cfg| cfg.resolve(base_stencil, base_ref));
    let pipeline = PipelineKey::Shader(ShaderPipelineKey {
        pass_index,
        vertex_extrude: pass.vertex == VertexMode::Extrude,
        cull: pass.cull.or_else(|| part_cull(material)),
        blend: pass.blend,
        depth_write: pass.depth_write.unwrap_or_else(|| pass.blend.is_none()),
        depth_compare: pass.depth_compare.unwrap_or(CompareOp::Less),
        stencil,
    });
    Some(Draw {
        part,
        pipeline,
        reference,
    })
}

/// Deterministic 4-phase color pass schedule:
/// 1. `surface` (opaque) sorted by `(render_queue, part_index)`
/// 2. `post_opaque` extra passes in manifest order
/// 3. `surface` (transparent) sorted by `(render_queue, back-to-front depth)`
/// 4. `overlay` extra passes in manifest order
pub fn schedule(
    scene: &Scene,
    camera: &Camera,
    materials: &[Option<&StructuredMaterial>],
    program: &Program,
) -> Vec<Draw> {
    let is_blend = |i: usize| materials[i].is_some_and(|m| m.draw.alpha_mode == AlphaMode::Blend);
    let queue = |i: usize| materials[i].map_or(0, |m| m.draw.render_queue);
    let [.., forward] = camera.basis();
    let eye = camera.eye().as_vec3();
    let depth = |i: usize| {
        let [lo, hi] = kata_model::bounds(scene.shown[i].points.iter().copied());
        ((Vec3::from(lo) + Vec3::from(hi)) * 0.5 - eye).dot(forward)
    };

    let mut opaque: Vec<usize> = (0..materials.len()).filter(|&i| !is_blend(i)).collect();
    opaque.sort_by_key(|&i| (queue(i), i));

    let mut transparent: Vec<usize> = (0..materials.len()).filter(|&i| is_blend(i)).collect();
    transparent.sort_by_cached_key(|&i| (queue(i), !depth(i).to_bits(), i));

    let surface_pass = &program.manifest.passes[0];
    let make_surface = |part: usize, blended: bool| -> Draw {
        let mat = materials[part];
        let (stencil, reference) = mat
            .and_then(|m| m.draw.stencil.as_ref())
            .map_or_else(|| (StencilKey::default(), 0), |s| (s.state, s.reference));
        let depth_write = surface_pass
            .depth_write
            .or_else(|| mat.and_then(|m| m.draw.depth_write))
            .unwrap_or(!blended);
        let blend = if blended {
            surface_pass
                .blend
                .or_else(|| Some(mat.map_or(BlendMode::Alpha, |m| m.draw.blend_mode)))
        } else {
            surface_pass.blend
        };
        let pipeline = PipelineKey::Shader(ShaderPipelineKey {
            pass_index: 0,
            vertex_extrude: surface_pass.vertex == VertexMode::Extrude,
            cull: surface_pass.cull.or_else(|| part_cull(mat)),
            blend,
            depth_write,
            depth_compare: surface_pass.depth_compare.unwrap_or(CompareOp::Less),
            stencil,
        });
        Draw {
            part,
            pipeline,
            reference,
        }
    };

    let mut draws = Vec::new();
    for &part in &opaque {
        draws.push(make_surface(part, false));
    }

    let ordered: Vec<usize> = opaque.iter().chain(&transparent).copied().collect();
    for (pass_index, pass) in program.manifest.passes.iter().enumerate().skip(1) {
        if pass.effective_phase(pass_index) == PassPhase::PostOpaque {
            for &part in &ordered {
                if let Some(cmd) = extra_pass_draw(part, pass_index, pass, materials[part]) {
                    draws.push(cmd);
                }
            }
        }
    }

    for &part in &transparent {
        draws.push(make_surface(part, true));
    }

    for (pass_index, pass) in program.manifest.passes.iter().enumerate().skip(1) {
        if pass.effective_phase(pass_index) == PassPhase::Overlay {
            for &part in &ordered {
                if let Some(cmd) = extra_pass_draw(part, pass_index, pass, materials[part]) {
                    draws.push(cmd);
                }
            }
        }
    }

    draws
}

#[allow(clippy::cast_precision_loss)]
pub fn width(material: Option<&StructuredMaterial>, view: &View) -> [f32; 4] {
    let outline = material.and_then(|m| m.outline.as_ref());
    let default_width = 0.0014_f32;
    let raw_width = outline.and_then(|o| o.width).unwrap_or(default_width) * view.outline.map_or(1.0, |o| o.scale);
    let unit = outline
        .and_then(|o| o.unit)
        .or_else(|| view.outline.map(|o| o.unit))
        .unwrap_or_default();
    let explicit = f32::from(u8::from(outline.is_some_and(|o| o.mode == OutlineMode::Hull)));
    let recess = outline.map_or(0.0, |o| o.recess);
    match unit {
        OutlineUnit::ScreenRatio => [raw_width * view.size[1] as f32, 0.0, explicit, recess],
        OutlineUnit::WorldMm => [0.0, raw_width / MM_PER_M, explicit, recess],
    }
}
