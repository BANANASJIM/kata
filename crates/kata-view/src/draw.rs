//! Generic GPU-state pipeline keys and deterministic 4-phase pass scheduler.

use glam::Vec3;
use kata_model::{AlphaMode, MM_PER_M};

use crate::Camera;
use crate::gpu::View;
use crate::material::{BlendMode, CompareOp, OutlineMode, StencilKey, StructuredMaterial, TangentAxis};
use crate::program::{CullFace, Pass, PassPhase, PassRequire, Program, VertexMode};
use crate::recipe::OutlineUnit;
use crate::scene::Scene;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum VertexEntry {
    Standard,
    Extrude,
    Ribbon,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PipelineKey {
    Geometry { ribbon: bool, cull: Option<CullFace> },
    Shadow { ribbon: bool },
    Shader(ShaderPipelineKey),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ShaderPipelineKey {
    pub pass_index: usize,
    pub vertex: VertexEntry,
    pub cull: Option<CullFace>,
    pub blend: Option<BlendMode>,
    pub depth_write: bool,
    pub depth_compare: CompareOp,
    pub stencil: StencilKey,
    pub alpha_to_coverage: bool,
    /// Bits of the `f32` pass opacity, which a key can order and hash.
    pub opacity: u32,
}

impl PipelineKey {
    #[must_use]
    pub fn fragment_entry(self) -> String {
        match self {
            Self::Geometry { .. } => "kata_geometry".to_owned(),
            Self::Shadow { .. } => "kata_shadow".to_owned(),
            Self::Shader(key) => format!("kata_pass_{}", key.pass_index),
        }
    }

    #[must_use]
    pub const fn vertex_entry(self) -> &'static str {
        match self {
            Self::Geometry { ribbon: true, .. }
            | Self::Shadow { ribbon: true }
            | Self::Shader(ShaderPipelineKey {
                vertex: VertexEntry::Ribbon,
                ..
            }) => "kata_ribbon_vertex",
            Self::Shader(ShaderPipelineKey {
                vertex: VertexEntry::Extrude,
                ..
            }) => "kata_extrude",
            _ => "kata_vertex",
        }
    }

    #[must_use]
    pub const fn depth_write(self) -> bool {
        match self {
            Self::Geometry { .. } | Self::Shadow { .. } => true,
            Self::Shader(key) => key.depth_write,
        }
    }

    #[must_use]
    pub const fn alpha_to_coverage(self) -> bool {
        match self {
            Self::Geometry { .. } | Self::Shadow { .. } => false,
            Self::Shader(key) => key.alpha_to_coverage,
        }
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

fn extra_pass_draw(
    part: usize,
    is_ribbon: bool,
    pass_index: usize,
    pass: &Pass,
    material: Option<&StructuredMaterial>,
    cull: Option<CullFace>,
    blend_extrude: bool,
) -> Option<Draw> {
    if is_ribbon && pass.vertex == VertexMode::Extrude {
        return None;
    }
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
    let vertex = if is_ribbon {
        VertexEntry::Ribbon
    } else if pass.vertex == VertexMode::Extrude {
        VertexEntry::Extrude
    } else {
        VertexEntry::Standard
    };
    let pass_blend = pass_stencil.and_then(|cfg| cfg.blend_mode).or(pass.blend);
    let blend = if blend_extrude {
        pass_blend.or(Some(BlendMode::Alpha))
    } else {
        pass_blend
    };
    // -0.0 and 0.0 draw the same but have different bits, so they would key two pipelines.
    let opacity = if blend.is_some() {
        pass_stencil.map_or(1.0_f32, |cfg| if cfg.opacity == 0.0 { 0.0 } else { cfg.opacity })
    } else {
        1.0_f32
    };
    let depth_write = if blend_extrude {
        false
    } else {
        pass.depth_write.unwrap_or_else(|| blend.is_none())
    };
    let depth_compare = pass_stencil
        .and_then(|cfg| cfg.depth_compare)
        .or(pass.depth_compare)
        .unwrap_or(CompareOp::Less);
    let resolved_cull = if is_ribbon {
        None
    } else if let Some(override_cull) = pass_stencil.and_then(|cfg| cfg.cull) {
        cull.filter(|_| pass.vertex != VertexMode::Extrude)
            .or_else(|| override_cull.to_cull_face())
    } else {
        // A hull shows its inside on purpose.
        cull.filter(|_| pass.vertex != VertexMode::Extrude)
            .or(pass.cull)
            .or_else(|| part_cull(material))
    };
    let pipeline = PipelineKey::Shader(ShaderPipelineKey {
        pass_index,
        vertex,
        cull: resolved_cull,
        blend,
        depth_write,
        depth_compare,
        stencil,
        alpha_to_coverage: false,
        opacity: opacity.to_bits(),
    });
    Some(Draw {
        part,
        pipeline,
        reference,
    })
}

fn surface_draw(
    scene: &Scene,
    surface_pass: &Pass,
    part: usize,
    mat: Option<&StructuredMaterial>,
    blended: bool,
    cull: Option<CullFace>,
) -> Draw {
    let is_ribbon = scene.shown[part].is_curves();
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
    let vertex = if is_ribbon {
        VertexEntry::Ribbon
    } else if surface_pass.vertex == VertexMode::Extrude {
        VertexEntry::Extrude
    } else {
        VertexEntry::Standard
    };
    let pipeline = PipelineKey::Shader(ShaderPipelineKey {
        pass_index: 0,
        vertex,
        cull: if is_ribbon {
            None
        } else {
            cull.or(surface_pass.cull).or_else(|| part_cull(mat))
        },
        blend,
        depth_write,
        depth_compare: surface_pass.depth_compare.unwrap_or(CompareOp::Less),
        stencil,
        alpha_to_coverage: blend.is_none() && mat.is_some_and(|m| m.draw.alpha_mode == AlphaMode::Mask),
        opacity: 1.0_f32.to_bits(),
    });
    Draw {
        part,
        pipeline,
        reference,
    }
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
    cull: Option<CullFace>,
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

    let mut transparent: Vec<(usize, f32)> = (0..materials.len())
        .filter(|&i| is_blend(i))
        .map(|i| (i, depth(i)))
        .collect();
    transparent.sort_by(|&(a, da), &(b, db)| {
        queue(a)
            .cmp(&queue(b))
            .then_with(|| db.total_cmp(&da))
            .then_with(|| a.cmp(&b))
    });
    let transparent: Vec<usize> = transparent.into_iter().map(|(i, _)| i).collect();

    let surface_pass = &program.manifest.passes[0];
    let make_surface =
        |part: usize, blended: bool| surface_draw(scene, surface_pass, part, materials[part], blended, cull);

    let extra = |part: usize, pass_index, pass, blend_extrude| {
        extra_pass_draw(
            part,
            scene.shown[part].is_curves(),
            pass_index,
            pass,
            materials[part],
            cull,
            blend_extrude,
        )
    };

    let mut draws = Vec::new();
    for &part in &opaque {
        draws.push(make_surface(part, false));
    }

    let ordered: Vec<usize> = opaque.iter().chain(&transparent).copied().collect();
    for (pass_index, pass) in program.manifest.passes.iter().enumerate().skip(1) {
        if pass.effective_phase(pass_index) == PassPhase::PostOpaque {
            let targets = if pass.vertex == VertexMode::Extrude {
                &opaque
            } else {
                &ordered
            };
            for &part in targets {
                draws.extend(extra(part, pass_index, pass, false));
            }
        }
    }

    for &part in &transparent {
        for (pass_index, pass) in program.manifest.passes.iter().enumerate().skip(1) {
            if pass.effective_phase(pass_index) == PassPhase::PostOpaque && pass.vertex == VertexMode::Extrude {
                draws.extend(extra(part, pass_index, pass, true));
            }
        }
        draws.push(make_surface(part, true));
    }

    for (pass_index, pass) in program.manifest.passes.iter().enumerate().skip(1) {
        if pass.effective_phase(pass_index) == PassPhase::Overlay {
            for &part in &ordered {
                draws.extend(extra(part, pass_index, pass, false));
            }
        }
    }

    draws
}

#[allow(clippy::cast_precision_loss)]
pub fn width(material: Option<&StructuredMaterial>, view: &View) -> [f32; 4] {
    let outline = material.and_then(|m| m.outline.as_ref());
    let default_width = kata_model::protocol::protocol().outline_width;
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

#[must_use]
pub fn outline_clamp(material: Option<&StructuredMaterial>) -> [f32; 4] {
    let outline = material.and_then(|m| m.outline.as_ref());
    let min_px = outline.and_then(|o| o.min_width_px).unwrap_or(0.0);
    let max_px = outline.and_then(|o| o.max_width_px).unwrap_or(-1.0);
    let tangent_axis = material.map_or(TangentAxis::U, |m| m.specular_tangent_axis);
    [min_px, max_px, f32::from(tangent_axis as u8), 0.0]
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::{PipelineKey, extra_pass_draw, schedule};
    use crate::material;
    use crate::program::{Pass, Program};
    use crate::recipe::Recipe;
    use crate::scene::{PartInput, Scene};
    use crate::{Camera, SceneInput};
    use kata_model::Mesh;
    use serde_json::json;

    fn panel_at(z: f32) -> Mesh {
        Mesh {
            positions: vec![[0.0, 0.0, z], [1.0, 0.0, z], [0.0, 1.0, z], [1.0, 1.0, z]].into(),
            indices: vec![[0, 1, 2], [2, 1, 3]].into(),
            ..Mesh::default()
        }
    }

    #[test]
    fn a_pass_opacity_keys_one_pipeline_for_both_zeros_and_none_without_blending() {
        let mesh = panel_at(0.0);
        let slots = ["material/m".to_owned()];
        let opacity = |blend: Option<&str>, opacity: f32| {
            let settings = json!({"draw": {"stencil": {"passes": {"over": {"opacity": opacity}}}}});
            let raw = BTreeMap::from([("material/m".to_owned(), settings)]);
            let parts = vec![PartInput {
                slots: &slots,
                assignments: &[0, 0],
                name: "panel",
                mesh: &mesh,
                positions: &mesh.positions,
                normals: None,
                edges: &[],
                triangle_colors: &[],
                edge_colors: &[],
            }];
            let scene = Scene::from_parts(&parts, &Recipe::default())
                .expect("scene")
                .batches()
                .expect("batches");
            let input = SceneInput {
                parts,
                materials: &raw,
                images: &BTreeMap::new(),
            };
            let prepared = material::prepare(&input, &scene, [0.5; 3]).expect("materials");
            let pass: Pass =
                serde_json::from_value(json!({"id": "over", "entry": "shade", "blend": blend})).expect("pass");
            let draw = extra_pass_draw(0, false, 1, &pass, Some(&prepared.materials["material/m"]), None, false)
                .expect("drawn");
            let PipelineKey::Shader(key) = draw.pipeline else {
                panic!("an extra pass draws with a shader");
            };
            key.opacity
        };
        assert_eq!(opacity(Some("alpha"), 0.5), 0.5_f32.to_bits());
        assert_eq!(opacity(Some("alpha"), -0.0), 0.0_f32.to_bits());
        assert_eq!(opacity(None, 0.0), 1.0_f32.to_bits());
    }

    #[test]
    fn transparent_sort_orders_back_to_front_across_negative_and_positive_depths() {
        // Camera at z=0 looking toward -Z (forward = [0, 0, -1]):
        // depth = (center - eye).dot(forward) = -z.
        // Part depths: z=-2.0 -> +2.0 (farthest), z=-0.5 -> +0.5, z=+0.5 -> -0.5, z=+2.0 -> -2.0 (behind eye).
        let meshes = [panel_at(0.5), panel_at(-2.0), panel_at(2.0), panel_at(-0.5)];
        let names = ["neg_near", "pos_far", "neg_far", "pos_near"];
        let slots_q0 = ["material/q0".to_owned()];
        let slots_q1 = ["material/q1".to_owned()];
        let parts: Vec<_> = names
            .iter()
            .zip(&meshes)
            .enumerate()
            .map(|(idx, (name, mesh))| PartInput {
                slots: if idx == 1 { &slots_q1 } else { &slots_q0 },
                assignments: &[0, 0],
                name,
                mesh,
                positions: &mesh.positions,
                normals: None,
                edges: &[],
                triangle_colors: &[],
                edge_colors: &[],
            })
            .collect();
        let scene = Scene::from_parts(&parts, &Recipe::default())
            .expect("scene")
            .batches()
            .expect("batches");
        let cam_json = json!({"position": [0.5, 0.5, 0.0], "look_at": [0.5, 0.5, -1.0], "height": 2.0});
        let camera = Camera::from_value(&cam_json, &[], [8, 8]).expect("camera");
        let raw_mats = BTreeMap::from([
            (
                "material/q0".to_owned(),
                json!({"draw": {"alpha_mode": "blend", "render_queue": 0}}),
            ),
            (
                "material/q1".to_owned(),
                json!({"draw": {"alpha_mode": "blend", "render_queue": 1}}),
            ),
        ]);
        let images = BTreeMap::new();
        let input = SceneInput {
            parts,
            materials: &raw_mats,
            images: &images,
        };
        let prepared = material::prepare(&input, &scene, [0.5; 3]).expect("materials");
        let mat_q0 = &prepared.materials["material/q0"];
        let mat_q1 = &prepared.materials["material/q1"];
        let program = Program::builtin("flat").expect("flat");

        let draws = schedule(
            &scene,
            &camera,
            &[Some(mat_q0), Some(mat_q0), Some(mat_q0), Some(mat_q0)],
            &program,
            None,
        );
        let order: Vec<usize> = draws.iter().map(|d| d.part).collect();
        // Descending depth: part 1 (+2.0), part 3 (+0.5), part 0 (-0.5), part 2 (-2.0).
        assert_eq!(order, vec![1, 3, 0, 2]);

        // Higher render_queue still draws after lower render_queue regardless of depth.
        let queued = schedule(
            &scene,
            &camera,
            &[Some(mat_q0), Some(mat_q1), Some(mat_q0), Some(mat_q0)],
            &program,
            None,
        );
        let q_order: Vec<usize> = queued.iter().map(|d| d.part).collect();
        assert_eq!(q_order, vec![3, 0, 2, 1]);
    }
}
