//! Colour passes share a depth/stencil attachment. Only a visible hair fragment
//! can enable the matching character's eye replay. Geometry has its own depth.
use crate::{Basis, Camera, Program, gpu::View, scene::Scene};
use glam::Vec3;
use kata_model::{AlphaMode, MM_PER_M, Material, OutlineMode, OutlineUnit, Toon, registry};
use serde_json::Value;
use wgpu::{BlendFactor, BlendState, CompareFunction, StencilFaceState, StencilOperation, StencilState};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Mode {
    Geometry,
    Shadow,
    Solid { write: bool, cull: bool },
    Layer { cull: bool, blend: u32, write: bool },
    Hull,
    Cornea,
    Reveal,
}

impl Mode {
    pub const fn entry(self) -> &'static str {
        match self {
            Self::Shadow => "kata_shadow",
            Self::Geometry => "kata_geometry",
            Self::Hull => "kata_hull",
            Self::Cornea => "kata_cornea",
            Self::Reveal => "kata_reveal",
            _ => "kata_surface",
        }
    }
    pub const fn writes(self) -> bool {
        matches!(
            self,
            Self::Geometry
                | Self::Shadow
                | Self::Solid { write: true, .. }
                | Self::Hull
                | Self::Layer { write: true, .. }
        )
    }
    pub const fn depth(self) -> CompareFunction {
        match self {
            Self::Reveal => CompareFunction::Always,
            Self::Cornea => CompareFunction::LessEqual,
            _ => CompareFunction::Less,
        }
    }
    pub const fn stencil(self) -> StencilState {
        if matches!(self, Self::Geometry | Self::Shadow) {
            return StencilState::default();
        }
        let mut face = StencilFaceState::IGNORE;
        if matches!(self, Self::Cornea | Self::Reveal) {
            face.compare = CompareFunction::Equal;
        } else {
            face.pass_op = StencilOperation::Replace;
        }
        StencilState {
            front: face,
            back: face,
            read_mask: 255,
            write_mask: 255,
        }
    }
    pub const fn blend(self) -> Option<BlendState> {
        let mut state = BlendState::ALPHA_BLENDING;
        match self {
            Self::Geometry | Self::Shadow | Self::Solid { .. } => return None,
            Self::Layer { blend: 1, .. } => state.color.src_factor = BlendFactor::Dst,
            Self::Layer { blend: 2, .. } | Self::Cornea => state.color.dst_factor = BlendFactor::One,
            _ => {}
        }
        Some(state)
    }
}
#[derive(Clone, Copy)]
pub struct Draw {
    pub part: usize,
    pub mode: Mode,
    pub reference: u32,
}

pub fn value(toon: Option<&Toon>, name: &str) -> Value {
    toon.and_then(|t| registry().resolve(t, name)?.channel.value)
        .unwrap_or_default()
}

pub fn choice(toon: Option<&Toon>, name: &str) -> u32 {
    let v = value(toon, name);
    let n = registry().channels[name]
        .choices
        .iter()
        .position(|k| Some(k.as_str()) == v.as_str());
    n.and_then(|i| u32::try_from(i).ok())
        .or_else(|| u32::try_from(v.as_u64()?).ok())
        .unwrap_or_default()
}

pub fn hair(toon: Option<&Toon>) -> bool {
    value(toon, "hair_occluder") == true
}

pub fn schedule(scene: &Scene, camera: &Camera, materials: &[Option<&Material>], program: &Program) -> Vec<Draw> {
    let mut order: Vec<_> = (0..materials.len()).collect();
    let toon = |i: usize| materials[i].and_then(|m| m.toon.as_ref());
    let blended = |i: usize| materials[i].is_some_and(|m| m.alpha_mode == Some(AlphaMode::Blend));
    let [.., forward] = camera.basis();
    let eye = camera.eye().as_vec3();
    let depth = |i: usize| {
        let [lo, hi] = kata_model::bounds(scene.shown[i].points.iter().copied());
        ((Vec3::from(lo) + Vec3::from(hi)) * 0.5 - eye).dot(forward)
    };
    order.sort_by_cached_key(|&i| {
        (
            blended(i),
            value(toon(i), "order.queue_offset").as_i64().unwrap_or_default(),
            if blended(i) { !depth(i).to_bits() } else { 0 },
        )
    });
    let mut draws = vec![];
    let mut hull = vec![];
    let mut overlays = vec![];
    let supports_eye = program.pass("cornea").is_some() || program.pass("reveal").is_some();
    for part in order {
        let t = toon(part);
        let eye = supports_eye && choice(t, "eye.layer") != 0;
        let bit = 1u32.checked_shl(choice(t, "stencil_bit")).unwrap_or_default();
        let reference = if eye {
            255
        } else if hair(t) {
            bit
        } else {
            0
        };
        let structured = scene.structured;
        let cull = structured && materials[part].is_some_and(|m| m.double_sided == Some(false));
        let write = t
            .and_then(|t| t.channels.get("order.z_write"))
            .and_then(|c| c.value.as_ref())
            .and_then(Value::as_bool)
            .unwrap_or_else(|| !blended(part));
        let mode = if blended(part) && (structured || !program.manifest.raw) {
            Mode::Layer {
                blend: choice(t, "eye.blend"),
                write,
                cull,
            }
        } else {
            Mode::Solid {
                write: !structured || write,
                cull,
            }
        };
        draws.push(Draw { part, mode, reference });
        if program.pass("hull").is_some()
            && !eye
            && t.and_then(|t| t.outline.as_ref())
                .is_none_or(|o| o.mode == OutlineMode::Hull)
        {
            hull.push(Draw {
                part,
                mode: Mode::Hull,
                reference: 0,
            });
        }
        if eye && program.pass("cornea").is_some() && value(t, "eye.screen").as_f64().unwrap_or_default() > 0. {
            overlays.push(Draw {
                part,
                mode: Mode::Cornea,
                reference,
            });
        }
        if eye && program.pass("reveal").is_some() && value(t, "eye.see_through_hair").as_f64().unwrap_or_default() > 0.
        {
            overlays.push(Draw {
                part,
                mode: Mode::Reveal,
                reference: bit,
            });
        }
    }
    let split = draws.partition_point(|d| matches!(d.mode, Mode::Solid { .. }));
    draws.splice(split..split, hull);
    draws.extend(overlays);
    draws
}

#[allow(clippy::cast_precision_loss)]
pub fn width(material: Option<&Material>, view: &View) -> [f32; 4] {
    let toon = material.and_then(|m| m.toon.as_ref());
    let outline = toon.and_then(|t| t.outline.as_ref());
    let empty = Toon::default();
    let default = registry()
        .resolve(toon.unwrap_or(&empty), "outline.size")
        .and_then(|r| r.channel.value)
        .and_then(|v| serde_json::from_value::<f32>(v).ok())
        .unwrap_or_default();
    let width = outline.and_then(|o| o.width).unwrap_or(default) * view.outline.map_or(1., |o| o.scale);
    let unit = outline
        .map(|o| o.unit)
        .or_else(|| view.outline.map(|o| o.unit))
        .unwrap_or_default();
    let explicit = f32::from(u8::from(outline.is_some()));
    let recess = serde_json::from_value::<f32>(value(toon, "outline.recess")).unwrap_or_default();
    match unit {
        OutlineUnit::ScreenRatio => [width * view.size[1] as f32, 0., explicit, recess],
        OutlineUnit::WorldMm => [0., width / MM_PER_M, explicit, recess],
    }
}

/// Shared crown space avoids a new highlight origin at every UV seam, lock or draw.
pub fn crown(scene: &Scene, materials: &[Option<&Material>], head: Basis) -> [f32; 4] {
    let [right, up, forward] = head.map(Vec3::from);
    let points = scene
        .shown
        .iter()
        .zip(materials)
        .filter(|(_, m)| hair(m.and_then(|m| m.toon.as_ref())))
        .flat_map(|(p, _)| p.points.iter())
        .map(|&p| {
            let p = Vec3::from(p);
            [p.dot(right), p.dot(up), p.dot(forward)]
        });
    let [lo, hi] = kata_model::bounds(points);
    let center = (Vec3::from(lo) + Vec3::from(hi)) * 0.5;
    let radius = (hi[0] - lo[0]) * 0.5;
    if !radius.is_finite() || radius <= 0. {
        return [0., 0., 0., 1.];
    }
    (right * center.x + up * hi[1] + forward * center.z)
        .extend(radius)
        .to_array()
}
