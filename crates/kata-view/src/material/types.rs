use std::collections::{BTreeMap, BTreeSet};

use kata_model::{AlphaMode, ColorSpace, Sampler};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::program::CullFace;
use crate::recipe::OutlineUnit;

pub(super) const MAGENTA: [f32; 3] = [1.0, 0.0, 1.0];
pub(super) const DEFAULT_RAMP_START: f32 = -0.1;
pub(super) const DEFAULT_RAMP_END: f32 = 0.1;
pub(super) const DEFAULT_TOONY: f32 = 0.9;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ChannelType {
    F32,
    Vec2,
    Vec3,
    Vec4,
    U32,
    I32,
    Bool,
}

impl ChannelType {
    #[must_use]
    pub fn fits(self, value: &Value) -> bool {
        let numbers = |count: usize| {
            value
                .as_array()
                .is_some_and(|items| items.len() == count && items.iter().all(Value::is_number))
        };
        match self {
            Self::F32 => value.is_number(),
            Self::Vec2 => numbers(2),
            Self::Vec3 => numbers(3),
            Self::Vec4 => numbers(4),
            Self::U32 => value.is_u64(),
            Self::I32 => value.is_i64(),
            Self::Bool => value.is_boolean(),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Component {
    R = 0,
    G = 1,
    B = 2,
    A = 3,
}

impl Component {
    #[must_use]
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "r" | "x" => Some(Self::R),
            "g" | "y" => Some(Self::G),
            "b" | "z" => Some(Self::B),
            "a" | "w" => Some(Self::A),
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Sampling {
    #[default]
    Linear,
    Nearest,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Encoding {
    pub color_space: ColorSpace,
    pub sampling: Sampling,
    pub mipmaps: bool,
    pub clamp: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Source {
    Material,
    Manifest,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Coverage {
    pub material: String,
    pub program: String,
    pub losses: Vec<Loss>,
    pub defaults: Vec<Defaulted>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Loss {
    pub semantic: String,
    pub reason: &'static str,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Defaulted {
    pub semantic: String,
    pub value: Value,
    pub source: Source,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BlendMode {
    #[default]
    Alpha,
    Multiply,
    Add,
    Premultiplied,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CullMode {
    None,
    Front,
    Back,
}

impl CullMode {
    #[must_use]
    pub const fn to_cull_face(self) -> Option<CullFace> {
        match self {
            Self::None => None,
            Self::Front => Some(CullFace::Front),
            Self::Back => Some(CullFace::Back),
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CompareOp {
    Never,
    #[default]
    Less,
    Equal,
    LessEqual,
    Greater,
    NotEqual,
    GreaterEqual,
    Always,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum StencilOp {
    #[default]
    Keep,
    Zero,
    Replace,
    Invert,
    IncrementClamp,
    DecrementClamp,
    IncrementWrap,
    DecrementWrap,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct StencilKey {
    pub compare: CompareOp,
    pub pass_op: StencilOp,
    pub fail_op: StencilOp,
    pub depth_fail_op: StencilOp,
    pub read_mask: u32,
    pub write_mask: u32,
}

impl Default for StencilKey {
    fn default() -> Self {
        Self {
            compare: CompareOp::Always,
            pass_op: StencilOp::Keep,
            fail_op: StencilOp::Keep,
            depth_fail_op: StencilOp::Keep,
            read_mask: 0xFF,
            write_mask: 0xFF,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StencilPassConfig {
    pub enabled: bool,
    /// Scales what the pass blends in, and nothing the surface pass draws.
    pub opacity: f32,
    pub reference: Option<u32>,
    pub compare: Option<CompareOp>,
    pub pass_op: Option<StencilOp>,
    pub fail_op: Option<StencilOp>,
    pub depth_fail_op: Option<StencilOp>,
    pub read_mask: Option<u32>,
    pub write_mask: Option<u32>,
    pub depth_compare: Option<CompareOp>,
    pub cull: Option<CullMode>,
    pub blend_mode: Option<BlendMode>,
}

impl StencilPassConfig {
    #[must_use]
    pub fn resolve(self, base: StencilKey, base_ref: u32) -> (StencilKey, u32) {
        (
            StencilKey {
                compare: self.compare.unwrap_or(base.compare),
                pass_op: self.pass_op.unwrap_or(base.pass_op),
                fail_op: self.fail_op.unwrap_or(base.fail_op),
                depth_fail_op: self.depth_fail_op.unwrap_or(base.depth_fail_op),
                read_mask: self.read_mask.unwrap_or(base.read_mask),
                write_mask: self.write_mask.unwrap_or(base.write_mask),
            },
            self.reference.unwrap_or(base_ref),
        )
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct StencilConfig {
    pub reference: u32,
    pub state: StencilKey,
    pub passes: BTreeMap<String, StencilPassConfig>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ShadowReceiveMode {
    #[default]
    Mix = 0,
    Ramp = 1,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ShadowReceive {
    pub layer: u32,
    pub weight: f32,
    pub radius: f32,
    pub bias: f32,
    pub mode: ShadowReceiveMode,
}

impl Default for ShadowReceive {
    fn default() -> Self {
        Self {
            layer: 0,
            weight: 0.0,
            radius: 1.2,
            bias: 1.0,
            mode: ShadowReceiveMode::Mix,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct DrawState {
    pub alpha_mode: AlphaMode,
    pub alpha_cutoff: f32,
    pub blend_mode: BlendMode,
    pub double_sided: bool,
    pub render_queue: i32,
    pub depth_write: Option<bool>,
    pub stencil: Option<StencilConfig>,
    pub cast_shadow: u32,
    pub receive_shadow: ShadowReceive,
}

impl Default for DrawState {
    fn default() -> Self {
        Self {
            alpha_mode: AlphaMode::Opaque,
            alpha_cutoff: 0.5,
            blend_mode: BlendMode::Alpha,
            double_sided: false,
            render_queue: 0,
            depth_write: None,
            stencil: None,
            cast_shadow: 1,
            receive_shadow: ShadowReceive::default(),
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct TextureBinding {
    pub image: String,
    pub tex_coord: u32,
    pub sampler: Option<Sampler>,
    pub component: Option<Component>,
    pub scale: Option<f32>,
    pub offset: Option<f32>,
    pub factor: Option<Value>,
    pub transform: Option<Value>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutlineMode {
    #[default]
    None,
    Hull,
}

#[derive(Clone, Debug, Default, PartialEq, Deserialize)]
#[serde(default)]
pub struct OutlineState {
    pub mode: OutlineMode,
    pub width: Option<f32>,
    pub unit: Option<OutlineUnit>,
    pub recess: f32,
    pub min_width_px: Option<f32>,
    pub max_width_px: Option<f32>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TangentAxis {
    #[default]
    U = 0,
    V = 1,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Interpolation {
    #[default]
    Linear,
    Smooth,
    Step,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MatcapBlend {
    #[default]
    Add = 0,
    Multiply = 1,
    Screen = 2,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum RampColor {
    Shade,
    Base,
    Mid,
    Constant([f32; 3]),
    Multiply([f32; 3]),
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RampStop {
    pub at: f32,
    pub color: RampColor,
    pub cool: Option<RampColor>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RampRow {
    pub stops: Vec<RampStop>,
    pub interpolation: Interpolation,
}

#[derive(Clone, Debug, PartialEq)]
pub struct RampData {
    pub stops: Vec<RampStop>,
    pub interpolation: Interpolation,
    pub rows: BTreeMap<u32, RampRow>,
    pub explicit: bool,
}

impl Default for RampData {
    fn default() -> Self {
        Self {
            stops: vec![
                RampStop {
                    at: DEFAULT_RAMP_START,
                    color: RampColor::Shade,
                    cool: None,
                },
                RampStop {
                    at: DEFAULT_RAMP_END,
                    color: RampColor::Base,
                    cool: None,
                },
            ],
            interpolation: Interpolation::Linear,
            rows: BTreeMap::new(),
            explicit: false,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct CoreSurface {
    pub base_color: [f32; 3],
    pub base_color_texture: Option<TextureBinding>,
    pub opacity: f32,
    pub opacity_texture: Option<TextureBinding>,
    pub normal_scale: f32,
    pub roughness: f32,
    pub metalness: f32,
    pub specular_weight: f32,
    pub specular_color: [f32; 3],
    pub specular_ior: f32,
    pub coat_weight: f32,
    pub coat_roughness: f32,
    pub fuzz_weight: f32,
    pub fuzz_color: [f32; 3],
    pub fuzz_roughness: f32,
    pub subsurface_weight: f32,
    pub subsurface_color: [f32; 3],
    pub emission: [f32; 3],
}

impl CoreSurface {
    #[must_use]
    pub const fn with_base(base_color: [f32; 3]) -> Self {
        Self {
            base_color,
            base_color_texture: None,
            opacity: 1.0,
            opacity_texture: None,
            normal_scale: 1.0,
            roughness: 1.0,
            metalness: 0.0,
            specular_weight: 1.0,
            specular_color: [1.0, 1.0, 1.0],
            specular_ior: 1.5,
            coat_weight: 0.0,
            coat_roughness: 0.0,
            fuzz_weight: 0.0,
            fuzz_color: [1.0, 1.0, 1.0],
            fuzz_roughness: 0.5,
            subsurface_weight: 0.0,
            subsurface_color: [0.8, 0.8, 0.8],
            emission: [0.0, 0.0, 0.0],
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct StructuredMaterial {
    pub surface: CoreSurface,
    pub draw: DrawState,
    pub outline: Option<OutlineState>,
    pub ramp: RampData,
    pub matcap_blend: MatcapBlend,
    pub specular_tangent_axis: TangentAxis,
    pub has_toon: bool,
    /// Name of the frame `ShadingContext.reference_frame` holds for this material; None is the camera's.
    pub reference_frame: Option<String>,
    pub raw_open_pbr: BTreeMap<String, Value>,
    pub raw_kata_toon: BTreeMap<String, Value>,
    pub raw_draw: BTreeMap<String, Value>,
    /// Validated texture bindings indexed by full dot path (e.g. `open_pbr.geometry_normal`).
    pub textures: BTreeMap<String, TextureBinding>,
    /// Paths that referenced an image missing from `SceneInput::images`.
    pub missing_textures: BTreeSet<String>,
}

impl StructuredMaterial {
    #[must_use]
    pub fn lookup(&self, path: &str) -> Option<&Value> {
        let mut segments = path.split('.');
        let root = segments.next()?;
        let map = match root {
            "open_pbr" => &self.raw_open_pbr,
            "kata_toon" => &self.raw_kata_toon,
            "draw" => &self.raw_draw,
            _ => return None,
        };
        let first = segments.next()?;
        let mut current = map.get(first)?;
        for segment in segments {
            current = current.as_object()?.get(segment)?;
        }
        Some(current)
    }

    #[must_use]
    pub const fn base_factor(&self) -> [f32; 4] {
        let [r, g, b] = self.surface.base_color;
        [r, g, b, self.surface.opacity]
    }

    #[must_use]
    pub fn ramp_bounds(&self) -> [f32; 2] {
        let stops = &self.ramp.stops;
        [stops[0].at, stops[stops.len() - 1].at]
    }

    /// Neutral material retaining only cutout/opacity state and face-winding visibility.
    #[must_use]
    pub fn cutout_only(&self) -> Self {
        let mut surface = CoreSurface::with_base([1.0, 1.0, 1.0]);
        if self.draw.alpha_mode != AlphaMode::Opaque {
            surface.opacity = self.surface.opacity;
            surface.base_color_texture.clone_from(&self.surface.base_color_texture);
            surface.opacity_texture.clone_from(&self.surface.opacity_texture);
        }
        let draw = DrawState {
            alpha_mode: self.draw.alpha_mode.clone(),
            alpha_cutoff: self.draw.alpha_cutoff,
            blend_mode: if self.draw.alpha_mode == AlphaMode::Blend {
                BlendMode::Alpha
            } else {
                DrawState::default().blend_mode
            },
            double_sided: self.draw.double_sided,
            ..DrawState::default()
        };
        Self {
            surface,
            draw,
            outline: None,
            ramp: RampData::default(),
            matcap_blend: MatcapBlend::Add,
            specular_tangent_axis: TangentAxis::U,
            has_toon: false,
            reference_frame: None,
            raw_open_pbr: BTreeMap::new(),
            raw_kata_toon: BTreeMap::new(),
            raw_draw: BTreeMap::new(),
            textures: BTreeMap::new(),
            missing_textures: BTreeSet::new(),
        }
    }
}

pub struct Prepared {
    pub materials: BTreeMap<String, StructuredMaterial>,
    pub missing: BTreeSet<String>,
    pub losses: Vec<String>,
}

pub struct Bound<'a> {
    pub values: [f32; 4],
    /// `[is_textured, scale, offset, component]`.
    pub decode: [f32; 4],
    pub texture: Option<&'a TextureBinding>,
    pub value: Value,
    pub source: Source,
}
