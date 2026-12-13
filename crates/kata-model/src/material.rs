use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{Column, Toon};

pub const IMAGE_MIME_TYPES: [&str; 2] = ["image/png", "image/jpeg"];

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct TextureRef {
    pub image: String,
    pub tex_coord: Option<u32>,
    pub scale: Option<f32>,
    pub strength: Option<f32>,
    pub sampler: Option<Sampler>,
    pub extensions: Option<Value>,
}

impl TextureRef {
    #[must_use]
    pub const fn new(image: String) -> Self {
        Self {
            image,
            tex_coord: None,
            scale: None,
            strength: None,
            sampler: None,
            extensions: None,
        }
    }
}

macro_rules! gl_enum {
    ($name:ident { $($variant:ident = $code:literal),+ $(,)? }) => {
        #[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
        #[serde(rename_all = "snake_case")]
        pub enum $name {
            $($variant),+
        }

        impl $name {
            #[must_use]
            pub const fn gl(self) -> u32 {
                match self {
                    $(Self::$variant => $code),+
                }
            }

            #[must_use]
            pub const fn from_gl(code: u32) -> Option<Self> {
                match code {
                    $($code => Some(Self::$variant),)+
                    _ => None,
                }
            }
        }
    };
}

gl_enum!(MagFilter { Nearest = 9728, Linear = 9729 });
gl_enum!(MinFilter {
    Nearest = 9728,
    Linear = 9729,
    NearestMipmapNearest = 9984,
    LinearMipmapNearest = 9985,
    NearestMipmapLinear = 9986,
    LinearMipmapLinear = 9987,
});
gl_enum!(Wrap { ClampToEdge = 33071, MirroredRepeat = 33648, Repeat = 10497 });

/// A glTF sampler; a field left out takes the glTF default, wrapping repeat and filtering by the viewer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Sampler {
    pub mag_filter: Option<MagFilter>,
    pub min_filter: Option<MinFilter>,
    pub wrap_s: Option<Wrap>,
    pub wrap_t: Option<Wrap>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "SCREAMING_SNAKE_CASE")]
pub enum AlphaMode {
    Opaque,
    Mask,
    Blend,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum OutlineWidthMode {
    None,
    WorldCoordinates,
    ScreenCoordinates,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Pbr {
    pub base_color_factor: Option<[f32; 4]>,
    pub base_color_texture: Option<TextureRef>,
    pub metallic_factor: Option<f32>,
    pub roughness_factor: Option<f32>,
    pub metallic_roughness_texture: Option<TextureRef>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct MToon {
    pub transparent_with_z_write: Option<bool>,
    pub render_queue_offset_number: Option<i32>,
    pub shade_color_factor: Option<[f32; 3]>,
    pub shade_multiply_texture: Option<TextureRef>,
    pub shading_shift_factor: Option<f32>,
    pub shading_shift_texture: Option<TextureRef>,
    pub shading_toony_factor: Option<f32>,
    pub gi_equalization_factor: Option<f32>,
    pub matcap_factor: Option<[f32; 3]>,
    pub matcap_texture: Option<TextureRef>,
    pub parametric_rim_color_factor: Option<[f32; 3]>,
    pub rim_multiply_texture: Option<TextureRef>,
    pub rim_lighting_mix_factor: Option<f32>,
    pub parametric_rim_fresnel_power_factor: Option<f32>,
    pub parametric_rim_lift_factor: Option<f32>,
    pub outline_width_mode: Option<OutlineWidthMode>,
    pub outline_width_factor: Option<f32>,
    pub outline_width_multiply_texture: Option<TextureRef>,
    pub outline_color_factor: Option<[f32; 3]>,
    pub outline_lighting_mix_factor: Option<f32>,
    pub uv_animation_mask_texture: Option<TextureRef>,
    pub uv_animation_scroll_x_speed_factor: Option<f32>,
    pub uv_animation_scroll_y_speed_factor: Option<f32>,
    pub uv_animation_rotation_speed_factor: Option<f32>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Material {
    pub pbr_metallic_roughness: Option<Pbr>,
    pub normal_texture: Option<TextureRef>,
    pub occlusion_texture: Option<TextureRef>,
    pub emissive_texture: Option<TextureRef>,
    pub emissive_factor: Option<[f32; 3]>,
    pub alpha_mode: Option<AlphaMode>,
    pub alpha_cutoff: Option<f32>,
    pub double_sided: Option<bool>,
    pub mtoon: Option<MToon>,
    pub toon: Option<Toon>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    pub mime_type: String,
    pub data: Column<u8>,
}

impl Material {
    /// Every texture with the registry channel it carries, so its encoding follows from its meaning.
    pub fn bindings(&self) -> impl Iterator<Item = (&str, &TextureRef)> {
        let pbr = self.pbr_metallic_roughness.iter();
        let mtoon = self.mtoon.iter();
        let core = [
            ("normal", &self.normal_texture),
            ("occlusion", &self.occlusion_texture),
            ("emission", &self.emissive_texture),
        ]
        .into_iter()
        .chain(pbr.flat_map(|pbr| {
            [
                ("base", &pbr.base_color_texture),
                ("metallic_roughness", &pbr.metallic_roughness_texture),
            ]
        }));
        let legacy = mtoon.flat_map(|mtoon| {
            [
                ("shade", &mtoon.shade_multiply_texture),
                ("shadow_bias", &mtoon.shading_shift_texture),
                ("matcap", &mtoon.matcap_texture),
                ("rim.color", &mtoon.rim_multiply_texture),
                ("outline.width", &mtoon.outline_width_multiply_texture),
                ("uv_animation.mask", &mtoon.uv_animation_mask_texture),
            ]
        });
        core.chain(legacy)
            .filter_map(|(channel, texture)| Some((channel, texture.as_ref()?)))
            .chain(self.toon.iter().flat_map(Toon::textures))
    }

    pub fn textures(&self) -> impl Iterator<Item = &TextureRef> {
        self.bindings().map(|(_, texture)| texture)
    }

    /// Fills what a new Kata material leaves out with the registry's initial values; `alphaCutoff` only for MASK.
    #[must_use]
    pub fn with_core(mut self, core: &Self) -> Self {
        let pbr = self.pbr_metallic_roughness.get_or_insert_with(Pbr::default);
        if let Some(initial) = &core.pbr_metallic_roughness {
            pbr.base_color_factor = pbr.base_color_factor.or(initial.base_color_factor);
            pbr.metallic_factor = pbr.metallic_factor.or(initial.metallic_factor);
            pbr.roughness_factor = pbr.roughness_factor.or(initial.roughness_factor);
        }
        self.emissive_factor = self.emissive_factor.or(core.emissive_factor);
        self.alpha_mode = self.alpha_mode.or_else(|| core.alpha_mode.clone());
        if self.alpha_mode == Some(AlphaMode::Mask) {
            self.alpha_cutoff = self.alpha_cutoff.or(core.alpha_cutoff);
        }
        self.double_sided = self.double_sided.or(core.double_sided);
        self
    }

    #[must_use]
    pub fn defaulted(&self) -> Vec<String> {
        let json = self.to_json();
        let mtoon = self.mtoon.is_some().then(fields::<MToon>);
        [("pbrMetallicRoughness", Some(fields::<Pbr>())), ("mtoon", mtoon)]
            .into_iter()
            .filter_map(|(section, fields)| Some((section, fields?)))
            .flat_map(|(section, fields)| {
                let present = json.get(section).cloned().unwrap_or(Value::Null);
                fields
                    .into_iter()
                    .filter(move |field| present.get(field).is_none())
                    .map(move |field| format!("{section}.{field}"))
            })
            .collect()
    }

    #[must_use]
    pub fn to_json(&self) -> Value {
        compact(serde_json::to_value(self).expect("materials serialize"))
    }
}

fn fields<T: Default + Serialize>() -> Vec<String> {
    match serde_json::to_value(T::default()).expect("materials serialize") {
        Value::Object(map) => map.into_iter().map(|(field, _)| field).collect(),
        _ => Vec::new(),
    }
}

fn compact(value: Value) -> Value {
    match value {
        Value::Object(map) => Value::Object(
            map.into_iter()
                .filter(|(_, item)| !item.is_null())
                .map(|(key, item)| (key, compact(item)))
                .collect(),
        ),
        other => other,
    }
}
