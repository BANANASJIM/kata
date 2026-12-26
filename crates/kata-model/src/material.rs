use serde::{Deserialize, Serialize};
use serde_json::Value;

use crate::{Column, MToon};

pub const IMAGE_MIME_TYPES: [&str; 2] = ["image/png", "image/jpeg"];

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ColorSpace {
    Srgb,
    Linear,
}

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
#[serde(deny_unknown_fields)]
pub struct Anisotropy {
    #[serde(default, rename = "anisotropyStrength", skip_serializing_if = "Option::is_none")]
    pub strength: Option<f32>,
    #[serde(default, rename = "anisotropyRotation", skip_serializing_if = "Option::is_none")]
    pub rotation: Option<f32>,
    #[serde(default, rename = "anisotropyTexture", skip_serializing_if = "Option::is_none")]
    pub texture: Option<TextureRef>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EmissiveStrength {
    #[serde(default, rename = "emissiveStrength", skip_serializing_if = "Option::is_none")]
    pub strength: Option<f32>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Material {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extras: Option<MaterialExtras>,
    pub pbr_metallic_roughness: Option<Pbr>,
    pub normal_texture: Option<TextureRef>,
    pub occlusion_texture: Option<TextureRef>,
    pub emissive_texture: Option<TextureRef>,
    pub emissive_factor: Option<[f32; 3]>,
    pub alpha_mode: Option<AlphaMode>,
    pub alpha_cutoff: Option<f32>,
    pub double_sided: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub anisotropy: Option<Anisotropy>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub emissive_strength: Option<EmissiveStrength>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mtoon: Option<MToon>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct MaterialExtras {
    /// `OpenPBR` roughness and anisotropy where the glTF mapping clips a roughness axis.
    pub kata_roughness: [f32; 2],
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Image {
    pub mime_type: String,
    pub data: Column<u8>,
}

impl Material {
    /// Every texture slot with its key name, for missing-image cleanup.
    pub fn texture_slots_mut(&mut self) -> impl Iterator<Item = (String, &mut Option<TextureRef>)> {
        [
            ("normalTexture", &mut self.normal_texture),
            ("occlusionTexture", &mut self.occlusion_texture),
            ("emissiveTexture", &mut self.emissive_texture),
        ]
        .into_iter()
        .chain(self.pbr_metallic_roughness.iter_mut().flat_map(|pbr| {
            [
                ("pbrMetallicRoughness.baseColorTexture", &mut pbr.base_color_texture),
                (
                    "pbrMetallicRoughness.metallicRoughnessTexture",
                    &mut pbr.metallic_roughness_texture,
                ),
            ]
        }))
        .chain(self.anisotropy.iter_mut().map(|aniso| {
            (
                "extensions.KHR_materials_anisotropy.anisotropyTexture",
                &mut aniso.texture,
            )
        }))
        .chain(self.mtoon.iter_mut().flat_map(MToon::texture_slots_mut))
        .map(|(key, slot)| (key.to_owned(), slot))
    }

    /// Every texture with its spec-defined color space (glTF 2.0 + `MToon` 1.0).
    pub fn texture_slots(&self) -> impl Iterator<Item = (&TextureRef, ColorSpace)> {
        let pbr = self.pbr_metallic_roughness.iter();
        let core = [
            (&self.normal_texture, ColorSpace::Linear),
            (&self.occlusion_texture, ColorSpace::Linear),
            (&self.emissive_texture, ColorSpace::Srgb),
        ]
        .into_iter()
        .chain(pbr.flat_map(|pbr| {
            [
                (&pbr.base_color_texture, ColorSpace::Srgb),
                (&pbr.metallic_roughness_texture, ColorSpace::Linear),
            ]
        }))
        .chain(self.anisotropy.iter().map(|aniso| (&aniso.texture, ColorSpace::Linear)));
        core.filter_map(|(texture, space)| Some((texture.as_ref()?, space)))
            .chain(self.mtoon.iter().flat_map(MToon::texture_slots))
    }

    pub fn textures(&self) -> impl Iterator<Item = &TextureRef> {
        self.texture_slots().map(|(texture, _)| texture)
    }

    #[must_use]
    pub fn defaulted(&self) -> Vec<String> {
        let json = self.to_json();
        let present = json.get("pbrMetallicRoughness").cloned().unwrap_or(Value::Null);
        fields::<Pbr>()
            .into_iter()
            .filter(|field| present.get(field).is_none())
            .map(|field| format!("pbrMetallicRoughness.{field}"))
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

#[must_use]
pub fn compact(value: Value) -> Value {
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
