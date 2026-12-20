//! Minimal `VRMC_materials_mtoon` 1.0 wire representation.

use serde::{Deserialize, Serialize};

use crate::{ColorSpace, TextureRef};

pub const MTOON_SPEC_VERSION: &str = "1.0";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub enum OutlineWidthMode {
    None,
    WorldCoordinates,
    ScreenCoordinates,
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

impl MToon {
    pub fn textures(&self) -> impl Iterator<Item = &TextureRef> {
        self.texture_slots().map(|(texture, _)| texture)
    }

    pub fn texture_slots(&self) -> impl Iterator<Item = (&TextureRef, ColorSpace)> {
        [
            (&self.shade_multiply_texture, ColorSpace::Srgb),
            (&self.shading_shift_texture, ColorSpace::Linear),
            (&self.matcap_texture, ColorSpace::Srgb),
            (&self.rim_multiply_texture, ColorSpace::Srgb),
            (&self.outline_width_multiply_texture, ColorSpace::Linear),
            (&self.uv_animation_mask_texture, ColorSpace::Linear),
        ]
        .into_iter()
        .filter_map(|(texture, space)| Some((texture.as_ref()?, space)))
    }

    pub fn texture_slots_mut(&mut self) -> impl Iterator<Item = (&'static str, &mut Option<TextureRef>)> {
        [
            ("mtoon.shadeMultiplyTexture", &mut self.shade_multiply_texture),
            ("mtoon.shadingShiftTexture", &mut self.shading_shift_texture),
            ("mtoon.matcapTexture", &mut self.matcap_texture),
            ("mtoon.rimMultiplyTexture", &mut self.rim_multiply_texture),
            (
                "mtoon.outlineWidthMultiplyTexture",
                &mut self.outline_width_multiply_texture,
            ),
            ("mtoon.uvAnimationMaskTexture", &mut self.uv_animation_mask_texture),
        ]
        .into_iter()
    }
}
