//! `VRMC_materials_mtoon` 1.0 as it is on disk, and its reading into a semantic toon material.

use std::collections::BTreeMap;

use kata_model::{
    ChannelValue, Component, Interpolation, MM_PER_M, Outline, OutlineMode, OutlineUnit, Ramp, Stop, TextureRef, Toon,
    registry,
};
use serde::{Deserialize, Serialize};
use serde_json::Value;

pub const SPEC_VERSION: &str = "1.0";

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

/// Where the two-colour transition of `MToon`'s shift and toony starts and ends, in N.L.
#[must_use]
pub fn ramp_bounds(shift: f32, toony: f32) -> [f32; 2] {
    [toony - 1.0 - shift, 1.0 - toony - shift]
}

/// The shift and toony of the registry's default ramp, which is what an `MToon` file that leaves one out means.
fn default_shift_toony() -> (f32, f32) {
    let [Stop { at: a, .. }, .., Stop { at: b, .. }] = registry().ramp.stops[..] else {
        unreachable!("the registry's ramp has stops")
    };
    (-(a + b) / 2.0, 1.0 - (b - a) / 2.0)
}

fn constant<T: Serialize>(value: Option<T>) -> Option<Value> {
    value.and_then(|value| serde_json::to_value(value).ok())
}

fn textured(value: Option<Value>, texture: Option<TextureRef>, component: Option<Component>) -> ChannelValue {
    let component = texture.as_ref().and(component);
    ChannelValue {
        value,
        texture,
        component,
        ..ChannelValue::default()
    }
}

impl MToon {
    #[must_use]
    pub fn into_toon(self) -> Toon {
        Toon {
            class: None,
            ramp: self.ramp(),
            outline: self.outline(),
            channels: self.channels(),
        }
    }

    fn ramp(&self) -> Option<Ramp> {
        if self.shading_shift_factor.is_none() && self.shading_toony_factor.is_none() {
            return None;
        }
        let (shift, toony) = default_shift_toony();
        let [at, end] = ramp_bounds(
            self.shading_shift_factor.unwrap_or(shift),
            self.shading_toony_factor.unwrap_or(toony),
        );
        Some(Ramp {
            rows: BTreeMap::new(),
            stops: vec![
                Stop {
                    cool: None,
                    at,
                    color: "shade".into(),
                },
                Stop {
                    cool: None,
                    at: end,
                    color: "base".into(),
                },
            ],
            interpolation: Interpolation::Linear,
        })
    }

    fn outline(&self) -> Option<Outline> {
        if self.outline_width_mode.is_none() && self.outline_width_factor.is_none() {
            return None;
        }
        let (mode, unit) = match self.outline_width_mode {
            Some(OutlineWidthMode::WorldCoordinates) => (OutlineMode::Hull, OutlineUnit::WorldMm),
            Some(OutlineWidthMode::ScreenCoordinates) => (OutlineMode::Hull, OutlineUnit::ScreenRatio),
            _ => (OutlineMode::None, OutlineUnit::default()),
        };
        Some(Outline {
            mode,
            width: self.outline_width_factor.map(|width| match unit {
                OutlineUnit::WorldMm => width * MM_PER_M,
                OutlineUnit::ScreenRatio => width,
            }),
            unit,
        })
    }

    fn channels(self) -> BTreeMap<String, ChannelValue> {
        let shift_scale = self.shading_shift_texture.as_ref().and_then(|texture| texture.scale);
        let shift_texture = self
            .shading_shift_texture
            .map(|texture| TextureRef { scale: None, ..texture });
        let bias = ChannelValue {
            scale: shift_scale,
            ..textured(None, shift_texture, None)
        };
        let channels = [
            (
                "shade",
                textured(constant(self.shade_color_factor), self.shade_multiply_texture, None),
            ),
            ("shadow_bias", bias),
            (
                "gi_equalization",
                textured(constant(self.gi_equalization_factor), None, None),
            ),
            (
                "matcap",
                textured(constant(self.matcap_factor), self.matcap_texture, None),
            ),
            (
                "rim.color",
                textured(
                    constant(self.parametric_rim_color_factor),
                    self.rim_multiply_texture,
                    None,
                ),
            ),
            (
                "rim.lighting_mix",
                textured(constant(self.rim_lighting_mix_factor), None, None),
            ),
            (
                "rim.fresnel_power",
                textured(constant(self.parametric_rim_fresnel_power_factor), None, None),
            ),
            (
                "rim.lift",
                textured(constant(self.parametric_rim_lift_factor), None, None),
            ),
            (
                "outline.width",
                textured(None, self.outline_width_multiply_texture, Some(Component::G)),
            ),
            (
                "outline.color",
                textured(constant(self.outline_color_factor), None, None),
            ),
            (
                "outline.lighting_mix",
                textured(constant(self.outline_lighting_mix_factor), None, None),
            ),
            (
                "uv_animation.mask",
                textured(None, self.uv_animation_mask_texture, Some(Component::B)),
            ),
            (
                "uv_animation.scroll_x",
                textured(constant(self.uv_animation_scroll_x_speed_factor), None, None),
            ),
            (
                "uv_animation.scroll_y",
                textured(constant(self.uv_animation_scroll_y_speed_factor), None, None),
            ),
            (
                "uv_animation.rotation",
                textured(constant(self.uv_animation_rotation_speed_factor), None, None),
            ),
            (
                "order.z_write",
                textured(constant(self.transparent_with_z_write), None, None),
            ),
            (
                "order.queue_offset",
                textured(constant(self.render_queue_offset_number), None, None),
            ),
        ];
        channels
            .into_iter()
            .filter(|(_, channel)| channel.value.is_some() || channel.texture.is_some())
            .map(|(name, channel)| (name.to_owned(), channel))
            .collect()
    }
}
