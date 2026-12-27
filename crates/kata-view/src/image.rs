use crate::{Camera, Error, Output, Present, ToneMap};

// Narkowicz (2015) ACES filmic approximation on non-negative linear RGB.
fn tone_map_aces(color: [f32; 3]) -> [f32; 3] {
    color.map(|raw| {
        if raw.is_infinite() && raw.is_sign_positive() {
            return 1.0;
        }
        let x = raw.max(0.0);
        let num = x * 2.51f32.mul_add(x, 0.03);
        let den = x.mul_add(2.43f32.mul_add(x, 0.59), 0.14);
        if !den.is_finite() {
            return 1.0;
        }
        (num / den).clamp(0.0, 1.0)
    })
}

// Khronos PBR Neutral tone mapper preserving low/mid saturation with smooth highlight desaturation.
fn tone_map_neutral(color: [f32; 3]) -> [f32; 3] {
    const START_COMPRESSION: f32 = 0.8 - 0.04;
    const DESATURATION: f32 = 0.15;
    let clamped = color.map(|v| v.max(0.0));
    if clamped.iter().any(|v| v.is_infinite()) {
        return [1.0; 3];
    }
    let x = clamped[0].min(clamped[1]).min(clamped[2]);
    let offset = if x < 0.08 { (-6.25 * x).mul_add(x, x) } else { 0.04 };
    let mut c = clamped.map(|v| v - offset);
    let peak = c[0].max(c[1]).max(c[2]);
    if peak < START_COMPRESSION {
        return c;
    }
    let d = 1.0 - START_COMPRESSION;
    let new_peak = 1.0 - (d * d) / (peak + d - START_COMPRESSION);
    let scale = new_peak / peak;
    c = c.map(|v| v * scale);
    let g = 1.0 - 1.0 / DESATURATION.mul_add(peak - new_peak, 1.0);
    c.map(|v| (new_peak - v).mul_add(g, v))
}

fn tone_map_reinhard(color: [f32; 3]) -> [f32; 3] {
    color.map(|raw| {
        if raw.is_infinite() && raw.is_sign_positive() {
            return 1.0;
        }
        let x = raw.max(0.0);
        x / (1.0 + x)
    })
}

fn apply_tone_map(color: [f32; 3], mode: ToneMap) -> [f32; 3] {
    match mode {
        ToneMap::None => color,
        ToneMap::Aces => tone_map_aces(color),
        ToneMap::Neutral => tone_map_neutral(color),
        ToneMap::Reinhard => tone_map_reinhard(color),
    }
}

fn present_pixels<'a>(
    color: &'a [[u8; 4]],
    linear: &[[f32; 4]],
    size: [u32; 2],
    style: Option<Present>,
) -> std::borrow::Cow<'a, [[u8; 4]]> {
    let Some(style) = style else {
        return color.into();
    };
    let gain = style.tint.unwrap_or([1.; 3]).map(|v| v * style.exposure.exp2());
    let mut rgb: Vec<[f32; 3]> = linear
        .iter()
        .map(|pixel| std::array::from_fn(|i| pixel[i] * gain[i]))
        .collect();
    if let Some(bloom) = style.bloom {
        let bright: Vec<_> = rgb
            .as_flattened()
            .iter()
            .map(|x| (x - bloom.threshold).max(0.))
            .collect();
        if bloom.redistribute {
            for (dst, src) in rgb.as_flattened_mut().iter_mut().zip(&bright) {
                *dst -= src * bloom.strength;
            }
        }
        let glow = kata_image::blur_rgb32f(size, bright, bloom.sigma);
        for (dst, src) in rgb.as_flattened_mut().iter_mut().zip(glow) {
            *dst = src.mul_add(bloom.strength, *dst);
        }
    }
    rgb.into_iter()
        .map(|pixel| {
            let mapped = apply_tone_map(pixel, style.tone_map);
            let [r, g, b] = mapped.map(|x| byte(encode(x)));
            [r, g, b, 255]
        })
        .collect::<Vec<_>>()
        .into()
}

#[allow(clippy::cast_possible_truncation)]
fn position_pixels(camera: &Camera, size: [u32; 2], depth: &[f32]) -> Vec<[f32; 3]> {
    let width = size[0] as usize;
    depth
        .iter()
        .enumerate()
        .map(|(index, &d)| {
            if d.is_finite() {
                let pixel = [
                    f64::from((index % width) as u32) + 0.5,
                    f64::from((index / width) as u32) + 0.5,
                ];
                camera.unproject(size, pixel, f64::from(d)).as_vec3().to_array()
            } else {
                [f32::NAN; 3]
            }
        })
        .collect()
}

impl Output {
    /// Display-transformed pixels when `present` is set, otherwise `color`.
    #[must_use]
    pub fn present(&self) -> std::borrow::Cow<'_, [[u8; 4]]> {
        present_pixels(&self.color, &self.linear, self.size, self.recipe.present)
    }

    /// World position of each pixel in metres, NaN on background.
    #[must_use]
    pub fn position(&self) -> Vec<[f32; 3]> {
        position_pixels(&self.camera, self.size, &self.depth)
    }

    /// PNG bytes for the displayed image (`present` when configured, else `color`).
    pub fn png(&self) -> Result<Vec<u8>, Error> {
        png_rgba(self.size, &self.present())
    }
}

pub fn png_rgba(size: [u32; 2], pixels: &[[u8; 4]]) -> Result<Vec<u8>, Error> {
    validate_rgba(size, pixels.as_flattened())?;
    kata_image::encode_png_rgba8(size, pixels).map_err(Error::Png)
}

#[must_use]
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn byte(value: f32) -> u8 {
    (value.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// The sRGB code value of a linear intensity, in 0..=1.
#[must_use]
pub fn encode(linear: f32) -> f32 {
    let linear = linear.clamp(0.0, 1.0);
    if linear <= 0.003_130_8 {
        12.92 * linear
    } else {
        1.055f32.mul_add(linear.powf(1.0 / 2.4), -0.055)
    }
}

/// The linear intensity of an sRGB code value, in 0..=1.
#[must_use]
pub fn decode(code: f32) -> f32 {
    let code = code.clamp(0.0, 1.0);
    if code <= 0.040_45 {
        code / 12.92
    } else {
        ((code + 0.055) / 1.055).powf(2.4)
    }
}

pub fn validate_rgba<T>(size: [u32; 2], pixels: &[T]) -> Result<(), Error> {
    let expected = (size[0] as usize)
        .checked_mul(size[1] as usize)
        .and_then(|count| count.checked_mul(4))
        .ok_or_else(|| Error::Image(format!("texture size {size:?} overflows")))?;
    if size.contains(&0) || pixels.len() != expected {
        return Err(Error::Image(format!(
            "texture size {size:?} needs {expected} RGBA samples; got {}",
            pixels.len()
        )));
    }
    Ok(())
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn decode16(code: u16) -> u16 {
    let max = f32::from(u16::MAX);
    (decode(f32::from(code) / max) * max).round() as u16
}

#[cfg(test)]
mod tests {
    use super::{apply_tone_map, png_rgba};
    use crate::ToneMap;

    #[test]
    fn png_rgba_returns_err_on_size_mismatch_or_zero_dimensions() {
        assert!(png_rgba([2, 2], &[[0; 4]; 3]).is_err());
        assert!(png_rgba([0, 2], &[]).is_err());
        let encoded = png_rgba([2, 1], &[[10, 20, 30, 255], [40, 50, 60, 128]]).expect("valid rgba");
        assert_eq!(&encoded[..8], b"\x89PNG\r\n\x1a\n");
    }

    #[test]
    fn tone_maps_are_monotonic_and_compress_hdr_highlights() {
        let levels = [0.0_f32, 0.25, 0.5, 1.0, 2.0, 5.0, 12.0];
        for mode in [ToneMap::Aces, ToneMap::Neutral, ToneMap::Reinhard] {
            let mut prev = -1.0_f32;
            for &v in &levels {
                let out = apply_tone_map([v, v, v], mode);
                assert!(
                    out[0].is_finite() && (0.0..=1.0).contains(&out[0]),
                    "{mode:?} {v} -> {out:?}"
                );
                assert!(out[0] > prev, "{mode:?} not monotonic at {v}: {prev} -> {}", out[0]);
                prev = out[0];
            }
            let at_2 = apply_tone_map([2.0, 2.0, 2.0], mode)[0];
            assert!(at_2 > 0.5 && at_2 < 0.99, "{mode:?} HDR 2.0 -> {at_2}");
        }
        assert_eq!(apply_tone_map([2.5, 0.5, 0.0], ToneMap::None), [2.5, 0.5, 0.0]);
    }

    #[test]
    fn tone_maps_saturate_positive_infinity_to_white_and_clamp_non_finite_safely() {
        for mode in [ToneMap::Aces, ToneMap::Neutral, ToneMap::Reinhard] {
            let inf_all = apply_tone_map([f32::INFINITY; 3], mode);
            assert_eq!(inf_all, [1.0; 3], "{mode:?} +Inf all channels");
            let inf_bytes = inf_all.map(|x| super::byte(super::encode(x)));
            assert_eq!(inf_bytes, [255; 3], "{mode:?} +Inf encoded bytes");

            let inf_r = apply_tone_map([f32::INFINITY, 0.5, 0.0], mode);
            assert!(
                inf_r.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)),
                "{mode:?} single-channel +Inf produced non-finite: {inf_r:?}"
            );
            assert!((inf_r[0] - 1.0).abs() < 1e-6, "{mode:?} +Inf red channel -> {inf_r:?}");

            let huge = apply_tone_map([1.0e25_f32; 3], mode);
            assert_eq!(huge, [1.0; 3], "{mode:?} huge finite overflow guard");

            let neg_nan = apply_tone_map([f32::NEG_INFINITY, -2.0, f32::NAN], mode);
            assert_eq!(neg_nan, [0.0; 3], "{mode:?} negative / -Inf / NaN");
        }
    }
}
