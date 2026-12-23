use crate::{Camera, Error, Output, Present};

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
        let [w, h] = size;
        let bright = ::image::Rgb32FImage::from_raw(
            w,
            h,
            rgb.as_flattened()
                .iter()
                .map(|x| (x - bloom.threshold).max(0.))
                .collect(),
        )
        .expect("frame size");
        if bloom.redistribute {
            for (dst, src) in rgb.as_flattened_mut().iter_mut().zip(bright.as_raw()) {
                *dst -= src * bloom.strength;
            }
        }
        let glow = ::image::imageops::blur(&bright, bloom.sigma);
        for (dst, src) in rgb.as_flattened_mut().iter_mut().zip(glow.as_raw()) {
            *dst = src.mul_add(bloom.strength, *dst);
        }
    }
    rgb.into_iter()
        .map(|pixel| {
            let [r, g, b] = pixel.map(|x| byte(encode(x)));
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

pub fn png_rgba([width, height]: [u32; 2], pixels: &[[u8; 4]]) -> Result<Vec<u8>, Error> {
    use ::image::ImageEncoder;

    validate_rgba([width, height], pixels.as_flattened())?;
    let mut out = Vec::new();
    ::image::codecs::png::PngEncoder::new(&mut out)
        .write_image(pixels.as_flattened(), width, height, ::image::ExtendedColorType::Rgba8)
        .map_err(|error| Error::Png(error.to_string()))?;
    Ok(out)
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
    use super::png_rgba;

    #[test]
    fn png_rgba_returns_err_on_size_mismatch_or_zero_dimensions() {
        assert!(png_rgba([2, 2], &[[0; 4]; 3]).is_err());
        assert!(png_rgba([0, 2], &[]).is_err());
        let encoded = png_rgba([2, 1], &[[10, 20, 30, 255], [40, 50, 60, 128]]).expect("valid rgba");
        assert_eq!(&encoded[..8], b"\x89PNG\r\n\x1a\n");
    }
}
