use crate::TextureData;
use crate::{Camera, Channel, Error, Output, Present, Render};
use kata_model::ColorSpace;

const HIT: [u8; 2] = u16::MAX.to_be_bytes();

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

pub fn png_rgba(size: [u32; 2], pixels: &[[u8; 4]]) -> Result<Vec<u8>, Error> {
    encode_png(size, png::ColorType::Rgba, png::BitDepth::Eight, pixels.as_flattened())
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

pub fn encode_png(
    [width, height]: [u32; 2],
    kind: png::ColorType,
    depth: png::BitDepth,
    bytes: &[u8],
) -> Result<Vec<u8>, Error> {
    let mut out = Vec::new();
    let mut encoder = png::Encoder::new(&mut out, width, height);
    encoder.set_color(kind);
    encoder.set_depth(depth);
    encoder.write_header()?.write_image_data(bytes)?;
    Ok(out)
}

impl Render {
    /// Optional display pass. Work in linear light, including the Gaussian spread.
    /// Never feed display pixels back into coverage, material comparisons or picking.
    #[must_use]
    pub fn present(&self) -> std::borrow::Cow<'_, [[u8; 4]]> {
        present_pixels(&self.color, &self.linear, self.size, self.recipe.present)
    }

    /// The displayed picture as a PNG, encoded by the call returned here so the drawing thread need not wait.
    pub fn displayed(&self) -> impl FnOnce() -> Result<Vec<u8>, Error> + Send + use<> {
        let size = self.size;
        let pixels = self.present().into_owned();
        move || encode_png(size, png::ColorType::Rgba, png::BitDepth::Eight, pixels.as_flattened())
    }

    pub fn png(&self, channel: Channel) -> Result<Vec<u8>, Error> {
        let (kind, depth, bytes) = match channel {
            Channel::Color => (
                png::ColorType::Rgba,
                png::BitDepth::Eight,
                self.color.as_flattened().to_vec(),
            ),
            Channel::Present => (
                png::ColorType::Rgba,
                png::BitDepth::Eight,
                self.present().as_flattened().to_vec(),
            ),
            Channel::Linear | Channel::Position => return Err(Error::NoPng(channel.name())),
            Channel::Normal => (png::ColorType::Rgba, png::BitDepth::Eight, self.normal_bytes()),
            Channel::Id => (png::ColorType::Rgba, png::BitDepth::Sixteen, self.id_bytes()),
            Channel::Depth => (
                png::ColorType::GrayscaleAlpha,
                png::BitDepth::Sixteen,
                self.depth_bytes(),
            ),
        };
        encode_png(self.size, kind, depth, &bytes)
    }

    #[must_use]
    pub fn rgb(&self, channel: Channel, palette: &[[u8; 3]]) -> Vec<u8> {
        let display = (channel == Channel::Present).then(|| self.present());
        let background = self.options.shading.background.map(byte);
        let [nearest, farthest] = self.depths();
        let span = (farthest - nearest).max(f32::MIN_POSITIVE);
        self.id
            .iter()
            .enumerate()
            .flat_map(|(pixel, id)| {
                if id[0] < 0 && !matches!(channel, Channel::Color | Channel::Linear | Channel::Present) {
                    return background;
                }
                let part = usize::try_from(id[0]).unwrap_or_default();
                match channel {
                    Channel::Color | Channel::Linear | Channel::Present => {
                        let [red, green, blue, _] = display.as_deref().unwrap_or(&self.color)[pixel];
                        [red, green, blue]
                    }
                    Channel::Depth | Channel::Position => [byte(1.0 - (self.depth[pixel] - nearest) / span); 3],
                    Channel::Normal => self.normal[pixel].map(|axis| byte(axis.mul_add(0.5, 0.5))),
                    Channel::Id => palette[part % palette.len()],
                }
            })
            .collect()
    }

    fn normal_bytes(&self) -> Vec<u8> {
        self.normal
            .iter()
            .zip(&self.id)
            .flat_map(|(normal, id)| {
                let [x, y, z] = normal.map(|value| quantize(value.mul_add(0.5, 0.5)).to_be_bytes()[0]);
                [x, y, z, if id[0] < 0 { 0 } else { u8::MAX }]
            })
            .collect()
    }

    fn id_bytes(&self) -> Vec<u8> {
        self.id
            .iter()
            .flat_map(|&[part, face]| {
                if part < 0 {
                    return [u8::MAX, u8::MAX, 0, 0, 0, 0, 0, 0];
                }
                let part = u16::try_from(part).expect("part indices fit in 16 bits").to_be_bytes();
                let [high_a, high_b, low_a, low_b] = face.cast_unsigned().to_be_bytes();
                [part[0], part[1], low_a, low_b, high_a, high_b, HIT[0], HIT[1]]
            })
            .collect()
    }

    /// The world point each pixel shows, NaN on background.
    #[must_use]
    pub fn position(&self) -> Vec<[f32; 3]> {
        position_pixels(&self.camera, self.size, &self.depth)
    }

    /// The nearest and farthest depth in the picture, which its PNG spans; zeros for an empty one.
    #[must_use]
    pub fn depths(&self) -> [f32; 2] {
        let seen = || self.depth.iter().copied().filter(|depth| depth.is_finite());
        let nearest = seen().fold(f32::INFINITY, f32::min);
        if nearest.is_finite() {
            [nearest, seen().fold(nearest, f32::max)]
        } else {
            [0.; 2]
        }
    }

    fn depth_bytes(&self) -> Vec<u8> {
        let [nearest, farthest] = self.depths();
        let span = (farthest - nearest).max(f32::MIN_POSITIVE);
        self.depth
            .iter()
            .flat_map(|&depth| {
                let [value, alpha] = if depth.is_finite() {
                    [quantize((depth - nearest) / span), u16::MAX]
                } else {
                    [0, 0]
                };
                [value, alpha].map(u16::to_be_bytes).into_iter().flatten()
            })
            .collect()
    }
}

fn quantize(value: f32) -> u16 {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    {
        (value.clamp(0.0, 1.0) * f32::from(u16::MAX)).round() as u16
    }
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

impl TextureData {
    pub(crate) fn channel(&self, c: usize) -> Result<([u32; 2], Vec<u16>), Error> {
        let linear = |value, space| {
            if c < 3 && space == ColorSpace::Srgb {
                decode16(value)
            } else {
                value
            }
        };
        match self {
            Self::Rgba8 {
                size,
                pixels,
                color_space,
            } => {
                validate_rgba(*size, pixels)?;
                let pixels = pixels
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|p| linear(u16::from(p[c]) * 257, *color_space))
                    .collect();
                Ok((*size, pixels))
            }
            Self::Rgba16 {
                size,
                pixels,
                color_space,
            } => {
                validate_rgba(*size, pixels)?;
                let pixels = pixels
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|p| linear(p[c], *color_space))
                    .collect();
                Ok((*size, pixels))
            }
            Self::Encoded(bytes) => {
                let image = ::image::load_from_memory(bytes)
                    .map_err(|e| Error::Image(e.to_string()))?
                    .into_rgba16();
                Ok((image.dimensions().into(), image.pixels().map(|p| p[c]).collect()))
            }
        }
    }
}
