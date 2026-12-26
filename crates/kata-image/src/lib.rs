use std::io::Cursor;

use image::{ExtendedColorType, ImageEncoder, ImageFormat};

const JPEG_QUALITY: u8 = 95;

pub fn transcode_legacy_to_png(data: &[u8]) -> Result<(Vec<u8>, &'static str), String> {
    let (format, name) = if data.starts_with(b"BM") {
        (ImageFormat::Bmp, "BMP")
    } else {
        (ImageFormat::Tga, "TGA")
    };
    let decoded = image::load_from_memory_with_format(data, format)
        .map_err(|_| "not PNG, JPEG, BMP or TGA, the formats Kata reads".to_owned())?;
    let mut png = Cursor::new(Vec::new());
    decoded
        .write_to(&mut png, ImageFormat::Png)
        .map_err(|error| error.to_string())?;
    Ok((png.into_inner(), name))
}

pub struct DecodedImage {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

pub enum DecodedPixels {
    U8(Vec<u8>),
    U16(Vec<u16>),
}

pub struct DecodedImageRaw {
    pub width: u32,
    pub height: u32,
    pub channels: usize,
    pub pixels: DecodedPixels,
}

pub fn decode_rgba(data: &[u8]) -> Result<DecodedImage, String> {
    let decoded = image::load_from_memory(data)
        .map_err(|error| error.to_string())?
        .into_rgba8();
    let (width, height) = decoded.dimensions();
    Ok(DecodedImage {
        width,
        height,
        rgba: decoded.into_raw(),
    })
}

pub fn decode_image(data: &[u8]) -> Result<DecodedImageRaw, String> {
    let decoded = image::load_from_memory(data).map_err(|error| error.to_string())?;
    let (width, height) = (decoded.width(), decoded.height());
    let (channels, pixels) = match decoded {
        image::DynamicImage::ImageLuma8(img) => (1, DecodedPixels::U8(img.into_raw())),
        image::DynamicImage::ImageLumaA8(img) => (2, DecodedPixels::U8(img.into_raw())),
        image::DynamicImage::ImageRgb8(img) => (3, DecodedPixels::U8(img.into_raw())),
        image::DynamicImage::ImageRgba8(img) => (4, DecodedPixels::U8(img.into_raw())),
        image::DynamicImage::ImageLuma16(img) => (1, DecodedPixels::U16(img.into_raw())),
        image::DynamicImage::ImageLumaA16(img) => (2, DecodedPixels::U16(img.into_raw())),
        image::DynamicImage::ImageRgb16(img) => (3, DecodedPixels::U16(img.into_raw())),
        image::DynamicImage::ImageRgba16(img) => (4, DecodedPixels::U16(img.into_raw())),
        image::DynamicImage::ImageRgb32F(_) => (3, DecodedPixels::U16(decoded.into_rgb16().into_raw())),
        _ => (4, DecodedPixels::U16(decoded.into_rgba16().into_raw())),
    };
    Ok(DecodedImageRaw {
        width,
        height,
        channels,
        pixels,
    })
}

pub fn decode_for_gpu(data: &[u8], linear: bool) -> Result<([u32; 2], DecodedPixels), String> {
    let image = image::load_from_memory(data).map_err(|error| error.to_string())?;
    let size = [image.width(), image.height()];
    let color = image.color();
    let pixels = if linear && color.bits_per_pixel() > u16::from(color.channel_count()) * 8 {
        DecodedPixels::U16(image.into_rgba16().into_raw())
    } else {
        DecodedPixels::U8(image.into_rgba8().into_raw())
    };
    Ok((size, pixels))
}

fn encode_png(width: u32, height: u32, pixels: &[u8], color: ExtendedColorType) -> Result<Vec<u8>, String> {
    let mut out = Vec::new();
    image::codecs::png::PngEncoder::new(&mut out)
        .write_image(pixels, width, height, color)
        .map_err(|error| error.to_string())?;
    Ok(out)
}

pub fn encode_png_rgba8([width, height]: [u32; 2], pixels: &[[u8; 4]]) -> Result<Vec<u8>, String> {
    encode_png(width, height, pixels.as_flattened(), ExtendedColorType::Rgba8)
}

pub fn encode_image(
    width: u32,
    height: u32,
    channels: usize,
    pixels: &DecodedPixels,
    format: &str,
) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 {
        return Err("image width and height must be positive".into());
    }
    let expected = (width as usize)
        .checked_mul(height as usize)
        .and_then(|px| px.checked_mul(channels))
        .ok_or("image dimensions overflow")?;
    let len = match pixels {
        DecodedPixels::U8(raw) => raw.len(),
        DecodedPixels::U16(raw) => raw.len(),
    };
    if len != expected {
        return Err(format!(
            "pixel buffer length {len} does not match {width}x{height}x{channels}"
        ));
    }
    match format {
        "png" => {
            let (raw, color): (&[u8], _) = match (pixels, channels) {
                (DecodedPixels::U8(raw), 1) => (raw, ExtendedColorType::L8),
                (DecodedPixels::U8(raw), 2) => (raw, ExtendedColorType::La8),
                (DecodedPixels::U8(raw), 3) => (raw, ExtendedColorType::Rgb8),
                (DecodedPixels::U8(raw), 4) => (raw, ExtendedColorType::Rgba8),
                (DecodedPixels::U16(raw), 1) => (bytemuck::cast_slice(raw), ExtendedColorType::L16),
                (DecodedPixels::U16(raw), 2) => (bytemuck::cast_slice(raw), ExtendedColorType::La16),
                (DecodedPixels::U16(raw), 3) => (bytemuck::cast_slice(raw), ExtendedColorType::Rgb16),
                (DecodedPixels::U16(raw), 4) => (bytemuck::cast_slice(raw), ExtendedColorType::Rgba16),
                _ => return Err(format!("PNG supports 1, 2, 3 or 4 channels; got {channels}")),
            };
            encode_png(width, height, raw, color)
        }
        "jpeg" | "jpg" => {
            let DecodedPixels::U8(raw) = pixels else {
                return Err("JPEG encoding requires 8-bit uint8 pixels".into());
            };
            let color = match channels {
                1 => ExtendedColorType::L8,
                3 => ExtendedColorType::Rgb8,
                _ => return Err(format!("JPEG supports 1 or 3 channels (no alpha); got {channels}")),
            };
            let mut out = Vec::new();
            image::codecs::jpeg::JpegEncoder::new_with_quality(&mut out, JPEG_QUALITY)
                .write_image(raw, width, height, color)
                .map_err(|error| error.to_string())?;
            Ok(out)
        }
        other => Err(format!("unsupported image format {other:?}; expected 'png' or 'jpeg'")),
    }
}

#[must_use]
pub fn blur_rgb32f([width, height]: [u32; 2], pixels: Vec<f32>, sigma: f32) -> Vec<f32> {
    let rgb = image::Rgb32FImage::from_raw(width, height, pixels).expect("frame size");
    image::imageops::blur(&rgb, sigma).into_raw()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_textures_keep_their_pixels_in_png() {
        let source = image::RgbImage::from_pixel(2, 1, image::Rgb([10, 20, 30]));
        for (format, expected) in [(ImageFormat::Bmp, "BMP"), (ImageFormat::Tga, "TGA")] {
            let mut encoded = Cursor::new(Vec::new());
            source.write_to(&mut encoded, format).expect("encode texture");
            let (png, name) = transcode_legacy_to_png(encoded.get_ref()).expect("transcode");
            assert_eq!(name, expected);
            assert_eq!(image::guess_format(&png).expect("format"), ImageFormat::Png);
            assert_eq!(
                decode_rgba(&png).expect("decode").rgba,
                [10, 20, 30, 255, 10, 20, 30, 255]
            );
        }
    }

    #[test]
    fn decode_rgba_reads_png_pixels() {
        let png = encode_png_rgba8([2, 1], &[[10, 20, 30, 255]; 2]).expect("encode test png");
        let decoded = decode_rgba(&png).expect("decode test png");
        assert_eq!((decoded.width, decoded.height), (2, 1));
        assert_eq!(decoded.rgba, [10, 20, 30, 255, 10, 20, 30, 255]);
    }

    #[test]
    fn encode_and_decode_image_preserve_u8_u16_png_and_jpeg() {
        let raw_u16 = vec![0x1234_u16, 0x5678, 0x9ABC, 0xFFFF, 0x0001, 0x8000];
        let png16 = encode_image(2, 1, 3, &DecodedPixels::U16(raw_u16.clone()), "png").expect("encode png16");
        let dec16 = decode_image(&png16).expect("decode png16");
        assert_eq!((dec16.width, dec16.height, dec16.channels), (2, 1, 3));
        let DecodedPixels::U16(got16) = dec16.pixels else {
            panic!("expected u16 pixels");
        };
        assert_eq!(got16, raw_u16);

        let raw_u8 = vec![10_u8, 20, 30, 255, 40, 50, 60, 128];
        let png8 = encode_image(2, 1, 4, &DecodedPixels::U8(raw_u8.clone()), "png").expect("encode png8");
        let dec8 = decode_image(&png8).expect("decode png8");
        assert_eq!((dec8.width, dec8.height, dec8.channels), (2, 1, 4));
        let DecodedPixels::U8(got8) = dec8.pixels else {
            panic!("expected u8 pixels");
        };
        assert_eq!(got8, raw_u8);

        let jpg_raw = vec![200_u8, 100, 50, 200, 100, 50];
        let jpg = encode_image(2, 1, 3, &DecodedPixels::U8(jpg_raw), "jpeg").expect("encode jpeg");
        let dec_jpg = decode_image(&jpg).expect("decode jpeg");
        assert_eq!((dec_jpg.width, dec_jpg.height, dec_jpg.channels), (2, 1, 3));
        assert!(encode_image(1, 1, 4, &DecodedPixels::U8(vec![0, 0, 0, 255]), "jpeg").is_err());
    }

    #[test]
    fn linear_textures_preserve_sixteen_bit_samples() {
        let samples = vec![0x1234, 0x5678, 0x9ABC, 0xFFFF];
        let png = encode_image(1, 1, 4, &DecodedPixels::U16(samples.clone()), "png").expect("encode");
        assert!(matches!(decode_for_gpu(&png, true), Ok(([1, 1], DecodedPixels::U16(raw))) if raw == samples));
        assert!(matches!(
            decode_for_gpu(&png, false),
            Ok(([1, 1], DecodedPixels::U8(_)))
        ));
    }
}
