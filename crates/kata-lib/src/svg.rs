//! Deterministic CPU SVG rasterization via `resvg` (no system fonts).
use resvg::{tiny_skia, usvg};

#[allow(clippy::cast_possible_truncation)]
fn axis_scale(target: u32, source: f32) -> f32 {
    (f64::from(target) / f64::from(source)) as f32
}

fn unpremultiply(channel: u8, alpha: u8) -> u8 {
    let scaled = (u32::from(channel) * 255 + u32::from(alpha) / 2) / u32::from(alpha);
    u8::try_from(scaled.min(255)).unwrap_or(u8::MAX)
}

/// Rasterize an SVG document into straight-alpha RGBA8 pixels `(height * width * 4)`.
pub fn raster_svg(svg: &str, width: u32, height: u32, background: Option<[u8; 4]>) -> Result<Vec<u8>, String> {
    if width == 0 || height == 0 {
        return Err("width and height must be positive".to_owned());
    }
    let options = usvg::Options::default();
    let tree = usvg::Tree::from_str(svg, &options).map_err(|err| format!("svg parse error: {err}"))?;
    let size = tree.size();
    if !size.width().is_finite() || !size.height().is_finite() || size.width() <= 0.0 || size.height() <= 0.0 {
        return Err("svg has non-positive dimensions".to_owned());
    }
    let mut pixmap =
        tiny_skia::Pixmap::new(width, height).ok_or_else(|| format!("invalid raster dimensions {width}x{height}"))?;
    if let Some([red, green, blue, alpha]) = background {
        pixmap.fill(tiny_skia::Color::from_rgba8(red, green, blue, alpha));
    }
    let transform =
        tiny_skia::Transform::from_scale(axis_scale(width, size.width()), axis_scale(height, size.height()));
    resvg::render(&tree, transform, &mut pixmap.as_mut());

    let raw = pixmap.data();
    let mut out = Vec::with_capacity(raw.len());
    for &[red, green, blue, alpha] in raw.as_chunks::<4>().0 {
        match alpha {
            0 => out.extend_from_slice(&[0, 0, 0, 0]),
            255 => out.extend_from_slice(&[red, green, blue, 255]),
            _ => out.extend_from_slice(&[
                unpremultiply(red, alpha),
                unpremultiply(green, alpha),
                unpremultiply(blue, alpha),
                alpha,
            ]),
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::raster_svg;

    const RECT_SVG: &str = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 4 4">
        <rect x="0" y="0" width="2" height="4" fill="#ff0000"/>
    </svg>"##;

    #[test]
    fn raster_solid_and_transparent() {
        let rgba = raster_svg(RECT_SVG, 4, 4, None).expect("valid svg");
        assert_eq!(rgba.len(), 4 * 4 * 4);
        assert_eq!(&rgba[0..4], &[255, 0, 0, 255]);
        assert_eq!(&rgba[8..12], &[0, 0, 0, 0]);
    }

    #[test]
    fn raster_semitransparent_unpremultiplies_cleanly() {
        let svg = r##"<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 2 2">
            <rect width="2" height="2" fill="#ff0000" fill-opacity="0.5"/>
        </svg>"##;
        let rgba = raster_svg(svg, 2, 2, None).expect("valid svg");
        assert!(rgba[0] >= 253, "expected straight red ~255, got {}", rgba[0]);
        assert_eq!(rgba[1], 0);
        assert_eq!(rgba[2], 0);
        assert!((i16::from(rgba[3]) - 128).abs() <= 1, "alpha was {}", rgba[3]);
    }

    #[test]
    fn raster_background_and_determinism() {
        let first = raster_svg(RECT_SVG, 8, 8, Some([0, 255, 0, 255])).expect("valid svg");
        let second = raster_svg(RECT_SVG, 8, 8, Some([0, 255, 0, 255])).expect("valid svg");
        assert_eq!(first, second);
        assert_eq!(&first[0..4], &[255, 0, 0, 255]);
        let right_pixel = (7 * 4)..(8 * 4);
        assert_eq!(&first[right_pixel], &[0, 255, 0, 255]);
    }

    #[test]
    fn raster_rejects_bad_inputs() {
        assert!(raster_svg(RECT_SVG, 0, 4, None).is_err());
        assert!(raster_svg(RECT_SVG, 4, 0, None).is_err());
        assert!(raster_svg("<not-svg", 4, 4, None).is_err());
    }
}
