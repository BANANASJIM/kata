use image::imageops::{FilterType, replace, resize};
use image::{Rgba, RgbaImage};

use crate::Error;
use crate::image::encode_png;

#[derive(Clone)]
pub struct Tile {
    pub image: RgbaImage,
    pub marks: Vec<([f32; 2], [u8; 4])>,
    pub lines: Vec<(Vec<[f32; 2]>, [u8; 4])>,
}

impl Tile {
    #[must_use]
    pub fn new(size: [u32; 2], color: &[[u8; 4]]) -> Self {
        Self {
            image: RgbaImage::from_raw(size[0], size[1], color.as_flattened().to_vec())
                .expect("a render fills its size"),
            marks: Vec::new(),
            lines: Vec::new(),
        }
    }

    #[must_use]
    pub fn filled(size: [u32; 2], color: [u8; 3]) -> Self {
        let [r, g, b] = color;
        Self {
            image: RgbaImage::from_pixel(size[0], size[1], Rgba([r, g, b, u8::MAX])),
            marks: Vec::new(),
            lines: Vec::new(),
        }
    }

    pub fn png(&self) -> Result<Vec<u8>, Error> {
        encode_png(
            [self.image.width(), self.image.height()],
            png::ColorType::Rgba,
            png::BitDepth::Eight,
            self.image.as_raw(),
        )
    }

    pub fn decode(bytes: &[u8], height: u32) -> Result<(Self, f32), Error> {
        let image = image::load_from_memory(bytes)
            .map_err(|error| Error::Image(error.to_string()))?
            .to_rgba8();
        #[allow(clippy::cast_precision_loss)]
        let scale = height as f32 / image.height() as f32;
        #[allow(
            clippy::cast_possible_truncation,
            clippy::cast_sign_loss,
            clippy::cast_precision_loss
        )]
        let width = (image.width() as f32 * scale).round().max(1.0) as u32;
        Ok((
            Self {
                image: resize(&image, width, height, FilterType::Triangle),
                marks: Vec::new(),
                lines: Vec::new(),
            },
            scale,
        ))
    }
}

pub fn sheet(tiles: &[Tile], columns: usize, marker: u32) -> Result<Vec<u8>, Error> {
    let rows = tiles.chunks(columns);
    let width = rows
        .clone()
        .map(|row| row.iter().map(|tile| tile.image.width()).sum::<u32>())
        .max()
        .unwrap_or(0);
    let heights: Vec<u32> = rows
        .map(|row| row.iter().map(|tile| tile.image.height()).max().unwrap_or(0))
        .collect();
    let mut canvas = RgbaImage::new(width, heights.iter().sum());
    let mut top = 0;
    for (row, height) in tiles.chunks(columns).zip(&heights) {
        let mut left = 0;
        for tile in row {
            let mut image = tile.image.clone();
            for (points, color) in &tile.lines {
                for pair in points.windows(2) {
                    line(&mut image, pair[0], pair[1], Rgba(*color));
                }
            }
            for &(at, color) in &tile.marks {
                cross(&mut image, at, marker, Rgba(color));
            }
            replace(&mut canvas, &image, i64::from(left), i64::from(top));
            left += tile.image.width();
        }
        top += height;
    }
    encode_png(
        canvas.dimensions().into(),
        png::ColorType::Rgba,
        png::BitDepth::Eight,
        &canvas,
    )
}

fn line(image: &mut RgbaImage, [ax, ay]: [f32; 2], [bx, by]: [f32; 2], color: Rgba<u8>) {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let steps = (bx - ax).abs().max((by - ay).abs()).ceil().max(1.0) as u32;
    for step in 0..=steps {
        #[allow(clippy::cast_precision_loss)]
        let w = step as f32 / steps as f32;
        cross(image, [(bx - ax).mul_add(w, ax), (by - ay).mul_add(w, ay)], 0, color);
    }
}

fn cross(image: &mut RgbaImage, [x, y]: [f32; 2], size: u32, color: Rgba<u8>) {
    #[allow(clippy::cast_possible_truncation)]
    let (x, y) = (x.floor() as i64, y.floor() as i64);
    let size = i64::from(size);
    for step in -size..=size {
        for (px, py) in [(x + step, y), (x, y + step)] {
            if let (Ok(px), Ok(py)) = (u32::try_from(px), u32::try_from(py))
                && px < image.width()
                && py < image.height()
            {
                image.put_pixel(px, py, color);
            }
        }
    }
}
