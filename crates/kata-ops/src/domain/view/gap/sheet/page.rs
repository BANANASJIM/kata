//! A page of pictures, text and lines on one canvas, as a PNG.
use image::{RgbaImage, imageops};
use kata_view::{Canvas, Overlay, RampStop, ramp};

use super::super::settings::Sheet;
use crate::Error;

pub(super) type Color = [u8; 3];

pub(super) struct Page<'a> {
    pub style: &'a Sheet,
    canvas: Canvas,
    /// Top of the next block.
    pub y: usize,
    bottom: usize,
}

const GLYPH: usize = 8;

fn unit(color: Color) -> [f32; 3] {
    color.map(|c| f32::from(c) / 255.0)
}

fn pixel(v: f64) -> Option<usize> {
    (v >= 0.0).then_some(v.round() as usize)
}

impl<'a> Page<'a> {
    pub fn new(style: &'a Sheet, title: &str, subtitle: &[&str]) -> Self {
        let mut page = Self {
            style,
            canvas: Canvas::new(
                [style.width, style.height].map(|n| u32::try_from(n).expect("a page fits")),
                unit(style.colors.background),
            ),
            y: style.margin,
            bottom: 0,
        };
        page.write([style.margin, page.y], title, style.colors.ink, style.text.title);
        page.y += GLYPH * style.text.title + style.gap;
        for line in subtitle {
            page.write([style.margin, page.y], line, style.colors.dim, style.text.body);
            page.y += style.text.row;
        }
        page.y += style.gap;
        page
    }

    /// Where column `index` of the picture grid starts.
    pub const fn column(&self, index: usize) -> usize {
        self.style.margin + index * (self.style.panel + self.style.gap)
    }

    pub const fn line_height(&self) -> usize {
        GLYPH * self.style.text.body
    }

    pub fn write(&mut self, at: [usize; 2], text: &str, color: Color, scale: usize) {
        let overlay = Overlay {
            scale,
            margin: 0,
            padding: 0,
            color,
            backdrop: self.style.colors.background,
        };
        let clip = [0, 0, self.canvas.size[0], self.canvas.size[1]];
        self.canvas.text(text, at, &overlay, clip);
        self.bottom = self.bottom.max(at[1] + GLYPH * scale);
    }

    pub fn text(&mut self, at: [usize; 2], text: &str, color: Color) {
        self.write(at, text, color, self.style.text.body);
    }

    pub fn small(&mut self, at: [usize; 2], text: &str, color: Color) {
        self.write(at, text, color, self.style.text.small);
    }

    /// A line of text at the cursor, which moves below it.
    pub fn note(&mut self, text: &str, color: Color) {
        self.text([self.style.margin, self.y], text, color);
        self.y += self.style.text.row;
    }

    pub fn rule(&mut self) {
        let y = self.y as f64;
        let (left, right) = (self.style.margin as f64, (self.style.width - self.style.margin) as f64);
        self.polyline(&[[left, y], [right, y]], self.style.colors.rule, 1.0);
        self.y += self.style.gap;
    }

    /// A stroke `weight` pixels wide; points that are not finite break it.
    pub fn polyline(&mut self, points: &[[f64; 2]], color: Color, weight: f32) {
        let half = (f64::from(weight) / 2.0).max(0.5);
        let mut run: Option<[f64; 2]> = None;
        for &point in points {
            if !point.iter().all(|c| c.is_finite()) {
                run = None;
                continue;
            }
            if let Some(from) = run {
                let steps = (point[0] - from[0])
                    .abs()
                    .max((point[1] - from[1]).abs())
                    .ceil()
                    .max(1.0);
                for step in 0..=steps as usize {
                    let w = step as f64 / steps;
                    self.dot(
                        [from[0] + (point[0] - from[0]) * w, from[1] + (point[1] - from[1]) * w],
                        half,
                        color,
                    );
                }
            }
            run = Some(point);
        }
    }

    fn dot(&mut self, [x, y]: [f64; 2], radius: f64, color: Color) {
        let [width, height] = self.canvas.size;
        for py in pixel(y - radius).unwrap_or(0)..=pixel(y + radius).unwrap_or(0).min(height - 1) {
            for px in pixel(x - radius).unwrap_or(0)..=pixel(x + radius).unwrap_or(0).min(width - 1) {
                let at = (py * width + px) * 3;
                self.canvas.rgb[at..at + 3].copy_from_slice(&color);
            }
        }
        self.bottom = self.bottom.max(pixel(y + radius).unwrap_or(0));
    }

    /// A disc with a one pixel ring.
    pub fn circle(&mut self, [x, y]: [f64; 2], radius: f64, fill: Color, ring: Color) {
        let r = radius.ceil() as i32;
        for ys in -r..=r {
            for xs in -r..=r {
                let d = f64::from(xs).hypot(f64::from(ys));
                if d <= radius {
                    self.dot(
                        [x + f64::from(xs), y + f64::from(ys)],
                        0.5,
                        if d > radius - 1.0 { ring } else { fill },
                    );
                }
            }
        }
    }

    /// A picture scaled to `width` at a point; returns its height.
    pub fn image(&mut self, at: [usize; 2], width: usize, picture: &RgbaImage) -> usize {
        let scaled = u32::try_from(width).expect("a picture fits");
        let height = (u64::from(picture.height()) * u64::from(scaled)).div_ceil(u64::from(picture.width()));
        let fit = imageops::resize(
            picture,
            scaled,
            u32::try_from(height).expect("a picture fits"),
            imageops::FilterType::Triangle,
        );
        let rgb: Vec<u8> = fit.pixels().flat_map(|p| [p[0], p[1], p[2]]).collect();
        let size = [fit.width() as usize, fit.height() as usize];
        self.canvas.place(&rgb, size, at);
        self.bottom = self.bottom.max(at[1] + size[1]);
        size[1]
    }

    /// A gradient of `stops` over `0..=1` with its label beside it.
    pub fn key(&mut self, at: [usize; 2], label: &str, stops: &[RampStop], span: [f32; 2]) {
        let [width, height] = self.style.key;
        let strip = RgbaImage::from_fn(u32::try_from(width).expect("a key fits"), 1, |x, _| {
            let at = span[0] + (span[1] - span[0]) * x as f32 / (width - 1) as f32;
            let [r, g, b] = ramp(stops, at);
            image::Rgba([r, g, b, u8::MAX])
        });
        let strip = imageops::resize(
            &strip,
            strip.width(),
            u32::try_from(height).expect("a key fits"),
            imageops::FilterType::Nearest,
        );
        self.image(at, width, &strip);
        self.small(
            [
                at[0] + width + self.style.gap / 2,
                at[1] + height.saturating_sub(GLYPH) / 2,
            ],
            label,
            self.style.colors.dim,
        );
    }

    pub fn png(mut self) -> Result<Vec<u8>, Error> {
        let rows = (self.bottom + self.style.margin).min(self.canvas.size[1]);
        self.canvas.rgb.truncate(rows * self.canvas.size[0] * 3);
        self.canvas.size[1] = rows;
        Ok(self.canvas.png()?)
    }
}
