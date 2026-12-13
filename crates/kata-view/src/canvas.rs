use font8x8::legacy::BASIC_LEGACY;
use image::{ImageFormat, RgbImage};
use serde::{Deserialize, Serialize};

use crate::Error;
use crate::image::byte;

const GLYPH: usize = 8;
const LEAD: usize = 2;

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Overlay {
    pub scale: usize,
    pub margin: usize,
    pub padding: usize,
    pub color: [u8; 3],
    pub backdrop: [u8; 3],
}

impl Overlay {
    #[must_use]
    pub const fn height(&self) -> usize {
        GLYPH * self.scale + 2 * self.padding
    }

    #[must_use]
    pub const fn band(&self) -> usize {
        self.margin + self.height()
    }
}

pub struct Canvas {
    pub size: [usize; 2],
    pub rgb: Vec<u8>,
}

impl Canvas {
    #[must_use]
    pub fn new(size: [u32; 2], background: [f32; 3]) -> Self {
        let size = size.map(|side| side as usize);
        Self {
            size,
            rgb: background.map(byte).repeat(size[0] * size[1]),
        }
    }

    #[must_use]
    pub fn legend(rows: &[(String, [u8; 3])], overlay: &Overlay) -> Self {
        let swatch = GLYPH * overlay.scale;
        let width = rows
            .iter()
            .map(|(text, _)| (text.chars().count() + LEAD) * GLYPH * overlay.scale + 2 * overlay.padding)
            .max()
            .unwrap_or(0);
        let row = overlay.height();
        let mut canvas = Self::new(
            [
                u32::try_from(width).expect("a legend fits"),
                u32::try_from(row * rows.len()).expect("a legend fits"),
            ],
            [0.0; 3],
        );
        let clip = [0, 0, canvas.size[0], canvas.size[1]];
        for (index, (text, color)) in rows.iter().enumerate() {
            let top = index * row;
            canvas.fill([0, top], [width, row], overlay.backdrop, clip);
            canvas.text(&format!("{}{text}", " ".repeat(LEAD)), [0, top], overlay, clip);
            canvas.fill([overlay.padding, top + overlay.padding], [swatch, swatch], *color, clip);
        }
        canvas
    }

    pub fn blit_into(&self, color: &mut [[u8; 4]], size: [u32; 2], at: [usize; 2]) {
        let frame = size.map(|side| side as usize);
        for y in at[1]..(at[1] + self.size[1]).min(frame[1]) {
            for x in at[0]..(at[0] + self.size[0]).min(frame[0]) {
                let start = ((y - at[1]) * self.size[0] + x - at[0]) * 3;
                let [red, green, blue] = [0, 1, 2].map(|channel| self.rgb[start + channel]);
                color[y * frame[0] + x] = [red, green, blue, u8::MAX];
            }
        }
    }

    pub fn place(&mut self, rgb: &[u8], size: [usize; 2], at: [usize; 2]) {
        let row_bytes = size[0] * 3;
        for (row, line) in rgb.chunks_exact(row_bytes).enumerate() {
            let start = ((at[1] + row) * self.size[0] + at[0]) * 3;
            self.rgb[start..start + row_bytes].copy_from_slice(line);
        }
    }

    pub fn text(&mut self, text: &str, at: [usize; 2], overlay: &Overlay, clip: [usize; 4]) {
        let Overlay {
            scale,
            padding,
            color,
            backdrop,
            ..
        } = overlay;
        let width = text.chars().count() * GLYPH * scale + 2 * padding;
        self.fill(at, [width, overlay.height()], *backdrop, clip);
        for (index, character) in text.chars().enumerate() {
            let glyph = BASIC_LEGACY[usize::from(u8::try_from(character).ok().filter(u8::is_ascii).unwrap_or(b'?'))];
            for (row, bits) in glyph.iter().enumerate() {
                for column in (0..GLYPH).filter(|column| bits >> column & 1 == 1) {
                    let corner = [
                        at[0] + padding + (index * GLYPH + column) * scale,
                        at[1] + padding + row * scale,
                    ];
                    self.fill(corner, [*scale, *scale], *color, clip);
                }
            }
        }
    }

    fn fill(&mut self, at: [usize; 2], size: [usize; 2], color: [u8; 3], clip: [usize; 4]) {
        let [left, top, width, height] = clip;
        for y in at[1].max(top)..(at[1] + size[1]).min(top + height).min(self.size[1]) {
            for x in at[0].max(left)..(at[0] + size[0]).min(left + width).min(self.size[0]) {
                let start = (y * self.size[0] + x) * 3;
                self.rgb[start..start + 3].copy_from_slice(&color);
            }
        }
    }

    pub fn png(&self) -> Result<Vec<u8>, Error> {
        let [width, height] = self.size.map(|side| u32::try_from(side).expect("a canvas side fits"));
        let image = RgbImage::from_raw(width, height, self.rgb.clone()).expect("a canvas fills its size");
        let mut out = std::io::Cursor::new(Vec::new());
        image
            .write_to(&mut out, ImageFormat::Png)
            .map_err(|error| Error::Image(error.to_string()))?;
        Ok(out.into_inner())
    }
}
