use serde::{Deserialize, Serialize};

/// Pixel centres in E, leaving room below the chin and above the brow.
#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Grid {
    pub width: usize,
    pub height: usize,
    pub pixels_per_e: f64,
    pub top: f64,
}

#[allow(clippy::cast_precision_loss)]
pub(super) const fn float(n: usize) -> f64 {
    n as f64
}

impl Grid {
    pub const fn len(&self) -> usize {
        self.width * self.height
    }

    /// Pixel centre in E.
    pub fn x(&self, col: usize) -> f64 {
        (float(col) + 0.5 - float(self.width) / 2.0) / self.pixels_per_e
    }

    pub fn t(&self, row: usize) -> f64 {
        self.top - (float(row) + 0.5) / self.pixels_per_e
    }

    pub fn center(&self, index: usize) -> [f64; 2] {
        [self.x(index % self.width), self.t(index / self.width)]
    }

    /// Column and row range whose centres lie within `[low, high]` along x and t, or none.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn span(&self, low: [f64; 2], high: [f64; 2]) -> Option<([usize; 2], [usize; 2])> {
        let ppu = self.pixels_per_e;
        let cols = [
            (low[0] * ppu + float(self.width) / 2.0 - 0.5).ceil().max(0.0),
            (high[0] * ppu + float(self.width) / 2.0 - 0.5)
                .floor()
                .min(float(self.width) - 1.0),
        ];
        let rows = [
            ((self.top - high[1]) * ppu - 0.5).ceil().max(0.0),
            ((self.top - low[1]) * ppu - 0.5).floor().min(float(self.height) - 1.0),
        ];
        (cols[0] <= cols[1] && rows[0] <= rows[1]).then(|| {
            (
                [cols[0] as usize, cols[1] as usize],
                [rows[0] as usize, rows[1] as usize],
            )
        })
    }

    /// The pixel containing a point in E.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn cell(&self, x: f64, t: f64) -> Option<usize> {
        let col = (float(self.width) / 2.0 + x * self.pixels_per_e).floor();
        let row = ((self.top - t) * self.pixels_per_e).floor();
        (0.0..float(self.width)).contains(&col).then_some(())?;
        (0.0..float(self.height)).contains(&row).then_some(())?;
        Some(row as usize * self.width + col as usize)
    }
}

/// A nonnegative whole number held in a float, such as a rounded level count or an interpolation index.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub(super) const fn index(v: f64) -> usize {
    v as usize
}
