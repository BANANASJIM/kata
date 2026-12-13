//! Silhouettes as pixel masks: from a drawing, distances between them and the connected pieces of their difference.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::suboptimal_flops,
    clippy::while_float,
    clippy::similar_names,
    clippy::struct_field_names
)]

use image::RgbaImage;

/// The figure of a drawing: everything the near-white background does not reach from the border.
///
/// A pixel is background when it is transparent or every channel is at least `background_min`. Flood filling from
/// the border keeps white parts enclosed by line art (an apron) in the figure.
pub fn silhouette(image: &RgbaImage, background_min: u8, alpha_min: u8) -> Vec<bool> {
    let (width, height) = (image.width() as usize, image.height() as usize);
    let blank: Vec<bool> = image
        .pixels()
        .map(|pixel| {
            let [r, g, b, a] = pixel.0;
            a < alpha_min || (r >= background_min && g >= background_min && b >= background_min)
        })
        .collect();
    let mut outside = vec![false; blank.len()];
    let mut queue: Vec<usize> = (0..width)
        .flat_map(|x| [x, (height - 1) * width + x])
        .chain((0..height).flat_map(|y| [y * width, y * width + width - 1]))
        .filter(|&pixel| blank[pixel])
        .collect();
    for &pixel in &queue {
        outside[pixel] = true;
    }
    while let Some(pixel) = queue.pop() {
        for next in neighbours(pixel, [width, height]) {
            if blank[next] && !outside[next] {
                outside[next] = true;
                queue.push(next);
            }
        }
    }
    outside.into_iter().map(|out| !out).collect()
}

pub fn neighbours(pixel: usize, [width, height]: [usize; 2]) -> impl Iterator<Item = usize> {
    let (x, y) = (pixel % width, pixel / width);
    [
        (x > 0).then(|| pixel - 1),
        (x + 1 < width).then(|| pixel + 1),
        (y > 0).then(|| pixel - width),
        (y + 1 < height).then(|| pixel + width),
    ]
    .into_iter()
    .flatten()
}

/// The Euclidean distance in pixels from each pixel to the nearest `true` pixel (0 on them).
pub fn distance_to(mask: &[bool], [width, height]: [usize; 2]) -> Vec<f32> {
    const FAR: f64 = 1e12;
    let mut grid: Vec<f64> = mask.iter().map(|&on| if on { 0.0 } else { FAR }).collect();
    for x in 0..width {
        let column: Vec<f64> = (0..height).map(|y| grid[y * width + x]).collect();
        for (y, value) in squared(&column).into_iter().enumerate() {
            grid[y * width + x] = value;
        }
    }
    for y in 0..height {
        let row = squared(&grid[y * width..][..width]);
        grid[y * width..][..width].copy_from_slice(&row);
    }
    let reach = (width + height) as f64;
    grid.into_iter().map(|value| value.sqrt().min(reach) as f32).collect()
}

/// One pass of the squared distance transform of Felzenszwalb and Huttenlocher.
fn squared(line: &[f64]) -> Vec<f64> {
    let length = line.len();
    let (mut out, mut at, mut cut) = (vec![0.0; length], vec![0usize; length], vec![0.0; length + 1]);
    let (mut last, parabola) = (0usize, |q: usize| line[q] + (q * q) as f64);
    cut[0] = f64::NEG_INFINITY;
    cut[1] = f64::INFINITY;
    for q in 1..length {
        let crossing = loop {
            let p = at[last];
            let crossing = (parabola(q) - parabola(p)) / (2.0 * (q as f64 - p as f64));
            if crossing > cut[last] {
                break crossing;
            }
            last -= 1;
        };
        last += 1;
        at[last] = q;
        cut[last] = crossing;
        cut[last + 1] = f64::INFINITY;
    }
    last = 0;
    for (q, slot) in out.iter_mut().enumerate() {
        while cut[last + 1] < q as f64 {
            last += 1;
        }
        let p = at[last];
        *slot = (q as f64 - p as f64).powi(2) + line[p];
    }
    out
}

/// How far each pixel lies outside the mask (positive, to its nearest pixel) or inside it (negative, to the
/// nearest pixel outside, less one so that an edge pixel is 0).
pub struct Signed {
    pub outside: Vec<f32>,
    pub inside: Vec<f32>,
}

impl Signed {
    pub fn new(mask: &[bool], size: [usize; 2]) -> Self {
        let flipped: Vec<bool> = mask.iter().map(|&on| !on).collect();
        Self {
            outside: distance_to(mask, size),
            inside: distance_to(&flipped, size),
        }
    }

    /// Positive where `pixel` lies beyond the mask's edge by that many pixels, negative within it.
    pub fn at(&self, mask: &[bool], pixel: usize) -> f32 {
        if mask[pixel] {
            -(self.inside[pixel] - 1.0)
        } else {
            self.outside[pixel]
        }
    }
}

/// The pixels of the mask with a neighbour outside it (the image edge counts as outside).
pub fn boundary(mask: &[bool], [width, height]: [usize; 2]) -> Vec<usize> {
    (0..mask.len())
        .filter(|&pixel| {
            mask[pixel]
                && (neighbours(pixel, [width, height]).count() < 4
                    || neighbours(pixel, [width, height]).any(|next| !mask[next]))
        })
        .collect()
}

/// Eight-connected pieces of the flagged pixels.
pub fn pieces(flags: &[bool], [width, height]: [usize; 2]) -> Vec<Vec<usize>> {
    let mut seen = vec![false; flags.len()];
    let mut pieces = Vec::new();
    for start in (0..flags.len()).filter(|&pixel| flags[pixel]) {
        if seen[start] {
            continue;
        }
        seen[start] = true;
        let (mut piece, mut queue) = (Vec::new(), vec![start]);
        while let Some(pixel) = queue.pop() {
            piece.push(pixel);
            let (x, y) = ((pixel % width) as i64, (pixel / width) as i64);
            for (dx, dy) in [(-1, -1), (0, -1), (1, -1), (-1, 0), (1, 0), (-1, 1), (0, 1), (1, 1)] {
                let (nx, ny) = (x + dx, y + dy);
                if nx < 0 || ny < 0 || nx >= width as i64 || ny >= height as i64 {
                    continue;
                }
                let next = ny as usize * width + nx as usize;
                if flags[next] && !seen[next] {
                    seen[next] = true;
                    queue.push(next);
                }
            }
        }
        pieces.push(piece);
    }
    pieces
}

/// The value at quantile `q` of an unsorted list; None when empty.
pub fn quantile(values: &mut [f32], q: f32) -> Option<f32> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f32::total_cmp);
    Some(values[((values.len() - 1) as f32 * q).round() as usize])
}
