//! CPU UV-space rasterization: island masks, exact Voronoi seam dilation and anti-aliased wireframes.
use rayon::prelude::*;

#[allow(clippy::cast_precision_loss)]
const fn usize_to_f64(value: usize) -> f64 {
    value as f64
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn clamp_pixel_bound(value: f64, upper: usize) -> usize {
    if value <= 0.0 {
        0
    } else if value >= usize_to_f64(upper) {
        upper
    } else {
        value as usize
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
const fn f64_to_u8(value: f64) -> u8 {
    value.clamp(0.0, 255.0).round() as u8
}

#[allow(clippy::cast_possible_truncation)]
const fn f64_to_i64(value: f64) -> i64 {
    value as i64
}

fn all_finite(values: [f64; 6]) -> bool {
    values.into_iter().all(f64::is_finite)
}

fn edge_fn(ax: f64, ay: f64, bx: f64, by: f64, px: f64, py: f64) -> f64 {
    (bx - ax).mul_add(py - ay, -(by - ay) * (px - ax))
}

/// Rasterize UV triangles into a `(height * width)` `u8` mask (`0` outside, `255` inside).
///
/// Uses top-left `(u=0, v=0)` UV origin matching Kata and glTF textures.
#[must_use]
pub fn uv_mask(uvs: &[[f32; 2]], tris: &[[u32; 3]], width: u32, height: u32) -> Vec<u8> {
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let width_usize = width as usize;
    let height_usize = height as usize;
    let Some(pixel_count) = width_usize.checked_mul(height_usize) else {
        return Vec::new();
    };
    let wf = f64::from(width);
    let hf = f64::from(height);
    let mut mask = vec![0_u8; pixel_count];

    for &[i0, i1, i2] in tris {
        let Some(&p0) = uvs.get(i0 as usize) else { continue };
        let Some(&p1) = uvs.get(i1 as usize) else { continue };
        let Some(&p2) = uvs.get(i2 as usize) else { continue };
        let (ax, ay) = (f64::from(p0[0]) * wf, f64::from(p0[1]) * hf);
        let (mut bx, mut by) = (f64::from(p1[0]) * wf, f64::from(p1[1]) * hf);
        let (mut cx, mut cy) = (f64::from(p2[0]) * wf, f64::from(p2[1]) * hf);
        if !all_finite([ax, ay, bx, by, cx, cy]) {
            continue;
        }
        let mut area = edge_fn(ax, ay, bx, by, cx, cy);
        if area.abs() <= 1e-12 {
            continue;
        }
        if area < 0.0 {
            std::mem::swap(&mut bx, &mut cx);
            std::mem::swap(&mut by, &mut cy);
            area = -area;
        }
        let min_x = clamp_pixel_bound(ax.min(bx).min(cx).floor(), width_usize);
        let max_x = clamp_pixel_bound(ax.max(bx).max(cx).ceil(), width_usize);
        let min_y = clamp_pixel_bound(ay.min(by).min(cy).floor(), height_usize);
        let max_y = clamp_pixel_bound(ay.max(by).max(cy).ceil(), height_usize);
        if min_x >= max_x || min_y >= max_y {
            continue;
        }
        // Inclusive edge tolerance prevents 1-pixel cracks along shared internal triangle edges.
        let tol = -1e-9 * area;
        for row in min_y..max_y {
            let py = usize_to_f64(row) + 0.5;
            let row_offset = row * width_usize;
            for col in min_x..max_x {
                let px = usize_to_f64(col) + 0.5;
                if edge_fn(ax, ay, bx, by, px, py) >= tol
                    && edge_fn(bx, by, cx, cy, px, py) >= tol
                    && edge_fn(cx, cy, ax, ay, px, py) >= tol
                {
                    mask[row_offset + col] = 255;
                }
            }
        }
    }
    mask
}

/// Rasterize per-corner float attributes across UV triangles into a `(height * width * channels)`
/// `f32` image and `(height * width)` `u8` coverage mask (`0` outside, `255` inside).
///
/// Uses top-left `(u=0, v=0)` UV origin matching `uv_mask` and glTF textures.
#[allow(clippy::cast_possible_truncation)]
#[must_use]
pub fn uv_bake_attribute(
    uvs: &[[f32; 2]],
    values: &[f32],
    channels: usize,
    tris: &[[u32; 3]],
    width: u32,
    height: u32,
    background: &[f32],
) -> (Vec<f32>, Vec<u8>) {
    if width == 0 || height == 0 || channels == 0 || background.len() != channels {
        return (Vec::new(), Vec::new());
    }
    let width_usize = width as usize;
    let height_usize = height as usize;
    let Some(pixel_count) = width_usize.checked_mul(height_usize) else {
        return (Vec::new(), Vec::new());
    };
    let Some(total_floats) = pixel_count.checked_mul(channels) else {
        return (Vec::new(), Vec::new());
    };
    if values.len() != uvs.len().saturating_mul(channels) {
        return (Vec::new(), Vec::new());
    }
    let wf = f64::from(width);
    let hf = f64::from(height);
    let mut out = Vec::with_capacity(total_floats);
    for _ in 0..pixel_count {
        out.extend_from_slice(background);
    }
    let mut mask = vec![0_u8; pixel_count];

    for &[i0, mut i1, mut i2] in tris {
        let Some(&p0) = uvs.get(i0 as usize) else { continue };
        let Some(&p1) = uvs.get(i1 as usize) else { continue };
        let Some(&p2) = uvs.get(i2 as usize) else { continue };
        let (ax, ay) = (f64::from(p0[0]) * wf, f64::from(p0[1]) * hf);
        let (mut bx, mut by) = (f64::from(p1[0]) * wf, f64::from(p1[1]) * hf);
        let (mut cx, mut cy) = (f64::from(p2[0]) * wf, f64::from(p2[1]) * hf);
        if !all_finite([ax, ay, bx, by, cx, cy]) {
            continue;
        }
        let mut area = edge_fn(ax, ay, bx, by, cx, cy);
        if area.abs() <= 1e-12 {
            continue;
        }
        if area < 0.0 {
            std::mem::swap(&mut bx, &mut cx);
            std::mem::swap(&mut by, &mut cy);
            std::mem::swap(&mut i1, &mut i2);
            area = -area;
        }
        let min_x = clamp_pixel_bound(ax.min(bx).min(cx).floor(), width_usize);
        let max_x = clamp_pixel_bound(ax.max(bx).max(cx).ceil(), width_usize);
        let min_y = clamp_pixel_bound(ay.min(by).min(cy).floor(), height_usize);
        let max_y = clamp_pixel_bound(ay.max(by).max(cy).ceil(), height_usize);
        if min_x >= max_x || min_y >= max_y {
            continue;
        }
        let off0 = (i0 as usize) * channels;
        let off1 = (i1 as usize) * channels;
        let off2 = (i2 as usize) * channels;
        let v0 = &values[off0..off0 + channels];
        let v1 = &values[off1..off1 + channels];
        let v2 = &values[off2..off2 + channels];
        let tol = -1e-9 * area;
        for row in min_y..max_y {
            let py = usize_to_f64(row) + 0.5;
            let row_offset = row * width_usize;
            for col in min_x..max_x {
                let px = usize_to_f64(col) + 0.5;
                let w2 = edge_fn(ax, ay, bx, by, px, py);
                let w0 = edge_fn(bx, by, cx, cy, px, py);
                let w1 = edge_fn(cx, cy, ax, ay, px, py);
                if w0 >= tol && w1 >= tol && w2 >= tol {
                    let b0 = w0.max(0.0);
                    let b1 = w1.max(0.0);
                    let b2 = w2.max(0.0);
                    let sum = b0 + b1 + b2;
                    let (f0, f1, f2) = if sum > 0.0 {
                        (b0 / sum, b1 / sum, b2 / sum)
                    } else {
                        (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
                    };
                    let idx = row_offset + col;
                    mask[idx] = 255;
                    let dst = idx * channels;
                    for ch in 0..channels {
                        let interp =
                            f2.mul_add(f64::from(v2[ch]), f1.mul_add(f64::from(v1[ch]), f0 * f64::from(v0[ch])));
                        out[dst + ch] = interp as f32;
                    }
                }
            }
        }
    }
    (out, mask)
}

fn horizontal_pass(mask: &[u8], width: usize, height: usize) -> (Vec<f64>, Vec<u32>) {
    let mut dist = vec![f64::INFINITY; width * height];
    let mut src = vec![u32::MAX; width * height];
    dist.par_chunks_exact_mut(width)
        .zip(src.par_chunks_exact_mut(width))
        .enumerate()
        .for_each(|(row, (dist_row, src_row))| {
            let mask_row = &mask[row * width..(row + 1) * width];
            let mut last: Option<usize> = None;
            for col in 0..width {
                if mask_row[col] != 0 {
                    last = Some(col);
                    dist_row[col] = 0.0;
                    src_row[col] = u32::try_from(col).unwrap_or(u32::MAX);
                } else if let Some(left) = last {
                    let delta = usize_to_f64(col - left);
                    dist_row[col] = delta * delta;
                    src_row[col] = u32::try_from(left).unwrap_or(u32::MAX);
                }
            }
            let mut next: Option<usize> = None;
            for col in (0..width).rev() {
                if mask_row[col] != 0 {
                    next = Some(col);
                } else if let Some(right) = next {
                    let delta = usize_to_f64(right - col);
                    let d2 = delta * delta;
                    if d2 < dist_row[col] {
                        dist_row[col] = d2;
                        src_row[col] = u32::try_from(right).unwrap_or(u32::MAX);
                    }
                }
            }
        });
    (dist, src)
}

fn vertical_nearest_column(
    col: usize,
    width: usize,
    height: usize,
    h_dist: &[f64],
    h_src: &[u32],
    radius_sq: f64,
) -> Vec<usize> {
    let mut envelope_row = vec![0_usize; height];
    let mut envelope_z = vec![0.0_f64; height + 1];
    let mut count = 0_usize;
    let mut top = 0_usize;

    for row in 0..height {
        let fq = h_dist[row * width + col];
        if !fq.is_finite() {
            continue;
        }
        if count == 0 {
            envelope_row[0] = row;
            envelope_z[0] = f64::NEG_INFINITY;
            envelope_z[1] = f64::INFINITY;
            count = 1;
            top = 0;
            continue;
        }
        let row_f = usize_to_f64(row);
        let row_term = row_f.mul_add(row_f, fq);
        loop {
            let prev_row = envelope_row[top];
            let prev_f = usize_to_f64(prev_row);
            let prev_dist = h_dist[prev_row * width + col];
            let intersection = (row_term - prev_f.mul_add(prev_f, prev_dist)) / (2.0 * (row_f - prev_f));
            if intersection <= envelope_z[top] {
                top -= 1;
            } else {
                top += 1;
                envelope_row[top] = row;
                envelope_z[top] = intersection;
                envelope_z[top + 1] = f64::INFINITY;
                break;
            }
        }
    }

    let mut nearest = vec![usize::MAX; height];
    if count == 0 {
        return nearest;
    }
    let mut idx = 0_usize;
    for (row, slot) in nearest.iter_mut().enumerate() {
        let yf = usize_to_f64(row);
        idx += envelope_z[idx + 1..=top + 1].iter().take_while(|&&z| z < yf).count();
        let best_row = envelope_row[idx];
        let dy = yf - usize_to_f64(best_row);
        let d2 = dy.mul_add(dy, h_dist[best_row * width + col]);
        if d2 <= radius_sq {
            let best_col = h_src[best_row * width + col];
            if best_col != u32::MAX {
                *slot = best_row * width + (best_col as usize);
            }
        }
    }
    nearest
}

/// Dilate masked pixels outward up to `radius` pixels by copying the exact Euclidean nearest
/// masked pixel (Voronoi dilation). Preserves hard colors across UV seams without color mixing.
#[must_use]
pub fn uv_bleed(pixels: &[f32], channels: usize, mask: &[u8], width: u32, height: u32, radius: u32) -> Vec<f32> {
    if width == 0 || height == 0 || channels == 0 || radius == 0 {
        return pixels.to_vec();
    }
    let width_usize = width as usize;
    let height_usize = height as usize;
    let pixel_count = width_usize.saturating_mul(height_usize);
    if mask.len() != pixel_count || pixels.len() != pixel_count.saturating_mul(channels) {
        return pixels.to_vec();
    }
    let (h_dist, h_src) = horizontal_pass(mask, width_usize, height_usize);
    let radius_sq = f64::from(radius) * f64::from(radius);
    let col_nearest: Vec<Vec<usize>> = (0..width_usize)
        .into_par_iter()
        .map(|col| vertical_nearest_column(col, width_usize, height_usize, &h_dist, &h_src, radius_sq))
        .collect();

    let mut out = vec![0.0_f32; pixels.len()];
    out.par_chunks_exact_mut(width_usize * channels)
        .enumerate()
        .for_each(|(row, row_out)| {
            let row_base = row * width_usize;
            for (col, col_vec) in col_nearest.iter().enumerate() {
                let dst = row_base + col;
                let candidate = col_vec[row];
                let source = if mask[dst] != 0 || candidate == usize::MAX {
                    dst
                } else {
                    candidate
                };
                let src_off = source * channels;
                let dst_off = col * channels;
                row_out[dst_off..dst_off + channels].copy_from_slice(&pixels[src_off..src_off + channels]);
            }
        });
    out
}

fn blend_over(dst: &mut [u8; 4], src: [u8; 4], coverage: f64) {
    if coverage <= 0.0 || src[3] == 0 {
        return;
    }
    let sa = (f64::from(src[3]) / 255.0) * coverage.clamp(0.0, 1.0);
    let da = f64::from(dst[3]) / 255.0;
    let inv_sa = 1.0 - sa;
    let out_a = da.mul_add(inv_sa, sa);
    if out_a <= 0.0 {
        *dst = [0, 0, 0, 0];
        return;
    }
    let dst_weight = da * inv_sa;
    for ch in 0..3 {
        let blended = f64::from(src[ch]).mul_add(sa, f64::from(dst[ch]) * dst_weight) / out_a;
        dst[ch] = f64_to_u8(blended);
    }
    dst[3] = f64_to_u8(out_a * 255.0);
}

fn clip_segment(x0: f64, y0: f64, x1: f64, y1: f64, max_x: f64, max_y: f64) -> Option<(f64, f64, f64, f64)> {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let mut t0 = 0.0_f64;
    let mut t1 = 1.0_f64;
    let bounds = [(-dx, x0 + 1.0), (dx, max_x - x0), (-dy, y0 + 1.0), (dy, max_y - y0)];
    for (denom, numerator) in bounds {
        if denom == 0.0 {
            if numerator < 0.0 {
                return None;
            }
        } else {
            let ratio = numerator / denom;
            if denom < 0.0 {
                if ratio > t1 {
                    return None;
                }
                t0 = t0.max(ratio);
            } else {
                if ratio < t0 {
                    return None;
                }
                t1 = t1.min(ratio);
            }
        }
    }
    Some((
        dx.mul_add(t0, x0),
        dy.mul_add(t0, y0),
        dx.mul_add(t1, x0),
        dy.mul_add(t1, y0),
    ))
}

fn draw_aa_segment(out: &mut [u8], width: usize, height: usize, start: (f64, f64), end: (f64, f64), color: [u8; 4]) {
    let clipped = clip_segment(
        start.0,
        start.1,
        end.0,
        end.1,
        usize_to_f64(width),
        usize_to_f64(height),
    );
    let Some((mut x0, mut y0, mut x1, mut y1)) = clipped else {
        return;
    };
    let steep = (y1 - y0).abs() > (x1 - x0).abs();
    if steep {
        std::mem::swap(&mut x0, &mut y0);
        std::mem::swap(&mut x1, &mut y1);
    }
    if x0 > x1 {
        std::mem::swap(&mut x0, &mut x1);
        std::mem::swap(&mut y0, &mut y1);
    }

    let mut plot = |px: i64, py: i64, cov: f64| {
        let (col, row) = if steep { (py, px) } else { (px, py) };
        let Ok(col) = usize::try_from(col) else { return };
        let Ok(row) = usize::try_from(row) else { return };
        if col < width && row < height {
            let offset = (row * width + col) * 4;
            let mut pixel = [out[offset], out[offset + 1], out[offset + 2], out[offset + 3]];
            blend_over(&mut pixel, color, cov);
            out[offset..offset + 4].copy_from_slice(&pixel);
        }
    };

    let dx = x1 - x0;
    let dy = y1 - y0;
    if dx < 1e-9 {
        plot(f64_to_i64(x0.round()), f64_to_i64(y0.round()), 1.0);
        return;
    }
    let gradient = dy / dx;
    let frac = |val: f64| val - val.floor();
    let inv_frac = |val: f64| 1.0 - frac(val);

    let start_x = x0.round();
    let end_x = x1.round();
    let start_col = f64_to_i64(start_x);
    let end_col = f64_to_i64(end_x);
    if start_col == end_col {
        let mid_y = y0.midpoint(y1);
        let mid_row = f64_to_i64(mid_y.floor());
        let coverage = (x1 - x0).clamp(0.0, 1.0);
        plot(start_col, mid_row, inv_frac(mid_y) * coverage);
        plot(start_col, mid_row + 1, frac(mid_y) * coverage);
        return;
    }

    let start_y = gradient.mul_add(start_x - x0, y0);
    let start_gap = inv_frac(x0 + 0.5);
    let start_row = f64_to_i64(start_y.floor());
    plot(start_col, start_row, inv_frac(start_y) * start_gap);
    plot(start_col, start_row + 1, frac(start_y) * start_gap);
    let mut cur_y = start_y + gradient;

    let end_y = gradient.mul_add(end_x - x1, y1);
    let end_gap = frac(x1 + 0.5);
    let end_row = f64_to_i64(end_y.floor());
    plot(end_col, end_row, inv_frac(end_y) * end_gap);
    plot(end_col, end_row + 1, frac(end_y) * end_gap);

    for px in (start_col + 1)..end_col {
        let py = f64_to_i64(cur_y.floor());
        plot(px, py, inv_frac(cur_y));
        plot(px, py + 1, frac(cur_y));
        cur_y += gradient;
    }
}

/// Render an anti-aliased UV wireframe over an optional filled island mask into RGBA8 `(height * width * 4)`.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn uv_wireframe(
    uvs: &[[f32; 2]],
    edges: &[[u32; 2]],
    width: u32,
    height: u32,
    line_color: [u8; 4],
    background: [u8; 4],
    fill_mask: Option<&[u8]>,
    fill_color: Option<[u8; 4]>,
) -> Vec<u8> {
    if width == 0 || height == 0 {
        return Vec::new();
    }
    let width_usize = width as usize;
    let height_usize = height as usize;
    let Some(pixel_count) = width_usize.checked_mul(height_usize) else {
        return Vec::new();
    };
    let Some(byte_count) = pixel_count.checked_mul(4) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(byte_count);
    for _ in 0..pixel_count {
        out.extend_from_slice(&background);
    }
    if let (Some(mask), Some(fill)) = (fill_mask, fill_color)
        && mask.len() == pixel_count
    {
        for (idx, &covered) in mask.iter().enumerate() {
            if covered != 0 {
                let offset = idx * 4;
                let mut pixel = [out[offset], out[offset + 1], out[offset + 2], out[offset + 3]];
                blend_over(&mut pixel, fill, 1.0);
                out[offset..offset + 4].copy_from_slice(&pixel);
            }
        }
    }
    let scale_x = f64::from(width);
    let scale_y = f64::from(height);
    for &[i0, i1] in edges {
        let Some(&p0) = uvs.get(i0 as usize) else { continue };
        let Some(&p1) = uvs.get(i1 as usize) else { continue };
        let start = (
            f64::from(p0[0]).mul_add(scale_x, -0.5),
            f64::from(p0[1]).mul_add(scale_y, -0.5),
        );
        let end = (
            f64::from(p1[0]).mul_add(scale_x, -0.5),
            f64::from(p1[1]).mul_add(scale_y, -0.5),
        );
        if start.0.is_finite() && start.1.is_finite() && end.0.is_finite() && end.1.is_finite() {
            draw_aa_segment(&mut out, width_usize, height_usize, start, end, line_color);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{uv_bake_attribute, uv_bleed, uv_mask, uv_wireframe};

    #[test]
    fn uv_bake_attribute_interpolates_scalar_and_rgb_cleanly() {
        let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let tris = [[0, 1, 2], [0, 2, 3]];
        // Linear scalar ramp along U: 0.0 on left, 1.0 on right.
        let scalar = [0.0_f32, 1.0, 1.0, 0.0];
        let (img, mask) = uv_bake_attribute(&uvs, &scalar, 1, &tris, 8, 8, &[0.0]);
        assert!(mask.iter().all(|&m| m == 255));
        for row in 0..8_usize {
            for col in 0..8_u8 {
                let expected = (f32::from(col) + 0.5) / 8.0;
                assert!((img[row * 8 + usize::from(col)] - expected).abs() < 1e-5);
            }
        }

        // Flipped UV winding must still interpolate identically.
        let flipped_tris = [[0, 2, 1], [0, 3, 2]];
        let rgb = [
            1.0_f32, 0.0, 0.0, // (0, 0)
            0.0, 1.0, 0.0, // (1, 0)
            0.0, 1.0, 1.0, // (1, 1)
            1.0, 0.0, 1.0, // (0, 1)
        ];
        let (rgb_img, rgb_mask) = uv_bake_attribute(&uvs, &rgb, 3, &flipped_tris, 4, 4, &[0.0, 0.0, 0.0]);
        assert!(rgb_mask.iter().all(|&m| m == 255));
        let off = (3 * 4 + 3) * 3;
        assert!(rgb_img[off] < 0.25 && rgb_img[off + 1] > 0.75 && rgb_img[off + 2] > 0.75);
    }

    fn exact_bits(actual: &[f32], expected: &[f32]) -> bool {
        actual.len() == expected.len() && actual.iter().zip(expected).all(|(a, b)| a.to_bits() == b.to_bits())
    }

    #[test]
    fn uv_mask_covers_full_quad_and_respects_top_left_origin() {
        let quad_uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
        let quad_tris = [[0, 1, 2], [0, 2, 3]];
        let full = uv_mask(&quad_uvs, &quad_tris, 8, 8);
        assert_eq!(full.len(), 64);
        assert!(full.iter().all(|&v| v == 255), "shared diagonal must leave no crack");

        let top_left_uvs = [[0.0, 0.0], [0.5, 0.0], [0.5, 0.5], [0.0, 0.5]];
        let half = uv_mask(&top_left_uvs, &quad_tris, 8, 8);
        assert_eq!(half[0], 255);
        assert_eq!(half[3 * 8 + 3], 255);
        assert_eq!(half[4 * 8 + 4], 0);
        assert_eq!(half[7 * 8 + 7], 0);
    }

    #[test]
    fn uv_bleed_preserves_hard_two_color_seam_without_mixing() {
        // 16x4 image: left island cols 0..3 pure red, right island cols 13..16 pure blue,
        // unmasked gap in cols 3..13. Radius 3 bleeds 3 pixels from each side cleanly.
        let (width, height, channels) = (16_u32, 4_u32, 4_usize);
        let red = [1.0_f32, 0.0, 0.0, 1.0];
        let blue = [0.0_f32, 0.0, 1.0, 1.0];
        let clear = [0.0_f32, 0.0, 0.0, 0.0];
        let mut pixels = vec![0.0_f32; (width * height) as usize * channels];
        let mut mask = vec![0_u8; (width * height) as usize];
        for row in 0..height as usize {
            for col in 0..3 {
                let idx = row * width as usize + col;
                mask[idx] = 255;
                pixels[idx * 4..idx * 4 + 4].copy_from_slice(&red);
            }
            for col in 13..16 {
                let idx = row * width as usize + col;
                mask[idx] = 255;
                pixels[idx * 4..idx * 4 + 4].copy_from_slice(&blue);
            }
        }
        let bled = uv_bleed(&pixels, channels, &mask, width, height, 3);
        for row in 0..height as usize {
            for col in 3..=5 {
                let off = (row * width as usize + col) * 4;
                assert!(exact_bits(&bled[off..off + 4], &red));
            }
            for col in 6..10 {
                let off = (row * width as usize + col) * 4;
                assert!(exact_bits(&bled[off..off + 4], &clear));
            }
            for col in 10..=12 {
                let off = (row * width as usize + col) * 4;
                assert!(exact_bits(&bled[off..off + 4], &blue));
            }
        }

        let full = uv_bleed(&pixels, channels, &mask, width, height, 16);
        for row in 0..height as usize {
            for col in 0..width as usize {
                let off = (row * width as usize + col) * 4;
                let px = &full[off..off + 4];
                assert!(
                    exact_bits(px, &red) || exact_bits(px, &blue),
                    "mixed color at ({col}, {row}): {px:?}"
                );
            }
        }
    }

    #[test]
    fn uv_bleed_zero_radius_and_empty_mask_noop() {
        let pixels = vec![0.25_f32; 4 * 4 * 3];
        let empty = vec![0_u8; 16];
        let full = vec![255_u8; 16];
        assert!(exact_bits(&uv_bleed(&pixels, 3, &empty, 4, 4, 8), &pixels));
        assert!(exact_bits(&uv_bleed(&pixels, 3, &full, 4, 4, 0), &pixels));
    }

    #[test]
    fn uv_wireframe_draws_edges_over_fill_and_clips_out_of_range() {
        let uvs = [
            [0.0, 0.0],
            [1.0, 0.0],
            [1.0, 1.0],
            [0.0, 1.0],
            [1e6, 1e6],
            [0.0, 4.5 / 16.0],
            [1.0, 4.5 / 16.0],
        ];
        let tris = [[0, 1, 2], [0, 2, 3]];
        let edges = [[0, 1], [1, 2], [2, 3], [3, 0], [0, 4], [5, 6]];
        let mask = uv_mask(&uvs[..4], &tris, 16, 16);
        let rgba = uv_wireframe(
            &uvs,
            &edges,
            16,
            16,
            [20, 30, 40, 255],
            [0, 0, 0, 0],
            Some(&mask),
            Some([200, 210, 220, 255]),
        );
        assert_eq!(rgba.len(), 16 * 16 * 4);
        // Horizontal edge through pixel-row-4 center (v = 4.5/16 -> y = 4.0) draws with full coverage.
        let center_edge = (4 * 16 + 8) * 4;
        assert_eq!(&rgba[center_edge..center_edge + 4], &[20, 30, 40, 255]);
        // Boundary edge at v = 0.0 (y = -0.5) straddles pixel row 0 at 50% coverage over fill.
        let top_mid = 8 * 4;
        assert_eq!(&rgba[top_mid..top_mid + 4], &[110, 120, 130, 255]);
        let interior = (8 * 16 + 10) * 4;
        assert_eq!(&rgba[interior..interior + 4], &[200, 210, 220, 255]);
    }

    #[test]
    fn uv_wireframe_aligns_with_uv_mask_boundary() {
        // Left half island u in [0, 0.5] covers cols 0..8; its right edge u=0.5 sits at x = 7.5,
        // splitting coverage symmetrically between col 7 (inside) and col 8 (outside).
        let uvs = [[0.0, 0.0], [0.5, 0.0], [0.5, 1.0], [0.0, 1.0]];
        let rgba = uv_wireframe(&uvs, &[[1, 2]], 16, 16, [255, 255, 255, 255], [0, 0, 0, 0], None, None);
        let left_a = rgba[(8 * 16 + 7) * 4 + 3];
        let right_a = rgba[(8 * 16 + 8) * 4 + 3];
        assert_eq!(left_a, right_a);
        assert!((i16::from(left_a) - 128).abs() <= 1);
    }

    #[test]
    fn uv_wireframe_subpixel_segment_does_not_double_plot() {
        // Pixel (4, 4) center is at (4.5 / 16, 4.5 / 16); [4.6/16, 4.85/16] maps to x in [4.1, 4.35].
        let uvs = [[4.6 / 16.0, 4.5 / 16.0], [4.85 / 16.0, 4.5 / 16.0]];
        let edges = [[0, 1]];
        let rgba = uv_wireframe(&uvs, &edges, 16, 16, [255, 255, 255, 255], [0, 0, 0, 0], None, None);
        let alpha = rgba[(4 * 16 + 4) * 4 + 3];
        assert!(
            (i16::from(alpha) - 64).abs() <= 1,
            "expected single sub-pixel alpha ~64, got {alpha}"
        );
    }
}
