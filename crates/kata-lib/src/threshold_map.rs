//! Domain-neutral exact Euclidean distance transform (Felzenszwalb-Huttenlocher 2012)
//! monotonic threshold-map baker for ordered binary sweep masks.

use rayon::prelude::*;
use serde::Serialize;

use crate::uv_raster;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MonotonicMode {
    /// Once a pixel becomes shadowed, it stays shadowed for all higher sweep thresholds.
    FirstShadow,
    /// A pixel remains lit until its final transition into shadow.
    LastLit,
}

impl MonotonicMode {
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::FirstShadow => "first_shadow",
            Self::LastLit => "last_lit",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ThresholdMapReport {
    pub width: u32,
    pub height: u32,
    pub frame_count: usize,
    pub thresholds: Vec<f64>,
    pub monotonic_mode: String,
    pub total_pixels: usize,
    pub monotonic_pixels: usize,
    pub non_monotonic_pixels: usize,
    pub non_monotonic_ratio: f64,
    pub flip_count: usize,
    pub max_flips_per_pixel: usize,
    pub always_lit_pixels: usize,
    pub always_shadowed_pixels: usize,
    pub transition_pixels: usize,
}

#[derive(Clone, Debug)]
pub enum FrameDistance {
    AllLit,
    AllShadowed,
    Signed {
        values: Vec<f64>,
        max_lit: f64,
        max_shadow: f64,
    },
}

#[allow(clippy::cast_precision_loss)]
const fn usize_to_f64(value: usize) -> f64 {
    value as f64
}

/// Exact 1D Felzenszwalb-Huttenlocher squared distance transform on `values`.
fn edt_1d(values: &[f64], out: &mut [f64], envelope: &mut [usize], bounds: &mut [f64]) {
    let len = values.len();
    let mut count = 0_usize;
    let mut top = 0_usize;

    for (col, &val) in values.iter().enumerate() {
        if !val.is_finite() {
            continue;
        }
        if count == 0 {
            envelope[0] = col;
            bounds[0] = f64::NEG_INFINITY;
            bounds[1] = f64::INFINITY;
            count = 1;
            top = 0;
            continue;
        }
        let col_f = usize_to_f64(col);
        let col_term = col_f.mul_add(col_f, val);
        loop {
            let prev = envelope[top];
            let prev_f = usize_to_f64(prev);
            let cut = (col_term - prev_f.mul_add(prev_f, values[prev])) / (2.0 * (col_f - prev_f));
            if cut <= bounds[top] {
                top -= 1;
            } else {
                top += 1;
                envelope[top] = col;
                bounds[top] = cut;
                bounds[top + 1] = f64::INFINITY;
                break;
            }
        }
    }

    if count == 0 {
        out.fill(f64::INFINITY);
        return;
    }

    let mut idx = 0_usize;
    for (col, slot) in out.iter_mut().enumerate().take(len) {
        let col_f = usize_to_f64(col);
        idx += bounds[idx + 1..=top + 1].iter().take_while(|&&cut| cut < col_f).count();
        let best = envelope[idx];
        let delta = col_f - usize_to_f64(best);
        *slot = delta.mul_add(delta, values[best]);
    }
}

/// Exact 2D Felzenszwalb-Huttenlocher $O(W \cdot H)$ squared Euclidean distance transform.
fn edt_2d_sq(seeds: &[bool], width: usize, height: usize) -> Vec<f64> {
    let pixel_count = width * height;
    let mut horizontal = vec![f64::INFINITY; pixel_count];

    horizontal
        .par_chunks_exact_mut(width)
        .enumerate()
        .for_each(|(y, dst_row)| {
            let src_row = &seeds[y * width..(y + 1) * width];
            let mut input = vec![f64::INFINITY; width];
            for (x, &is_seed) in src_row.iter().enumerate() {
                if is_seed {
                    input[x] = 0.0;
                }
            }
            let mut v = vec![0_usize; width];
            let mut z = vec![0.0_f64; width + 1];
            edt_1d(&input, dst_row, &mut v, &mut z);
        });

    let cols: Vec<Vec<f64>> = (0..width)
        .into_par_iter()
        .map(|x| {
            let mut col_in = Vec::with_capacity(height);
            for y in 0..height {
                col_in.push(horizontal[y * width + x]);
            }
            let mut col_out = vec![f64::INFINITY; height];
            let mut v = vec![0_usize; height];
            let mut z = vec![0.0_f64; height + 1];
            edt_1d(&col_in, &mut col_out, &mut v, &mut z);
            col_out
        })
        .collect();

    let mut out = vec![f64::INFINITY; pixel_count];
    for (x, col) in cols.into_iter().enumerate() {
        for (y, val) in col.into_iter().enumerate() {
            out[y * width + x] = val;
        }
    }
    out
}

/// Compute the half-pixel centered exact signed Euclidean distance field of a binary mask
/// (`0` = shadow, nonzero = lit) using the Felzenszwalb-Huttenlocher $O(W \cdot H)$ algorithm.
///
/// When `uv_mask` is provided, pixels outside the UV island (`uv_mask[i] == 0`) are excluded from
/// both lit and shadow seed sets and from `max_lit` / `max_shadow`, preventing exterior UV gutters
/// from creating artificial shadow walls along island borders.
#[must_use]
pub fn signed_distance_edt(mask: &[u8], width: usize, height: usize, uv_mask: Option<&[u8]>) -> FrameDistance {
    let pixel_count = width * height;
    let mut valid_count = 0_usize;
    let mut lit_count = 0_usize;
    let mut shadow_seeds = vec![false; pixel_count];
    let mut lit_seeds = vec![false; pixel_count];

    for i in 0..pixel_count {
        if let Some(island) = uv_mask
            && island[i] == 0
        {
            continue;
        }
        valid_count += 1;
        if mask[i] != 0 {
            lit_count += 1;
            lit_seeds[i] = true;
        } else {
            shadow_seeds[i] = true;
        }
    }

    if valid_count == 0 || lit_count == 0 {
        return FrameDistance::AllShadowed;
    }
    if lit_count == valid_count {
        return FrameDistance::AllLit;
    }

    let d2_to_shadow = edt_2d_sq(&shadow_seeds, width, height);
    let d2_to_lit = edt_2d_sq(&lit_seeds, width, height);

    let mut values = vec![0.0_f64; pixel_count];
    let mut max_lit = 0.0_f64;
    let mut max_shadow = 0.0_f64;
    for i in 0..pixel_count {
        if let Some(island) = uv_mask
            && island[i] == 0
        {
            continue;
        }
        if mask[i] != 0 {
            let d = d2_to_shadow[i].sqrt() - 0.5;
            max_lit = max_lit.max(d);
            values[i] = d;
        } else {
            let d = d2_to_lit[i].sqrt() - 0.5;
            max_shadow = max_shadow.max(d);
            values[i] = -d;
        }
    }
    FrameDistance::Signed {
        values,
        max_lit,
        max_shadow,
    }
}

fn validate_inputs(
    masks: &[&[u8]],
    width: u32,
    height: u32,
    thresholds: &[f64],
    uv_mask: Option<&[u8]>,
) -> Result<usize, String> {
    if width == 0 || height == 0 {
        return Err("width and height must be positive".into());
    }
    if masks.len() < 2 {
        return Err(format!("expected at least 2 binary masks, got {}", masks.len()));
    }
    if thresholds.len() != masks.len() {
        return Err(format!(
            "thresholds length ({}) must match mask count ({})",
            thresholds.len(),
            masks.len()
        ));
    }
    for (idx, &t) in thresholds.iter().enumerate() {
        if !t.is_finite() || !(0.0..=1.0).contains(&t) {
            return Err(format!("thresholds[{idx}]={t} must be finite and within [0, 1]"));
        }
        if idx > 0 && t <= thresholds[idx - 1] {
            return Err(format!(
                "thresholds must be strictly increasing; got thresholds[{}]={} >= thresholds[{idx}]={t}",
                idx - 1,
                thresholds[idx - 1]
            ));
        }
    }
    let pixel_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or_else(|| "image dimensions overflow".to_owned())?;
    for (idx, mask) in masks.iter().enumerate() {
        if mask.len() != pixel_count {
            return Err(format!(
                "masks[{idx}] length ({}) does not match width*height ({pixel_count})",
                mask.len()
            ));
        }
    }
    if let Some(island) = uv_mask
        && island.len() != pixel_count
    {
        return Err(format!(
            "uv_mask length ({}) does not match width*height ({pixel_count})",
            island.len()
        ));
    }
    Ok(pixel_count)
}

fn build_monotonic_masks(masks: &[&[u8]], pixel_count: usize, mode: MonotonicMode) -> Vec<Vec<u8>> {
    let n = masks.len();
    let mut out = vec![vec![0_u8; pixel_count]; n];
    match mode {
        MonotonicMode::FirstShadow => {
            for (dst, &src) in out[0].iter_mut().zip(masks[0]) {
                *dst = u8::from(src != 0);
            }
            for k in 1..n {
                let (prev, curr) = out.split_at_mut(k);
                let prev_row = &prev[k - 1];
                let curr_row = &mut curr[0];
                let src_row = masks[k];
                for i in 0..pixel_count {
                    curr_row[i] = u8::from(prev_row[i] != 0 && src_row[i] != 0);
                }
            }
        }
        MonotonicMode::LastLit => {
            for (dst, &src) in out[n - 1].iter_mut().zip(masks[n - 1]) {
                *dst = u8::from(src != 0);
            }
            for k in (0..n - 1).rev() {
                let (head, tail) = out.split_at_mut(k + 1);
                let curr_row = &mut head[k];
                let next_row = &tail[0];
                let src_row = masks[k];
                for i in 0..pixel_count {
                    curr_row[i] = u8::from(next_row[i] != 0 || src_row[i] != 0);
                }
            }
        }
    }
    out
}

struct MonotonicityStats {
    total_pixels: usize,
    monotonic_pixels: usize,
    non_monotonic_pixels: usize,
    flip_count: usize,
    max_flips_per_pixel: usize,
}

fn measure_monotonicity(masks: &[&[u8]], pixel_count: usize, uv_mask: Option<&[u8]>) -> MonotonicityStats {
    let mut stats = MonotonicityStats {
        total_pixels: 0,
        monotonic_pixels: 0,
        non_monotonic_pixels: 0,
        flip_count: 0,
        max_flips_per_pixel: 0,
    };
    for i in 0..pixel_count {
        if let Some(island) = uv_mask
            && island[i] == 0
        {
            continue;
        }
        stats.total_pixels += 1;
        let mut prev = masks[0][i] != 0;
        let mut rises = 0_usize;
        let mut falls = 0_usize;
        for frame in &masks[1..] {
            let cur = frame[i] != 0;
            if cur && !prev {
                rises += 1;
            } else if !cur && prev {
                falls += 1;
            }
            prev = cur;
        }
        stats.max_flips_per_pixel = stats.max_flips_per_pixel.max(rises + falls);
        if rises == 0 {
            stats.monotonic_pixels += 1;
        } else {
            stats.non_monotonic_pixels += 1;
            stats.flip_count += rises;
        }
    }
    stats
}

fn interval_alpha(a: &FrameDistance, b: &FrameDistance, pixel: usize) -> f64 {
    match (a, b) {
        (FrameDistance::Signed { values: a_vals, .. }, FrameDistance::Signed { values: b_vals, .. }) => {
            let da = a_vals[pixel].max(0.0);
            let db = (-b_vals[pixel]).max(0.0);
            if da + db > 0.0 { da / (da + db) } else { 0.5 }
        }
        (
            FrameDistance::AllLit,
            FrameDistance::Signed {
                values: b_vals,
                max_shadow,
                ..
            },
        ) => {
            let db = (-b_vals[pixel]).max(0.0);
            1.0 - db / (max_shadow + 0.5)
        }
        (
            FrameDistance::Signed {
                values: a_vals,
                max_lit,
                ..
            },
            FrameDistance::AllShadowed,
        ) => {
            let da = a_vals[pixel].max(0.0);
            da / (max_lit + 0.5)
        }
        _ => 0.5,
    }
}

/// Bake a linear `[0, 1]` monotonic threshold map from an ordered sequence of binary sweep masks
/// (`0` = shadowed, nonzero = lit) and strictly increasing sweep thresholds in `[0, 1]`.
///
/// Returns `(pixels, report)` where `pixels` is row-major `(height * width)` float32 in `[0, 1]`.
pub fn bake_threshold_map(
    masks: &[&[u8]],
    width: u32,
    height: u32,
    thresholds: &[f64],
    mode: MonotonicMode,
    uv_mask: Option<&[u8]>,
    bleed_radius: u32,
) -> Result<(Vec<f32>, ThresholdMapReport), String> {
    let pixel_count = validate_inputs(masks, width, height, thresholds, uv_mask)?;
    let frame_count = masks.len();
    let stats = measure_monotonicity(masks, pixel_count, uv_mask);

    let mono_masks = build_monotonic_masks(masks, pixel_count, mode);
    let sdfs: Vec<FrameDistance> = mono_masks
        .par_iter()
        .map(|m| signed_distance_edt(m, width as usize, height as usize, uv_mask))
        .collect();

    let mut out = vec![0.0_f32; pixel_count];
    let mut always_lit_pixels = 0_usize;
    let mut always_shadowed_pixels = 0_usize;
    let mut transition_pixels = 0_usize;

    for (i, slot) in out.iter_mut().enumerate() {
        if let Some(island) = uv_mask
            && island[i] == 0
        {
            *slot = 0.0;
            continue;
        }
        if mono_masks[frame_count - 1][i] != 0 {
            *slot = 1.0;
            always_lit_pixels += 1;
            continue;
        }
        if mono_masks[0][i] == 0 {
            *slot = 0.0;
            always_shadowed_pixels += 1;
            continue;
        }
        // Unique transition index k where mono_masks[k][i] == 1 and mono_masks[k + 1][i] == 0.
        let mut k = 0_usize;
        while k + 1 < frame_count && mono_masks[k + 1][i] != 0 {
            k += 1;
        }
        let alpha = interval_alpha(&sdfs[k], &sdfs[k + 1], i).clamp(0.0, 1.0);
        let t = alpha.mul_add(thresholds[k + 1] - thresholds[k], thresholds[k]);
        #[allow(clippy::cast_possible_truncation)]
        {
            *slot = t.clamp(0.0, 1.0) as f32;
        }
        transition_pixels += 1;
    }

    if let Some(island) = uv_mask
        && bleed_radius > 0
    {
        out = uv_raster::uv_bleed(&out, 1, island, width, height, bleed_radius);
    }

    let non_monotonic_ratio = if stats.total_pixels > 0 {
        usize_to_f64(stats.non_monotonic_pixels) / usize_to_f64(stats.total_pixels)
    } else {
        0.0
    };

    let report = ThresholdMapReport {
        width,
        height,
        frame_count,
        thresholds: thresholds.to_vec(),
        monotonic_mode: mode.as_str().to_owned(),
        total_pixels: stats.total_pixels,
        monotonic_pixels: stats.monotonic_pixels,
        non_monotonic_pixels: stats.non_monotonic_pixels,
        non_monotonic_ratio,
        flip_count: stats.flip_count,
        max_flips_per_pixel: stats.max_flips_per_pixel,
        always_lit_pixels,
        always_shadowed_pixels,
        transition_pixels,
    };
    Ok((out, report))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_edt_matches_half_plane_and_danielsson_triple_junction() {
        let (w, h) = (32, 32);
        let split = 12;
        let mut half_plane = vec![0_u8; w * h];
        for y in 0..h {
            for x in 0..split {
                half_plane[y * w + x] = 255;
            }
        }
        let FrameDistance::Signed { values, .. } = signed_distance_edt(&half_plane, w, h, None) else {
            panic!("expected signed field");
        };
        for y in 0..h {
            for x in 0..w {
                let expected = (usize_to_f64(split) - 0.5) - usize_to_f64(x);
                assert!(
                    (values[y * w + x] - expected).abs() < 1e-12,
                    "at ({x},{y}): got {}, expected {expected}",
                    values[y * w + x]
                );
            }
        }

        // Brute-force exact Euclidean verification on a sparse multi-seed pattern (including Voronoi triple junctions).
        let seeds = [(3_usize, 5_usize), (19, 2), (11, 24), (27, 21), (15, 13)];
        let mut dots = vec![0_u8; w * h];
        for &(sx, sy) in &seeds {
            dots[sy * w + sx] = 255;
        }
        let FrameDistance::Signed { values, .. } = signed_distance_edt(&dots, w, h, None) else {
            panic!("expected signed field");
        };
        for y in 0..h {
            for x in 0..w {
                if seeds.contains(&(x, y)) {
                    assert!((values[y * w + x] - 0.5).abs() < 1e-12);
                    continue;
                }
                let exact = seeds
                    .iter()
                    .map(|&(sx, sy)| (usize_to_f64(x) - usize_to_f64(sx)).hypot(usize_to_f64(y) - usize_to_f64(sy)))
                    .fold(f64::INFINITY, f64::min)
                    - 0.5;
                assert!(
                    (values[y * w + x] + exact).abs() < 1e-12,
                    "exact EDT mismatch at ({x},{y}): got {}, expected {}",
                    values[y * w + x],
                    -exact
                );
            }
        }
    }

    #[test]
    fn uv_mask_isolates_exterior_gutter_from_interior_distances() {
        // 32x32 texture with a 16x16 UV island at [8..24, 8..24]. Exterior gutter is 0 in all frames.
        let (w, h) = (32_u32, 32_u32);
        let n = (w * h) as usize;
        let mut island = vec![0_u8; n];
        for y in 8..24_usize {
            for x in 8..24_usize {
                island[y * w as usize + x] = 255;
            }
        }

        // Frame 0: entire island lit (gutter = 0). Frame 1: left half lit [8..16], right half shadowed [16..24].
        // Frame 2: entire island shadowed.
        let f0 = island.clone();
        let mut f1 = vec![0_u8; n];
        for y in 8..24_usize {
            for x in 8..16_usize {
                f1[y * w as usize + x] = 255;
            }
        }
        let f2 = vec![0_u8; n];

        let thresholds = [0.0, 0.5, 1.0];
        let refs = [f0.as_slice(), f1.as_slice(), f2.as_slice()];
        let (baked, report) =
            bake_threshold_map(&refs, w, h, &thresholds, MonotonicMode::FirstShadow, Some(&island), 0)
                .expect("masked bake");

        assert_eq!(report.total_pixels, 16 * 16);
        assert_eq!(report.non_monotonic_pixels, 0);

        // Because exterior gutters are excluded from EDT seeds, every row y in [8..24] must be 100% identical
        // (zero border warping at y=8 and y=23, and zero left/right gutter shadow-wall artifacts at x=8 and x=23).
        let mid_row: Vec<f32> = (8..24_usize).map(|x| baked[16 * w as usize + x]).collect();
        for y in 8..24_usize {
            let row: Vec<f32> = (8..24_usize).map(|x| baked[y * w as usize + x]).collect();
            assert_eq!(row, mid_row, "row y={y} was warped by exterior UV gutter");
        }
        // Strictly decreasing left-to-right across the island from x=8 (deepest lit) to x=23 (deepest shadow).
        for i in 1..mid_row.len() {
            assert!(
                mid_row[i - 1] > mid_row[i],
                "expected strict decrease across island at offset {i}: {mid_row:?}"
            );
        }
    }

    #[test]
    fn linear_moving_edge_bakes_exact_analytical_threshold_and_reconstructs_keyframes() {
        let (w, h) = (64_u32, 16_u32);
        let thresholds = [0.0, 0.25, 0.5, 0.75, 1.0];
        let splits = [64_usize, 48, 32, 16, 0];
        let masks: Vec<Vec<u8>> = splits
            .iter()
            .map(|&s| {
                let mut m = vec![0_u8; (w * h) as usize];
                for y in 0..h as usize {
                    for x in 0..s {
                        m[y * w as usize + x] = 255;
                    }
                }
                m
            })
            .collect();
        let refs: Vec<&[u8]> = masks.iter().map(Vec::as_slice).collect();
        let (baked, report) =
            bake_threshold_map(&refs, w, h, &thresholds, MonotonicMode::FirstShadow, None, 0).expect("bake");

        assert_eq!(report.non_monotonic_pixels, 0);
        assert_eq!(report.flip_count, 0);
        assert_eq!(report.monotonic_pixels, (w * h) as usize);

        for x in 16..48_usize {
            let got = f64::from(baked[8 * w as usize + x]);
            let expected = (63.5 - usize_to_f64(x)) / 64.0;
            assert!((got - expected).abs() < 1e-5, "x={x}: got {got}, expected {expected}");
        }
        for x in 1..w as usize {
            assert!(
                baked[8 * w as usize + x - 1] > baked[8 * w as usize + x],
                "expected strict decrease at x={x}: {} vs {}",
                baked[8 * w as usize + x - 1],
                baked[8 * w as usize + x]
            );
        }
        for (&t, mask) in thresholds[1..4].iter().zip(&masks[1..4]) {
            for (idx, (&val, &m)) in baked.iter().zip(mask).enumerate() {
                let lit = f64::from(val) > t;
                assert_eq!(lit, m != 0, "mismatch at threshold {t}, pixel {idx}");
            }
        }
    }

    #[test]
    fn non_monotonic_pixels_are_diagnosed_and_repaired() {
        let (w, h) = (8_u32, 4_u32);
        let n = (w * h) as usize;
        let mut f0 = vec![255_u8; n];
        let mut f1 = vec![255_u8; n];
        let mut f2 = vec![0_u8; n];
        let mut f3 = vec![0_u8; n];
        f1[0] = 0;
        f2[0] = 255;
        f0[1] = 0;
        f1[1] = 255;
        f2[1] = 0;
        f3[1] = 255;

        let thresholds = [0.0, 1.0 / 3.0, 2.0 / 3.0, 1.0];
        let refs = [f0.as_slice(), f1.as_slice(), f2.as_slice(), f3.as_slice()];

        let (first_map, first_rep) =
            bake_threshold_map(&refs, w, h, &thresholds, MonotonicMode::FirstShadow, None, 0).expect("first_shadow");
        assert_eq!(first_rep.non_monotonic_pixels, 2);
        assert_eq!(first_rep.flip_count, 3);
        assert_eq!(first_rep.max_flips_per_pixel, 3);
        assert!(f64::from(first_map[0]) < thresholds[1]);
        assert_eq!(first_map[1], 0.0);

        let (last_map, last_rep) =
            bake_threshold_map(&refs, w, h, &thresholds, MonotonicMode::LastLit, None, 0).expect("last_lit");
        assert_eq!(last_rep.non_monotonic_pixels, 2);
        assert_eq!(last_rep.flip_count, 3);
        assert!(f64::from(last_map[0]) > thresholds[2]);
        assert_eq!(last_map[1], 1.0);
    }
}
