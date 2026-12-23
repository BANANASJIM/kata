//! Island orientation alignment, 64-bit `BitImage` exact-shape concave packing, and standalone `uv_pack`.

use super::{
    AREA_EPS, IslandMesh, MAX_MARGIN, PolyMesh, compute_min_border_px, compute_region_texel_density,
    extract_uv_islands, is_flipped_area, tri_signed_area_2d, validate_poly_mesh,
};
use serde::Serialize;
use std::collections::BTreeMap;
use std::f64::consts::PI;

pub const DEFAULT_PACK_GRID: usize = 512;
pub const MIN_PACK_GRID: usize = 64;
pub const MAX_PACK_GRID: usize = 2048;
const PACK_BINARY_STEPS: usize = 11;
const MIN_BORDER_REF_RES: u32 = 2048;
const UDIM_COLUMNS: usize = 10;

/// Allowed island rotation set during concave atlas packing.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PackRotation {
    None,
    #[default]
    Cardinal,
    Free,
}

impl PackRotation {
    fn angles_rad(self) -> Vec<f64> {
        match self {
            Self::None => vec![0.0],
            Self::Cardinal => vec![0.0, 0.5 * PI, PI, 1.5 * PI],
            Self::Free => (0..16).map(|k| f64::from(k) * (2.0 * PI / 16.0)).collect(),
        }
    }
}

/// Pre-packing island orientation policy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum PackAlign {
    UprightY,
    #[default]
    MinBbox,
    Keep,
}

/// Configuration for standalone [`uv_pack`].
#[derive(Clone, Debug)]
pub struct UvPackOptions {
    pub margin: f32,
    pub rotation: PackRotation,
    pub align: PackAlign,
    pub target_texel_density: Option<f64>,
    pub grid_size: usize,
    pub udim: bool,
    pub region_weights: BTreeMap<String, f64>,
}

impl Default for UvPackOptions {
    fn default() -> Self {
        Self {
            margin: 0.004,
            rotation: PackRotation::Cardinal,
            align: PackAlign::Keep,
            target_texel_density: None,
            grid_size: DEFAULT_PACK_GRID,
            udim: false,
            region_weights: BTreeMap::new(),
        }
    }
}

/// Quality metrics and diagnostics returned by [`uv_pack`].
#[derive(Clone, Debug, Serialize)]
pub struct UvPackReport {
    pub islands: usize,
    pub utilization: f64,
    pub flipped_triangles: usize,
    pub udim_tiles: usize,
    pub texel_density_by_region: BTreeMap<String, f64>,
    pub min_border_px: f64,
    pub warnings: Vec<String>,
}

/// Per-corner UV coordinates and quality report produced by [`uv_pack`].
#[derive(Clone, Debug)]
pub struct UvPackOutput {
    pub corner_uvs: Vec<[f32; 2]>,
    pub report: UvPackReport,
}

pub(super) fn validate_grid_size(grid_size: usize) -> Result<usize, String> {
    if !(MIN_PACK_GRID..=MAX_PACK_GRID).contains(&grid_size) {
        return Err(format!(
            "grid_size must be in [{MIN_PACK_GRID}, {MAX_PACK_GRID}], got {grid_size}"
        ));
    }
    Ok(grid_size)
}

#[derive(Clone)]
struct BitMask {
    width: usize,
    height: usize,
    words_per_row: usize,
    bits: Vec<u64>,
}

impl BitMask {
    fn new(width: usize, height: usize) -> Self {
        let words_per_row = width.div_ceil(64).max(1);
        Self {
            width,
            height,
            words_per_row,
            bits: vec![0_u64; height * words_per_row],
        }
    }

    #[inline]
    fn set(&mut self, x: usize, y: usize) {
        self.bits[y * self.words_per_row + (x >> 6)] |= 1_u64 << (x & 63);
    }

    #[inline]
    fn row(&self, y: usize) -> &[u64] {
        let start = y * self.words_per_row;
        &self.bits[start..start + self.words_per_row]
    }

    fn rasterize_conservative(uvs: &[[f64; 2]], triangles: &[[u32; 3]], scale: f64, grid_size: usize) -> Option<Self> {
        #[allow(clippy::cast_precision_loss)]
        let grid_f = grid_size as f64;
        let factor = scale * grid_f;
        let mut max_x = 0.0_f64;
        let mut max_y = 0.0_f64;
        let scaled: Vec<[f64; 2]> = uvs
            .iter()
            .map(|&[u, v]| {
                let x = u * factor;
                let y = v * factor;
                max_x = max_x.max(x);
                max_y = max_y.max(y);
                [x, y]
            })
            .collect();

        if !max_x.is_finite() || !max_y.is_finite() {
            return None;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let width = (max_x.ceil() as usize).max(1);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let height = (max_y.ceil() as usize).max(1);
        if width > grid_size || height > grid_size {
            return None;
        }

        let mut mask = Self::new(width, height);
        for &tri in triangles {
            let p0 = scaled[tri[0] as usize];
            let mut p1 = scaled[tri[1] as usize];
            let mut p2 = scaled[tri[2] as usize];
            let signed = (p1[0] - p0[0]).mul_add(p2[1] - p0[1], -(p1[1] - p0[1]) * (p2[0] - p0[0]));
            if signed < 0.0 {
                std::mem::swap(&mut p1, &mut p2);
            }
            let lo_x = p0[0].min(p1[0]).min(p2[0]).floor().max(0.0);
            let lo_y = p0[1].min(p1[1]).min(p2[1]).floor().max(0.0);
            #[allow(clippy::cast_precision_loss)]
            let hi_x = p0[0].max(p1[0]).max(p2[0]).floor().min((width - 1) as f64);
            #[allow(clippy::cast_precision_loss)]
            let hi_y = p0[1].max(p1[1]).max(p2[1]).floor().min((height - 1) as f64);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let (x0, y0, x1, y1) = (lo_x as usize, lo_y as usize, hi_x as usize, hi_y as usize);

            let edges = [(p0, p1), (p1, p2), (p2, p0)];
            let normals = edges.map(|(a, b)| [-(b[1] - a[1]), b[0] - a[0]]);
            for cell_y in y0..=y1 {
                #[allow(clippy::cast_precision_loss)]
                let cy0 = cell_y as f64;
                let cy1 = cy0 + 1.0;
                for cell_x in x0..=x1 {
                    #[allow(clippy::cast_precision_loss)]
                    let cx0 = cell_x as f64;
                    let cx1 = cx0 + 1.0;
                    let mut inside = true;
                    for k in 0..3 {
                        let n = normals[k];
                        let a = edges[k].0;
                        let sx = if n[0] >= 0.0 { cx1 } else { cx0 };
                        let sy = if n[1] >= 0.0 { cy1 } else { cy0 };
                        if n[0].mul_add(sx - a[0], n[1] * (sy - a[1])) < -1e-9 {
                            inside = false;
                            break;
                        }
                    }
                    if inside {
                        mask.set(cell_x, cell_y);
                    }
                }
            }
        }
        Some(mask)
    }
}

struct BitCanvas {
    grid_size: usize,
    words: usize,
    last_word_mask: u64,
    rows: Vec<u64>,
}

impl BitCanvas {
    fn new(grid_size: usize) -> Self {
        let words = grid_size.div_ceil(64).max(1);
        let rem = grid_size & 63;
        let last_word_mask = if rem == 0 { u64::MAX } else { (1_u64 << rem) - 1 };
        Self {
            grid_size,
            words,
            last_word_mask,
            rows: vec![0_u64; grid_size * words],
        }
    }

    #[inline]
    fn row_slice(&self, y: usize) -> &[u64] {
        let start = y * self.words;
        &self.rows[start..start + self.words]
    }

    #[inline]
    fn row_slice_mut(&mut self, y: usize) -> &mut [u64] {
        let start = y * self.words;
        &mut self.rows[start..start + self.words]
    }

    #[inline]
    fn overlaps(&self, mask: &BitMask, ox: usize, oy: usize) -> bool {
        let word_shift = ox >> 6;
        let bit_shift = ox & 63;
        for r in 0..mask.height {
            let canvas_row = self.row_slice(oy + r);
            let mask_row = mask.row(r);
            for (w, &bits) in mask_row.iter().enumerate() {
                if bits == 0 {
                    continue;
                }
                let dst = word_shift + w;
                if (canvas_row[dst] & (bits << bit_shift)) != 0 {
                    return true;
                }
                if bit_shift > 0 && dst + 1 < self.words && (canvas_row[dst + 1] & (bits >> (64 - bit_shift))) != 0 {
                    return true;
                }
            }
        }
        false
    }

    fn blit_dilated(&mut self, mask: &BitMask, ox: usize, oy: usize, pad: usize) {
        let word_shift = ox >> 6;
        let bit_shift = ox & 63;
        let mut shifted_rows = vec![0_u64; mask.height * self.words];
        let mut scratch_left = vec![0_u64; self.words];
        let mut scratch_right = vec![0_u64; self.words];
        for r in 0..mask.height {
            let dst_row = &mut shifted_rows[r * self.words..(r + 1) * self.words];
            for (w, &bits) in mask.row(r).iter().enumerate() {
                if bits == 0 {
                    continue;
                }
                let dst = word_shift + w;
                if dst < self.words {
                    dst_row[dst] |= bits << bit_shift;
                }
                if bit_shift > 0 && dst + 1 < self.words {
                    dst_row[dst + 1] |= bits >> (64 - bit_shift);
                }
            }
            if pad > 0 {
                dilate_row_horizontal(
                    dst_row,
                    pad,
                    self.grid_size,
                    self.last_word_mask,
                    &mut scratch_left,
                    &mut scratch_right,
                );
            }
        }
        for r in 0..mask.height {
            let dilated_row = &shifted_rows[r * self.words..(r + 1) * self.words];
            let cy = oy + r;
            let y_lo = cy.saturating_sub(pad);
            let y_hi = (cy + pad).min(self.grid_size - 1);
            for y in y_lo..=y_hi {
                let canvas_row = self.row_slice_mut(y);
                for (dst, &src) in canvas_row.iter_mut().zip(dilated_row.iter()) {
                    *dst |= src;
                }
            }
        }
    }
}

fn shift_row_left(row: &[u64], shift: usize, grid_size: usize, last_word_mask: u64, out: &mut [u64]) {
    out.fill(0);
    if shift >= grid_size {
        return;
    }
    let words = row.len();
    let word_shift = shift >> 6;
    let bit_shift = shift & 63;
    for (w, &bits) in row.iter().enumerate() {
        if w + word_shift < words {
            out[w + word_shift] |= bits << bit_shift;
        }
        if bit_shift > 0 && w + word_shift + 1 < words {
            out[w + word_shift + 1] |= bits >> (64 - bit_shift);
        }
    }
    if let Some(last) = out.last_mut() {
        *last &= last_word_mask;
    }
}

fn shift_row_right(row: &[u64], shift: usize, grid_size: usize, out: &mut [u64]) {
    out.fill(0);
    if shift >= grid_size {
        return;
    }
    let words = row.len();
    let word_shift = shift >> 6;
    let bit_shift = shift & 63;
    for w in word_shift..words {
        let dst = w - word_shift;
        out[dst] |= row[w] >> bit_shift;
        if bit_shift > 0 && w + 1 < words {
            out[dst] |= row[w + 1] << (64 - bit_shift);
        }
    }
}

fn dilate_row_horizontal(
    row: &mut [u64],
    pad: usize,
    grid_size: usize,
    last_word_mask: u64,
    left: &mut [u64],
    right: &mut [u64],
) {
    let mut step = 1;
    let mut remaining = pad;
    while remaining > 0 {
        let delta = step.min(remaining);
        shift_row_left(row, delta, grid_size, last_word_mask, left);
        shift_row_right(row, delta, grid_size, right);
        for ((dst, &l), &r) in row.iter_mut().zip(left.iter()).zip(right.iter()) {
            *dst |= l | r;
        }
        remaining -= delta;
        step <<= 1;
    }
}

fn convex_hull_2d(points: &[[f64; 2]]) -> Vec<[f64; 2]> {
    let mut pts = points.to_vec();
    pts.sort_by(|a, b| a[0].total_cmp(&b[0]).then_with(|| a[1].total_cmp(&b[1])));
    pts.dedup_by(|a, b| (a[0] - b[0]).abs() <= 1e-12 && (a[1] - b[1]).abs() <= 1e-12);
    if pts.len() <= 2 {
        return pts;
    }
    let cross =
        |o: [f64; 2], a: [f64; 2], b: [f64; 2]| (a[0] - o[0]).mul_add(b[1] - o[1], -(a[1] - o[1]) * (b[0] - o[0]));
    let mut lower: Vec<[f64; 2]> = Vec::new();
    for p in &pts {
        while lower.len() >= 2 && cross(lower[lower.len() - 2], lower[lower.len() - 1], *p) <= 0.0 {
            lower.pop();
        }
        lower.push(*p);
    }
    let mut upper: Vec<[f64; 2]> = Vec::new();
    for p in pts.iter().rev() {
        while upper.len() >= 2 && cross(upper[upper.len() - 2], upper[upper.len() - 1], *p) <= 0.0 {
            upper.pop();
        }
        upper.push(*p);
    }
    lower.pop();
    upper.pop();
    lower.extend(upper);
    lower
}

/// Aligns an island to its minimum-area enclosing rectangle (horizontal major side).
pub(super) fn align_min_area_bbox(uvs: &mut [[f64; 2]]) {
    let hull = convex_hull_2d(uvs);
    if hull.len() < 3 {
        return;
    }
    let mut best_area = f64::INFINITY;
    let mut best_angle = 0.0_f64;
    for i in 0..hull.len() {
        let p_start = hull[i];
        let p_end = hull[(i + 1) % hull.len()];
        let dx = p_end[0] - p_start[0];
        let dy = p_end[1] - p_start[1];
        if dx.hypot(dy) <= 1e-12 {
            continue;
        }
        let angle = -dy.atan2(dx);
        let cos_a = angle.cos();
        let sin_a = angle.sin();
        let (mut min_u, mut max_u) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut min_v, mut max_v) = (f64::INFINITY, f64::NEG_INFINITY);
        for &pt in &hull {
            let ru = cos_a.mul_add(pt[0], -sin_a * pt[1]);
            let rv = sin_a.mul_add(pt[0], cos_a * pt[1]);
            min_u = min_u.min(ru);
            max_u = max_u.max(ru);
            min_v = min_v.min(rv);
            max_v = max_v.max(rv);
        }
        let width = max_u - min_u;
        let height = max_v - min_v;
        let area = width * height;
        if area + 1e-12 < best_area {
            best_area = area;
            best_angle = if height > width {
                0.5_f64.mul_add(PI, angle)
            } else {
                angle
            };
        }
    }
    rotate_uvs_in_place(uvs, best_angle);
}

fn rotate_uvs_in_place(uvs: &mut [[f64; 2]], angle: f64) {
    let c = angle.cos();
    let s = angle.sin();
    for p in uvs.iter_mut() {
        let u = p[0];
        let v = p[1];
        p[0] = c.mul_add(u, -s * v);
        p[1] = s.mul_add(u, c * v);
    }
}

/// Rotates an island in UV space (preserving winding) so its area-weighted 3D `+Y` gradient points along `-V`
/// (canonical top-left V-down UV orientation).
pub(super) fn align_island_upright_y(isl: &mut IslandMesh) {
    let mut sum_u = 0.0_f64;
    let mut sum_v = 0.0_f64;
    for &tri in &isl.triangles {
        let p0 = isl.positions[tri[0] as usize];
        let p1 = isl.positions[tri[1] as usize];
        let p2 = isl.positions[tri[2] as usize];
        let a3 = super::tri_area_3d(&isl.positions, tri);
        if a3 <= AREA_EPS {
            continue;
        }
        let uv0 = isl.uvs[tri[0] as usize];
        let uv1 = isl.uvs[tri[1] as usize];
        let uv2 = isl.uvs[tri[2] as usize];
        let du1 = uv1[0] - uv0[0];
        let dv1 = uv1[1] - uv0[1];
        let du2 = uv2[0] - uv0[0];
        let dv2 = uv2[1] - uv0[1];
        let det = du1.mul_add(dv2, -dv1 * du2);
        if det.abs() <= AREA_EPS {
            continue;
        }
        let dy1 = p1[1] - p0[1];
        let dy2 = p2[1] - p0[1];
        let gu = dy1.mul_add(dv2, -dy2 * dv1) / det;
        let gv = du1.mul_add(dy2, -du2 * dy1) / det;
        let len = gu.hypot(gv);
        if len > 1e-12 && len.is_finite() {
            sum_u = a3.mul_add(gu, sum_u);
            sum_v = a3.mul_add(gv, sum_v);
        }
    }
    if sum_u.hypot(sum_v) > 1e-12 {
        let angle = (-0.5_f64).mul_add(PI, -sum_v.atan2(sum_u));
        rotate_uvs_in_place(&mut isl.uvs, angle);
    }
}

pub(super) fn apply_alignment(isl: &mut IslandMesh, align: PackAlign) {
    match align {
        PackAlign::UprightY => align_island_upright_y(isl),
        PackAlign::MinBbox => align_min_area_bbox(&mut isl.uvs),
        PackAlign::Keep => {}
    }
}

fn rotate_and_shift_uvs(uvs: &[[f64; 2]], angle: f64) -> (Vec<[f64; 2]>, [f64; 2]) {
    let c = angle.cos();
    let s = angle.sin();
    let mut min_u = f64::INFINITY;
    let mut min_v = f64::INFINITY;
    let mut max_u = f64::NEG_INFINITY;
    let mut max_v = f64::NEG_INFINITY;
    let mut out: Vec<[f64; 2]> = uvs
        .iter()
        .map(|&[u, v]| {
            let ru = c.mul_add(u, -s * v);
            let rv = s.mul_add(u, c * v);
            min_u = min_u.min(ru);
            min_v = min_v.min(rv);
            max_u = max_u.max(ru);
            max_v = max_v.max(rv);
            [ru, rv]
        })
        .collect();
    for p in &mut out {
        p[0] -= min_u;
        p[1] -= min_v;
    }
    (out, [max_u - min_u, max_v - min_v])
}

struct IslandPlacement {
    island_idx: usize,
    rotated_uvs: Vec<[f64; 2]>,
    tile_idx: usize,
    offset_x: usize,
    offset_y: usize,
}

struct IslandCandidate {
    uvs: Vec<[f64; 2]>,
    extent: [f64; 2],
}

fn place_on_canvas(
    canvas: &BitCanvas,
    occ_w: usize,
    occ_h: usize,
    tris: &[[u32; 3]],
    cands: &[IslandCandidate],
    scale: f64,
    border: usize,
) -> Option<(usize, usize, usize, BitMask)> {
    let grid_size = canvas.grid_size;
    let avail = grid_size - 2 * border;
    let stride_sum = (2 * grid_size + 1) as u64;
    let stride_max = stride_sum * (2 * grid_size + 1) as u64;
    let mut best_cost = u64::MAX;
    let mut best: Option<(usize, usize, usize, BitMask)> = None;

    for (ang_idx, cand) in cands.iter().enumerate() {
        let Some(mask) = BitMask::rasterize_conservative(&cand.uvs, tris, scale, grid_size) else {
            continue;
        };
        if mask.width > avail || mask.height > avail {
            continue;
        }
        let max_x = avail - mask.width;
        let max_y = avail - mask.height;
        let mut found_for_angle: Option<(usize, usize)> = None;
        for y in 0..=max_y {
            let new_h = occ_h.max(y + mask.height);
            let min_cost_y = (occ_w.max(new_h) as u64) * stride_max + ((occ_w + new_h) as u64) * stride_sum + y as u64;
            if min_cost_y >= best_cost {
                break;
            }
            for x in 0..=max_x {
                let new_w = occ_w.max(x + mask.width);
                let cost =
                    (new_w.max(new_h) as u64) * stride_max + ((new_w + new_h) as u64) * stride_sum + (y + x) as u64;
                if cost >= best_cost {
                    break;
                }
                if !canvas.overlaps(&mask, border + x, border + y) {
                    best_cost = cost;
                    found_for_angle = Some((x, y));
                    break;
                }
            }
        }
        if let Some((bx, by)) = found_for_angle {
            best = Some((ang_idx, bx, by, mask));
        }
    }
    best
}

fn try_pack_single_tile(
    islands: &[IslandMesh],
    order: &[usize],
    candidates: &[Vec<IslandCandidate>],
    scale: f64,
    border: usize,
    pad: usize,
    grid_size: usize,
) -> Option<Vec<IslandPlacement>> {
    let mut canvas = BitCanvas::new(grid_size);
    let mut occ_w = 0_usize;
    let mut occ_h = 0_usize;
    let mut placements = Vec::with_capacity(islands.len());

    for &idx in order {
        let (ang_idx, ox, oy, mask) = place_on_canvas(
            &canvas,
            occ_w,
            occ_h,
            &islands[idx].triangles,
            &candidates[idx],
            scale,
            border,
        )?;
        canvas.blit_dilated(&mask, border + ox, border + oy, pad);
        occ_w = occ_w.max(ox + mask.width);
        occ_h = occ_h.max(oy + mask.height);
        placements.push(IslandPlacement {
            island_idx: idx,
            rotated_uvs: candidates[idx][ang_idx].uvs.clone(),
            tile_idx: 0,
            offset_x: border + ox,
            offset_y: border + oy,
        });
    }

    Some(placements)
}

fn pack_udim_tiles(
    islands: &[IslandMesh],
    order: &[usize],
    candidates: &[Vec<IslandCandidate>],
    scale: f64,
    border: usize,
    pad: usize,
    grid_size: usize,
) -> Result<(usize, Vec<IslandPlacement>), String> {
    let mut tiles: Vec<(BitCanvas, usize, usize)> = Vec::new();
    let mut placements = Vec::with_capacity(islands.len());

    for &idx in order {
        let mut chosen: Option<(usize, usize, usize, usize, BitMask)> = None;
        for (tile_idx, (canvas, occ_w, occ_h)) in tiles.iter().enumerate() {
            if let Some((ang_idx, ox, oy, mask)) = place_on_canvas(
                canvas,
                *occ_w,
                *occ_h,
                &islands[idx].triangles,
                &candidates[idx],
                scale,
                border,
            ) {
                chosen = Some((tile_idx, ang_idx, ox, oy, mask));
                break;
            }
        }
        let (tile_idx, ang_idx, ox, oy, mask) = if let Some(hit) = chosen {
            hit
        } else {
            let new_idx = tiles.len();
            let canvas = BitCanvas::new(grid_size);
            let Some((ang_idx, ox, oy, mask)) =
                place_on_canvas(&canvas, 0, 0, &islands[idx].triangles, &candidates[idx], scale, border)
            else {
                return Err(format!(
                    "island {idx} exceeds single UDIM tile capacity at the requested density; reduce target_texel_density or margin"
                ));
            };
            tiles.push((canvas, 0, 0));
            (new_idx, ang_idx, ox, oy, mask)
        };
        let (canvas, occ_w, occ_h) = &mut tiles[tile_idx];
        canvas.blit_dilated(&mask, border + ox, border + oy, pad);
        *occ_w = (*occ_w).max(ox + mask.width);
        *occ_h = (*occ_h).max(oy + mask.height);
        placements.push(IslandPlacement {
            island_idx: idx,
            rotated_uvs: candidates[idx][ang_idx].uvs.clone(),
            tile_idx,
            offset_x: border + ox,
            offset_y: border + oy,
        });
    }

    Ok((tiles.len().max(1), placements))
}

fn search_best_pack(
    islands: &[IslandMesh],
    order: &[usize],
    candidates: &[Vec<IslandCandidate>],
    s_hi: f64,
    border: usize,
    pad: usize,
    grid_size: usize,
) -> Result<(f64, Vec<IslandPlacement>), String> {
    if let Some(placed) = try_pack_single_tile(islands, order, candidates, s_hi, border, pad, grid_size) {
        return Ok((s_hi, placed));
    }
    let mut best_scale = s_hi * 0.5;
    let mut initial_placed = None;
    for _ in 0..24 {
        if let Some(placed) = try_pack_single_tile(islands, order, candidates, best_scale, border, pad, grid_size) {
            initial_placed = Some(placed);
            break;
        }
        best_scale *= 0.5;
    }
    let mut best_placements = initial_placed
        .ok_or_else(|| "failed to pack UV islands within [0, 1]^2; reduce margin or island count".to_owned())?;
    let mut hi = s_hi;
    for _ in 0..PACK_BINARY_STEPS {
        let mid = f64::midpoint(best_scale, hi);
        if let Some(placed) = try_pack_single_tile(islands, order, candidates, mid, border, pad, grid_size) {
            best_scale = mid;
            best_placements = placed;
        } else {
            hi = mid;
        }
    }
    Ok((best_scale, best_placements))
}

fn compute_grid_margins(margin: f32, grid_size: usize) -> Result<(usize, usize, f64), String> {
    #[allow(clippy::cast_precision_loss)]
    let grid_f = grid_size as f64;
    let margin_f = f64::from(margin);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let pad = if margin_f > 0.0 {
        (margin_f * grid_f).ceil().max(1.0) as usize
    } else {
        0
    };
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let border = if margin_f > 0.0 {
        (0.5 * margin_f * grid_f).ceil().max(1.0) as usize
    } else {
        0
    };
    if 2 * border >= grid_size {
        return Err("margin is too large for atlas packing".into());
    }
    #[allow(clippy::cast_precision_loss)]
    let avail_frac = ((grid_size - 2 * border) as f64) / grid_f;
    Ok((border, pad, avail_frac))
}

fn build_candidates_and_order(
    islands: &[IslandMesh],
    rotation: PackRotation,
) -> (Vec<Vec<IslandCandidate>>, Vec<usize>) {
    let angles = rotation.angles_rad();
    let candidates: Vec<Vec<IslandCandidate>> = islands
        .iter()
        .map(|isl| {
            angles
                .iter()
                .map(|&ang| {
                    let (uvs, extent) = rotate_and_shift_uvs(&isl.uvs, ang);
                    IslandCandidate { uvs, extent }
                })
                .collect()
        })
        .collect();
    let mut order: Vec<usize> = (0..islands.len()).collect();
    order.sort_by(|&a, &b| {
        islands[b]
            .area_2d
            .total_cmp(&islands[a].area_2d)
            .then_with(|| a.cmp(&b))
    });
    (candidates, order)
}

fn apply_placements(islands: &mut [IslandMesh], placements: Vec<IslandPlacement>, scale: f64, grid_size: usize) {
    #[allow(clippy::cast_precision_loss)]
    let grid_f = grid_size as f64;
    for placed in placements {
        #[allow(clippy::cast_precision_loss)]
        let ox = (placed.offset_x as f64) / grid_f;
        #[allow(clippy::cast_precision_loss)]
        let oy = (placed.offset_y as f64) / grid_f;
        #[allow(clippy::cast_precision_loss)]
        let tile_u = (placed.tile_idx % UDIM_COLUMNS) as f64;
        #[allow(clippy::cast_precision_loss)]
        let tile_v = (placed.tile_idx / UDIM_COLUMNS) as f64;
        let isl = &mut islands[placed.island_idx];
        isl.uvs = placed
            .rotated_uvs
            .into_iter()
            .map(|[u, v]| {
                let pu = tile_u + u.mul_add(scale, ox).clamp(0.0, 1.0);
                let pv = tile_v + v.mul_add(scale, oy).clamp(0.0, 1.0);
                [pu, pv]
            })
            .collect();
        isl.area_2d = isl
            .triangles
            .iter()
            .map(|&t| tri_signed_area_2d(&isl.uvs, t).abs())
            .sum::<f64>();
    }
}

fn max_single_tile_scale(islands: &[IslandMesh], candidates: &[Vec<IslandCandidate>], avail_frac: f64) -> f64 {
    let total_area_2d: f64 = islands.iter().map(|i| i.area_2d).sum();
    let mut s_hi = if total_area_2d > AREA_EPS {
        (avail_frac * avail_frac / total_area_2d).sqrt()
    } else {
        1.0
    };
    for cands in candidates {
        let min_side = cands
            .iter()
            .map(|c| c.extent[0].max(c.extent[1]))
            .fold(f64::INFINITY, f64::min);
        if min_side > 1e-12 {
            s_hi = s_hi.min(avail_frac / min_side);
        }
    }
    s_hi
}

fn max_per_island_tile_scale(candidates: &[Vec<IslandCandidate>], border: usize, grid_size: usize) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let safe_avail = (((grid_size - 2 * border) as f64) - 1e-6).max(1.0) / (grid_size as f64);
    let mut s_tile = 1.0_f64;
    for cands in candidates {
        let min_side = cands
            .iter()
            .map(|c| c.extent[0].max(c.extent[1]))
            .fold(f64::INFINITY, f64::min);
        if min_side > 1e-12 {
            s_tile = s_tile.min(safe_avail / min_side);
        }
    }
    s_tile
}

pub(super) fn pack_islands(
    islands: &mut [IslandMesh],
    margin: f32,
    rotation: PackRotation,
    grid_size: usize,
) -> Result<(), String> {
    let grid_size = validate_grid_size(grid_size)?;
    let (border, pad, avail_frac) = compute_grid_margins(margin, grid_size)?;
    let (candidates, order) = build_candidates_and_order(islands, rotation);

    let total_area_2d: f64 = islands.iter().map(|i| i.area_2d).sum();
    if total_area_2d <= AREA_EPS {
        return Err("islands have zero total UV area".into());
    }

    let s_hi = max_single_tile_scale(islands, &candidates, avail_frac);
    let (best_scale, best_placements) = search_best_pack(islands, &order, &candidates, s_hi, border, pad, grid_size)?;
    apply_placements(islands, best_placements, best_scale, grid_size);
    Ok(())
}

fn compute_face_weights(
    n_faces: usize,
    regions: &BTreeMap<String, Vec<bool>>,
    region_weights: &BTreeMap<String, f64>,
) -> Result<Vec<f64>, String> {
    for (name, &w) in region_weights {
        if !w.is_finite() || w <= 0.0 {
            return Err(format!("region weight for {name:?} must be finite and > 0, got {w}"));
        }
        if !regions.contains_key(name) {
            return Err(format!("unknown region {name:?} in region_weights"));
        }
    }
    let mut face_w = vec![1.0_f64; n_faces];
    let mut assigned = vec![false; n_faces];
    for (name, &w) in region_weights {
        let mask = &regions[name];
        for (f, &in_reg) in mask.iter().enumerate() {
            if in_reg {
                face_w[f] = if assigned[f] { face_w[f].max(w) } else { w };
                assigned[f] = true;
            }
        }
    }
    Ok(face_w)
}

fn rescale_islands_for_pack(
    islands: &mut [IslandMesh],
    poly: &PolyMesh<'_>,
    face_weights: &[f64],
    has_weights: bool,
    target_density: Option<f64>,
) -> Result<(), String> {
    let mut face_area_3d = vec![0.0_f64; poly.face_sizes.len()];
    for f in 0..poly.face_sizes.len() {
        let sz = poly.face_sizes[f] as usize;
        let start = poly.face_starts[f];
        let p0 = poly.positions[poly.corners[start] as usize];
        let a = glam::DVec3::new(f64::from(p0[0]), f64::from(p0[1]), f64::from(p0[2]));
        let mut area = 0.0_f64;
        for k in 1..(sz - 1) {
            let p1 = poly.positions[poly.corners[start + k] as usize];
            let p2 = poly.positions[poly.corners[start + k + 1] as usize];
            let b = glam::DVec3::new(f64::from(p1[0]), f64::from(p1[1]), f64::from(p1[2]));
            let c = glam::DVec3::new(f64::from(p2[0]), f64::from(p2[1]), f64::from(p2[2]));
            area = 0.5_f64.mul_add((b - a).cross(c - a).length(), area);
        }
        face_area_3d[f] = area;
    }

    let total_3d: f64 = islands.iter().map(|i| i.area_3d).sum();
    let total_2d: f64 = islands.iter().map(|i| i.area_2d).sum();
    let base_density = target_density.unwrap_or_else(|| {
        if total_3d > AREA_EPS && total_2d > AREA_EPS {
            (total_2d / total_3d).sqrt()
        } else {
            1.0
        }
    });

    if !has_weights && target_density.is_none() {
        return Ok(());
    }

    for (idx, isl) in islands.iter_mut().enumerate() {
        if isl.area_2d <= AREA_EPS {
            return Err(format!("island {idx} has zero UV area and cannot be rescaled"));
        }
        if isl.area_3d <= AREA_EPS {
            continue;
        }
        let weight = if has_weights {
            let mut w_sum = 0.0_f64;
            let mut a_sum = 0.0_f64;
            for &f in &isl.faces {
                w_sum = face_area_3d[f].mul_add(face_weights[f], w_sum);
                a_sum += face_area_3d[f];
            }
            if a_sum > AREA_EPS { w_sum / a_sum } else { 1.0 }
        } else {
            1.0
        };
        let desired_td = base_density * weight;
        let current_td = (isl.area_2d / isl.area_3d).sqrt();
        let factor = desired_td / current_td;
        for uv in &mut isl.uvs {
            uv[0] *= factor;
            uv[1] *= factor;
        }
        isl.area_2d *= factor * factor;
    }
    Ok(())
}

fn validate_pack_inputs(
    positions: &[[f32; 3]],
    face_sizes: &[u32],
    corners: &[u32],
    corner_uvs: &[[f32; 2]],
    regions: &BTreeMap<String, Vec<bool>>,
    options: &UvPackOptions,
) -> Result<(usize, Vec<usize>, Vec<f64>), String> {
    if !options.margin.is_finite() || !(0.0..MAX_MARGIN).contains(&options.margin) {
        return Err(format!(
            "margin must be finite and in [0.0, {MAX_MARGIN}), got {}",
            options.margin
        ));
    }
    if let Some(td) = options.target_texel_density
        && (!td.is_finite() || td <= 0.0)
    {
        return Err(format!("target_texel_density must be finite and > 0, got {td}"));
    }
    let grid_size = validate_grid_size(options.grid_size)?;
    let face_starts = validate_poly_mesh(positions, face_sizes, corners)?;
    if corner_uvs.len() != corners.len() {
        return Err(format!(
            "corner_uvs length ({}) does not match corner count ({})",
            corner_uvs.len(),
            corners.len()
        ));
    }
    for (idx, uv) in corner_uvs.iter().enumerate() {
        if !uv[0].is_finite() || !uv[1].is_finite() {
            return Err(format!("corner UV {idx} is non-finite"));
        }
    }
    for (name, mask) in regions {
        if mask.len() != face_sizes.len() {
            return Err(format!(
                "region {name:?} mask length ({}) does not match face count ({})",
                mask.len(),
                face_sizes.len()
            ));
        }
    }
    let face_weights = compute_face_weights(face_sizes.len(), regions, &options.region_weights)?;
    Ok((grid_size, face_starts, face_weights))
}

fn run_pack_layout(
    islands: &mut [IslandMesh],
    options: &UvPackOptions,
    grid_size: usize,
) -> Result<(usize, Vec<String>), String> {
    let (border, pad, avail_frac) = compute_grid_margins(options.margin, grid_size)?;
    let (candidates, order) = build_candidates_and_order(islands, options.rotation);
    let total_area_2d: f64 = islands.iter().map(|i| i.area_2d).sum();
    if total_area_2d <= AREA_EPS {
        return Err("islands have zero total UV area".into());
    }

    let mut warnings = Vec::new();
    let udim_tiles = if let Some(td) = options.target_texel_density {
        if options.udim {
            let (tiles, placements) = pack_udim_tiles(islands, &order, &candidates, 1.0, border, pad, grid_size)?;
            apply_placements(islands, placements, 1.0, grid_size);
            tiles
        } else if let Some(placements) = try_pack_single_tile(islands, &order, &candidates, 1.0, border, pad, grid_size)
        {
            apply_placements(islands, placements, 1.0, grid_size);
            1
        } else {
            let s_hi = max_single_tile_scale(islands, &candidates, avail_frac).min(1.0);
            let (best_scale, placements) =
                search_best_pack(islands, &order, &candidates, s_hi, border, pad, grid_size)?;
            warnings.push(format!(
                "target_texel_density={td:.4} exceeded single-tile capacity; scaled down by {best_scale:.4} (set udim=True to spill across UDIM tiles)"
            ));
            apply_placements(islands, placements, best_scale, grid_size);
            1
        }
    } else if options.udim {
        let s_tile = max_per_island_tile_scale(&candidates, border, grid_size);
        if try_pack_single_tile(islands, &order, &candidates, s_tile, border, pad, grid_size).is_none() {
            let (tiles, placements) = pack_udim_tiles(islands, &order, &candidates, s_tile, border, pad, grid_size)?;
            apply_placements(islands, placements, s_tile, grid_size);
            tiles
        } else {
            let s_hi = max_single_tile_scale(islands, &candidates, avail_frac);
            let (best_scale, placements) =
                search_best_pack(islands, &order, &candidates, s_hi, border, pad, grid_size)?;
            apply_placements(islands, placements, best_scale, grid_size);
            1
        }
    } else {
        let s_hi = max_single_tile_scale(islands, &candidates, avail_frac);
        let (best_scale, placements) = search_best_pack(islands, &order, &candidates, s_hi, border, pad, grid_size)?;
        apply_placements(islands, placements, best_scale, grid_size);
        1
    };
    Ok((udim_tiles, warnings))
}

/// Packs existing UV islands into `[0, 1]^2` (or multi-tile UDIM layout) with optional per-region density weights.
pub fn uv_pack(
    positions: &[[f32; 3]],
    face_sizes: &[u32],
    corners: &[u32],
    corner_uvs: &[[f32; 2]],
    regions: &BTreeMap<String, Vec<bool>>,
    options: &UvPackOptions,
) -> Result<UvPackOutput, String> {
    let (grid_size, face_starts, face_weights) =
        validate_pack_inputs(positions, face_sizes, corners, corner_uvs, regions, options)?;

    let poly = PolyMesh {
        positions,
        face_sizes,
        face_starts: &face_starts,
        corners,
    };
    let (mut islands, corner_map) = extract_uv_islands(&poly, corner_uvs, None);
    if islands.is_empty() {
        return Err("mesh has no UV islands to pack".into());
    }

    for isl in &mut islands {
        apply_alignment(isl, options.align);
    }

    rescale_islands_for_pack(
        &mut islands,
        &poly,
        &face_weights,
        !options.region_weights.is_empty(),
        options.target_texel_density,
    )?;

    let (udim_tiles, warnings) = run_pack_layout(&mut islands, options, grid_size)?;

    let mut flipped_triangles = 0_usize;
    let mut total_area = 0.0_f64;
    for isl in &mut islands {
        for uv in &mut isl.uvs {
            #[allow(clippy::cast_possible_truncation)]
            let u = uv[0] as f32;
            #[allow(clippy::cast_possible_truncation)]
            let v = uv[1] as f32;
            *uv = [f64::from(u), f64::from(v)];
        }
        for &tri in &isl.triangles {
            let a2 = tri_signed_area_2d(&isl.uvs, tri);
            if is_flipped_area(a2) {
                flipped_triangles += 1;
            }
            if a2.is_finite() {
                total_area += a2.abs();
            }
        }
    }

    let mut out_uvs = Vec::with_capacity(corners.len());
    for entry in &corner_map {
        let Some((isl_idx, vert_idx)) = *entry else {
            out_uvs.push([0.0_f32, 0.0_f32]);
            continue;
        };
        let [u, v] = islands[isl_idx].uvs[vert_idx];
        #[allow(clippy::cast_possible_truncation)]
        out_uvs.push([u as f32, v as f32]);
    }

    #[allow(clippy::cast_precision_loss)]
    let utilization = total_area / (udim_tiles as f64);
    let texel_density_by_region = compute_region_texel_density(&poly, &out_uvs, regions, None);
    let min_border_px = compute_min_border_px(
        &out_uvs,
        &face_starts,
        face_sizes,
        None,
        MIN_BORDER_REF_RES,
        options.udim,
    );

    Ok(UvPackOutput {
        corner_uvs: out_uvs,
        report: UvPackReport {
            islands: islands.len(),
            utilization,
            flipped_triangles,
            udim_tiles,
            texel_density_by_region,
            min_border_px,
            warnings,
        },
    })
}
