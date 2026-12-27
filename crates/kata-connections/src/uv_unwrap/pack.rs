//! Island orientation alignment, 64-bit `BitCanvas` exact-shape concave packing, box/atlas packing, and standalone `uv_pack`.

use super::{
    AREA_EPS, IslandMesh, MAX_MARGIN, PolyMesh, compute_min_border_px, compute_region_texel_density,
    extract_uv_islands, is_flipped_area, tri_signed_area_2d, validate_poly_mesh,
};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::f64::consts::PI;

pub const DEFAULT_PACK_GRID: usize = 512;
pub const MIN_PACK_GRID: usize = 64;
pub const MAX_PACK_GRID: usize = 2048;
const PACK_BINARY_STEPS: usize = 11;
const BOX_BINARY_STEPS: usize = 12;
const MIN_BORDER_REF_RES: u32 = 2048;
const UDIM_COLUMNS: usize = 10;
const NORM_EPS: f64 = 1e-12;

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
    pub stack_mirrors: bool,
    pub stack_groups: Vec<Vec<String>>,
    pub stack_offset_u: f64,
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
            stack_mirrors: false,
            stack_groups: Vec::new(),
            stack_offset_u: 0.0,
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
    pub stacked_groups: usize,
    pub stacked_islands: usize,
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

/// One movable island descriptor for [`uv_pack_boxes`].
#[derive(Clone, Debug, Deserialize)]
pub struct PackBoxItemSpec {
    pub uv_start: usize,
    pub uv_end: usize,
    pub tri_start: usize,
    pub tri_end: usize,
    #[serde(default)]
    pub dock: Option<[f64; 4]>,
    #[serde(default)]
    pub centered: bool,
    #[serde(default)]
    pub partner: Option<usize>,
    #[serde(default)]
    pub stack_leader: Option<usize>,
    #[serde(default)]
    pub flip_u: bool,
}

/// One pre-positioned obstacle island descriptor for [`uv_pack_boxes`].
#[derive(Clone, Debug, Deserialize)]
pub struct PinIslandSpec {
    pub uv_start: usize,
    pub uv_end: usize,
    pub tri_start: usize,
    pub tri_end: usize,
}

/// Configuration for [`uv_pack_boxes`].
#[derive(Clone, Copy, Debug)]
pub struct UvPackBoxesOptions {
    pub bounds: [f64; 4],
    pub margin: f32,
    pub rotation: PackRotation,
    pub grid_size: usize,
    pub stack_offset_u: f64,
}

impl Default for UvPackBoxesOptions {
    fn default() -> Self {
        Self {
            bounds: [0.0, 0.0, 1.0, 1.0],
            margin: 0.004,
            rotation: PackRotation::None,
            grid_size: DEFAULT_PACK_GRID,
            stack_offset_u: 0.0,
        }
    }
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
    fn get(&self, x: usize, y: usize) -> bool {
        (self.bits[y * self.words_per_row + (x >> 6)] & (1_u64 << (x & 63))) != 0
    }

    #[inline]
    fn row(&self, y: usize) -> &[u64] {
        let start = y * self.words_per_row;
        &self.bits[start..start + self.words_per_row]
    }

    fn flip_horizontal(&self) -> Self {
        let mut out = Self::new(self.width, self.height);
        for y in 0..self.height {
            for x in 0..self.width {
                if self.get(x, y) {
                    out.set(self.width - 1 - x, y);
                }
            }
        }
        out
    }

    fn union_at_origin(&self, other: &Self) -> Self {
        let width = self.width.max(other.width);
        let height = self.height.max(other.height);
        let mut out = Self::new(width, height);
        for r in 0..self.height {
            let dst = &mut out.bits[r * out.words_per_row..r * out.words_per_row + self.words_per_row];
            for (d, &s) in dst.iter_mut().zip(self.row(r).iter()) {
                *d |= s;
            }
        }
        for r in 0..other.height {
            let dst = &mut out.bits[r * out.words_per_row..r * out.words_per_row + other.words_per_row];
            for (d, &s) in dst.iter_mut().zip(other.row(r).iter()) {
                *d |= s;
            }
        }
        out
    }

    fn rasterize_in_cells(scaled: &[[f64; 2]], triangles: &[[u32; 3]], width: usize, height: usize) -> Self {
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
            if lo_x > hi_x || lo_y > hi_y {
                continue;
            }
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
        mask
    }

    fn rasterize_conservative(
        uvs: &[[f64; 2]],
        triangles: &[[u32; 3]],
        scale: f64,
        grid_w: usize,
        grid_h: usize,
    ) -> Option<Self> {
        #[allow(clippy::cast_precision_loss)]
        let factor_x = scale * (grid_w as f64);
        #[allow(clippy::cast_precision_loss)]
        let factor_y = scale * (grid_h as f64);
        let mut max_x = 0.0_f64;
        let mut max_y = 0.0_f64;
        let scaled: Vec<[f64; 2]> = uvs
            .iter()
            .map(|&[u, v]| {
                let x = u * factor_x;
                let y = v * factor_y;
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
        if width > grid_w || height > grid_h {
            return None;
        }
        Some(Self::rasterize_in_cells(&scaled, triangles, width, height))
    }
}

#[derive(Clone)]
struct BitCanvas {
    grid_w: usize,
    grid_h: usize,
    words: usize,
    last_word_mask: u64,
    rows: Vec<u64>,
}

impl BitCanvas {
    fn new(grid_w: usize, grid_h: usize) -> Self {
        let words = grid_w.div_ceil(64).max(1);
        let rem = grid_w & 63;
        let last_word_mask = if rem == 0 { u64::MAX } else { (1_u64 << rem) - 1 };
        Self {
            grid_w,
            grid_h,
            words,
            last_word_mask,
            rows: vec![0_u64; grid_h * words],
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
    fn get(&self, x: usize, y: usize) -> bool {
        (self.row_slice(y)[x >> 6] & (1_u64 << (x & 63))) != 0
    }

    #[inline]
    fn set(&mut self, x: usize, y: usize) {
        self.row_slice_mut(y)[x >> 6] |= 1_u64 << (x & 63);
    }

    /// Folds both halves of an even-width canvas onto `[0..grid_w/2]` across the vertical midline.
    fn fold_symmetric_half(&self) -> Self {
        let mid = self.grid_w / 2;
        let mut folded = Self::new(mid, self.grid_h);
        for y in 0..self.grid_h {
            for x in 0..mid {
                if self.get(mid + x, y) || self.get(mid - 1 - x, y) {
                    folded.set(x, y);
                }
            }
        }
        folded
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
                    self.grid_w,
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
            let y_hi = (cy + pad).min(self.grid_h - 1);
            for y in y_lo..=y_hi {
                let canvas_row = self.row_slice_mut(y);
                for (dst, &src) in canvas_row.iter_mut().zip(dilated_row.iter()) {
                    *dst |= src;
                }
            }
        }
    }

    fn blit_pin(
        &mut self,
        uvs: &[[f64; 2]],
        triangles: &[[u32; 3]],
        bounds: [f64; 4],
        cell_u: f64,
        cell_v: f64,
        pad: usize,
    ) {
        if uvs.is_empty() || triangles.is_empty() {
            return;
        }
        let [u0, v0, _, _] = bounds;
        let mut min_x = f64::INFINITY;
        let mut min_y = f64::INFINITY;
        let rel: Vec<[f64; 2]> = uvs
            .iter()
            .map(|&[u, v]| {
                let rx = (u - u0) / cell_u;
                let ry = (v - v0) / cell_v;
                min_x = min_x.min(rx);
                min_y = min_y.min(ry);
                [rx, ry]
            })
            .collect();
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let lo_x = (min_x.floor().max(0.0) as usize).min(self.grid_w);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let lo_y = (min_y.floor().max(0.0) as usize).min(self.grid_h);
        if lo_x >= self.grid_w || lo_y >= self.grid_h {
            return;
        }
        #[allow(clippy::cast_precision_loss)]
        let shift_x = lo_x as f64;
        #[allow(clippy::cast_precision_loss)]
        let shift_y = lo_y as f64;
        let mut max_x = 0.0_f64;
        let mut max_y = 0.0_f64;
        let shifted: Vec<[f64; 2]> = rel
            .into_iter()
            .map(|[rx, ry]| {
                let sx = rx - shift_x;
                let sy = ry - shift_y;
                max_x = max_x.max(sx);
                max_y = max_y.max(sy);
                [sx, sy]
            })
            .collect();
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let w = (max_x.ceil().max(1.0) as usize).min(self.grid_w - lo_x);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let h = (max_y.ceil().max(1.0) as usize).min(self.grid_h - lo_y);
        if w == 0 || h == 0 {
            return;
        }
        let mask = BitMask::rasterize_in_cells(&shifted, triangles, w, h);
        self.blit_dilated(&mask, lo_x, lo_y, pad);
    }
}

fn shift_row_left(row: &[u64], shift: usize, grid_w: usize, last_word_mask: u64, out: &mut [u64]) {
    out.fill(0);
    if shift >= grid_w {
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

fn shift_row_right(row: &[u64], shift: usize, grid_w: usize, out: &mut [u64]) {
    out.fill(0);
    if shift >= grid_w {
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
    grid_w: usize,
    last_word_mask: u64,
    left: &mut [u64],
    right: &mut [u64],
) {
    let mut step = 1;
    let mut remaining = pad;
    while remaining > 0 {
        let delta = step.min(remaining);
        shift_row_left(row, delta, grid_w, last_word_mask, left);
        shift_row_right(row, delta, grid_w, right);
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
    angle_idx: usize,
    tile_idx: usize,
    offset_x: usize,
    offset_y: usize,
}

struct IslandCandidate {
    uvs: Vec<[f64; 2]>,
    extent: [f64; 2],
    follower_uvs: Vec<(usize, Vec<[f64; 2]>)>,
}

fn rasterize_group_mask(
    islands: &[IslandMesh],
    leader_idx: usize,
    cand: &IslandCandidate,
    scale: f64,
    grid_size: usize,
) -> Option<BitMask> {
    let mut mask =
        BitMask::rasterize_conservative(&cand.uvs, &islands[leader_idx].triangles, scale, grid_size, grid_size)?;
    for (f_idx, f_uvs) in &cand.follower_uvs {
        let f_mask = BitMask::rasterize_conservative(f_uvs, &islands[*f_idx].triangles, scale, grid_size, grid_size)?;
        mask = mask.union_at_origin(&f_mask);
    }
    Some(mask)
}

#[allow(clippy::too_many_arguments)]
fn place_on_canvas(
    canvas: &BitCanvas,
    occ_w: usize,
    occ_h: usize,
    islands: &[IslandMesh],
    leader_idx: usize,
    cands: &[IslandCandidate],
    scale: f64,
    border: usize,
) -> Option<(usize, usize, usize, BitMask)> {
    let grid_size = canvas.grid_w;
    let avail = grid_size - 2 * border;
    let stride_sum = (2 * grid_size + 1) as u64;
    let stride_max = stride_sum * (2 * grid_size + 1) as u64;
    let mut best_cost = u64::MAX;
    let mut best: Option<(usize, usize, usize, BitMask)> = None;

    for (ang_idx, cand) in cands.iter().enumerate() {
        let Some(mask) = rasterize_group_mask(islands, leader_idx, cand, scale, grid_size) else {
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
    let mut canvas = BitCanvas::new(grid_size, grid_size);
    let mut occ_w = 0_usize;
    let mut occ_h = 0_usize;
    let mut placements = Vec::with_capacity(order.len());

    for &idx in order {
        let (ang_idx, ox, oy, mask) =
            place_on_canvas(&canvas, occ_w, occ_h, islands, idx, &candidates[idx], scale, border)?;
        canvas.blit_dilated(&mask, border + ox, border + oy, pad);
        occ_w = occ_w.max(ox + mask.width);
        occ_h = occ_h.max(oy + mask.height);
        placements.push(IslandPlacement {
            island_idx: idx,
            angle_idx: ang_idx,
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
    let mut placements = Vec::with_capacity(order.len());

    for &idx in order {
        let mut chosen: Option<(usize, usize, usize, usize, BitMask)> = None;
        for (tile_idx, (canvas, occ_w, occ_h)) in tiles.iter().enumerate() {
            if let Some((ang_idx, ox, oy, mask)) =
                place_on_canvas(canvas, *occ_w, *occ_h, islands, idx, &candidates[idx], scale, border)
            {
                chosen = Some((tile_idx, ang_idx, ox, oy, mask));
                break;
            }
        }
        let (tile_idx, ang_idx, ox, oy, mask) = if let Some(hit) = chosen {
            hit
        } else {
            let new_idx = tiles.len();
            let canvas = BitCanvas::new(grid_size, grid_size);
            let Some((ang_idx, ox, oy, mask)) =
                place_on_canvas(&canvas, 0, 0, islands, idx, &candidates[idx], scale, border)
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
            angle_idx: ang_idx,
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
    followers_by_leader: &[Vec<(usize, bool)>],
    is_follower: &[bool],
) -> (Vec<Vec<IslandCandidate>>, Vec<usize>) {
    let angles = rotation.angles_rad();
    let candidates: Vec<Vec<IslandCandidate>> = (0..islands.len())
        .map(|idx| {
            if is_follower[idx] {
                return Vec::new();
            }
            angles
                .iter()
                .map(|&ang| {
                    let (uvs, mut extent) = rotate_and_shift_uvs(&islands[idx].uvs, ang);
                    let mut follower_uvs = Vec::with_capacity(followers_by_leader[idx].len());
                    for &(f_idx, flip_u) in &followers_by_leader[idx] {
                        let base: Vec<[f64; 2]> = if flip_u {
                            islands[f_idx].uvs.iter().map(|&[u, v]| [-u, v]).collect()
                        } else {
                            islands[f_idx].uvs.clone()
                        };
                        let (f_rot, f_ext) = rotate_and_shift_uvs(&base, ang);
                        extent[0] = extent[0].max(f_ext[0]);
                        extent[1] = extent[1].max(f_ext[1]);
                        follower_uvs.push((f_idx, f_rot));
                    }
                    IslandCandidate {
                        uvs,
                        extent,
                        follower_uvs,
                    }
                })
                .collect()
        })
        .collect();
    let mut order: Vec<usize> = (0..islands.len()).filter(|&i| !is_follower[i]).collect();
    order.sort_by(|&a, &b| {
        islands[b]
            .area_2d
            .total_cmp(&islands[a].area_2d)
            .then_with(|| a.cmp(&b))
    });
    (candidates, order)
}

fn check_stack_offset_collisions(
    placements: &[IslandPlacement],
    candidates: &[Vec<IslandCandidate>],
    stack_offset_u: f64,
) -> Result<(), String> {
    if stack_offset_u == 0.0 {
        return Ok(());
    }
    #[allow(clippy::cast_possible_truncation)]
    let offset_i = stack_offset_u.round() as i64;
    let mut occupied: HashSet<(i64, i64)> = HashSet::with_capacity(placements.len());
    for placed in placements {
        let tu = i64::try_from(placed.tile_idx % UDIM_COLUMNS).unwrap_or(0);
        let tv = i64::try_from(placed.tile_idx / UDIM_COLUMNS).unwrap_or(0);
        occupied.insert((tu, tv));
    }
    for placed in placements {
        let cand = &candidates[placed.island_idx][placed.angle_idx];
        if cand.follower_uvs.is_empty() {
            continue;
        }
        let tu = i64::try_from(placed.tile_idx % UDIM_COLUMNS).unwrap_or(0);
        let tv = i64::try_from(placed.tile_idx / UDIM_COLUMNS).unwrap_or(0);
        let target = (tu + offset_i, tv);
        if occupied.contains(&target) {
            return Err(format!(
                "stack_offset_u={stack_offset_u} shifts stacked followers from UDIM tile ({tu}, {tv}) onto occupied tile ({}, {}); use stack_offset_u=0.0 or a non-colliding integer tile offset",
                target.0, target.1
            ));
        }
    }
    Ok(())
}

fn apply_placements(
    islands: &mut [IslandMesh],
    candidates: &[Vec<IslandCandidate>],
    placements: &[IslandPlacement],
    scale: f64,
    grid_size: usize,
    stack_offset_u: f64,
) -> Result<(), String> {
    check_stack_offset_collisions(placements, candidates, stack_offset_u)?;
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
        let cand = &candidates[placed.island_idx][placed.angle_idx];
        let isl = &mut islands[placed.island_idx];
        isl.uvs = cand
            .uvs
            .iter()
            .map(|&[u, v]| {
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

        for (f_idx, f_uvs) in &cand.follower_uvs {
            let f_isl = &mut islands[*f_idx];
            f_isl.uvs = f_uvs
                .iter()
                .map(|&[u, v]| {
                    let pu = tile_u + stack_offset_u + u.mul_add(scale, ox).clamp(0.0, 1.0);
                    let pv = tile_v + v.mul_add(scale, oy).clamp(0.0, 1.0);
                    [pu, pv]
                })
                .collect();
            f_isl.area_2d = f_isl
                .triangles
                .iter()
                .map(|&t| tri_signed_area_2d(&f_isl.uvs, t).abs())
                .sum::<f64>();
        }
    }
    Ok(())
}

fn max_single_tile_scale(
    islands: &[IslandMesh],
    order: &[usize],
    candidates: &[Vec<IslandCandidate>],
    avail_frac: f64,
) -> f64 {
    let total_area_2d: f64 = order.iter().map(|&i| islands[i].area_2d).sum();
    let mut s_hi = if total_area_2d > AREA_EPS {
        (avail_frac * avail_frac / total_area_2d).sqrt()
    } else {
        1.0
    };
    for &idx in order {
        let min_side = candidates[idx]
            .iter()
            .map(|c| c.extent[0].max(c.extent[1]))
            .fold(f64::INFINITY, f64::min);
        if min_side > 1e-12 {
            s_hi = s_hi.min(avail_frac / min_side);
        }
    }
    s_hi
}

fn max_per_island_tile_scale(
    order: &[usize],
    candidates: &[Vec<IslandCandidate>],
    border: usize,
    grid_size: usize,
) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let safe_avail = (((grid_size - 2 * border) as f64) - 1e-6).max(1.0) / (grid_size as f64);
    let mut s_tile = 1.0_f64;
    for &idx in order {
        let min_side = candidates[idx]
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
    let empty_followers = vec![Vec::new(); islands.len()];
    let not_follower = vec![false; islands.len()];
    let (candidates, order) = build_candidates_and_order(islands, rotation, &empty_followers, &not_follower);

    let total_area_2d: f64 = islands.iter().map(|i| i.area_2d).sum();
    if total_area_2d <= AREA_EPS {
        return Err("islands have zero total UV area".into());
    }

    let s_hi = max_single_tile_scale(islands, &order, &candidates, avail_frac);
    let (best_scale, best_placements) = search_best_pack(islands, &order, &candidates, s_hi, border, pad, grid_size)?;
    apply_placements(islands, &candidates, &best_placements, best_scale, grid_size, 0.0)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Unified Box / Dock / Pin / Symmetric / Stacked Packer (`uv_pack_boxes`)
// ---------------------------------------------------------------------------

struct BoxGridSpec {
    grid_w: usize,
    grid_h: usize,
    cell_u: f64,
    cell_v: f64,
    pad_cells: usize,
    bx: usize,
    by: usize,
}

fn build_box_grid(bounds: [f64; 4], margin: f32, grid_size: usize) -> Result<BoxGridSpec, String> {
    let [u0, v0, u1, v1] = bounds;
    let box_w = u1 - u0;
    let box_h = v1 - v0;
    if !box_w.is_finite() || !box_h.is_finite() || box_w <= 0.0 || box_h <= 0.0 {
        return Err(format!("uv_bounds must satisfy u0 < u1 and v0 < v1, got {bounds:?}"));
    }
    let margin_f = f64::from(margin);
    if !margin_f.is_finite() || margin_f < 0.0 {
        return Err(format!("margin must be finite and >= 0, got {margin}"));
    }
    if 2.0 * margin_f >= box_w.min(box_h) {
        return Err(format!(
            "margin/padding ({margin_f}) exceeds available box size ({box_w:.4} x {box_h:.4})"
        ));
    }
    #[allow(clippy::cast_precision_loss)]
    let target_cell = box_w.max(box_h) / (grid_size as f64);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let mut grid_w = ((box_w / target_cell).round() as usize).max(MIN_PACK_GRID);
    grid_w += grid_w % 2;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let grid_h = ((box_h / target_cell).round() as usize).max(MIN_PACK_GRID);
    #[allow(clippy::cast_precision_loss)]
    let cell_u = box_w / (grid_w as f64);
    #[allow(clippy::cast_precision_loss)]
    let cell_v = box_h / (grid_h as f64);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let pad_cells = if margin_f > 0.0 {
        ((margin_f / cell_u.min(cell_v)) + 1e-4).ceil().max(1.0) as usize
    } else {
        0
    };
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let bx = if margin_f > 0.0 {
        (margin_f / cell_u).ceil().max(1.0) as usize
    } else {
        0
    };
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let by = if margin_f > 0.0 {
        (margin_f / cell_v).ceil().max(1.0) as usize
    } else {
        0
    };
    #[allow(clippy::cast_precision_loss)]
    let avail_u = (2.0 * (bx as f64)).mul_add(-cell_u, box_w);
    #[allow(clippy::cast_precision_loss)]
    let avail_v = (2.0 * (by as f64)).mul_add(-cell_v, box_h);
    if avail_u <= cell_u.max(cell_v) || avail_v <= cell_u.max(cell_v) {
        return Err(format!("margin ({margin_f}) leaves no packable area in box {bounds:?}"));
    }
    Ok(BoxGridSpec {
        grid_w,
        grid_h,
        cell_u,
        cell_v,
        pad_cells,
        bx,
        by,
    })
}

fn compute_item_window(
    dock: Option<[f64; 4]>,
    has_partner: bool,
    bounds: [f64; 4],
    spec: &BoxGridSpec,
    margin: f64,
) -> Result<(usize, usize, usize, usize), String> {
    let mut x0 = spec.bx;
    let mut y0 = spec.by;
    let mut x1 = spec.grid_w.saturating_sub(spec.bx);
    let mut y1 = spec.grid_h.saturating_sub(spec.by);
    if let Some([du0, dv0, du1, dv1]) = dock {
        let inset = margin * 0.5;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            x0 = (((du0 - bounds[0] + inset) / spec.cell_u).ceil().max(0.0) as usize).min(spec.grid_w);
            y0 = (((dv0 - bounds[1] + inset) / spec.cell_v).ceil().max(0.0) as usize).min(spec.grid_h);
            x1 = (((du1 - bounds[0] - inset) / spec.cell_u).floor().max(0.0) as usize).min(spec.grid_w);
            y1 = (((dv1 - bounds[1] - inset) / spec.cell_v).floor().max(0.0) as usize).min(spec.grid_h);
        }
    }
    if has_partner {
        #[allow(clippy::cast_possible_wrap)]
        let mid = (spec.grid_w / 2) as isize;
        #[allow(clippy::cast_possible_wrap)]
        let min_half = spec.pad_cells.div_ceil(2) as isize;
        #[allow(clippy::cast_possible_wrap)]
        let nx0 = (x0 as isize - mid).max(min_half);
        #[allow(clippy::cast_possible_wrap)]
        let nx1 = x1 as isize - mid;
        if nx1 <= nx0 || y1 <= y0 {
            return Err(format!(
                "no space to pack island in {dock:?} with margin {margin} at this grid size"
            ));
        }
        #[allow(clippy::cast_sign_loss)]
        return Ok((nx0 as usize, y0, nx1 as usize, y1));
    }
    if x1 <= x0 || y1 <= y0 {
        return Err(format!(
            "no space to pack island in {dock:?} with margin {margin} at this grid size"
        ));
    }
    Ok((x0, y0, x1, y1))
}

struct BoxCandidate {
    uvs: Vec<[f64; 2]>,
    partner: Option<Vec<[f64; 2]>>,
    followers: Vec<(usize, Vec<[f64; 2]>)>,
}

type BoxPlacement = (usize, Vec<[f64; 2]>, f64);
type StackPlan = (Vec<Vec<(usize, bool)>>, Vec<bool>);

struct BoxJob {
    leader_idx: usize,
    partner_idx: Option<usize>,
    centered: bool,
    has_dock: bool,
    window: (usize, usize, usize, usize),
    max_scale: f64,
    sort_extent: f64,
    candidates: Vec<BoxCandidate>,
}

struct BoxHit {
    placements: Vec<BoxPlacement>,
    blits: Vec<(BitMask, usize, usize)>,
}

fn find_placement_in_window(
    canvas: &BitCanvas,
    mask: &BitMask,
    window: (usize, usize, usize, usize),
) -> Option<(usize, usize, usize)> {
    let (x0, y0, x1, y1) = window;
    if mask.width > x1.saturating_sub(x0) || mask.height > y1.saturating_sub(y0) {
        return None;
    }
    let x_max = x1 - mask.width;
    let y_max = y1 - mask.height;
    let mut best_score = usize::MAX;
    let mut best_pos: Option<(usize, usize)> = None;

    for y in y0..=y_max {
        let min_score_y = y + x0 + (y + mask.height).max(x0 + mask.width);
        if min_score_y >= best_score {
            break;
        }
        for x in x0..=x_max {
            let score = y + x + (y + mask.height).max(x + mask.width);
            if score >= best_score {
                break;
            }
            if !canvas.overlaps(mask, x, y) {
                best_score = score;
                best_pos = Some((x, y));
                break;
            }
        }
    }
    best_pos.map(|(ox, oy)| (best_score, ox, oy))
}

fn scale_and_rasterize(
    uvs_cells: &[[f64; 2]],
    triangles: &[[u32; 3]],
    scale: f64,
    max_w: usize,
    max_h: usize,
) -> Option<(Vec<[f64; 2]>, BitMask)> {
    let mut max_x = 0.0_f64;
    let mut max_y = 0.0_f64;
    let scaled: Vec<[f64; 2]> = uvs_cells
        .iter()
        .map(|&[u, v]| {
            let sx = u * scale;
            let sy = v * scale;
            max_x = max_x.max(sx);
            max_y = max_y.max(sy);
            [sx, sy]
        })
        .collect();
    if !max_x.is_finite() || !max_y.is_finite() {
        return None;
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let w = (max_x.ceil() as usize).max(1);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let h = (max_y.ceil() as usize).max(1);
    if w > max_w || h > max_h {
        return None;
    }
    let mask = BitMask::rasterize_in_cells(&scaled, triangles, w, h);
    Some((scaled, mask))
}

#[allow(clippy::too_many_lines, clippy::similar_names)]
fn place_box_candidate(
    canvas: &BitCanvas,
    job: &BoxJob,
    cand: &BoxCandidate,
    items: &[PackBoxItemSpec],
    triangles: &[[u32; 3]],
    scale: f64,
    stack_offset_u: f64,
) -> Option<(usize, BoxHit)> {
    let (mut x0, y0, mut x1, y1) = job.window;
    let leader_tris = &triangles[items[job.leader_idx].tri_start..items[job.leader_idx].tri_end];

    if job.centered {
        #[allow(clippy::cast_precision_loss)]
        let mid_f = (canvas.grid_w / 2) as f64;
        let mut min_x = f64::INFINITY;
        let mut max_x = f64::NEG_INFINITY;
        let mut max_y = 0.0_f64;
        let mut shifted: Vec<[f64; 2]> = cand
            .uvs
            .iter()
            .map(|&[u, v]| {
                let sx = u.mul_add(scale, mid_f);
                let sy = v * scale;
                min_x = min_x.min(sx);
                max_x = max_x.max(sx);
                max_y = max_y.max(sy);
                [sx, sy]
            })
            .collect();
        if !min_x.is_finite() || !max_x.is_finite() || !max_y.is_finite() {
            return None;
        }
        let lo_x_f = min_x.floor();
        if lo_x_f < 0.0 {
            return None;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let lo_x = lo_x_f as usize;
        if lo_x < x0 {
            return None;
        }
        for p in &mut shifted {
            p[0] -= lo_x_f;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let w = ((max_x - lo_x_f).ceil() as usize).max(1);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let h = (max_y.ceil() as usize).max(1);
        if lo_x + w > x1 || h > y1.saturating_sub(y0) {
            return None;
        }
        x0 = lo_x;
        x1 = lo_x + w;
        let mut footprint = BitMask::rasterize_in_cells(&shifted, leader_tris, w, h);
        let mut follower_scaled = Vec::with_capacity(cand.followers.len());
        for (f_idx, f_cells) in &cand.followers {
            let f_tris = &triangles[items[*f_idx].tri_start..items[*f_idx].tri_end];
            let mut f_max_x = 0.0_f64;
            let mut f_max_y = 0.0_f64;
            let f_s: Vec<[f64; 2]> = f_cells
                .iter()
                .map(|&[u, v]| {
                    let sx = u.mul_add(scale, mid_f) - lo_x_f;
                    let sy = v * scale;
                    f_max_x = f_max_x.max(sx);
                    f_max_y = f_max_y.max(sy);
                    [sx, sy]
                })
                .collect();
            if f_s.iter().any(|p| p[0] < -1e-9 || p[1] < -1e-9) {
                return None;
            }
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let fw = (f_max_x.ceil() as usize).max(1);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let fh = (f_max_y.ceil() as usize).max(1);
            if lo_x + fw > canvas.grid_w || fh > y1.saturating_sub(y0) {
                return None;
            }
            let f_mask = BitMask::rasterize_in_cells(&f_s, f_tris, fw, fh);
            footprint = footprint.union_at_origin(&f_mask);
            follower_scaled.push((*f_idx, f_s));
        }
        let (score, ox, oy) = find_placement_in_window(canvas, &footprint, (x0, y0, x1.max(x0 + footprint.width), y1))?;
        #[allow(clippy::cast_precision_loss)]
        let (shift_x, shift_y) = (ox as f64, oy as f64);
        let placed_leader: Vec<[f64; 2]> = shifted.into_iter().map(|[x, y]| [x + shift_x, y + shift_y]).collect();
        let mut placements = vec![(job.leader_idx, placed_leader, 0.0)];
        for (f_idx, f_s) in follower_scaled {
            let pf = f_s.into_iter().map(|[x, y]| [x + shift_x, y + shift_y]).collect();
            placements.push((f_idx, pf, stack_offset_u));
        }
        return Some((
            score,
            BoxHit {
                placements,
                blits: vec![(footprint, ox, oy)],
            },
        ));
    }

    let max_w = x1.saturating_sub(x0);
    let max_h = y1.saturating_sub(y0);
    let (scaled_leader, mask_leader) = scale_and_rasterize(&cand.uvs, leader_tris, scale, max_w, max_h)?;

    if let (Some(p_idx), Some(partner_cells)) = (job.partner_idx, &cand.partner) {
        let p_tris = &triangles[items[p_idx].tri_start..items[p_idx].tri_end];
        let (scaled_partner, mask_partner) = scale_and_rasterize(partner_cells, p_tris, scale, max_w, max_h)?;
        let footprint = mask_leader.union_at_origin(&mask_partner);
        let folded = canvas.fold_symmetric_half();
        let (score, ox, oy) = find_placement_in_window(&folded, &footprint, (x0, y0, x1, y1))?;
        let mid = canvas.grid_w / 2;
        #[allow(clippy::cast_precision_loss)]
        let (mid_f, shift_x, shift_y) = (mid as f64, ox as f64, oy as f64);
        let left_uv: Vec<[f64; 2]> = scaled_leader
            .into_iter()
            .map(|[x, y]| [x + mid_f + shift_x, y + shift_y])
            .collect();
        let right_uv: Vec<[f64; 2]> = scaled_partner
            .into_iter()
            .map(|[x, y]| [mid_f - (x + shift_x), y + shift_y])
            .collect();
        let right_mask = mask_partner.flip_horizontal();
        let right_ox = mid - ox - right_mask.width;
        return Some((
            score,
            BoxHit {
                placements: vec![(job.leader_idx, left_uv, 0.0), (p_idx, right_uv, 0.0)],
                blits: vec![(mask_leader, mid + ox, oy), (right_mask, right_ox, oy)],
            },
        ));
    }

    let mut footprint = mask_leader;
    let mut follower_scaled = Vec::with_capacity(cand.followers.len());
    for (f_idx, f_cells) in &cand.followers {
        let f_tris = &triangles[items[*f_idx].tri_start..items[*f_idx].tri_end];
        let (f_s, f_mask) = scale_and_rasterize(f_cells, f_tris, scale, max_w, max_h)?;
        footprint = footprint.union_at_origin(&f_mask);
        follower_scaled.push((*f_idx, f_s));
    }
    let (score, ox, oy) = find_placement_in_window(canvas, &footprint, (x0, y0, x1, y1))?;
    #[allow(clippy::cast_precision_loss)]
    let (shift_x, shift_y) = (ox as f64, oy as f64);
    let placed_leader: Vec<[f64; 2]> = scaled_leader
        .into_iter()
        .map(|[x, y]| [x + shift_x, y + shift_y])
        .collect();
    let mut placements = vec![(job.leader_idx, placed_leader, 0.0)];
    for (f_idx, f_s) in follower_scaled {
        let pf = f_s.into_iter().map(|[x, y]| [x + shift_x, y + shift_y]).collect();
        placements.push((f_idx, pf, stack_offset_u));
    }
    Some((
        score,
        BoxHit {
            placements,
            blits: vec![(footprint, ox, oy)],
        },
    ))
}

fn try_box_layout(
    jobs: &[BoxJob],
    items: &[PackBoxItemSpec],
    triangles: &[[u32; 3]],
    occupied: &BitCanvas,
    pad: usize,
    scale: f64,
    stack_offset_u: f64,
) -> Option<Vec<BoxPlacement>> {
    let mut canvas = occupied.clone();
    let mut placed = Vec::with_capacity(items.len());
    for job in jobs {
        let mut best_score = usize::MAX;
        let mut best_hit: Option<BoxHit> = None;
        for cand in &job.candidates {
            if let Some((score, hit)) = place_box_candidate(&canvas, job, cand, items, triangles, scale, stack_offset_u)
                && score < best_score
            {
                best_score = score;
                best_hit = Some(hit);
            }
        }
        let hit = best_hit?;
        for (mask, bx, by) in hit.blits {
            canvas.blit_dilated(&mask, bx, by, pad);
        }
        placed.extend(hit.placements);
    }
    Some(placed)
}

fn island_area_2d(uvs: &[[f64; 2]], triangles: &[[u32; 3]]) -> f64 {
    triangles.iter().map(|&t| tri_signed_area_2d(uvs, t).abs()).sum()
}

fn validate_box_slice(
    uv_start: usize,
    uv_end: usize,
    tri_start: usize,
    tri_end: usize,
    uvs_len: usize,
    tris: &[[u32; 3]],
    label: &str,
) -> Result<(), String> {
    if uv_start > uv_end || uv_end > uvs_len {
        return Err(format!(
            "{label}: uv range [{uv_start}, {uv_end}) out of bounds ({uvs_len})"
        ));
    }
    if tri_start > tri_end || tri_end > tris.len() {
        return Err(format!(
            "{label}: triangle range [{tri_start}, {tri_end}) out of bounds ({})",
            tris.len()
        ));
    }
    let n_local = uv_end - uv_start;
    for (ti, &t) in tris[tri_start..tri_end].iter().enumerate() {
        if (t[0] as usize) >= n_local || (t[1] as usize) >= n_local || (t[2] as usize) >= n_local {
            return Err(format!(
                "{label}: triangle {ti} ({t:?}) references vertex outside 0..{n_local}"
            ));
        }
    }
    Ok(())
}

/// Packs movable UV islands into `options.bounds` with optional docks, obstacle pins, bilateral `U = 0.5`
/// symmetry, and shared-footprint stack groups using the unified 64-bit `BitCanvas` engine.
#[allow(clippy::too_many_lines)]
pub fn uv_pack_boxes(
    uvs: &[[f64; 2]],
    triangles: &[[u32; 3]],
    items: &[PackBoxItemSpec],
    pins: &[PinIslandSpec],
    options: &UvPackBoxesOptions,
) -> Result<Vec<[f64; 2]>, String> {
    let grid_size = validate_grid_size(options.grid_size)?;
    if !options.stack_offset_u.is_finite() || options.stack_offset_u.fract() != 0.0 {
        return Err(format!(
            "stack_offset_u must be an exact integer tile offset (e.g. 0.0, 1.0, -1.0), got {}",
            options.stack_offset_u
        ));
    }
    for (i, uv) in uvs.iter().enumerate() {
        if !uv[0].is_finite() || !uv[1].is_finite() {
            return Err(format!("uv[{i}] is non-finite"));
        }
    }
    for (i, item) in items.iter().enumerate() {
        validate_box_slice(
            item.uv_start,
            item.uv_end,
            item.tri_start,
            item.tri_end,
            uvs.len(),
            triangles,
            &format!("items[{i}]"),
        )?;
    }
    for (i, pin) in pins.iter().enumerate() {
        validate_box_slice(
            pin.uv_start,
            pin.uv_end,
            pin.tri_start,
            pin.tri_end,
            uvs.len(),
            triangles,
            &format!("pins[{i}]"),
        )?;
    }
    if items.is_empty() {
        return Ok(uvs.to_vec());
    }

    let spec = build_box_grid(options.bounds, options.margin, grid_size)?;
    let mut occupied = BitCanvas::new(spec.grid_w, spec.grid_h);
    for pin in pins {
        occupied.blit_pin(
            &uvs[pin.uv_start..pin.uv_end],
            &triangles[pin.tri_start..pin.tri_end],
            options.bounds,
            spec.cell_u,
            spec.cell_v,
            spec.pad_cells,
        );
    }

    let n = items.len();
    let mut consumed = vec![false; n];
    let mut followers_by_leader: Vec<Vec<(usize, bool)>> = vec![Vec::new(); n];
    for (i, item) in items.iter().enumerate() {
        if let Some(p) = item.partner {
            if p >= n || p == i {
                return Err(format!("items[{i}].partner ({p}) is out of range"));
            }
            if consumed[p] {
                return Err(format!("items[{p}] is claimed by multiple partners or stack groups"));
            }
            consumed[p] = true;
        }
        if let Some(leader) = item.stack_leader {
            if leader >= n || leader == i {
                return Err(format!("items[{i}].stack_leader ({leader}) is out of range"));
            }
            if items[leader].stack_leader.is_some() {
                return Err(format!("items[{i}] cannot stack onto another follower items[{leader}]"));
            }
            if item.partner.is_some() || consumed[i] {
                return Err(format!("items[{i}] cannot specify both partner and stack_leader"));
            }
            consumed[i] = true;
            followers_by_leader[leader].push((i, item.flip_u));
        }
    }
    let has_followers = followers_by_leader.iter().any(|fl| !fl.is_empty());
    let bounds_w = options.bounds[2] - options.bounds[0];
    if options.stack_offset_u != 0.0 && has_followers && options.stack_offset_u.abs() < bounds_w - 1e-9 {
        return Err(format!(
            "stack_offset_u={} shifts stacked followers inside packing bounds width {bounds_w}",
            options.stack_offset_u
        ));
    }

    let angles = options.rotation.angles_rad();
    let mut jobs: Vec<BoxJob> = Vec::new();
    let mut total_unique_area = 0.0_f64;

    for (i, item) in items.iter().enumerate() {
        if consumed[i] {
            continue;
        }
        let window = compute_item_window(
            item.dock,
            item.partner.is_some(),
            options.bounds,
            &spec,
            f64::from(options.margin),
        )?;
        let (x0, y0, x1, y1) = window;
        #[allow(clippy::cast_precision_loss)]
        let avail_w = (x1 - x0) as f64;
        #[allow(clippy::cast_precision_loss)]
        let avail_h = (y1 - y0) as f64;
        let leader_uvs = &uvs[item.uv_start..item.uv_end];
        let leader_tris = &triangles[item.tri_start..item.tri_end];
        total_unique_area += island_area_2d(leader_uvs, leader_tris);
        if let Some(p) = item.partner {
            total_unique_area += island_area_2d(
                &uvs[items[p].uv_start..items[p].uv_end],
                &triangles[items[p].tri_start..items[p].tri_end],
            );
        }

        let (mut lo_u, mut hi_u, mut lo_v, mut hi_v) =
            (f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY);
        for &[u, v] in leader_uvs {
            lo_u = lo_u.min(u);
            hi_u = hi_u.max(u);
            lo_v = lo_v.min(v);
            hi_v = hi_v.max(v);
        }
        let sort_extent = (hi_u - lo_u).max(hi_v - lo_v);

        let partner_reflected: Option<Vec<[f64; 2]>> = item.partner.map(|p| {
            uvs[items[p].uv_start..items[p].uv_end]
                .iter()
                .map(|&[u, v]| [-u, v])
                .collect()
        });

        // Lock bilaterally symmetric centered midline islands to 0 deg so the vertical midline stays on U = 0.5.
        let item_angles: &[f64] = if item.centered { &[0.0] } else { &angles };
        let mut candidates = Vec::with_capacity(item_angles.len());
        let mut max_scale = 0.0_f64;
        for &ang in item_angles {
            let (mut rot_l, mut ext_l) = rotate_and_shift_uvs(leader_uvs, ang);
            if item.centered {
                let half_u = 0.5 * ext_l[0];
                for p in &mut rot_l {
                    p[0] -= half_u;
                }
            }
            let uvs_cells: Vec<[f64; 2]> = rot_l.iter().map(|&[u, v]| [u / spec.cell_u, v / spec.cell_v]).collect();
            let mut ext_cells = [ext_l[0] / spec.cell_u, ext_l[1] / spec.cell_v];
            if item.centered {
                let max_abs_u = uvs_cells.iter().map(|p| p[0].abs()).fold(0.0_f64, f64::max);
                ext_cells[0] = 2.0 * max_abs_u;
            }

            let partner_cells = partner_reflected.as_ref().map(|p_ref| {
                let (p_rot, p_ext) = rotate_and_shift_uvs(p_ref, ang);
                ext_cells[0] = ext_cells[0].max(p_ext[0] / spec.cell_u);
                ext_cells[1] = ext_cells[1].max(p_ext[1] / spec.cell_v);
                p_rot
                    .into_iter()
                    .map(|[u, v]| [u / spec.cell_u, v / spec.cell_v])
                    .collect::<Vec<[f64; 2]>>()
            });

            let mut followers_cells = Vec::with_capacity(followers_by_leader[i].len());
            for &(f_idx, flip_u) in &followers_by_leader[i] {
                let f_raw = &uvs[items[f_idx].uv_start..items[f_idx].uv_end];
                let base: Vec<[f64; 2]> = if flip_u {
                    f_raw.iter().map(|&[u, v]| [-u, v]).collect()
                } else {
                    f_raw.to_vec()
                };
                let (mut f_rot, f_ext) = rotate_and_shift_uvs(&base, ang);
                if item.centered {
                    let half_u = 0.5 * f_ext[0];
                    for p in &mut f_rot {
                        p[0] -= half_u;
                    }
                }
                let f_cells: Vec<[f64; 2]> = f_rot
                    .into_iter()
                    .map(|[u, v]| [u / spec.cell_u, v / spec.cell_v])
                    .collect();
                ext_l[0] = ext_l[0].max(f_ext[0]);
                ext_l[1] = ext_l[1].max(f_ext[1]);
                ext_cells[0] = ext_cells[0].max(f_ext[0] / spec.cell_u);
                ext_cells[1] = ext_cells[1].max(f_ext[1] / spec.cell_v);
                followers_cells.push((f_idx, f_cells));
            }

            let s_u = avail_w / ext_cells[0].max(NORM_EPS);
            let s_v = avail_h / ext_cells[1].max(NORM_EPS);
            max_scale = max_scale.max(s_u.min(s_v));
            candidates.push(BoxCandidate {
                uvs: uvs_cells,
                partner: partner_cells,
                followers: followers_cells,
            });
        }

        jobs.push(BoxJob {
            leader_idx: i,
            partner_idx: item.partner,
            centered: item.centered,
            has_dock: item.dock.is_some(),
            window,
            max_scale,
            sort_extent,
            candidates,
        });
    }

    jobs.sort_by(|a, b| {
        (!a.has_dock)
            .cmp(&(!b.has_dock))
            .then_with(|| (!a.centered).cmp(&(!b.centered)))
            .then_with(|| a.partner_idx.is_none().cmp(&b.partner_idx.is_none()))
            .then_with(|| b.sort_extent.total_cmp(&a.sort_extent))
            .then_with(|| a.leader_idx.cmp(&b.leader_idx))
    });

    let box_area = (options.bounds[2] - options.bounds[0]) * (options.bounds[3] - options.bounds[1]);
    let area_cap = (box_area / total_unique_area.max(AREA_EPS)).sqrt();
    let mut upper = jobs
        .iter()
        .map(|j| j.max_scale)
        .fold(f64::INFINITY, f64::min)
        .min(area_cap);

    let mut best_layout = try_box_layout(
        &jobs,
        items,
        triangles,
        &occupied,
        spec.pad_cells,
        upper,
        options.stack_offset_u,
    );
    if best_layout.is_none() {
        let mut lower = 0.0_f64;
        for _ in 0..BOX_BINARY_STEPS {
            let mid = f64::midpoint(lower, upper);
            if let Some(trial) = try_box_layout(
                &jobs,
                items,
                triangles,
                &occupied,
                spec.pad_cells,
                mid,
                options.stack_offset_u,
            ) {
                lower = mid;
                best_layout = Some(trial);
            } else {
                upper = mid;
            }
        }
    }

    let layout = best_layout.ok_or_else(|| {
        format!(
            "could not pack islands into box {:?} with margin {}",
            options.bounds, options.margin
        )
    })?;

    let mut out = uvs.to_vec();
    for (idx, cell_uvs, offset_u) in layout {
        let item = &items[idx];
        for (dst, &[cx, cy]) in out[item.uv_start..item.uv_end].iter_mut().zip(cell_uvs.iter()) {
            *dst = [
                cx.mul_add(spec.cell_u, options.bounds[0]) + offset_u,
                cy.mul_add(spec.cell_v, options.bounds[1]),
            ];
        }
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Standalone `uv_pack` (single mesh with optional region weights, UDIM, stacking)
// ---------------------------------------------------------------------------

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

fn split_side_suffix(name: &str) -> Option<(&str, char)> {
    for sep in [".", "_"] {
        if let Some(base) = name.strip_suffix(&format!("{sep}L"))
            && !base.is_empty()
        {
            return Some((base, 'L'));
        }
        if let Some(base) = name.strip_suffix(&format!("{sep}R"))
            && !base.is_empty()
        {
            return Some((base, 'R'));
        }
    }
    None
}

fn island_signed_area(isl: &IslandMesh) -> f64 {
    isl.triangles.iter().map(|&t| tri_signed_area_2d(&isl.uvs, t)).sum()
}

fn island_centroid_3d(isl: &IslandMesh) -> [f64; 3] {
    if isl.positions.is_empty() {
        return [0.0; 3];
    }
    let mut sum = [0.0_f64; 3];
    for p in &isl.positions {
        sum[0] += p[0];
        sum[1] += p[1];
        sum[2] += p[2];
    }
    #[allow(clippy::cast_precision_loss)]
    let inv = 1.0 / (isl.positions.len() as f64);
    [sum[0] * inv, sum[1] * inv, sum[2] * inv]
}

#[allow(clippy::too_many_lines)]
fn resolve_pack_stacks(
    islands: &[IslandMesh],
    regions: &BTreeMap<String, Vec<bool>>,
    options: &UvPackOptions,
) -> Result<StackPlan, String> {
    let n = islands.len();
    let mut followers_by_leader: Vec<Vec<(usize, bool)>> = vec![Vec::new(); n];
    let mut is_follower = vec![false; n];
    let mut claimed = vec![false; n];
    let mut group_of_island: Vec<Option<usize>> = vec![None; n];

    let mut islands_in_region: HashMap<&str, Vec<usize>> = HashMap::new();
    for (name, mask) in regions {
        let mut members = Vec::new();
        for (idx, isl) in islands.iter().enumerate() {
            if isl.faces.iter().any(|&f| mask[f]) {
                members.push(idx);
            }
        }
        islands_in_region.insert(name.as_str(), members);
    }

    // 1. Explicit region stack groups.
    for (group_idx, group) in options.stack_groups.iter().enumerate() {
        if group.len() < 2 {
            return Err(format!(
                "stack group {group:?} must name at least 2 regions (leader + follower)"
            ));
        }
        let mut seen_names: HashSet<&str> = HashSet::with_capacity(group.len());
        for name in group {
            if !seen_names.insert(name.as_str()) {
                return Err(format!("stack group {group:?} contains duplicate member {name:?}"));
            }
            if !regions.contains_key(name) {
                return Err(format!("unknown region {name:?} in stack group"));
            }
        }
        let leader_name = &group[0];
        let leader_list = &islands_in_region[leader_name.as_str()];
        if leader_list.is_empty() {
            return Err(format!("stack group leader region {leader_name:?} has no UV islands"));
        }
        for follower_name in &group[1..] {
            let follower_list = &islands_in_region[follower_name.as_str()];
            let is_mirror_pair = match (split_side_suffix(leader_name), split_side_suffix(follower_name)) {
                (Some((base_a, side_a)), Some((base_b, side_b))) => base_a == base_b && side_a != side_b,
                _ => false,
            };
            let count = leader_list.len().min(follower_list.len());
            for k in 0..count {
                let l_idx = leader_list[k];
                let f_idx = follower_list[k];
                if l_idx == f_idx {
                    return Err(format!(
                        "cannot stack region {follower_name:?} onto {leader_name:?}: both resolve to island {l_idx}"
                    ));
                }
                if is_follower[l_idx] || group_of_island[l_idx].is_some_and(|g| g != group_idx) {
                    return Err(format!(
                        "stack group leader region {leader_name:?} (island {l_idx}) is already in another stack group"
                    ));
                }
                if is_follower[f_idx] || claimed[f_idx] {
                    return Err(format!(
                        "stack group member {follower_name:?} (island {f_idx}) appears in multiple stack groups"
                    ));
                }
                let flip_u =
                    is_mirror_pair && (island_signed_area(&islands[l_idx]) * island_signed_area(&islands[f_idx]) > 0.0);
                group_of_island[l_idx] = Some(group_idx);
                group_of_island[f_idx] = Some(group_idx);
                claimed[l_idx] = true;
                claimed[f_idx] = true;
                is_follower[f_idx] = true;
                followers_by_leader[l_idx].push((f_idx, flip_u));
            }
        }
    }

    // 2. Automatic `.L`/`.R` region pairing and 3D X=0 mirror geometry pairing when `stack_mirrors=true`.
    if options.stack_mirrors {
        let mut by_base: BTreeMap<&str, (Vec<usize>, Vec<usize>)> = BTreeMap::new();
        for (name, members) in &islands_in_region {
            if let Some((base, side)) = split_side_suffix(name) {
                let entry = by_base.entry(base).or_default();
                if side == 'L' {
                    entry.0.extend(members.iter().copied());
                } else {
                    entry.1.extend(members.iter().copied());
                }
            }
        }
        for (lefts, rights) in by_base.values() {
            for (&l_idx, &r_idx) in lefts.iter().zip(rights.iter()) {
                if l_idx == r_idx || claimed[l_idx] || claimed[r_idx] {
                    continue;
                }
                let flip_u = island_signed_area(&islands[l_idx]) * island_signed_area(&islands[r_idx]) > 0.0;
                claimed[l_idx] = true;
                claimed[r_idx] = true;
                is_follower[r_idx] = true;
                followers_by_leader[l_idx].push((r_idx, flip_u));
            }
        }

        // Geometric X=0 bilateral mirror pairing for remaining unlabeled islands.
        let centroids: Vec<[f64; 3]> = islands.iter().map(island_centroid_3d).collect();
        for i in 0..n {
            if claimed[i] || centroids[i][0].abs() <= 1e-4 {
                continue;
            }
            let mut best_j: Option<usize> = None;
            let mut best_err = f64::INFINITY;
            for j in (i + 1)..n {
                if claimed[j] || islands[i].faces.len() != islands[j].faces.len() {
                    continue;
                }
                let area_hi = islands[i].area_3d.max(islands[j].area_3d).max(AREA_EPS);
                if (islands[i].area_3d - islands[j].area_3d).abs() / area_hi > 0.02 {
                    continue;
                }
                let dx = (centroids[i][0] + centroids[j][0]).abs();
                let dy = (centroids[i][1] - centroids[j][1]).abs();
                let dz = (centroids[i][2] - centroids[j][2]).abs();
                let err = dx.max(dy).max(dz);
                if err <= 1e-2 && err < best_err {
                    best_err = err;
                    best_j = Some(j);
                }
            }
            if let Some(j) = best_j {
                let (l_idx, r_idx) = if centroids[i][0] >= centroids[j][0] {
                    (i, j)
                } else {
                    (j, i)
                };
                let flip_u = island_signed_area(&islands[l_idx]) * island_signed_area(&islands[r_idx]) > 0.0;
                claimed[l_idx] = true;
                claimed[r_idx] = true;
                is_follower[r_idx] = true;
                followers_by_leader[l_idx].push((r_idx, flip_u));
            }
        }
    }

    Ok((followers_by_leader, is_follower))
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
    if !options.stack_offset_u.is_finite() || options.stack_offset_u.fract() != 0.0 {
        return Err(format!(
            "stack_offset_u must be an exact integer tile offset (e.g. 0.0, 1.0, -1.0), got {}",
            options.stack_offset_u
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
    followers_by_leader: &[Vec<(usize, bool)>],
    is_follower: &[bool],
    options: &UvPackOptions,
    grid_size: usize,
) -> Result<(usize, Vec<String>), String> {
    let (border, pad, avail_frac) = compute_grid_margins(options.margin, grid_size)?;
    let (candidates, order) = build_candidates_and_order(islands, options.rotation, followers_by_leader, is_follower);
    let total_area_2d: f64 = order.iter().map(|&i| islands[i].area_2d).sum();
    if total_area_2d <= AREA_EPS {
        return Err("islands have zero total UV area".into());
    }

    let mut warnings = Vec::new();
    let udim_tiles = if let Some(td) = options.target_texel_density {
        if options.udim {
            let (tiles, placements) = pack_udim_tiles(islands, &order, &candidates, 1.0, border, pad, grid_size)?;
            apply_placements(
                islands,
                &candidates,
                &placements,
                1.0,
                grid_size,
                options.stack_offset_u,
            )?;
            tiles
        } else if let Some(placements) = try_pack_single_tile(islands, &order, &candidates, 1.0, border, pad, grid_size)
        {
            apply_placements(
                islands,
                &candidates,
                &placements,
                1.0,
                grid_size,
                options.stack_offset_u,
            )?;
            1
        } else {
            let s_hi = max_single_tile_scale(islands, &order, &candidates, avail_frac).min(1.0);
            let (best_scale, placements) =
                search_best_pack(islands, &order, &candidates, s_hi, border, pad, grid_size)?;
            warnings.push(format!(
                "target_texel_density={td:.4} exceeded single-tile capacity; scaled down by {best_scale:.4} (set udim=True to spill across UDIM tiles)"
            ));
            apply_placements(
                islands,
                &candidates,
                &placements,
                best_scale,
                grid_size,
                options.stack_offset_u,
            )?;
            1
        }
    } else if options.udim {
        let s_tile = max_per_island_tile_scale(&order, &candidates, border, grid_size);
        if try_pack_single_tile(islands, &order, &candidates, s_tile, border, pad, grid_size).is_none() {
            let (tiles, placements) = pack_udim_tiles(islands, &order, &candidates, s_tile, border, pad, grid_size)?;
            apply_placements(
                islands,
                &candidates,
                &placements,
                s_tile,
                grid_size,
                options.stack_offset_u,
            )?;
            tiles
        } else {
            let s_hi = max_single_tile_scale(islands, &order, &candidates, avail_frac);
            let (best_scale, placements) =
                search_best_pack(islands, &order, &candidates, s_hi, border, pad, grid_size)?;
            apply_placements(
                islands,
                &candidates,
                &placements,
                best_scale,
                grid_size,
                options.stack_offset_u,
            )?;
            1
        }
    } else {
        let s_hi = max_single_tile_scale(islands, &order, &candidates, avail_frac);
        let (best_scale, placements) = search_best_pack(islands, &order, &candidates, s_hi, border, pad, grid_size)?;
        apply_placements(
            islands,
            &candidates,
            &placements,
            best_scale,
            grid_size,
            options.stack_offset_u,
        )?;
        1
    };
    Ok((udim_tiles, warnings))
}

/// Packs existing UV islands into `[0, 1]^2` (or multi-tile UDIM layout) with optional per-region density weights
/// and mirrored/shared-group UV stacking.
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

    let (followers_by_leader, is_follower) = resolve_pack_stacks(&islands, regions, options)?;
    let stacked_groups = followers_by_leader.iter().filter(|f| !f.is_empty()).count();
    let stacked_islands = is_follower.iter().filter(|&&f| f).count();

    let (udim_tiles, warnings) = run_pack_layout(&mut islands, &followers_by_leader, &is_follower, options, grid_size)?;

    let mut flipped_triangles = 0_usize;
    let mut unique_area = 0.0_f64;
    for (idx, isl) in islands.iter_mut().enumerate() {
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
            if a2.is_finite() && !is_follower[idx] {
                unique_area += a2.abs();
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
    let utilization = unique_area / (udim_tiles as f64);
    let texel_density_by_region = compute_region_texel_density(&poly, &out_uvs, regions, None);
    let allow_udim = options.udim || options.stack_offset_u.abs() >= 1.0;
    let min_border_px = compute_min_border_px(&out_uvs, &face_starts, face_sizes, None, MIN_BORDER_REF_RES, allow_udim);

    Ok(UvPackOutput {
        corner_uvs: out_uvs,
        report: UvPackReport {
            islands: islands.len(),
            utilization,
            flipped_triangles,
            udim_tiles,
            stacked_groups,
            stacked_islands,
            texel_density_by_region,
            min_border_px,
            warnings,
        },
    })
}
