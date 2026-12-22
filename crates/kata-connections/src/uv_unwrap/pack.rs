//! Minimum-area bounding-box alignment and 64-bit `BitImage` exact-shape concave UV island packer.

use super::{AREA_EPS, IslandMesh, tri_signed_area_2d};
use std::f64::consts::PI;

const PACK_GRID: usize = 256;
const PACK_WORDS: usize = PACK_GRID / 64;
const PACK_BINARY_STEPS: usize = 11;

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

    fn rasterize_conservative(uvs: &[[f64; 2]], triangles: &[[u32; 3]], scale: f64) -> Option<Self> {
        #[allow(clippy::cast_precision_loss)]
        let grid_f = PACK_GRID as f64;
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
        if width > PACK_GRID || height > PACK_GRID {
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
    rows: [[u64; PACK_WORDS]; PACK_GRID],
}

impl BitCanvas {
    const fn new() -> Self {
        Self {
            rows: [[0_u64; PACK_WORDS]; PACK_GRID],
        }
    }

    #[inline]
    fn overlaps(&self, mask: &BitMask, ox: usize, oy: usize) -> bool {
        let word_shift = ox >> 6;
        let bit_shift = ox & 63;
        for r in 0..mask.height {
            let canvas_row = &self.rows[oy + r];
            let mask_row = mask.row(r);
            for (w, &bits) in mask_row.iter().enumerate() {
                if bits == 0 {
                    continue;
                }
                let dst = word_shift + w;
                if (canvas_row[dst] & (bits << bit_shift)) != 0 {
                    return true;
                }
                if bit_shift > 0 && dst + 1 < PACK_WORDS && (canvas_row[dst + 1] & (bits >> (64 - bit_shift))) != 0 {
                    return true;
                }
            }
        }
        false
    }

    fn blit_dilated(&mut self, mask: &BitMask, ox: usize, oy: usize, pad: usize) {
        let word_shift = ox >> 6;
        let bit_shift = ox & 63;
        let mut shifted_rows = vec![[0_u64; PACK_WORDS]; mask.height];
        for (r, dst_row) in shifted_rows.iter_mut().enumerate() {
            for (w, &bits) in mask.row(r).iter().enumerate() {
                if bits == 0 {
                    continue;
                }
                let dst = word_shift + w;
                if dst < PACK_WORDS {
                    dst_row[dst] |= bits << bit_shift;
                }
                if bit_shift > 0 && dst + 1 < PACK_WORDS {
                    dst_row[dst + 1] |= bits >> (64 - bit_shift);
                }
            }
            if pad > 0 {
                *dst_row = dilate_row_horizontal(*dst_row, pad);
            }
        }
        for (r, dilated_row) in shifted_rows.iter().enumerate() {
            let cy = oy + r;
            let y_lo = cy.saturating_sub(pad);
            let y_hi = (cy + pad).min(PACK_GRID - 1);
            for canvas_row in &mut self.rows[y_lo..=y_hi] {
                for (dst, &src) in canvas_row.iter_mut().zip(dilated_row.iter()) {
                    *dst |= src;
                }
            }
        }
    }
}

fn shift_row_left(row: [u64; PACK_WORDS], shift: usize) -> [u64; PACK_WORDS] {
    if shift >= PACK_GRID {
        return [0; PACK_WORDS];
    }
    let word_shift = shift >> 6;
    let bit_shift = shift & 63;
    let mut out = [0_u64; PACK_WORDS];
    for w in 0..PACK_WORDS {
        if w + word_shift < PACK_WORDS {
            out[w + word_shift] |= row[w] << bit_shift;
        }
        if bit_shift > 0 && w + word_shift + 1 < PACK_WORDS {
            out[w + word_shift + 1] |= row[w] >> (64 - bit_shift);
        }
    }
    out
}

fn shift_row_right(row: [u64; PACK_WORDS], shift: usize) -> [u64; PACK_WORDS] {
    if shift >= PACK_GRID {
        return [0; PACK_WORDS];
    }
    let word_shift = shift >> 6;
    let bit_shift = shift & 63;
    let mut out = [0_u64; PACK_WORDS];
    for w in word_shift..PACK_WORDS {
        let dst = w - word_shift;
        out[dst] |= row[w] >> bit_shift;
        if bit_shift > 0 && w + 1 < PACK_WORDS {
            out[dst] |= row[w + 1] << (64 - bit_shift);
        }
    }
    out
}

fn dilate_row_horizontal(mut row: [u64; PACK_WORDS], pad: usize) -> [u64; PACK_WORDS] {
    // Doubling steps cover [0..=pad] in O(log pad) bitwise operations.
    let mut step = 1;
    let mut remaining = pad;
    while remaining > 0 {
        let delta = step.min(remaining);
        let left = shift_row_left(row, delta);
        let right = shift_row_right(row, delta);
        for w in 0..PACK_WORDS {
            row[w] |= left[w] | right[w];
        }
        remaining -= delta;
        step <<= 1;
    }
    row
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
            // Orient longer side horizontally for deterministic packing.
            best_angle = if height > width {
                0.5_f64.mul_add(PI, angle)
            } else {
                angle
            };
        }
    }
    let c = best_angle.cos();
    let s = best_angle.sin();
    for p in uvs.iter_mut() {
        let u = p[0];
        let v = p[1];
        p[0] = c.mul_add(u, -s * v);
        p[1] = s.mul_add(u, c * v);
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
    offset_x: usize,
    offset_y: usize,
}

struct IslandCandidate {
    uvs: Vec<[f64; 2]>,
    extent: [f64; 2],
}

fn try_pack_at_scale(
    islands: &[IslandMesh],
    order: &[usize],
    candidates: &[Vec<IslandCandidate>],
    scale: f64,
    border: usize,
    pad: usize,
) -> Option<Vec<IslandPlacement>> {
    let avail = PACK_GRID - 2 * border;
    let mut canvas = BitCanvas::new();
    let mut occ_w = 0_usize;
    let mut occ_h = 0_usize;
    let mut placements = Vec::with_capacity(islands.len());

    for &idx in order {
        let tris = &islands[idx].triangles;
        let mut best_cost = usize::MAX;
        let mut best: Option<(usize, usize, usize, BitMask)> = None;

        for (ang_idx, cand) in candidates[idx].iter().enumerate() {
            let Some(mask) = BitMask::rasterize_conservative(&cand.uvs, tris, scale) else {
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
                let min_cost_y = occ_w.max(new_h) * 4096 + (occ_w + new_h) * 512 + y;
                if min_cost_y >= best_cost {
                    break;
                }
                for x in 0..=max_x {
                    let new_w = occ_w.max(x + mask.width);
                    let cost = new_w.max(new_h) * 4096 + (new_w + new_h) * 512 + y + x;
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

        let (ang_idx, ox, oy, mask) = best?;
        canvas.blit_dilated(&mask, border + ox, border + oy, pad);
        occ_w = occ_w.max(ox + mask.width);
        occ_h = occ_h.max(oy + mask.height);
        placements.push(IslandPlacement {
            island_idx: idx,
            rotated_uvs: candidates[idx][ang_idx].uvs.clone(),
            offset_x: border + ox,
            offset_y: border + oy,
        });
    }

    Some(placements)
}

fn search_best_pack(
    islands: &[IslandMesh],
    order: &[usize],
    candidates: &[Vec<IslandCandidate>],
    s_hi: f64,
    border: usize,
    pad: usize,
) -> Result<(f64, Vec<IslandPlacement>), String> {
    if let Some(placed) = try_pack_at_scale(islands, order, candidates, s_hi, border, pad) {
        return Ok((s_hi, placed));
    }
    let mut best_scale = s_hi * 0.5;
    let mut initial_placed = None;
    for _ in 0..24 {
        if let Some(placed) = try_pack_at_scale(islands, order, candidates, best_scale, border, pad) {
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
        if let Some(placed) = try_pack_at_scale(islands, order, candidates, mid, border, pad) {
            best_scale = mid;
            best_placements = placed;
        } else {
            hi = mid;
        }
    }
    Ok((best_scale, best_placements))
}

pub(super) fn pack_islands(islands: &mut [IslandMesh], margin: f32, rotation: PackRotation) -> Result<(), String> {
    #[allow(clippy::cast_precision_loss)]
    let grid_f = PACK_GRID as f64;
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
    if 2 * border >= PACK_GRID {
        return Err("margin is too large for atlas packing".into());
    }
    #[allow(clippy::cast_precision_loss)]
    let avail_frac = ((PACK_GRID - 2 * border) as f64) / grid_f;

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

    let total_area_2d: f64 = islands.iter().map(|i| i.area_2d).sum();
    if total_area_2d <= AREA_EPS {
        return Err("islands have zero total UV area".into());
    }

    let mut s_hi = (avail_frac * avail_frac / total_area_2d).sqrt();
    for cands in &candidates {
        let min_side = cands
            .iter()
            .map(|c| c.extent[0].max(c.extent[1]))
            .fold(f64::INFINITY, f64::min);
        if min_side > 1e-12 {
            s_hi = s_hi.min(avail_frac / min_side);
        }
    }

    let (best_scale, best_placements) = search_best_pack(islands, &order, &candidates, s_hi, border, pad)?;
    for placed in best_placements {
        #[allow(clippy::cast_precision_loss)]
        let ox = (placed.offset_x as f64) / grid_f;
        #[allow(clippy::cast_precision_loss)]
        let oy = (placed.offset_y as f64) / grid_f;
        let isl = &mut islands[placed.island_idx];
        isl.uvs = placed
            .rotated_uvs
            .into_iter()
            .map(|[u, v]| {
                let pu = u.mul_add(best_scale, ox).clamp(0.0, 1.0);
                let pv = v.mul_add(best_scale, oy).clamp(0.0, 1.0);
                [pu, pv]
            })
            .collect();
        isl.area_2d = isl
            .triangles
            .iter()
            .map(|&t| tri_signed_area_2d(&isl.uvs, t))
            .sum::<f64>();
    }
    Ok(())
}
