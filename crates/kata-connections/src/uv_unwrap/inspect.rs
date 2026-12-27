//! Standalone UV quality inspection metrics (`uv_inspect`): exact sub-pixel overlap, stacked vs unintended
//! overlap separation, per-region conformal anisotropy, and meridian V-alignment diagnostics.

use super::{
    AREA_EPS, IslandMesh, PolyMesh, compute_hv_aligned_fraction, compute_min_border_px, compute_region_texel_density,
    extract_uv_islands, is_flipped_area, tri_area_3d, tri_signed_area_2d, triangle_jacobian_sv, triangle_stretch,
    validate_poly_mesh,
};
use glam::DVec3;
use serde::Serialize;
use std::collections::{BTreeMap, HashMap};

const HV_TOL_DEG: f64 = 10.0;
const UPRIGHT_COS_TOL: f64 = 0.866_025_403_784_438_6; // cos(30 deg)
const MIN_VERT_PROJ: f64 = 0.2;
const OUT_OF_UNIT_EPS: f64 = 1e-5;
const RASTER_MAX_RES: usize = 512;
const RASTER_MIN_RES: usize = 64;
const EXACT_OVERLAP_AREA_EPS: f64 = 1e-12;
const BOX_EPS: f64 = 1e-10;
const STACK_AREA_RATIO_MIN: f64 = 0.90;
const STACK_BBOX_REL_TOL: f64 = 0.02;
const STACK_BBOX_MIN_TOL: f64 = 1e-5;

/// Comprehensive UV quality metrics returned by [`uv_inspect`].
#[derive(Clone, Debug, Serialize)]
pub struct UvInspectReport {
    pub islands: usize,
    pub utilization: f64,
    pub overlap_fraction: f64,
    pub stacked_overlap_fraction: f64,
    pub unintended_overlap_fraction: f64,
    pub exact_overlap_pairs: usize,
    pub exact_overlap_px: f64,
    pub mean_stack_depth: f64,
    pub flipped_triangles: usize,
    pub stretch_l2: f64,
    pub stretch_linf: f64,
    pub anisotropy_p50: f64,
    pub anisotropy_p95: f64,
    pub anisotropy_p95_by_region: BTreeMap<String, f64>,
    pub hv_aligned_fraction: f64,
    pub meridian_v_angle_mean_deg: f64,
    pub meridian_v_angle_p95_deg: f64,
    pub upright_fraction: f64,
    pub texel_density_by_region: BTreeMap<String, f64>,
    pub out_of_unit_fraction: f64,
    pub min_border_px: f64,
}

#[derive(Clone, Copy)]
struct PixelHit {
    depth: u32,
    first_island: u32,
    first_group: u32,
    unintended: bool,
}

impl Default for PixelHit {
    fn default() -> Self {
        Self {
            depth: 0,
            first_island: u32::MAX,
            first_group: u32::MAX,
            unintended: false,
        }
    }
}

fn edge_fn(ax: f64, ay: f64, bx: f64, by: f64, px: f64, py: f64) -> f64 {
    (bx - ax).mul_add(py - ay, -(by - ay) * (px - ax))
}

fn edge_inside(ax: f64, ay: f64, bx: f64, by: f64, px: f64, py: f64) -> bool {
    // Evaluate a shared edge in one direction so rounding cannot give both triangles the same texel.
    if (by, bx) > (ay, ax) {
        edge_fn(ax, ay, bx, by, px, py) >= 0.0
    } else {
        edge_fn(bx, by, ax, ay, px, py) < 0.0
    }
}

/// Clips convex 2D polygon `poly[..n]` against the left half-plane of directed edge `a -> b`.
fn clip_poly_edge(poly: &[[f64; 2]], n: usize, a: [f64; 2], b: [f64; 2], out: &mut [[f64; 2]; 12]) -> usize {
    if n == 0 {
        return 0;
    }
    let ex = b[0] - a[0];
    let ey = b[1] - a[1];
    let mut out_len = 0_usize;
    let mut prev = poly[n - 1];
    let mut prev_d = ex.mul_add(prev[1] - a[1], -ey * (prev[0] - a[0]));
    for &curr in &poly[..n] {
        let curr_d = ex.mul_add(curr[1] - a[1], -ey * (curr[0] - a[0]));
        let prev_in = prev_d >= 0.0;
        let curr_in = curr_d >= 0.0;
        if prev_in != curr_in {
            let denom = prev_d - curr_d;
            if denom.abs() > 1e-18 {
                let t = (prev_d / denom).clamp(0.0, 1.0);
                out[out_len] = [
                    (curr[0] - prev[0]).mul_add(t, prev[0]),
                    (curr[1] - prev[1]).mul_add(t, prev[1]),
                ];
                out_len += 1;
            }
        }
        if curr_in {
            out[out_len] = curr;
            out_len += 1;
        }
        prev = curr;
        prev_d = curr_d;
    }
    out_len
}

/// Exact positive intersection area between two CCW 2D triangles via Sutherland-Hodgman clipping.
fn tri_intersection_area_2d(tri_a: [[f64; 2]; 3], tri_b: [[f64; 2]; 3]) -> f64 {
    let mut buf0 = [[0.0_f64; 2]; 12];
    let mut buf1 = [[0.0_f64; 2]; 12];
    buf0[..3].copy_from_slice(&tri_b);
    let n1 = clip_poly_edge(&buf0, 3, tri_a[0], tri_a[1], &mut buf1);
    if n1 < 3 {
        return 0.0;
    }
    let n2 = clip_poly_edge(&buf1, n1, tri_a[1], tri_a[2], &mut buf0);
    if n2 < 3 {
        return 0.0;
    }
    let n3 = clip_poly_edge(&buf0, n2, tri_a[2], tri_a[0], &mut buf1);
    if n3 < 3 {
        return 0.0;
    }
    let mut twice_area = 0.0_f64;
    for i in 0..n3 {
        let p = buf1[i];
        let q = buf1[(i + 1) % n3];
        twice_area += p[0].mul_add(q[1], -q[0] * p[1]);
    }
    0.5 * twice_area.abs()
}

struct SweptTri {
    island: usize,
    pts: [[f64; 2]; 3],
    min_u: f64,
    max_u: f64,
    min_v: f64,
    max_v: f64,
}

struct ExactOverlapSummary {
    stack_group_by_island: Vec<u32>,
    exact_overlap_pairs: usize,
    unintended_area_uv: f64,
}

const fn find_root(parent: &mut [usize], mut x: usize) -> usize {
    while parent[x] != x {
        let p = parent[x];
        parent[x] = parent[p];
        x = p;
    }
    x
}

/// Sweeps all UV triangles for exact sub-pixel positive-area intersections and classifies congruent
/// stacked island pairs separately from unintended overlaps.
#[allow(clippy::too_many_lines)]
fn analyze_exact_overlaps(islands: &[IslandMesh]) -> ExactOverlapSummary {
    let n_isl = islands.len();
    let mut isl_lo = vec![[f64::INFINITY; 2]; n_isl];
    let mut isl_hi = vec![[f64::NEG_INFINITY; 2]; n_isl];
    let mut isl_area = vec![0.0_f64; n_isl];
    let mut swept: Vec<SweptTri> = Vec::new();

    for (isl_id, isl) in islands.iter().enumerate() {
        for &[u, v] in &isl.uvs {
            isl_lo[isl_id][0] = isl_lo[isl_id][0].min(u);
            isl_lo[isl_id][1] = isl_lo[isl_id][1].min(v);
            isl_hi[isl_id][0] = isl_hi[isl_id][0].max(u);
            isl_hi[isl_id][1] = isl_hi[isl_id][1].max(v);
        }
        for &tri in &isl.triangles {
            let p0 = isl.uvs[tri[0] as usize];
            let mut p1 = isl.uvs[tri[1] as usize];
            let mut p2 = isl.uvs[tri[2] as usize];
            let signed = edge_fn(p0[0], p0[1], p1[0], p1[1], p2[0], p2[1]);
            if !signed.is_finite() || signed.abs() <= EXACT_OVERLAP_AREA_EPS {
                continue;
            }
            if signed < 0.0 {
                std::mem::swap(&mut p1, &mut p2);
            }
            isl_area[isl_id] = 0.5_f64.mul_add(signed.abs(), isl_area[isl_id]);
            swept.push(SweptTri {
                island: isl_id,
                pts: [p0, p1, p2],
                min_u: p0[0].min(p1[0]).min(p2[0]),
                max_u: p0[0].max(p1[0]).max(p2[0]),
                min_v: p0[1].min(p1[1]).min(p2[1]),
                max_v: p0[1].max(p1[1]).max(p2[1]),
            });
        }
    }

    swept.sort_by(|a, b| a.min_u.total_cmp(&b.min_u));

    let mut self_pairs = 0_usize;
    let mut self_area = 0.0_f64;
    let mut pair_stats: HashMap<(usize, usize), (usize, f64)> = HashMap::new();

    for i in 0..swept.len() {
        let a = &swept[i];
        for b in &swept[(i + 1)..] {
            if b.min_u >= a.max_u - BOX_EPS {
                break;
            }
            if b.max_v <= a.min_v + BOX_EPS || a.max_v <= b.min_v + BOX_EPS {
                continue;
            }
            let inter = tri_intersection_area_2d(a.pts, b.pts);
            if inter <= EXACT_OVERLAP_AREA_EPS {
                continue;
            }
            if a.island == b.island {
                self_pairs += 1;
                self_area += inter;
            } else {
                let key = if a.island < b.island {
                    (a.island, b.island)
                } else {
                    (b.island, a.island)
                };
                let entry = pair_stats.entry(key).or_insert((0, 0.0));
                entry.0 += 1;
                entry.1 += inter;
            }
        }
    }

    let mut uf: Vec<usize> = (0..n_isl).collect();
    let mut unintended_pairs = self_pairs;
    let mut unintended_area = self_area;

    for ((i, j), (cnt, area)) in pair_stats {
        let a_min = isl_area[i].min(isl_area[j]);
        let a_max = isl_area[i].max(isl_area[j]);
        let span_u = (isl_hi[i][0] - isl_lo[i][0]).max(isl_hi[j][0] - isl_lo[j][0]);
        let span_v = (isl_hi[i][1] - isl_lo[i][1]).max(isl_hi[j][1] - isl_lo[j][1]);
        let tol_u = (STACK_BBOX_REL_TOL * span_u).max(STACK_BBOX_MIN_TOL);
        let tol_v = (STACK_BBOX_REL_TOL * span_v).max(STACK_BBOX_MIN_TOL);
        let bbox_close = (isl_lo[i][0] - isl_lo[j][0]).abs() <= tol_u
            && (isl_hi[i][0] - isl_hi[j][0]).abs() <= tol_u
            && (isl_lo[i][1] - isl_lo[j][1]).abs() <= tol_v
            && (isl_hi[i][1] - isl_hi[j][1]).abs() <= tol_v;
        let is_stacked = bbox_close
            && a_max > EXACT_OVERLAP_AREA_EPS
            && (a_min / a_max) >= STACK_AREA_RATIO_MIN
            && area >= STACK_AREA_RATIO_MIN * a_max;
        if is_stacked {
            let ri = find_root(&mut uf, i);
            let rj = find_root(&mut uf, j);
            if ri != rj {
                if ri < rj {
                    uf[rj] = ri;
                } else {
                    uf[ri] = rj;
                }
            }
        } else {
            unintended_pairs += cnt;
            unintended_area += area;
        }
    }

    let stack_group_by_island = (0..n_isl)
        .map(|i| {
            let r = find_root(&mut uf, i);
            u32::try_from(r).unwrap_or(u32::MAX)
        })
        .collect();

    ExactOverlapSummary {
        stack_group_by_island,
        exact_overlap_pairs: unintended_pairs,
        unintended_area_uv: unintended_area,
    }
}

#[allow(clippy::too_many_arguments)]
fn rasterize_tri_in_tile(
    tiles: &mut BTreeMap<(i32, i32), Vec<PixelHit>>,
    tile_u: i32,
    tile_v: i32,
    tri: [(f64, f64); 3],
    isl_id: u32,
    stack_group: u32,
    raster_res: usize,
    res_f: f64,
) {
    let base_u = f64::from(tile_u);
    let base_v = f64::from(tile_v);
    let (ax, ay) = ((tri[0].0 - base_u) * res_f, (tri[0].1 - base_v) * res_f);
    let (bx, by) = ((tri[1].0 - base_u) * res_f, (tri[1].1 - base_v) * res_f);
    let (cx, cy) = ((tri[2].0 - base_u) * res_f, (tri[2].1 - base_v) * res_f);
    let min_x = ax.min(bx).min(cx).floor().max(0.0);
    let max_x = ax.max(bx).max(cx).ceil().min(res_f);
    let min_y = ay.min(by).min(cy).floor().max(0.0);
    let max_y = ay.max(by).max(cy).ceil().min(res_f);
    if min_x >= max_x || min_y >= max_y {
        return;
    }
    let hits = tiles
        .entry((tile_u, tile_v))
        .or_insert_with(|| vec![PixelHit::default(); raster_res * raster_res]);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let (x0, x1, y0, y1) = (min_x as usize, max_x as usize, min_y as usize, max_y as usize);
    for py in y0..y1 {
        #[allow(clippy::cast_precision_loss)]
        let y = (py as f64) + 0.5;
        let row_off = py * raster_res;
        for px in x0..x1 {
            #[allow(clippy::cast_precision_loss)]
            let x = (px as f64) + 0.5;
            if edge_inside(ax, ay, bx, by, x, y)
                && edge_inside(bx, by, cx, cy, x, y)
                && edge_inside(cx, cy, ax, ay, x, y)
            {
                let cell = &mut hits[row_off + px];
                if cell.depth == 0 {
                    cell.first_island = isl_id;
                    cell.first_group = stack_group;
                } else if cell.first_island == isl_id || cell.first_group != stack_group {
                    cell.unintended = true;
                }
                cell.depth = cell.depth.saturating_add(1);
            }
        }
    }
}

fn tile_span_for_tri(tri: [(f64, f64); 3]) -> (std::ops::RangeInclusive<i32>, std::ops::RangeInclusive<i32>) {
    const MAX_TRI_TILES: i64 = 100;
    const TILE_UPPER_EPS: f64 = 1e-9;

    let min_u = tri[0].0.min(tri[1].0).min(tri[2].0);
    let max_u = tri[0].0.max(tri[1].0).max(tri[2].0);
    let min_v = tri[0].1.min(tri[1].1).min(tri[2].1);
    let max_v = tri[0].1.max(tri[1].1).max(tri[2].1);
    #[allow(clippy::cast_possible_truncation)]
    let u_lo = min_u.floor() as i32;
    #[allow(clippy::cast_possible_truncation)]
    let u_hi = ((max_u - TILE_UPPER_EPS).floor() as i32).max(u_lo);
    #[allow(clippy::cast_possible_truncation)]
    let v_lo = min_v.floor() as i32;
    #[allow(clippy::cast_possible_truncation)]
    let v_hi = ((max_v - TILE_UPPER_EPS).floor() as i32).max(v_lo);

    let count_u = i64::from(u_hi) - i64::from(u_lo) + 1;
    let count_v = i64::from(v_hi) - i64::from(v_lo) + 1;
    if count_u.saturating_mul(count_v) > MAX_TRI_TILES {
        #[allow(clippy::cast_possible_truncation)]
        let cu = ((tri[0].0 + tri[1].0 + tri[2].0) / 3.0).floor() as i32;
        #[allow(clippy::cast_possible_truncation)]
        let cv = ((tri[0].1 + tri[1].1 + tri[2].1) / 3.0).floor() as i32;
        (cu..=cu, cv..=cv)
    } else {
        (u_lo..=u_hi, v_lo..=v_hi)
    }
}

fn rasterize_coverage(
    islands: &[IslandMesh],
    stack_group_by_island: &[u32],
    unintended_area_uv: f64,
    raster_res: usize,
) -> (f64, f64, f64, f64, f64) {
    #[allow(clippy::cast_precision_loss)]
    let res_f = raster_res as f64;
    let mut tiles: BTreeMap<(i32, i32), Vec<PixelHit>> = BTreeMap::new();

    for (isl_idx, isl) in islands.iter().enumerate() {
        let isl_u32 = u32::try_from(isl_idx).unwrap_or(u32::MAX);
        let group = stack_group_by_island[isl_idx];
        for &tri_idx in &isl.triangles {
            let p0 = isl.uvs[tri_idx[0] as usize];
            let mut p1 = isl.uvs[tri_idx[1] as usize];
            let mut p2 = isl.uvs[tri_idx[2] as usize];
            let area = edge_fn(p0[0], p0[1], p1[0], p1[1], p2[0], p2[1]);
            if !area.is_finite() || area.abs() <= 1e-12 {
                continue;
            }
            if area < 0.0 {
                std::mem::swap(&mut p1, &mut p2);
            }
            let tri = [p0.into(), p1.into(), p2.into()];
            let (u_range, v_range) = tile_span_for_tri(tri);
            for tile_v in v_range {
                for tile_u in u_range.clone() {
                    rasterize_tri_in_tile(&mut tiles, tile_u, tile_v, tri, isl_u32, group, raster_res, res_f);
                }
            }
        }
    }

    let mut covered = 0_u64;
    let mut overlapped = 0_u64;
    let mut stacked_only = 0_u64;
    let mut unintended_px = 0_u64;
    let mut total_hits = 0_u64;
    let mut occupied_tiles = 0_usize;
    for hits in tiles.values() {
        let mut tile_covered = 0_u64;
        for cell in hits {
            if cell.depth > 0 {
                tile_covered += 1;
                total_hits += u64::from(cell.depth);
                if cell.depth > 1 {
                    overlapped += 1;
                    if cell.unintended {
                        unintended_px += 1;
                    } else {
                        stacked_only += 1;
                    }
                }
            }
        }
        if tile_covered > 0 {
            occupied_tiles += 1;
            covered += tile_covered;
        }
    }
    #[allow(clippy::cast_precision_loss)]
    let total_px = (occupied_tiles.max(1) * raster_res * raster_res) as f64;
    #[allow(clippy::cast_precision_loss)]
    let utilization = (covered as f64) / total_px;
    #[allow(clippy::cast_precision_loss)]
    let overlap_fraction = if covered > 0 {
        (overlapped as f64) / (covered as f64)
    } else {
        0.0
    };
    #[allow(clippy::cast_precision_loss)]
    let stacked_overlap_fraction = if covered > 0 {
        (stacked_only as f64) / (covered as f64)
    } else {
        0.0
    };
    #[allow(clippy::cast_precision_loss)]
    let raster_unintended = if covered > 0 {
        (unintended_px as f64) / (covered as f64)
    } else {
        0.0
    };
    #[allow(clippy::cast_precision_loss)]
    let covered_uv_area = (covered as f64) / ((raster_res * raster_res) as f64);
    let exact_unintended_frac = if unintended_area_uv > 0.0 && covered_uv_area > AREA_EPS {
        (unintended_area_uv / covered_uv_area).min(1.0)
    } else if unintended_area_uv > 0.0 {
        1.0
    } else {
        0.0
    };
    let unintended_overlap_fraction = raster_unintended.max(exact_unintended_frac);
    let overlap_fraction = overlap_fraction.max((stacked_overlap_fraction + unintended_overlap_fraction).min(1.0));
    #[allow(clippy::cast_precision_loss)]
    let mean_stack_depth = if covered > 0 {
        (total_hits as f64) / (covered as f64)
    } else {
        0.0
    };
    (
        utilization,
        overlap_fraction,
        stacked_overlap_fraction,
        unintended_overlap_fraction,
        mean_stack_depth,
    )
}

fn weighted_percentile(samples: &mut [(f64, f64)], quantile: f64, default: f64) -> f64 {
    if samples.is_empty() {
        return default;
    }
    samples.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total_w: f64 = samples.iter().map(|&(_, w)| w).sum();
    if total_w <= AREA_EPS {
        return default;
    }
    let target = (quantile.clamp(0.0, 1.0)) * total_w;
    let mut acc = 0.0_f64;
    for &(val, w) in samples.iter() {
        acc += w;
        if acc >= target {
            return val;
        }
    }
    samples.last().map_or(default, |&(v, _)| v)
}

fn compute_anisotropy(
    islands: &[IslandMesh],
    regions: &BTreeMap<String, Vec<bool>>,
    face_mask: Option<&[bool]>,
) -> (f64, f64, BTreeMap<String, f64>) {
    let mut global_samples: Vec<(f64, f64)> = Vec::new();
    let mut per_face: HashMap<usize, Vec<(f64, f64)>> = HashMap::new();

    for isl in islands {
        for (&tri, &face_idx) in isl.triangles.iter().zip(isl.tri_faces.iter()) {
            if let Some((a3, s1, s2)) = triangle_jacobian_sv(isl, tri, 1.0) {
                let kappa = (s1 / s2).max(1.0);
                global_samples.push((kappa, a3));
                if !regions.is_empty() {
                    per_face.entry(face_idx).or_default().push((kappa, a3));
                }
            }
        }
    }

    let p50 = weighted_percentile(&mut global_samples, 0.50, 1.0);
    let p95 = weighted_percentile(&mut global_samples, 0.95, 1.0);

    let mut by_region = BTreeMap::new();
    for (name, mask) in regions {
        let mut reg_samples: Vec<(f64, f64)> = Vec::new();
        for (f, &in_reg) in mask.iter().enumerate() {
            if in_reg
                && face_mask.is_none_or(|m| m[f])
                && let Some(tris) = per_face.get(&f)
            {
                reg_samples.extend_from_slice(tris);
            }
        }
        if !reg_samples.is_empty() {
            by_region.insert(name.clone(), weighted_percentile(&mut reg_samples, 0.95, 1.0));
        }
    }

    (p50, p95, by_region)
}

fn compute_meridian_v_alignment(
    poly: &PolyMesh<'_>,
    corner_uvs: &[[f32; 2]],
    face_mask: Option<&[bool]>,
) -> (f64, f64) {
    let mut samples: Vec<(f64, f64)> = Vec::new();
    let mut weighted_sum = 0.0_f64;
    let mut weight_total = 0.0_f64;

    for (f, &sz_u32) in poly.face_sizes.iter().enumerate() {
        if face_mask.is_some_and(|m| !m[f]) {
            continue;
        }
        let start = poly.face_starts[f];
        let sz = sz_u32 as usize;
        for e in 0..sz {
            let ca = start + e;
            let cb = start + (e + 1) % sz;
            let ua = corner_uvs[ca];
            let ub = corner_uvs[cb];
            let du = (f64::from(ub[0]) - f64::from(ua[0])).abs();
            let dv = (f64::from(ub[1]) - f64::from(ua[1])).abs();
            if du.hypot(dv) <= 1e-12 || dv < du {
                continue;
            }
            let pa = poly.positions[poly.corners[ca] as usize];
            let pb = poly.positions[poly.corners[cb] as usize];
            let len3d = DVec3::new(f64::from(pa[0]), f64::from(pa[1]), f64::from(pa[2]))
                .distance(DVec3::new(f64::from(pb[0]), f64::from(pb[1]), f64::from(pb[2])))
                .max(1e-9);
            let angle_deg = du.atan2(dv).to_degrees();
            samples.push((angle_deg, len3d));
            weighted_sum = angle_deg.mul_add(len3d, weighted_sum);
            weight_total += len3d;
        }
    }

    if samples.is_empty() || weight_total <= AREA_EPS {
        return (0.0, 0.0);
    }
    let mean_deg = weighted_sum / weight_total;
    let p95_deg = weighted_percentile(&mut samples, 0.95, 0.0);
    (mean_deg, p95_deg)
}

fn compute_upright_fraction(islands: &[IslandMesh]) -> f64 {
    let mut vert_area = 0.0_f64;
    let mut aligned_area = 0.0_f64;
    for isl in islands {
        for &tri in &isl.triangles {
            let p0 = DVec3::from_array(isl.positions[tri[0] as usize]);
            let p1 = DVec3::from_array(isl.positions[tri[1] as usize]);
            let p2 = DVec3::from_array(isl.positions[tri[2] as usize]);
            let cross = (p1 - p0).cross(p2 - p0);
            let two_area = cross.length();
            if two_area <= AREA_EPS {
                continue;
            }
            let normal = cross / two_area;
            let y_tan_sq = 1.0_f64.mul_add(1.0, -(normal.y * normal.y)).max(0.0);
            if y_tan_sq.sqrt() < MIN_VERT_PROJ {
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
            let dy1 = p1.y - p0.y;
            let dy2 = p2.y - p0.y;
            let gu = dy1.mul_add(dv2, -dy2 * dv1) / det;
            let gv = du1.mul_add(dy2, -du2 * dy1) / det;
            let grad_len = gu.hypot(gv);
            if grad_len <= 1e-12 || !grad_len.is_finite() {
                continue;
            }
            let area = 0.5 * two_area;
            vert_area += area;
            // Canonical top-left V-down convention maps 3D +Y to decreasing V (-V).
            if -gv / grad_len >= UPRIGHT_COS_TOL {
                aligned_area += area;
            }
        }
    }
    if vert_area > AREA_EPS {
        aligned_area / vert_area
    } else {
        0.0
    }
}

fn compute_stretch_and_flips(islands: &[IslandMesh]) -> (usize, f64, f64) {
    let mut flipped_triangles = 0_usize;
    let mut total_3d = 0.0_f64;
    let mut total_abs_2d = 0.0_f64;
    for isl in islands {
        for &tri in &isl.triangles {
            let a3 = tri_area_3d(&isl.positions, tri);
            let a2 = tri_signed_area_2d(&isl.uvs, tri);
            total_3d += a3;
            if is_flipped_area(a2) {
                flipped_triangles += 1;
            }
            if a2.is_finite() {
                total_abs_2d += a2.abs();
            }
        }
    }
    let global_scale = if total_3d > AREA_EPS && total_abs_2d > AREA_EPS {
        (total_abs_2d / total_3d).sqrt()
    } else {
        1.0
    };
    let mut weighted_l2_sq = 0.0_f64;
    let mut stretch_linf = 1.0_f64;
    for isl in islands {
        for &tri in &isl.triangles {
            if let Some((a3, l2_sq_term, gamma_max)) = triangle_stretch(isl, tri, global_scale) {
                weighted_l2_sq = a3.mul_add(l2_sq_term, weighted_l2_sq);
                stretch_linf = stretch_linf.max(gamma_max);
            }
        }
    }
    let stretch_l2 = if total_3d > AREA_EPS {
        (weighted_l2_sq / total_3d).sqrt()
    } else {
        1.0
    };
    (flipped_triangles, stretch_l2, stretch_linf)
}

fn compute_out_of_unit_fraction(
    corner_uvs: &[[f32; 2]],
    face_starts: &[usize],
    face_sizes: &[u32],
    face_mask: Option<&[bool]>,
) -> f64 {
    let mut sel_corners = 0_usize;
    let mut out_corners = 0_usize;
    for (f, &sz_u32) in face_sizes.iter().enumerate() {
        if face_mask.is_some_and(|m| !m[f]) {
            continue;
        }
        let start = face_starts[f];
        let sz = sz_u32 as usize;
        for k in 0..sz {
            let [u, v] = corner_uvs[start + k];
            let uf = f64::from(u);
            let vf = f64::from(v);
            sel_corners += 1;
            if !uf.is_finite()
                || !vf.is_finite()
                || uf < -OUT_OF_UNIT_EPS
                || uf > 1.0 + OUT_OF_UNIT_EPS
                || vf < -OUT_OF_UNIT_EPS
                || vf > 1.0 + OUT_OF_UNIT_EPS
            {
                out_corners += 1;
            }
        }
    }
    #[allow(clippy::cast_precision_loss)]
    if sel_corners > 0 {
        (out_corners as f64) / (sel_corners as f64)
    } else {
        0.0
    }
}

/// Inspects any UV channel on a polygon mesh and returns quantitative UV quality metrics.
pub fn uv_inspect(
    positions: &[[f32; 3]],
    face_sizes: &[u32],
    corners: &[u32],
    corner_uvs: &[[f32; 2]],
    regions: &BTreeMap<String, Vec<bool>>,
    face_mask: Option<&[bool]>,
    resolution: u32,
) -> Result<UvInspectReport, String> {
    if resolution == 0 {
        return Err("resolution must be positive".into());
    }
    let face_starts = validate_poly_mesh(positions, face_sizes, corners)?;
    if corner_uvs.len() != corners.len() {
        return Err(format!(
            "corner_uvs length ({}) does not match corner count ({})",
            corner_uvs.len(),
            corners.len()
        ));
    }
    if let Some(mask) = face_mask
        && mask.len() != face_sizes.len()
    {
        return Err(format!(
            "face_mask length ({}) does not match face count ({})",
            mask.len(),
            face_sizes.len()
        ));
    }
    for (f, &sz_u32) in face_sizes.iter().enumerate() {
        if face_mask.is_some_and(|m| !m[f]) {
            continue;
        }
        let start = face_starts[f];
        let sz = sz_u32 as usize;
        for k in 0..sz {
            let c_idx = start + k;
            let [u, v] = corner_uvs[c_idx];
            if !u.is_finite() || !v.is_finite() {
                return Err(format!("corner UV {c_idx} is non-finite"));
            }
        }
    }

    let poly = PolyMesh {
        positions,
        face_sizes,
        face_starts: &face_starts,
        corners,
    };
    let (islands, _) = extract_uv_islands(&poly, corner_uvs, face_mask);
    let (flipped_triangles, stretch_l2, stretch_linf) = compute_stretch_and_flips(&islands);
    let exact = analyze_exact_overlaps(&islands);
    let exact_overlap_px = exact.unintended_area_uv * f64::from(resolution) * f64::from(resolution);

    let raster_res = (resolution as usize).clamp(RASTER_MIN_RES, RASTER_MAX_RES);
    let (utilization, overlap_fraction, stacked_overlap_fraction, unintended_overlap_fraction, mean_stack_depth) =
        rasterize_coverage(
            &islands,
            &exact.stack_group_by_island,
            exact.unintended_area_uv,
            raster_res,
        );

    let (anisotropy_p50, anisotropy_p95, anisotropy_p95_by_region) = compute_anisotropy(&islands, regions, face_mask);
    let hv_aligned_fraction = compute_hv_aligned_fraction(corner_uvs, &face_starts, face_sizes, face_mask, HV_TOL_DEG);
    let (meridian_v_angle_mean_deg, meridian_v_angle_p95_deg) =
        compute_meridian_v_alignment(&poly, corner_uvs, face_mask);
    let upright_fraction = compute_upright_fraction(&islands);
    let texel_density_by_region = compute_region_texel_density(&poly, corner_uvs, regions, face_mask);
    let out_of_unit_fraction = compute_out_of_unit_fraction(corner_uvs, &face_starts, face_sizes, face_mask);
    let min_border_px = compute_min_border_px(corner_uvs, &face_starts, face_sizes, face_mask, resolution, true);

    Ok(UvInspectReport {
        islands: islands.len(),
        utilization,
        overlap_fraction,
        stacked_overlap_fraction,
        unintended_overlap_fraction,
        exact_overlap_pairs: exact.exact_overlap_pairs,
        exact_overlap_px,
        mean_stack_depth,
        flipped_triangles,
        stretch_l2,
        stretch_linf,
        anisotropy_p50,
        anisotropy_p95,
        anisotropy_p95_by_region,
        hv_aligned_fraction,
        meridian_v_angle_mean_deg,
        meridian_v_angle_p95_deg,
        upright_fraction,
        texel_density_by_region,
        out_of_unit_fraction,
        min_border_px,
    })
}
