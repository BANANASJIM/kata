//! Standalone UV quality inspection metrics (`uv_inspect`).

use super::{
    AREA_EPS, PolyMesh, compute_hv_aligned_fraction, compute_min_border_px, compute_region_texel_density,
    extract_uv_islands, is_flipped_area, tri_area_3d, tri_signed_area_2d, triangle_stretch, validate_poly_mesh,
};
use glam::DVec3;
use serde::Serialize;
use std::collections::BTreeMap;

const HV_TOL_DEG: f64 = 10.0;
const UPRIGHT_COS_TOL: f64 = 0.866_025_403_784_438_6; // cos(30 deg)
const MIN_VERT_PROJ: f64 = 0.2;
const OUT_OF_UNIT_EPS: f64 = 1e-5;
const RASTER_MAX_RES: usize = 512;
const RASTER_MIN_RES: usize = 64;

/// Comprehensive UV quality metrics returned by [`uv_inspect`].
#[derive(Clone, Debug, Serialize)]
pub struct UvInspectReport {
    pub islands: usize,
    pub utilization: f64,
    pub overlap_fraction: f64,
    pub mean_stack_depth: f64,
    pub flipped_triangles: usize,
    pub stretch_l2: f64,
    pub stretch_linf: f64,
    pub hv_aligned_fraction: f64,
    pub upright_fraction: f64,
    pub texel_density_by_region: BTreeMap<String, f64>,
    pub out_of_unit_fraction: f64,
    pub min_border_px: f64,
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

#[allow(clippy::too_many_arguments)]
fn rasterize_tri_in_tile(
    tiles: &mut BTreeMap<(i32, i32), Vec<u32>>,
    tile_u: i32,
    tile_v: i32,
    tri: [(f64, f64); 3],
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
    let depth = tiles
        .entry((tile_u, tile_v))
        .or_insert_with(|| vec![0_u32; raster_res * raster_res]);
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
                depth[row_off + px] = depth[row_off + px].saturating_add(1);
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
    corner_uvs: &[[f32; 2]],
    face_starts: &[usize],
    face_sizes: &[u32],
    face_mask: Option<&[bool]>,
    raster_res: usize,
) -> (f64, f64, f64) {
    #[allow(clippy::cast_precision_loss)]
    let res_f = raster_res as f64;
    let mut tiles: BTreeMap<(i32, i32), Vec<u32>> = BTreeMap::new();

    for (f, &sz_u32) in face_sizes.iter().enumerate() {
        if face_mask.is_some_and(|m| !m[f]) {
            continue;
        }
        let sz = sz_u32 as usize;
        let start = face_starts[f];
        for k in 1..(sz - 1) {
            let p0 = corner_uvs[start];
            let p1 = corner_uvs[start + k];
            let p2 = corner_uvs[start + k + 1];
            let (u0, v0) = (f64::from(p0[0]), f64::from(p0[1]));
            let (mut u1, mut v1) = (f64::from(p1[0]), f64::from(p1[1]));
            let (mut u2, mut v2) = (f64::from(p2[0]), f64::from(p2[1]));
            let area = edge_fn(u0, v0, u1, v1, u2, v2);
            if !area.is_finite() || area.abs() <= 1e-12 {
                continue;
            }
            if area < 0.0 {
                std::mem::swap(&mut u1, &mut u2);
                std::mem::swap(&mut v1, &mut v2);
            }
            let tri = [(u0, v0), (u1, v1), (u2, v2)];
            let (u_range, v_range) = tile_span_for_tri(tri);
            for tile_v in v_range {
                for tile_u in u_range.clone() {
                    rasterize_tri_in_tile(&mut tiles, tile_u, tile_v, tri, raster_res, res_f);
                }
            }
        }
    }

    let mut covered = 0_u64;
    let mut overlapped = 0_u64;
    let mut total_hits = 0_u64;
    let mut occupied_tiles = 0_usize;
    for depth in tiles.values() {
        let mut tile_covered = 0_u64;
        for &d in depth {
            if d > 0 {
                tile_covered += 1;
                total_hits += u64::from(d);
                if d > 1 {
                    overlapped += 1;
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
    let mean_stack_depth = if covered > 0 {
        (total_hits as f64) / (covered as f64)
    } else {
        0.0
    };
    (utilization, overlap_fraction, mean_stack_depth)
}

fn compute_upright_fraction(islands: &[super::IslandMesh]) -> f64 {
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

fn compute_stretch_and_flips(islands: &[super::IslandMesh]) -> (usize, f64, f64) {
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

    let raster_res = (resolution as usize).clamp(RASTER_MIN_RES, RASTER_MAX_RES);
    let (utilization, overlap_fraction, mean_stack_depth) =
        rasterize_coverage(corner_uvs, &face_starts, face_sizes, face_mask, raster_res);

    let hv_aligned_fraction = compute_hv_aligned_fraction(corner_uvs, &face_starts, face_sizes, face_mask, HV_TOL_DEG);
    let upright_fraction = compute_upright_fraction(&islands);
    let texel_density_by_region = compute_region_texel_density(&poly, corner_uvs, regions, face_mask);
    let out_of_unit_fraction = compute_out_of_unit_fraction(corner_uvs, &face_starts, face_sizes, face_mask);
    let min_border_px = compute_min_border_px(corner_uvs, &face_starts, face_sizes, face_mask, resolution, true);

    Ok(UvInspectReport {
        islands: islands.len(),
        utilization,
        overlap_fraction,
        mean_stack_depth,
        flipped_triangles,
        stretch_l2,
        stretch_linf,
        hv_aligned_fraction,
        upright_fraction,
        texel_density_by_region,
        out_of_unit_fraction,
        min_border_px,
    })
}
