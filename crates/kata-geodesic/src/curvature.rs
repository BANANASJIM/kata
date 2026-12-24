//! Polygon-native discrete mean and Gaussian surface curvature via vendored geometry-central.

use std::ffi::c_char;

unsafe extern "C" {
    fn kata_surface_curvature(
        xyz: *const f64,
        vertices: usize,
        poly_vertices: *const u32,
        total_corners: usize,
        poly_offsets: *const u32,
        faces: usize,
        out_mean: *mut f64,
        out_gaussian: *mut f64,
        out_is_boundary: *mut u8,
        out_is_non_manifold: *mut u8,
        error: *mut c_char,
        error_length: usize,
    ) -> i32;
}

/// Per-vertex discrete curvature outputs and manifold/boundary flags on a compacted polygon surface.
#[derive(Clone, Debug, PartialEq)]
pub struct CurvatureResult {
    /// Signed mean curvature `H` in `1/m` (`+` convex outward, `-` concave, `0` flat).
    pub mean: Vec<f64>,
    /// Gaussian curvature `K` in `1/m^2`.
    pub gaussian: Vec<f64>,
    /// Whether each vertex lies on a manifold open boundary.
    pub is_boundary: Vec<bool>,
    /// Whether each vertex is topologically non-manifold.
    pub is_non_manifold: Vec<bool>,
}

/// Computes discrete signed mean curvature (`1/m`) and Gaussian curvature (`1/m^2`) on a polygon mesh.
///
/// `poly_offsets` has `faces + 1` entries slicing `poly_vertices` into individual polygon corner loops.
/// Every vertex in `0..positions.len()` must be referenced by at least one polygon.
pub fn surface_curvature(
    positions: &[[f64; 3]],
    poly_vertices: &[u32],
    poly_offsets: &[u32],
) -> Result<CurvatureResult, String> {
    if poly_offsets.len() < 2 {
        return Err("surface curvature requires at least one polygon".into());
    }
    if poly_offsets[0] != 0 || poly_offsets[poly_offsets.len() - 1] as usize != poly_vertices.len() {
        return Err("polygon offsets do not match total corner count".into());
    }
    for pair in poly_offsets.windows(2) {
        let [begin, end] = [pair[0], pair[1]];
        if end < begin || end as usize > poly_vertices.len() || (end - begin) < 3 {
            return Err("invalid or non-monotonic polygon offsets".into());
        }
    }
    let faces = poly_offsets.len() - 1;
    let n = positions.len();
    let mut mean = vec![0.0_f64; n];
    let mut gaussian = vec![0.0_f64; n];
    let mut is_boundary = vec![0_u8; n];
    let mut is_non_manifold = vec![0_u8; n];
    let mut error = [0 as c_char; 512];

    // SAFETY: all input/output buffers outlive the call with matching lengths; `error` is NUL-terminated.
    let status = unsafe {
        kata_surface_curvature(
            positions.as_flattened().as_ptr(),
            n,
            poly_vertices.as_ptr(),
            poly_vertices.len(),
            poly_offsets.as_ptr(),
            faces,
            mean.as_mut_ptr(),
            gaussian.as_mut_ptr(),
            is_boundary.as_mut_ptr(),
            is_non_manifold.as_mut_ptr(),
            error.as_mut_ptr(),
            error.len(),
        )
    };
    if status != 0 {
        return Err(crate::message(&error));
    }
    Ok(CurvatureResult {
        mean,
        gaussian,
        is_boundary: is_boundary.into_iter().map(|b| b != 0).collect(),
        is_non_manifold: is_non_manifold.into_iter().map(|b| b != 0).collect(),
    })
}

#[cfg(test)]
mod tests {
    use super::surface_curvature;
    use std::collections::HashMap;

    fn pack_polygons(polys: &[Vec<u32>]) -> (Vec<u32>, Vec<u32>) {
        let mut verts = Vec::new();
        let mut offsets = Vec::with_capacity(polys.len() + 1);
        offsets.push(0);
        for poly in polys {
            verts.extend_from_slice(poly);
            offsets.push(u32::try_from(verts.len()).expect("corner count fits u32"));
        }
        (verts, offsets)
    }

    // Subdivided icosahedron projected onto a sphere of `radius`.
    fn icosphere(radius: f64, subdivisions: usize) -> (Vec<[f64; 3]>, Vec<Vec<u32>>) {
        let t = f64::midpoint(1.0, 5.0_f64.sqrt());
        let raw = [
            [-1.0, t, 0.0],
            [1.0, t, 0.0],
            [-1.0, -t, 0.0],
            [1.0, -t, 0.0],
            [0.0, -1.0, t],
            [0.0, 1.0, t],
            [0.0, -1.0, -t],
            [0.0, 1.0, -t],
            [t, 0.0, -1.0],
            [t, 0.0, 1.0],
            [-t, 0.0, -1.0],
            [-t, 0.0, 1.0],
        ];
        let normalize = |p: [f64; 3]| {
            let len = p[2].mul_add(p[2], p[1].mul_add(p[1], p[0] * p[0])).sqrt();
            [p[0] / len * radius, p[1] / len * radius, p[2] / len * radius]
        };
        let mut pts: Vec<[f64; 3]> = raw.into_iter().map(normalize).collect();
        let mut tris: Vec<[u32; 3]> = vec![
            [0, 11, 5],
            [0, 5, 1],
            [0, 1, 7],
            [0, 7, 10],
            [0, 10, 11],
            [1, 5, 9],
            [5, 11, 4],
            [11, 10, 2],
            [10, 7, 6],
            [7, 1, 8],
            [3, 9, 4],
            [3, 4, 2],
            [3, 2, 6],
            [3, 6, 8],
            [3, 8, 9],
            [4, 9, 5],
            [2, 4, 11],
            [6, 2, 10],
            [8, 6, 7],
            [9, 8, 1],
        ];
        for _ in 0..subdivisions {
            let mut mid_cache: HashMap<(u32, u32), u32> = HashMap::new();
            let mut midpoint = |a: u32, b: u32, pts: &mut Vec<[f64; 3]>| {
                let key = (a.min(b), a.max(b));
                if let Some(&idx) = mid_cache.get(&key) {
                    return idx;
                }
                let pa = pts[a as usize];
                let pb = pts[b as usize];
                let idx = u32::try_from(pts.len()).expect("idx");
                pts.push(normalize([
                    f64::midpoint(pa[0], pb[0]),
                    f64::midpoint(pa[1], pb[1]),
                    f64::midpoint(pa[2], pb[2]),
                ]));
                mid_cache.insert(key, idx);
                idx
            };
            let mut next = Vec::with_capacity(tris.len() * 4);
            for [a, b, c] in tris {
                let ab = midpoint(a, b, &mut pts);
                let bc = midpoint(b, c, &mut pts);
                let ca = midpoint(c, a, &mut pts);
                next.push([a, ab, ca]);
                next.push([b, bc, ab]);
                next.push([c, ca, bc]);
                next.push([ab, bc, ca]);
            }
            tris = next;
        }
        let polys = tris.into_iter().map(|tri| tri.to_vec()).collect();
        (pts, polys)
    }

    fn quad_grid(nx: usize, ny: usize, height: impl Fn(f64, f64) -> f64) -> (Vec<[f64; 3]>, Vec<Vec<u32>>) {
        let mut pts = Vec::with_capacity((nx + 1) * (ny + 1));
        for j in 0..=ny {
            #[allow(clippy::cast_precision_loss)]
            let y = -1.0 + 2.0 * (j as f64) / (ny as f64);
            for i in 0..=nx {
                #[allow(clippy::cast_precision_loss)]
                let x = -1.0 + 2.0 * (i as f64) / (nx as f64);
                pts.push([x, y, height(x, y)]);
            }
        }
        let mut polys = Vec::with_capacity(nx * ny);
        for j in 0..ny {
            for i in 0..nx {
                let v00 = u32::try_from(j * (nx + 1) + i).expect("idx");
                let v10 = v00 + 1;
                let v01 = u32::try_from((j + 1) * (nx + 1) + i).expect("idx");
                let v11 = v01 + 1;
                polys.push(vec![v00, v10, v11, v01]);
            }
        }
        (pts, polys)
    }

    #[test]
    fn sphere_and_inverted_sphere_match_analytical_curvature() {
        for radius in [0.5_f64, 0.01_f64] {
            let (pts, polys) = icosphere(radius, 3);
            let (pv, po) = pack_polygons(&polys);
            let res = surface_curvature(&pts, &pv, &po).expect("sphere curvature");
            let expected_h = 1.0 / radius;
            let expected_k = 1.0 / (radius * radius);
            assert!(res.is_boundary.iter().all(|&b| !b));
            assert!(res.is_non_manifold.iter().all(|&nm| !nm));
            for (&h, &k) in res.mean.iter().zip(&res.gaussian) {
                assert!(
                    (h - expected_h).abs() / expected_h < 0.02,
                    "R={radius}: expected H={expected_h}, got {h}"
                );
                assert!(
                    (k - expected_k).abs() / expected_k < 0.02,
                    "R={radius}: expected K={expected_k}, got {k}"
                );
            }

            // Flipping winding inverts outward normal -> H flips sign while K remains +1/R^2.
            let inv_polys: Vec<Vec<u32>> = polys.iter().map(|p| vec![p[0], p[2], p[1]]).collect();
            let (ipv, ipo) = pack_polygons(&inv_polys);
            let inv = surface_curvature(&pts, &ipv, &ipo).expect("inverted sphere curvature");
            for (&h, &k) in inv.mean.iter().zip(&inv.gaussian) {
                assert!((h + expected_h).abs() / expected_h < 0.02, "got H={h}");
                assert!((k - expected_k).abs() / expected_k < 0.02, "got K={k}");
            }
        }
    }

    #[test]
    fn saddle_and_plane_and_mirror_quad_cage_are_exact() {
        // Flat plane: H == 0, K == 0 everywhere (interior and open boundary).
        let (plane_pts, plane_polys) = quad_grid(6, 6, |_, _| 0.0);
        let (pv, po) = pack_polygons(&plane_polys);
        let plane = surface_curvature(&plane_pts, &pv, &po).expect("plane curvature");
        assert!(plane.mean.iter().all(|&h| h.abs() < 1e-12));
        assert!(plane.gaussian.iter().all(|&k| k.abs() < 1e-12));
        assert_eq!(plane.is_boundary.iter().filter(|&&b| b).count(), 24);

        // Quad saddle z = 0.5 * x * y: at origin (0,0,0), H = 0 and K = -0.25.
        let (saddle_pts, saddle_polys) = quad_grid(12, 12, |x, y| 0.5 * x * y);
        let (sv, so) = pack_polygons(&saddle_polys);
        let saddle = surface_curvature(&saddle_pts, &sv, &so).expect("saddle curvature");
        let center = 6 * 13 + 6;
        assert!(saddle.mean[center].abs() < 1e-6, "center H={}", saddle.mean[center]);
        assert!(
            (saddle.gaussian[center] + 0.25).abs() < 0.02,
            "center K={}",
            saddle.gaussian[center]
        );
        assert!(saddle.mean.iter().all(|v| v.is_finite()));
        assert!(saddle.gaussian.iter().all(|v| v.is_finite()));

        // Mirrored quad cage where -X half has flipped corner order (same outward normal) must be < 1e-6 symmetric.
        let (sym_pts, mut sym_polys) = quad_grid(8, 8, |x, y| {
            (0.15 * x.abs()).mul_add(y, (0.25 * y).mul_add(y, -0.3 * x * x))
        });
        for (idx, poly) in sym_polys.iter_mut().enumerate() {
            let col = idx % 8;
            if col < 4 {
                // Rotate start corner on the -X half to simulate mirrored face indexing while keeping outward winding.
                poly.rotate_left(1);
            }
        }
        let (mv, mo) = pack_polygons(&sym_polys);
        let sym = surface_curvature(&sym_pts, &mv, &mo).expect("symmetric quad curvature");
        for j in 0..=8 {
            for i in 0..4 {
                let left = j * 9 + i;
                let right = j * 9 + (8 - i);
                assert!(
                    (sym.mean[left] - sym.mean[right]).abs() < 1e-6,
                    "mean asymmetry at ({i},{j}): {} vs {}",
                    sym.mean[left],
                    sym.mean[right]
                );
                assert!(
                    (sym.gaussian[left] - sym.gaussian[right]).abs() < 1e-6,
                    "gaussian asymmetry at ({i},{j}): {} vs {}",
                    sym.gaussian[left],
                    sym.gaussian[right]
                );
            }
        }
    }

    #[test]
    fn non_manifold_fin_reports_flags_without_nan() {
        let pts = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
        ];
        let polys = vec![vec![0, 1, 2], vec![0, 3, 1], vec![0, 1, 4]];
        let (pv, po) = pack_polygons(&polys);
        let res = surface_curvature(&pts, &pv, &po).expect("non-manifold curvature");
        assert!(res.is_non_manifold[0] && res.is_non_manifold[1]);
        assert!(res.mean.iter().all(|v| v.is_finite()));
        assert!(res.gaussian.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn rejects_invalid_offsets_and_duplicate_polygon_vertices() {
        let pts = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        assert!(surface_curvature(&pts, &[0, 1, 2], &[0, 1_000_000, 3]).is_err());
        assert!(surface_curvature(&pts, &[], &[0, 10, 0]).is_err());
        assert!(surface_curvature(&pts, &[0, 1, 2, 1], &[0, 4]).is_err());
    }

    #[test]
    fn degenerate_zero_area_face_and_large_translation_keep_neighbors_finite() {
        // Curved open patch translated by 1e6 m with one adjacent collinear zero-area triangle along a border edge.
        let offset = [1.0e6, -2.0e6, 3.0e6];
        let (mut pts, mut polys) = quad_grid(8, 8, |x, y| -0.25 * y.mul_add(y, x * x));
        // Add a collinear point at the midpoint of border edge (0, 1) and attach a zero-area triangle.
        let p0 = pts[0];
        let p1 = pts[1];
        let mid_idx = u32::try_from(pts.len()).expect("idx");
        pts.push([
            f64::midpoint(p0[0], p1[0]),
            f64::midpoint(p0[1], p1[1]),
            f64::midpoint(p0[2], p1[2]),
        ]);
        polys.push(vec![1, 0, mid_idx]);
        for p in &mut pts {
            p[0] += offset[0];
            p[1] += offset[1];
            p[2] += offset[2];
        }
        let (pv, po) = pack_polygons(&polys);
        let res = surface_curvature(&pts, &pv, &po).expect("translated degenerate-neighbor curvature");
        assert!(res.mean.iter().all(|v| v.is_finite()));
        assert!(res.gaussian.iter().all(|v| v.is_finite()));
        // Center interior vertex on z = -0.25 * (x^2 + y^2) has exact H = +0.5, K = +0.25.
        let center = 4 * 9 + 4;
        assert!((res.mean[center] - 0.5).abs() < 0.03, "center H={}", res.mean[center]);
        assert!(
            (res.gaussian[center] - 0.25).abs() < 0.03,
            "center K={}",
            res.gaussian[center]
        );
        // Neighbors of the degenerate triangle (vertices 0 and 1) must stay finite and non-NaN.
        assert!(res.mean[0].is_finite() && res.mean[1].is_finite());
        assert!(res.mean[0].abs() > 1e-3 || res.mean[1].abs() > 1e-3);
    }
}
