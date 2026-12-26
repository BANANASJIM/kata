//! Intrinsic surface field solvers and polyline extraction via vendored geometry-central:
//! - [`vector_heat_field`]: tangent vector interpolation via Vector Heat Method
//! - [`heat_distance`]: geodesic distance scalar field via Heat Method
//! - [`tufted_fiedler`]: normalized Fiedler eigenvector via intrinsic Delaunay tufted Laplacian
//! - [`marching_isolines`]: triangle isoline extraction at target scalar levels
//! - [`stripe_polylines`]: flow-aligned surface polylines via Stripe Patterns

use std::ffi::c_char;
use std::ptr::NonNull;

#[repr(C)]
struct RawPolylines {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn kata_vector_heat_field(
        xyz: *const f64,
        vertices: usize,
        triangles: *const u32,
        faces: usize,
        seed_vertices: *const u32,
        seed_vectors: *const f64,
        n_seeds: usize,
        out_vectors: *mut f64,
        error: *mut c_char,
        error_length: usize,
    ) -> i32;

    fn kata_nearest_sources(
        xyz: *const f64,
        vertices: usize,
        triangles: *const u32,
        faces: usize,
        seeds: *const u32,
        count: usize,
        band: f64,
        nearest: *mut u32,
        error: *mut c_char,
        error_length: usize,
    ) -> i32;

    fn kata_heat_distance(
        xyz: *const f64,
        vertices: usize,
        triangles: *const u32,
        faces: usize,
        seed_vertices: *const u32,
        n_seeds: usize,
        out_distances: *mut f64,
        error: *mut c_char,
        error_length: usize,
    ) -> i32;

    fn kata_tufted_fiedler(
        xyz: *const f64,
        vertices: usize,
        triangles: *const u32,
        faces: usize,
        out_values: *mut f64,
        error: *mut c_char,
        error_length: usize,
    ) -> i32;

    fn kata_marching_isolines(
        xyz: *const f64,
        vertices: usize,
        triangles: *const u32,
        faces: usize,
        values: *const f64,
        isovalues: *const f64,
        n_isovalues: usize,
        error: *mut c_char,
        error_length: usize,
    ) -> *mut RawPolylines;

    fn kata_stripe_polylines(
        xyz: *const f64,
        vertices: usize,
        triangles: *const u32,
        faces: usize,
        tangent_field: *const f64,
        frequency: f64,
        error: *mut c_char,
        error_length: usize,
    ) -> *mut RawPolylines;

    fn kata_polylines_count(poly: *const RawPolylines) -> usize;
    fn kata_polylines_offsets(poly: *const RawPolylines) -> *const usize;
    fn kata_polylines_points(poly: *const RawPolylines) -> *const f64;
    fn kata_polylines_free(poly: *mut RawPolylines);
}

struct OwnedPolylines(NonNull<RawPolylines>);

impl OwnedPolylines {
    fn to_vecs(&self) -> Vec<Vec<[f64; 3]>> {
        // SAFETY: the handle is live until `self` is dropped.
        let count = unsafe { kata_polylines_count(self.0.as_ptr()) };
        if count == 0 {
            return Vec::new();
        }
        // SAFETY: `offsets` has `count + 1` valid entries and `points` has `3 * offsets[count]` entries.
        let offsets = unsafe { std::slice::from_raw_parts(kata_polylines_offsets(self.0.as_ptr()), count + 1) };
        let total_pts = offsets[count];
        let flat = if total_pts == 0 {
            &[]
        } else {
            // SAFETY: `total_pts > 0` implies `kata_polylines_points` returned a valid non-null pointer.
            unsafe { std::slice::from_raw_parts(kata_polylines_points(self.0.as_ptr()), total_pts * 3) }
        };
        let mut out = Vec::with_capacity(count);
        for window in offsets.windows(2) {
            let [start, end] = [window[0], window[1]];
            let mut chain = Vec::with_capacity(end - start);
            for i in start..end {
                chain.push([flat[3 * i], flat[3 * i + 1], flat[3 * i + 2]]);
            }
            out.push(chain);
        }
        out
    }
}

impl Drop for OwnedPolylines {
    fn drop(&mut self) {
        // SAFETY: the pointer came from a `kata_*` polyline constructor and is freed once.
        unsafe { kata_polylines_free(self.0.as_ptr()) }
    }
}

/// Interpolates sparse 3D tangent vector constraints across a manifold triangle mesh via the Vector Heat Method.
///
/// Returns one unit 3D tangent vector per vertex. Rejects non-manifold surfaces, unreferenced vertices,
/// unseeded connected components, and seed vectors orthogonal to the surface tangent plane.
pub fn vector_heat_field(
    positions: &[[f64; 3]],
    triangles: &[[u32; 3]],
    seed_vertices: &[u32],
    seed_vectors: &[[f64; 3]],
) -> Result<Vec<[f64; 3]>, String> {
    if seed_vertices.len() != seed_vectors.len() {
        return Err(format!(
            "seed_vertices length ({}) does not match seed_vectors length ({})",
            seed_vertices.len(),
            seed_vectors.len()
        ));
    }
    let mut out = vec![[0.0_f64; 3]; positions.len()];
    let mut error = [0 as c_char; 512];
    // SAFETY: all input/output slices outlive the call with matching lengths; `error` is NUL-terminated.
    let status = unsafe {
        kata_vector_heat_field(
            positions.as_flattened().as_ptr(),
            positions.len(),
            triangles.as_flattened().as_ptr(),
            triangles.len(),
            seed_vertices.as_ptr(),
            seed_vectors.as_flattened().as_ptr(),
            seed_vertices.len(),
            out.as_flattened_mut().as_mut_ptr(),
            error.as_mut_ptr(),
            error.len(),
        )
    };
    if status != 0 {
        return Err(crate::message(&error));
    }
    Ok(out)
}

/// Closest seed vertex by exact surface distance, leaving vertices outside the band mapped to themselves.
pub fn nearest_sources(
    positions: &[[f64; 3]],
    triangles: &[[u32; 3]],
    seeds: &[u32],
    band: f64,
) -> Result<Vec<u32>, String> {
    let mut nearest: Vec<_> = (0..).take(positions.len()).collect();
    let mut error = [0 as c_char; 512];
    // SAFETY: the inputs outlive the call, with one output index per vertex and a bounded error buffer.
    let status = unsafe {
        kata_nearest_sources(
            positions.as_flattened().as_ptr(),
            positions.len(),
            triangles.as_flattened().as_ptr(),
            triangles.len(),
            seeds.as_ptr(),
            seeds.len(),
            band,
            nearest.as_mut_ptr(),
            error.as_mut_ptr(),
            error.len(),
        )
    };
    if status != 0 {
        return Err(crate::message(&error));
    }
    Ok(nearest)
}

/// Computes smooth geodesic distances from `seed_vertices` across a manifold triangle mesh via the Heat Method.
pub fn heat_distance(
    positions: &[[f64; 3]],
    triangles: &[[u32; 3]],
    seed_vertices: &[u32],
) -> Result<Vec<f64>, String> {
    let mut out = vec![0.0_f64; positions.len()];
    let mut error = [0 as c_char; 512];
    // SAFETY: all slices outlive the call with matching lengths; `error` is NUL-terminated.
    let status = unsafe {
        kata_heat_distance(
            positions.as_flattened().as_ptr(),
            positions.len(),
            triangles.as_flattened().as_ptr(),
            triangles.len(),
            seed_vertices.as_ptr(),
            seed_vertices.len(),
            out.as_mut_ptr(),
            error.as_mut_ptr(),
            error.len(),
        )
    };
    if status != 0 {
        return Err(crate::message(&error));
    }
    Ok(out)
}

/// Computes the normalized `[0, 1]` Fiedler vector (2nd smallest non-trivial eigenvector) via the tufted
/// intrinsic Delaunay Laplacian. Supports open boundaries and non-manifold triangle meshes.
pub fn tufted_fiedler(positions: &[[f64; 3]], triangles: &[[u32; 3]]) -> Result<Vec<f64>, String> {
    let mut out = vec![0.0_f64; positions.len()];
    let mut error = [0 as c_char; 512];
    // SAFETY: all slices outlive the call with matching lengths; `error` is NUL-terminated.
    let status = unsafe {
        kata_tufted_fiedler(
            positions.as_flattened().as_ptr(),
            positions.len(),
            triangles.as_flattened().as_ptr(),
            triangles.len(),
            out.as_mut_ptr(),
            error.as_mut_ptr(),
            error.len(),
        )
    };
    if status != 0 {
        return Err(crate::message(&error));
    }
    Ok(out)
}

/// Extracts ordered 3D isoline polylines from a per-vertex scalar field at every level in `isovalues`.
pub fn marching_isolines(
    positions: &[[f64; 3]],
    triangles: &[[u32; 3]],
    values: &[f64],
    isovalues: &[f64],
) -> Result<Vec<Vec<[f64; 3]>>, String> {
    if values.len() != positions.len() {
        return Err(format!(
            "values length ({}) does not match vertex count ({})",
            values.len(),
            positions.len()
        ));
    }
    let mut error = [0 as c_char; 512];
    // SAFETY: all slices outlive the call with matching lengths; `error` is NUL-terminated.
    let raw = unsafe {
        kata_marching_isolines(
            positions.as_flattened().as_ptr(),
            positions.len(),
            triangles.as_flattened().as_ptr(),
            triangles.len(),
            values.as_ptr(),
            isovalues.as_ptr(),
            isovalues.len(),
            error.as_mut_ptr(),
            error.len(),
        )
    };
    NonNull::new(raw)
        .map(|ptr| OwnedPolylines(ptr).to_vecs())
        .ok_or_else(|| crate::message(&error))
}

/// Extracts evenly spaced flow-aligned surface polylines along `tangent_field` at `frequency` (cycles per metre).
pub fn stripe_polylines(
    positions: &[[f64; 3]],
    triangles: &[[u32; 3]],
    tangent_field: &[[f64; 3]],
    frequency: f64,
) -> Result<Vec<Vec<[f64; 3]>>, String> {
    if tangent_field.len() != positions.len() {
        return Err(format!(
            "tangent_field length ({}) does not match vertex count ({})",
            tangent_field.len(),
            positions.len()
        ));
    }
    let mut error = [0 as c_char; 512];
    // SAFETY: all slices outlive the call with matching lengths; `error` is NUL-terminated.
    let raw = unsafe {
        kata_stripe_polylines(
            positions.as_flattened().as_ptr(),
            positions.len(),
            triangles.as_flattened().as_ptr(),
            triangles.len(),
            tangent_field.as_flattened().as_ptr(),
            frequency,
            error.as_mut_ptr(),
            error.len(),
        )
    };
    NonNull::new(raw)
        .map(|ptr| OwnedPolylines(ptr).to_vecs())
        .ok_or_else(|| crate::message(&error))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn grid_sheet(nx: usize, ny: usize, width: f64, height: f64) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
        let mut pts = Vec::with_capacity((nx + 1) * (ny + 1));
        for j in 0..=ny {
            #[allow(clippy::cast_precision_loss)]
            let y = height * (j as f64) / (ny as f64);
            for i in 0..=nx {
                #[allow(clippy::cast_precision_loss)]
                let x = width * (i as f64) / (nx as f64);
                pts.push([x, y, 0.0]);
            }
        }
        let mut tris = Vec::with_capacity(2 * nx * ny);
        for j in 0..ny {
            for i in 0..nx {
                #[allow(clippy::cast_possible_truncation)]
                let v00 = (j * (nx + 1) + i) as u32;
                let v10 = v00 + 1;
                #[allow(clippy::cast_possible_truncation)]
                let v01 = ((j + 1) * (nx + 1) + i) as u32;
                let v11 = v01 + 1;
                tris.push([v00, v10, v11]);
                tris.push([v00, v11, v01]);
            }
        }
        (pts, tris)
    }

    fn dome_mesh(rings: usize, sectors: usize, radius: f64) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
        let mut pts = vec![[0.0, radius, 0.0]];
        for r in 1..=rings {
            #[allow(clippy::cast_precision_loss)]
            let theta = (0.5 * PI) * (r as f64) / (rings as f64);
            let st = theta.sin();
            let ct = theta.cos();
            for s in 0..sectors {
                #[allow(clippy::cast_precision_loss)]
                let phi = 2.0 * PI * (s as f64) / (sectors as f64);
                pts.push([radius * st * phi.cos(), radius * ct, radius * st * phi.sin()]);
            }
        }
        let mut tris = Vec::new();
        for s in 0..sectors {
            let next = (s + 1) % sectors;
            #[allow(clippy::cast_possible_truncation)]
            tris.push([0_u32, (1 + next) as u32, (1 + s) as u32]);
        }
        for r in 1..rings {
            let row0 = 1 + (r - 1) * sectors;
            let row1 = 1 + r * sectors;
            for s in 0..sectors {
                let next = (s + 1) % sectors;
                #[allow(clippy::cast_possible_truncation)]
                let (a, b, c, d) = (
                    (row0 + s) as u32,
                    (row0 + next) as u32,
                    (row1 + next) as u32,
                    (row1 + s) as u32,
                );
                tris.push([a, b, c]);
                tris.push([a, c, d]);
            }
        }
        (pts, tris)
    }

    #[test]
    fn vector_heat_field_transports_tangent_and_rejects_non_manifold() {
        let (pts, tris) = grid_sheet(6, 6, 1.0, 1.0);
        // Seed at center interior vertex (3, 3) -> index 3 * 7 + 3 = 24.
        let field = vector_heat_field(&pts, &tris, &[24], &[[1.0, 0.0, 0.0]]).expect("flat vector heat");
        assert_eq!(field.len(), pts.len());
        for (idx, v) in field.iter().enumerate() {
            let len = v[2].mul_add(v[2], v[1].mul_add(v[1], v[0] * v[0])).sqrt();
            assert!((len - 1.0).abs() < 1e-6);
            assert!(v[2].abs() < 1e-6);
            let col = idx % 7;
            let row = idx / 7;
            let is_interior = col > 0 && col < 6 && row > 0 && row < 6;
            if is_interior {
                assert!(
                    (v[0] - 1.0).abs() < 1e-2 && v[1].abs() < 0.05,
                    "interior vertex ({col},{row}): {v:?}"
                );
            }
        }

        // Non-manifold fin mesh must be rejected.
        let nm_pts = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., -1., 0.], [0., 0., 1.]];
        let nm_tris = [[0, 1, 2], [0, 1, 3], [0, 1, 4]];
        assert!(vector_heat_field(&nm_pts, &nm_tris, &[0], &[[1.0, 0.0, 0.0]]).is_err());
    }

    #[test]
    fn heat_distance_matches_geodesic_arc_on_dome() {
        let radius = 0.5;
        let (pts, tris) = dome_mesh(12, 24, radius);
        let dists = heat_distance(&pts, &tris, &[0]).expect("dome heat distance");
        assert_eq!(dists.len(), pts.len());
        assert!(dists[0] < 1e-2, "apex distance = {}", dists[0]);
        // Equator vertices sit at geodesic arc length (pi/2) * R from the apex.
        let expected_eq = 0.5 * PI * radius;
        let eq_start = pts.len() - 24;
        for &d in &dists[eq_start..] {
            assert!(
                (d - expected_eq).abs() < 0.06 * expected_eq,
                "expected ~{expected_eq:.4}, got {d:.4}"
            );
        }
    }

    #[test]
    fn tufted_fiedler_orders_strip_and_tolerates_non_manifold_fin() {
        let (mut pts, mut tris) = grid_sheet(12, 2, 2.0, 0.2);
        // Attach a non-manifold fin along an interior edge (3 triangles sharing one edge).
        let fin_tip = u32::try_from(pts.len()).expect("idx");
        pts.push([1.0, 0.1, 0.15]);
        let v_a = 6_u32;
        let v_b = 7_u32;
        tris.push([v_a, v_b, fin_tip]);

        let fiedler = tufted_fiedler(&pts, &tris).expect("non-manifold tufted fiedler");
        assert_eq!(fiedler.len(), pts.len());
        assert!(fiedler.iter().all(|&v| v.is_finite() && (0.0..=1.0).contains(&v)));
        // Monotone progression along the long X axis from x=0 to x=2.
        let left_val = fiedler[0];
        let right_val = fiedler[12];
        assert!(
            (right_val - left_val).abs() > 0.8,
            "left={left_val:.3}, right={right_val:.3}"
        );
    }

    #[test]
    fn marching_isolines_extracts_clean_contours() {
        let (pts, tris) = grid_sheet(8, 8, 1.0, 1.0);
        let vals: Vec<f64> = pts.iter().map(|p| p[1]).collect();
        let lines = marching_isolines(&pts, &tris, &vals, &[0.25, 0.75]).expect("isolines");
        assert_eq!(lines.len(), 2);
        for (line, target_y) in lines.iter().zip([0.25, 0.75]) {
            assert!(line.len() >= 9);
            for p in line {
                assert!((p[1] - target_y).abs() < 1e-6, "got y={}", p[1]);
                assert!(p[2].abs() < 1e-9);
            }
        }
    }

    #[test]
    fn stripe_polylines_align_with_tangent_field_and_spacing() {
        let (pts, tris) = grid_sheet(16, 16, 1.0, 1.0);
        let tangent = vec![[1.0, 0.0, 0.0]; pts.len()];
        let lines = stripe_polylines(&pts, &tris, &tangent, 4.0).expect("stripes");
        assert!(lines.len() >= 3 && lines.len() <= 6, "got {} stripes", lines.len());
        for line in &lines {
            assert!(line.len() >= 4);
            let mut along_x = 0.0;
            let mut along_y = 0.0;
            for pair in line.windows(2) {
                along_x += (pair[1][0] - pair[0][0]).abs();
                along_y += (pair[1][1] - pair[0][1]).abs();
            }
            assert!(
                along_x > 5.0 * along_y,
                "stripes should run along +X: along_x={along_x:.3}, along_y={along_y:.3}"
            );
        }
    }
}

#[test]
fn nearest_seed_can_cross_a_face_interior() {
    // Vertex 3 is sqrt(2) from 1 on the surface, but 2 along triangle edges.
    let points = [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.], [-1.5, 1., 0.]];
    let faces = [[0, 1, 2], [0, 2, 3], [0, 3, 4]];
    let nearest = nearest_sources(&points, &faces, &[1, 4], 1.45).expect("planar patch");
    assert_eq!(nearest[3], 1);
    let nearest = nearest_sources(&points, &faces, &[1, 4], 1.4).expect("smaller band");
    assert_eq!(nearest[3], 3);
}
