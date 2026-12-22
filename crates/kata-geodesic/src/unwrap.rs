//! Disk-topology UV parameterization via geometry-central BFF, LSCM, Tutte convex-disk fallback,
//! and SLIM (Symmetric Dirichlet local-global minimization with analytic flip-free line search).

use std::ffi::c_char;

unsafe extern "C" {
    fn kata_unwrap_island(
        xyz: *const f64,
        vertices: usize,
        triangles: *const u32,
        faces: usize,
        method: i32,
        iterations: usize,
        out_uv: *mut f64,
        out_used_tutte_fallback: *mut i32,
        out_iterations_run: *mut usize,
        error: *mut c_char,
        error_length: usize,
    ) -> i32;
}

/// Parameterization algorithm for a single topological-disk triangle mesh island.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum UnwrapMethod {
    Bff,
    Lscm,
    #[default]
    Slim,
}

impl UnwrapMethod {
    const fn code(self) -> i32 {
        match self {
            Self::Bff => 0,
            Self::Lscm => 1,
            Self::Slim => 2,
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bff => "bff",
            Self::Lscm => "lscm",
            Self::Slim => "slim",
        }
    }
}

/// Output of parameterizing a single topological-disk island.
#[derive(Clone, Debug)]
pub struct IslandUnwrap {
    pub uvs: Vec<[f64; 2]>,
    pub used_tutte_fallback: bool,
    pub iterations_run: usize,
}

/// Parameterizes a single connected, manifold, topological-disk triangle mesh.
///
/// Rejects closed surfaces, multi-boundary islands, nonzero-genus surfaces, non-manifold meshes,
/// unused vertices, and zero-area triangles with an actionable error message.
pub fn unwrap_island(
    positions: &[[f64; 3]],
    triangles: &[[u32; 3]],
    method: UnwrapMethod,
    iterations: usize,
) -> Result<IslandUnwrap, String> {
    let mut out_uv = vec![[0.0_f64; 2]; positions.len()];
    let mut used_tutte = 0_i32;
    let mut iterations_run = 0_usize;
    let mut error = [0 as c_char; 512];
    // SAFETY: every slice outlives the call and its length is passed; `out_uv` holds 2 f64 values per
    // vertex and the error buffer is always NUL-terminated within `error.len()`.
    let status = unsafe {
        kata_unwrap_island(
            positions.as_flattened().as_ptr(),
            positions.len(),
            triangles.as_flattened().as_ptr(),
            triangles.len(),
            method.code(),
            iterations,
            out_uv.as_flattened_mut().as_mut_ptr(),
            &raw mut used_tutte,
            &raw mut iterations_run,
            error.as_mut_ptr(),
            error.len(),
        )
    };
    if status != 0 {
        return Err(crate::message(&error));
    }
    Ok(IslandUnwrap {
        uvs: out_uv,
        used_tutte_fallback: used_tutte != 0,
        iterations_run,
    })
}

#[cfg(test)]
mod tests {
    use super::{UnwrapMethod, unwrap_island};
    use std::f64::consts::PI;

    fn dot3(a: [f64; 3], b: [f64; 3]) -> f64 {
        a[2].mul_add(b[2], a[1].mul_add(b[1], a[0] * b[0]))
    }

    fn norm3(a: [f64; 3]) -> f64 {
        dot3(a, a).sqrt()
    }

    fn cross3(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
        [
            a[1].mul_add(b[2], -a[2] * b[1]),
            a[2].mul_add(b[0], -a[0] * b[2]),
            a[0].mul_add(b[1], -a[1] * b[0]),
        ]
    }

    fn signed_area_2d(uvs: &[[f64; 2]], tri: [u32; 3]) -> f64 {
        let a = uvs[tri[0] as usize];
        let b = uvs[tri[1] as usize];
        let c = uvs[tri[2] as usize];
        0.5 * (b[0] - a[0]).mul_add(c[1] - a[1], -(b[1] - a[1]) * (c[0] - a[0]))
    }

    fn symmetric_dirichlet(positions: &[[f64; 3]], triangles: &[[u32; 3]], uvs: &[[f64; 2]]) -> f64 {
        let mut total_3d = 0.0;
        let mut total_2d = 0.0;
        for &t in triangles {
            let p0 = positions[t[0] as usize];
            let p1 = positions[t[1] as usize];
            let p2 = positions[t[2] as usize];
            let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
            total_3d = 0.5_f64.mul_add(norm3(cross3(e1, e2)), total_3d);
            total_2d += signed_area_2d(uvs, t);
        }
        let scale = (total_3d / total_2d).sqrt();
        let mut energy = 0.0;
        for &t in triangles {
            let p0 = positions[t[0] as usize];
            let p1 = positions[t[1] as usize];
            let p2 = positions[t[2] as usize];
            let e1 = [p1[0] - p0[0], p1[1] - p0[1], p1[2] - p0[2]];
            let e2 = [p2[0] - p0[0], p2[1] - p0[1], p2[2] - p0[2]];
            let x1 = norm3(e1);
            let d = dot3(e1, e2) / x1;
            let two_area = norm3(cross3(e1, e2));
            let a1 = 1.0 / x1;
            let b1 = -d / two_area;
            let b2 = x1 / two_area;
            let gx = [-a1, a1, 0.0];
            let gy = [-(b1 + b2), b1, b2];
            let mut jac = [[0.0_f64; 2]; 2];
            for k in 0..3 {
                let u = uvs[t[k] as usize][0] * scale;
                let v = uvs[t[k] as usize][1] * scale;
                jac[0][0] = gx[k].mul_add(u, jac[0][0]);
                jac[0][1] = gy[k].mul_add(u, jac[0][1]);
                jac[1][0] = gx[k].mul_add(v, jac[1][0]);
                jac[1][1] = gy[k].mul_add(v, jac[1][1]);
            }
            let det = jac[0][0].mul_add(jac[1][1], -jac[0][1] * jac[1][0]);
            let f2 = jac[1][1].mul_add(
                jac[1][1],
                jac[1][0].mul_add(jac[1][0], jac[0][1].mul_add(jac[0][1], jac[0][0] * jac[0][0])),
            );
            energy = ((0.5 * two_area / total_3d) * f2).mul_add(1.0 + 1.0 / (det * det), energy);
        }
        energy
    }

    /// Deep spherical cap (more than a hemisphere: max polar angle 130 deg) where area distortion is large.
    fn deep_spherical_cap(rings: usize, sectors: usize, max_theta: f64) -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
        let mut pts = vec![[0.0, 0.0, 1.0]];
        for r in 1..=rings {
            #[allow(clippy::cast_precision_loss)]
            let theta = max_theta * (r as f64) / (rings as f64);
            let st = theta.sin();
            let ct = theta.cos();
            for s in 0..sectors {
                #[allow(clippy::cast_precision_loss)]
                let phi = 2.0 * PI * (s as f64) / (sectors as f64);
                pts.push([st * phi.cos(), st * phi.sin(), ct]);
            }
        }
        let mut tris = Vec::new();
        for s in 0..sectors {
            let next = (s + 1) % sectors;
            #[allow(clippy::cast_possible_truncation)]
            tris.push([0_u32, (1 + s) as u32, (1 + next) as u32]);
        }
        for r in 1..rings {
            let row0 = 1 + (r - 1) * sectors;
            let row1 = 1 + r * sectors;
            for s in 0..sectors {
                let next = (s + 1) % sectors;
                #[allow(clippy::cast_possible_truncation)]
                let (a, b, c, d) = (
                    (row0 + s) as u32,
                    (row1 + s) as u32,
                    (row1 + next) as u32,
                    (row0 + next) as u32,
                );
                tris.push([a, b, c]);
                tris.push([a, c, d]);
            }
        }
        (pts, tris)
    }

    #[test]
    fn slim_reduces_distortion_over_bff_and_lscm_with_zero_flips() {
        let (pts, tris) = deep_spherical_cap(6, 16, 2.1);
        let bff = unwrap_island(&pts, &tris, UnwrapMethod::Bff, 20).expect("bff cap");
        let lscm = unwrap_island(&pts, &tris, UnwrapMethod::Lscm, 20).expect("lscm cap");
        let slim = unwrap_island(&pts, &tris, UnwrapMethod::Slim, 20).expect("slim cap");

        for res in [&bff, &lscm, &slim] {
            assert!(
                tris.iter().all(|&t| signed_area_2d(&res.uvs, t) > 0.0),
                "expected zero flipped triangles"
            );
        }
        let e_bff = symmetric_dirichlet(&pts, &tris, &bff.uvs);
        let e_lscm = symmetric_dirichlet(&pts, &tris, &lscm.uvs);
        let e_slim = symmetric_dirichlet(&pts, &tris, &slim.uvs);
        assert!(
            e_slim < e_bff && e_slim < e_lscm,
            "SLIM ({e_slim:.4}) should beat BFF ({e_bff:.4}) and LSCM ({e_lscm:.4})"
        );
        assert!(slim.iterations_run > 0);
    }

    #[test]
    fn tutte_fallback_recovers_flip_free_embedding_on_extreme_cap() {
        // Nearly closed spherical cap (170 deg polar angle): conformal maps suffer extreme boundary
        // contraction or self-overlap; Tutte fallback guarantees a strictly positive disk embedding.
        let (pts, tris) = deep_spherical_cap(8, 16, 2.95);
        let res = unwrap_island(&pts, &tris, UnwrapMethod::Slim, 25).expect("extreme cap");
        assert!(tris.iter().all(|&t| signed_area_2d(&res.uvs, t) > 0.0));
        let e_slim = symmetric_dirichlet(&pts, &tris, &res.uvs);
        assert!(e_slim.is_finite() && e_slim >= 4.0);

        // Non-convex C-shaped pleated ribbon with extreme opposite-angle obtuse triangles where
        // conformal LSCM/BFF folds back on itself, exercising the Tutte convex-disk fallback.
        let (cap_pts, cap_tris) = deep_spherical_cap(6, 12, 3.05);
        // Flatten one meridian rim inward to induce severe boundary foldover in conformal maps.
        let mut folded_pts = cap_pts;
        for (i, p) in folded_pts.iter_mut().enumerate().skip(1) {
            if i % 12 == 0 {
                p[0] *= -0.9;
                p[2] -= 0.8;
            }
        }
        let fallback_res = unwrap_island(&folded_pts, &cap_tris, UnwrapMethod::Bff, 0).expect("folded cap bff");
        assert!(cap_tris.iter().all(|&t| signed_area_2d(&fallback_res.uvs, t) > 0.0));
        assert!(
            fallback_res.used_tutte_fallback,
            "expected Tutte fallback to trigger on fold-inducing cap"
        );
    }

    #[test]
    fn closed_surface_without_seams_is_rejected() {
        // Closed octahedron (0 boundary loops).
        let pts = [
            [1.0, 0.0, 0.0],
            [-1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, -1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, -1.0],
        ];
        let tris = [
            [0, 2, 4],
            [2, 1, 4],
            [1, 3, 4],
            [3, 0, 4],
            [2, 0, 5],
            [1, 2, 5],
            [3, 1, 5],
            [0, 3, 5],
        ];
        let err = unwrap_island(&pts, &tris, UnwrapMethod::Slim, 20).expect_err("closed surface must fail");
        assert!(
            err.contains("closed surface") || err.contains("seam"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn slim_strictly_improves_high_anisotropy_tutte_fallback_without_nan() {
        // Deep folded-rim anisotropic cap where conformal BFF and LSCM both fail and fall back to
        // Tutte convex-disk embedding with extreme singular-value ratio s1/s2.
        let (mut pts, tris) = deep_spherical_cap(6, 12, 3.05);
        for (i, p) in pts.iter_mut().enumerate().skip(1) {
            p[2] *= 15.0;
            if i % 12 == 0 {
                p[0] *= -0.9;
                p[2] -= 12.0;
            }
        }

        let tutte_only = unwrap_island(&pts, &tris, UnwrapMethod::Slim, 0).expect("tutte init");
        let slim = unwrap_island(&pts, &tris, UnwrapMethod::Slim, 25).expect("tutte then slim");

        assert!(tutte_only.used_tutte_fallback, "expected Tutte fallback on folded cap");
        assert!(slim.used_tutte_fallback, "expected Tutte fallback before SLIM");
        assert!(
            slim.iterations_run > 0,
            "SLIM should make progress after Tutte fallback"
        );
        assert!(slim.uvs.iter().all(|uv| uv[0].is_finite() && uv[1].is_finite()));
        assert!(tris.iter().all(|&t| signed_area_2d(&slim.uvs, t) > 0.0));

        let e_tutte = symmetric_dirichlet(&pts, &tris, &tutte_only.uvs);
        let e_slim = symmetric_dirichlet(&pts, &tris, &slim.uvs);
        assert!(e_tutte.is_finite() && e_slim.is_finite());
        assert!(
            e_slim < e_tutte,
            "SLIM ({e_slim:.4}) must strictly reduce Symmetric Dirichlet energy from Tutte ({e_tutte:.4})"
        );
    }

    #[test]
    fn huge_scale_tutte_and_slim_are_scale_invariant() {
        let (unit_pts, tris) = deep_spherical_cap(6, 12, 3.05);
        let mut folded_unit = unit_pts;
        for (i, p) in folded_unit.iter_mut().enumerate().skip(1) {
            if i % 12 == 0 {
                p[0] *= -0.9;
                p[2] -= 0.8;
            }
        }
        let scale = 1e5_f64;
        let folded_huge: Vec<[f64; 3]> = folded_unit
            .iter()
            .map(|p| [p[0] * scale, p[1] * scale, p[2] * scale])
            .collect();

        let unit_res = unwrap_island(&folded_unit, &tris, UnwrapMethod::Slim, 25).expect("unit scale slim");
        let huge_res = unwrap_island(&folded_huge, &tris, UnwrapMethod::Slim, 25).expect("huge scale slim");

        assert!(unit_res.used_tutte_fallback && huge_res.used_tutte_fallback);
        assert!(huge_res.iterations_run > 0);
        assert!(huge_res.uvs.iter().all(|uv| uv[0].is_finite() && uv[1].is_finite()));
        assert!(tris.iter().all(|&t| signed_area_2d(&huge_res.uvs, t) > 0.0));

        let e_unit = symmetric_dirichlet(&folded_unit, &tris, &unit_res.uvs);
        let e_huge = symmetric_dirichlet(&folded_huge, &tris, &huge_res.uvs);
        let rel_diff = (e_huge - e_unit).abs() / e_unit.max(1.0);
        assert!(
            rel_diff < 1e-3,
            "expected scale-invariant SLIM energy: unit={e_unit:.6}, huge={e_huge:.6} (rel_diff={rel_diff:.6})"
        );
    }

    #[test]
    fn bff_handles_zero_interior_vertices_strip() {
        // Two-quad ribbon (6 vertices, 4 triangles): every vertex lies on the boundary loop.
        let pts = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.2],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [2.0, 1.0, 0.2],
        ];
        let tris = [[0, 1, 4], [0, 4, 3], [1, 2, 5], [1, 5, 4]];

        let res = unwrap_island(&pts, &tris, UnwrapMethod::Bff, 0).expect("zero-interior bff");
        assert!(res.uvs.iter().all(|uv| uv[0].is_finite() && uv[1].is_finite()));
        assert!(tris.iter().all(|&t| signed_area_2d(&res.uvs, t) > 0.0));
        let energy = symmetric_dirichlet(&pts, &tris, &res.uvs);
        assert!(energy.is_finite() && energy < 4.5, "unexpected energy {energy:.4}");
    }
}
