//! Tetrahedral mesh audit, boundary extraction, and two-stage interior node update
//! (3D P1 FEM harmonic solve with Garanzha-Kaporin barrier untangling).

use std::collections::BTreeMap;

use glam::{DMat3, DVec3};
use nalgebra::{Matrix3, Vector3};
use serde::Serialize;

use crate::laplacian::{FreeLaplacian, Vec3PcgScratch};

const DEGEN_VOL_EPS: f64 = 1e-30;
const LINE_SEARCH_STEPS: usize = 32;
const ARMIJO_C: f64 = 1e-4;
const MIN_DELTA: f64 = 1e-6;

/// Quality and validity diagnostics for a tetrahedral mesh.
#[derive(Clone, Debug, Serialize)]
pub struct TetAudit {
    pub cell_count: usize,
    pub signed_volume_m3: f64,
    pub inverted: Vec<u32>,
    pub min_radius_ratio: f64,
    pub mean_radius_ratio: f64,
    pub min_dihedral_deg: f64,
    pub max_dihedral_deg: f64,
    pub min_edge_m: f64,
    pub max_edge_m: f64,
}

/// Convergence and quality summary for [`tet_update_interior`].
#[derive(Clone, Debug, Serialize)]
pub struct TetUpdateStats {
    pub stage: String,
    pub pcg_iters: usize,
    pub untangle_iters: usize,
    pub inverted: usize,
    pub min_radius_ratio: f64,
    pub max_shift_m: f64,
    pub boundary_locked: bool,
}

struct RestCell {
    verts: [usize; 4],
    vol: f64,
    inv_dm: DMat3,
    grads: [DVec3; 4],
}

fn edge_matrix(pts: [DVec3; 4]) -> DMat3 {
    DMat3::from_cols(pts[1] - pts[0], pts[2] - pts[0], pts[3] - pts[0])
}

fn check_points_and_cells(points: &[[f64; 3]], cells: &[[u32; 4]]) -> Result<(), String> {
    if let Some((idx, _)) = points
        .iter()
        .enumerate()
        .find(|(_, pt)| pt.iter().any(|c| !c.is_finite()))
    {
        return Err(format!("non-finite point at index {idx}"));
    }
    let n_pts = points.len();
    for (ci, &cell) in cells.iter().enumerate() {
        for &vi in &cell {
            if (vi as usize) >= n_pts {
                return Err(format!(
                    "cell {ci} references vertex {vi} out of range for {n_pts} points"
                ));
            }
        }
        let [a, b, c, d] = cell;
        if a == b || a == c || a == d || b == c || b == d || c == d {
            return Err(format!("cell {ci} has duplicate vertex indices {cell:?}"));
        }
    }
    Ok(())
}

fn cell_metrics(pts: [DVec3; 4]) -> (f64, f64, f64, f64, f64, f64) {
    let e01 = pts[1] - pts[0];
    let e02 = pts[2] - pts[0];
    let e03 = pts[3] - pts[0];
    let vol = edge_matrix(pts).determinant() / 6.0;

    let edges = [
        e01.length(),
        e02.length(),
        e03.length(),
        (pts[2] - pts[1]).length(),
        (pts[3] - pts[1]).length(),
        (pts[3] - pts[2]).length(),
    ];
    let min_edge = edges.into_iter().fold(f64::INFINITY, f64::min);
    let max_edge = edges.into_iter().fold(0.0_f64, f64::max);

    // Outward face area vectors (2x area) for a positively oriented tet.
    let face_vecs = [
        (pts[2] - pts[1]).cross(pts[3] - pts[1]),
        e03.cross(e02),
        e01.cross(e03),
        e02.cross(e01),
    ];
    let mut area_sum_2x = 0.0;
    let mut normals = [DVec3::ZERO; 4];
    for (idx, vec) in face_vecs.iter().enumerate() {
        let len = vec.length();
        area_sum_2x += len;
        if len > 0.0 {
            normals[idx] = *vec / len;
        }
    }
    let area_sum = 0.5 * area_sum_2x;

    let crelle = e02.cross(e03) * e01.length_squared()
        + e03.cross(e01) * e02.length_squared()
        + e01.cross(e02) * e03.length_squared();
    let denom = area_sum * crelle.length();
    let radius_ratio = if denom > DEGEN_VOL_EPS {
        (108.0 * vol * vol.abs() / denom).clamp(-1.0, 1.0)
    } else {
        0.0
    };

    let mut min_dihedral = f64::INFINITY;
    let mut max_dihedral = 0.0_f64;
    for i in 0..4 {
        for j in (i + 1)..4 {
            let deg = if normals[i] == DVec3::ZERO || normals[j] == DVec3::ZERO {
                0.0
            } else {
                (-normals[i].dot(normals[j])).clamp(-1.0, 1.0).acos().to_degrees()
            };
            min_dihedral = min_dihedral.min(deg);
            max_dihedral = max_dihedral.max(deg);
        }
    }
    (vol, radius_ratio, min_dihedral, max_dihedral, min_edge, max_edge)
}

/// Audits a tetrahedral mesh for signed volume, inversions, radius ratios, dihedral angles and edge lengths.
pub fn tet_audit(points: &[[f64; 3]], cells: &[[u32; 4]]) -> Result<TetAudit, String> {
    check_points_and_cells(points, cells)?;
    if cells.is_empty() {
        return Ok(TetAudit {
            cell_count: 0,
            signed_volume_m3: 0.0,
            inverted: Vec::new(),
            min_radius_ratio: 0.0,
            mean_radius_ratio: 0.0,
            min_dihedral_deg: 0.0,
            max_dihedral_deg: 0.0,
            min_edge_m: 0.0,
            max_edge_m: 0.0,
        });
    }

    let mut total_vol = 0.0;
    let mut inverted = Vec::new();
    let mut min_rr = f64::INFINITY;
    let mut sum_rr = 0.0;
    let mut min_dih = f64::INFINITY;
    let mut max_dih = 0.0_f64;
    let mut min_edge = f64::INFINITY;
    let mut max_edge = 0.0_f64;

    for (ci, &cell) in cells.iter().enumerate() {
        let pts = cell.map(|idx| DVec3::from(points[idx as usize]));
        let (vol, rr, c_min_dih, c_max_dih, c_min_e, c_max_e) = cell_metrics(pts);
        total_vol += vol;
        if vol <= 0.0 {
            inverted.push(u32::try_from(ci).map_err(|_| "cell count exceeds u32".to_owned())?);
        }
        min_rr = min_rr.min(rr);
        sum_rr += rr;
        min_dih = min_dih.min(c_min_dih);
        max_dih = max_dih.max(c_max_dih);
        min_edge = min_edge.min(c_min_e);
        max_edge = max_edge.max(c_max_e);
    }

    let count = f64::from(u32::try_from(cells.len()).map_err(|_| "cell count exceeds u32".to_owned())?);
    Ok(TetAudit {
        cell_count: cells.len(),
        signed_volume_m3: total_vol,
        inverted,
        min_radius_ratio: min_rr,
        mean_radius_ratio: sum_rr / count,
        min_dihedral_deg: min_dih,
        max_dihedral_deg: max_dih,
        min_edge_m: min_edge,
        max_edge_m: max_edge,
    })
}

/// Extracts outward-oriented boundary triangles of a tetrahedral mesh, cancelling internal shared faces.
///
/// Rejects duplicate vertex indices within a cell and non-manifold or overlapping internal faces.
pub fn tet_boundary(cells: &[[u32; 4]]) -> Result<Vec<[u32; 3]>, String> {
    let mut sides: BTreeMap<[u32; 3], Option<bool>> = BTreeMap::new();
    for (ci, &cell) in cells.iter().enumerate() {
        let [a, b, c, d] = cell;
        if a == b || a == c || a == d || b == c || b == d || c == d {
            return Err(format!("cell {ci} has duplicate vertex indices {cell:?}"));
        }
        for mut face in [[a, c, b], [a, b, d], [a, d, c], [b, c, d]] {
            let [first, second, third] = face;
            let winding = (first < second) ^ (second < third) ^ (third < first);
            face.sort_unstable();
            if let Some(previous) = sides.insert(face, Some(winding)) {
                if previous != Some(!winding) {
                    return Err(format!("multiple cells on the same side of face {face:?}"));
                }
                sides.insert(face, None);
            }
        }
    }
    Ok(sides
        .into_iter()
        .filter_map(|([first, second, third], side)| {
            side.map(|odd| {
                if odd {
                    [first, third, second]
                } else {
                    [first, second, third]
                }
            })
        })
        .collect())
}

fn build_rest_cells(old_points: &[[f64; 3]], cells: &[[u32; 4]]) -> Result<Vec<RestCell>, String> {
    let mut out = Vec::with_capacity(cells.len());
    for (ci, &cell) in cells.iter().enumerate() {
        let verts = cell.map(|v| v as usize);
        let pts = verts.map(|v| DVec3::from(old_points[v]));
        let dm = edge_matrix(pts);
        let vol = dm.determinant() / 6.0;
        if !vol.is_finite() || vol <= 0.0 {
            return Err(format!("cell {ci} must have positive rest volume, got {vol}"));
        }
        let inv_dm = dm.inverse();
        let inv_t = inv_dm.transpose();
        let g1 = inv_t.x_axis;
        let g2 = inv_t.y_axis;
        let g3 = inv_t.z_axis;
        let g0 = -(g1 + g2 + g3);
        out.push(RestCell {
            verts,
            vol,
            inv_dm,
            grads: [g0, g1, g2, g3],
        });
    }
    Ok(out)
}

fn assemble_fem_laplacian(rest_cells: &[RestCell], n_total: usize, n_surface: usize) -> Result<FreeLaplacian, String> {
    let mut raw_edges = Vec::with_capacity(rest_cells.len() * 6);
    let mut used = vec![false; n_total];
    for cell in rest_cells {
        for &v in &cell.verts {
            used[v] = true;
        }
        for i in 0..4 {
            for j in (i + 1)..4 {
                let (va, vb) = (cell.verts[i], cell.verts[j]);
                let (lo, hi) = if va < vb { (va, vb) } else { (vb, va) };
                let weight = -cell.vol * cell.grads[i].dot(cell.grads[j]);
                raw_edges.push((lo, hi, weight));
            }
        }
    }
    if let Some(local) = (n_surface..n_total).find(|&idx| !used[idx]) {
        return Err(format!(
            "interior node {} is not referenced by any tetrahedron",
            local - n_surface
        ));
    }
    raw_edges.sort_unstable_by_key(|&(lo, hi, _)| (lo, hi));
    let mut edges: Vec<(usize, usize, f64)> = Vec::new();
    for (lo, hi, w) in raw_edges {
        if let Some(last) = edges.last_mut()
            && last.0 == lo
            && last.1 == hi
        {
            last.2 += w;
        } else {
            edges.push((lo, hi, w));
        }
    }
    let free_of: Vec<Option<usize>> = (0..n_total)
        .map(|i| if i < n_surface { None } else { Some(i - n_surface) })
        .collect();
    let lap = FreeLaplacian::build_signed(&edges, &free_of, n_total - n_surface, None);
    if !lap.has_positive_diag() {
        return Err("degenerate FEM stiffness diagonal on interior node".into());
    }
    Ok(lap)
}

fn cofactor(mat: DMat3) -> DMat3 {
    DMat3::from_cols(
        mat.y_axis.cross(mat.z_axis),
        mat.z_axis.cross(mat.x_axis),
        mat.x_axis.cross(mat.y_axis),
    )
}

fn frob_sq(mat: DMat3) -> f64 {
    mat.x_axis.length_squared() + mat.y_axis.length_squared() + mat.z_axis.length_squared()
}

fn outer(u: DVec3, v: DVec3) -> DMat3 {
    DMat3::from_cols(u * v.x, u * v.y, u * v.z)
}

fn barrier_terms(det_f: f64, delta: f64) -> (f64, f64, f64) {
    let rad = det_f.hypot(delta);
    let chi = if det_f >= 0.0 {
        f64::midpoint(det_f, rad)
    } else {
        0.5 * (delta * delta) / (rad - det_f)
    }
    .max(1e-300);
    let val = chi.powf(-2.0 / 3.0) / 3.0;
    let inv_rad = rad.recip();
    let d1 = -(2.0 / 3.0) * val * inv_rad;
    let d2 = val * (2.0 / 3.0) * inv_rad * inv_rad * det_f.mul_add(inv_rad, 2.0 / 3.0);
    (val, d1, d2)
}

fn cell_energy(cell: &RestCell, current: &[DVec3], delta: f64) -> f64 {
    let ds = edge_matrix(cell.verts.map(|v| current[v]));
    let def_grad = ds * cell.inv_dm;
    let (val, _, _) = barrier_terms(def_grad.determinant(), delta);
    cell.vol * frob_sq(def_grad) * val
}

fn star_energy(star: &[(usize, usize)], rest_cells: &[RestCell], current: &[DVec3], delta: f64) -> f64 {
    star.iter()
        .map(|&(ci, _)| cell_energy(&rest_cells[ci], current, delta))
        .sum()
}

fn star_grad_hess(
    star: &[(usize, usize)],
    rest_cells: &[RestCell],
    current: &[DVec3],
    delta: f64,
) -> (f64, DVec3, DMat3) {
    let mut energy = 0.0;
    let mut grad = DVec3::ZERO;
    let mut hess = DMat3::ZERO;
    for &(ci, local_a) in star {
        let cell = &rest_cells[ci];
        let ds = edge_matrix(cell.verts.map(|v| current[v]));
        let def_grad = ds * cell.inv_dm;
        let det_f = def_grad.determinant();
        let s_norm = frob_sq(def_grad);
        let (val, d1, d2) = barrier_terms(det_f, delta);
        energy = (cell.vol * s_norm).mul_add(val, energy);

        let g_a = cell.grads[local_a];
        let grad_s = (def_grad * g_a) * 2.0;
        let grad_j = cofactor(def_grad) * g_a;
        let c_s = 2.0 * g_a.length_squared();

        grad += (grad_s * val + grad_j * (s_norm * d1)) * cell.vol;
        let h_term = DMat3::IDENTITY * (val * c_s)
            + (outer(grad_s, grad_j) + outer(grad_j, grad_s)) * d1
            + outer(grad_j, grad_j) * (s_norm * d2);
        hess += h_term * cell.vol;
    }
    (energy, grad, hess)
}

fn spd_newton_step(hess: DMat3, grad: DVec3) -> DVec3 {
    let xy = f64::midpoint(hess.x_axis.y, hess.y_axis.x);
    let xz = f64::midpoint(hess.x_axis.z, hess.z_axis.x);
    let yz = f64::midpoint(hess.y_axis.z, hess.z_axis.y);
    let sym = Matrix3::new(hess.x_axis.x, xy, xz, xy, hess.y_axis.y, yz, xz, yz, hess.z_axis.z);
    let eigen = sym.symmetric_eigen();
    let max_abs = eigen.eigenvalues.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
    let floor = (1e-3 * max_abs).max(1e-12);
    let g_vec = Vector3::new(grad.x, grad.y, grad.z);
    let proj = eigen.eigenvectors.transpose() * g_vec;
    let scaled = Vector3::new(
        proj[0] / eigen.eigenvalues[0].abs().max(floor),
        proj[1] / eigen.eigenvalues[1].abs().max(floor),
        proj[2] / eigen.eigenvalues[2].abs().max(floor),
    );
    let step = -(eigen.eigenvectors * scaled);
    DVec3::new(step[0], step[1], step[2])
}

fn min_det_f(rest_cells: &[RestCell], current: &[DVec3]) -> f64 {
    rest_cells
        .iter()
        .map(|cell| {
            let ds = edge_matrix(cell.verts.map(|v| current[v]));
            (ds * cell.inv_dm).determinant()
        })
        .fold(f64::INFINITY, f64::min)
}

fn untangle_interior(rest_cells: &[RestCell], current: &mut [DVec3], n_surface: usize, untangle_iters: usize) -> usize {
    let n_interior = current.len() - n_surface;
    let mut stars: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_interior];
    for (ci, cell) in rest_cells.iter().enumerate() {
        for (local_a, &vert) in cell.verts.iter().enumerate() {
            if vert >= n_surface {
                stars[vert - n_surface].push((ci, local_a));
            }
        }
    }

    let mut sweeps = 0;
    for iter in 0..untangle_iters {
        let j_min = min_det_f(rest_cells, current);
        if j_min > 0.0 {
            break;
        }
        let exp = i32::try_from(iter.min(30)).unwrap_or(30);
        let scale = (0.5 * 0.85_f64.powi(exp)).max(0.05);
        let delta = (scale * (-j_min).max(MIN_DELTA)).max(MIN_DELTA);
        sweeps = iter + 1;

        for (local, star) in stars.iter().enumerate() {
            let vert = n_surface + local;
            let (base_e, grad, hess) = star_grad_hess(star, rest_cells, current, delta);
            let dir = spd_newton_step(hess, grad);
            let slope = grad.dot(dir);
            if !slope.is_finite() || slope >= 0.0 {
                continue;
            }
            let origin = current[vert];
            let mut alpha = 1.0;
            for _ in 0..LINE_SEARCH_STEPS {
                current[vert] = origin + dir * alpha;
                let trial = star_energy(star, rest_cells, current, delta);
                if trial.is_finite() && trial <= (ARMIJO_C * alpha).mul_add(slope, base_e) {
                    break;
                }
                alpha *= 0.5;
                current[vert] = origin;
            }
        }
    }
    sweeps
}

/// Updates free interior nodes `n_surface..N` to follow `new_surface` while keeping surface nodes locked.
///
/// Stage 1 solves the 3D P1 FEM harmonic displacement system (`FreeLaplacian::build_signed` +
/// `solve_pcg_vec3`), reproducing identity and any 3D affine transform to `< 1e-11`.
/// Stage 2 runs local Garanzha-Kaporin barrier untangling only when Stage 1 leaves inverted cells.
pub fn tet_update_interior(
    old_points: &[[f64; 3]],
    cells: &[[u32; 4]],
    n_surface: usize,
    new_surface: &[[f64; 3]],
    untangle_iters: usize,
) -> Result<(Vec<[f64; 3]>, TetUpdateStats), String> {
    check_points_and_cells(old_points, cells)?;
    if n_surface > old_points.len() {
        return Err(format!(
            "n_surface ({n_surface}) exceeds total point count ({})",
            old_points.len()
        ));
    }
    if new_surface.len() != n_surface {
        return Err(format!(
            "new_surface has {} points; expected n_surface ({n_surface})",
            new_surface.len()
        ));
    }
    if let Some((idx, _)) = new_surface
        .iter()
        .enumerate()
        .find(|(_, pt)| pt.iter().any(|c| !c.is_finite()))
    {
        return Err(format!("non-finite new_surface point at index {idx}"));
    }
    if cells.is_empty() {
        return Err("cells cannot be empty".into());
    }

    let rest_cells = build_rest_cells(old_points, cells)?;
    let n_interior = old_points.len() - n_surface;
    if n_interior == 0 {
        let audit = tet_audit(new_surface, cells)?;
        return Ok((
            Vec::new(),
            TetUpdateStats {
                stage: "none".into(),
                pcg_iters: 0,
                untangle_iters: 0,
                inverted: audit.inverted.len(),
                min_radius_ratio: audit.min_radius_ratio,
                max_shift_m: 0.0,
                boundary_locked: true,
            },
        ));
    }

    let lap = assemble_fem_laplacian(&rest_cells, old_points.len(), n_surface)?;
    let boundary_disp: Vec<DVec3> = (0..n_surface)
        .map(|i| DVec3::from(new_surface[i]) - DVec3::from(old_points[i]))
        .collect();
    let rhs = lap.rhs_from_boundary(&boundary_disp);
    let mut sol = vec![DVec3::ZERO; n_interior];
    let mut scratch = Vec3PcgScratch::new(n_interior);
    let pcg = lap.solve_pcg_vec3(&rhs, &mut sol, &mut scratch);

    let mut current: Vec<DVec3> = Vec::with_capacity(old_points.len());
    current.extend(new_surface.iter().map(|&p| DVec3::from(p)));
    for (k, &disp) in sol.iter().enumerate() {
        current.push(DVec3::from(old_points[n_surface + k]) + disp);
    }

    let mut stage = if pcg.iters == 0 { "none" } else { "harmonic" };
    let mut used_untangle = 0;
    if untangle_iters > 0 && min_det_f(&rest_cells, &current) <= 0.0 {
        used_untangle = untangle_interior(&rest_cells, &mut current, n_surface, untangle_iters);
        if used_untangle > 0 {
            stage = "untangle";
        }
    }

    let all_out: Vec<[f64; 3]> = current.iter().map(DVec3::to_array).collect();
    let audit = tet_audit(&all_out, cells)?;
    let max_shift_m = (0..n_interior)
        .map(|k| current[n_surface + k].distance(DVec3::from(old_points[n_surface + k])))
        .fold(0.0_f64, f64::max);
    Ok((
        all_out[n_surface..].to_vec(),
        TetUpdateStats {
            stage: stage.into(),
            pcg_iters: pcg.iters,
            untangle_iters: used_untangle,
            inverted: audit.inverted.len(),
            min_radius_ratio: audit.min_radius_ratio,
            max_shift_m,
            boundary_locked: true,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Unit cube `[0, 1]^3` with 8 corners + 6 face centers (14 surface verts) and 1 interior center (24 tets).
    fn star_cube() -> (Vec<[f64; 3]>, Vec<[u32; 4]>, usize) {
        let mut pts = vec![
            // 0..8 corners
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
            // 8..14 face centers (-Z, +Z, -Y, +Y, -X, +X)
            [0.5, 0.5, 0.0],
            [0.5, 0.5, 1.0],
            [0.5, 0.0, 0.5],
            [0.5, 1.0, 0.5],
            [0.0, 0.5, 0.5],
            [1.0, 0.5, 0.5],
            // 14 interior center
            [0.5, 0.5, 0.5],
        ];
        // Outward-oriented boundary triangles around each face center.
        let faces = [
            // -Z (center 8): outward normal (0, 0, -1)
            [8, 0, 3],
            [8, 3, 2],
            [8, 2, 1],
            [8, 1, 0],
            // +Z (center 9): outward normal (0, 0, +1)
            [9, 4, 5],
            [9, 5, 6],
            [9, 6, 7],
            [9, 7, 4],
            // -Y (center 10): outward normal (0, -1, 0)
            [10, 0, 1],
            [10, 1, 5],
            [10, 5, 4],
            [10, 4, 0],
            // +Y (center 11): outward normal (0, +1, 0)
            [11, 3, 7],
            [11, 7, 6],
            [11, 6, 2],
            [11, 2, 3],
            // -X (center 12): outward normal (-1, 0, 0)
            [12, 0, 4],
            [12, 4, 7],
            [12, 7, 3],
            [12, 3, 0],
            // +X (center 13): outward normal (+1, 0, 0)
            [13, 1, 2],
            [13, 2, 6],
            [13, 6, 5],
            [13, 5, 1],
        ];
        // Each outward boundary face [a, b, c] paired with interior center 14 -> tet [14, a, b, c] has det > 0.
        let cells: Vec<[u32; 4]> = faces.iter().map(|&[a, b, c]| [14, a, b, c]).collect();
        // Shift interior slightly off-center so tets have mixed/obtuse dihedral angles too.
        pts[14] = [0.55, 0.45, 0.5];
        (pts, cells, 14)
    }

    #[test]
    fn audit_regular_and_right_tet_exact_and_detects_inversion() {
        let regular = [[0.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 1.0], [1.0, 0.0, 1.0]];
        let reg_audit = tet_audit(&regular, &[[0, 1, 2, 3]]).expect("valid");
        assert_eq!(reg_audit.inverted, [] as [u32; 0]);
        assert!((reg_audit.signed_volume_m3 - 1.0 / 3.0).abs() < 1e-12);
        assert!((reg_audit.min_radius_ratio - 1.0).abs() < 1e-12);
        assert!((reg_audit.min_dihedral_deg - (1.0_f64 / 3.0).acos().to_degrees()).abs() < 1e-10);
        assert!((reg_audit.min_edge_m - 2.0_f64.sqrt()).abs() < 1e-12);

        let right = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        let right_audit = tet_audit(&right, &[[0, 1, 2, 3]]).expect("valid");
        assert_eq!(right_audit.inverted, [] as [u32; 0]);
        assert!((right_audit.signed_volume_m3 - 1.0 / 6.0).abs() < 1e-12);
        assert!((right_audit.min_radius_ratio - (3.0_f64.sqrt() - 1.0)).abs() < 1e-12);
        assert!((right_audit.max_dihedral_deg - 90.0).abs() < 1e-10);

        let inv_audit = tet_audit(&right, &[[0, 1, 3, 2]]).expect("valid");
        assert_eq!(inv_audit.inverted, vec![0]);
        assert!(inv_audit.signed_volume_m3 < 0.0);
        assert!(inv_audit.min_radius_ratio < 0.0);
    }

    #[test]
    fn boundary_cancels_internal_faces_and_rejects_non_manifold() {
        let (_, cells, n_surf) = star_cube();
        let boundary = tet_boundary(&cells).expect("manifold");
        assert_eq!(boundary.len(), 24);
        assert!(boundary.iter().flatten().all(|&v| (v as usize) < n_surf));

        // Duplicate cell creates same-side overlapping faces and must fail.
        let dup = vec![[0, 1, 2, 3], [0, 1, 2, 3]];
        assert!(tet_boundary(&dup).is_err());
    }

    #[test]
    fn update_interior_reproduces_identity_rotation_and_anisotropic_affine() {
        let (pts, cells, n_surf) = star_cube();
        let old_surf = &pts[..n_surf];

        // 1. Identity -> exact 0 shift, 0 PCG iters.
        let (id_int, id_stats) = tet_update_interior(&pts, &cells, n_surf, old_surf, 32).expect("id");
        assert_eq!(id_stats.stage, "none");
        assert_eq!(id_stats.pcg_iters, 0);
        assert_eq!(id_stats.inverted, 0);
        assert!(id_stats.max_shift_m < 1e-15);
        assert_eq!(id_int[0], pts[n_surf]);

        // 2. 90-degree rotation about Z + translation.
        let rot = |p: [f64; 3]| [-p[1] + 2.0, p[0] - 1.5, p[2] + 0.75];
        let rot_surf: Vec<[f64; 3]> = old_surf.iter().copied().map(rot).collect();
        let (rot_int, rot_stats) = tet_update_interior(&pts, &cells, n_surf, &rot_surf, 32).expect("rot");
        assert_eq!(rot_stats.stage, "harmonic");
        assert_eq!(rot_stats.inverted, 0);
        let expected_rot = DVec3::from(rot(pts[n_surf]));
        assert!(DVec3::from(rot_int[0]).distance(expected_rot) < 1e-11);

        // 3. Anisotropic scale + shear (general 3D affine).
        let affine = |p: [f64; 3]| {
            [
                2.2_f64.mul_add(p[0], 0.3 * p[1]),
                0.6_f64.mul_add(p[1], -0.2 * p[2]),
                1.5 * p[2],
            ]
        };
        let aff_surf: Vec<[f64; 3]> = old_surf.iter().copied().map(affine).collect();
        let (aff_int, aff_stats) = tet_update_interior(&pts, &cells, n_surf, &aff_surf, 32).expect("affine");
        assert_eq!(aff_stats.stage, "harmonic");
        assert_eq!(aff_stats.inverted, 0);
        let expected_aff = DVec3::from(affine(pts[n_surf]));
        assert!(DVec3::from(aff_int[0]).distance(expected_aff) < 1e-11);
    }

    #[test]
    fn extreme_boundary_poke_triggers_stage2_untangling_to_zero_inversions() {
        let (pts, cells, n_surf) = star_cube();
        let mut poked = pts[..n_surf].to_vec();
        // Push the +Z face center (vertex 9) deep inside the cube past the interior center (z=0.5 -> 0.15).
        poked[9] = [0.5, 0.5, 0.15];

        // Stage 1 alone (untangle_iters = 0) leaves inverted tets on the poked +Z cap.
        let (_, harmonic_only) = tet_update_interior(&pts, &cells, n_surf, &poked, 0).expect("stage 1");
        assert!(harmonic_only.inverted > 0);
        assert_eq!(harmonic_only.stage, "harmonic");

        // Stage 2 untangles the interior node back into the valid kernel with 0 inversions.
        let (untangled, stats) = tet_update_interior(&pts, &cells, n_surf, &poked, 32).expect("stage 2");
        assert_eq!(stats.stage, "untangle");
        assert_eq!(stats.inverted, 0);
        assert!(stats.untangle_iters > 0);
        assert!(stats.boundary_locked);
        assert!(stats.min_radius_ratio > 0.0);
        assert!(untangled[0][2] > 0.0 && untangled[0][2] < 0.15);
    }
}
