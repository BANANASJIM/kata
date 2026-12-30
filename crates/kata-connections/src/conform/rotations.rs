use crate::follow::stabilized_prior;
use glam::{DMat3, DVec3, Vec3};
use kata_kernel::field::Similarity;
use kata_kernel::laplacian::{FreeLaplacian, Vec3PcgScratch};
use kata_lib::linalg::polar_rotation;
use kata_model::Mesh;

const BLEND_DET_FLOOR: f64 = 1e-6;
pub(super) const COV_NORM_FLOOR_SQ: f64 = 1e-18;

pub(super) fn frobenius_sq(mat: DMat3) -> f64 {
    mat.x_axis.length_squared() + mat.y_axis.length_squared() + mat.z_axis.length_squared()
}

pub(super) fn outer(lhs: DVec3, rhs: DVec3) -> DMat3 {
    DMat3::from_cols(lhs * rhs.x, lhs * rhs.y, lhs * rhs.z)
}

pub(super) fn contact_surface_normals(mesh: &Mesh, twins: &[u32], is_contact: &[bool]) -> Vec<DVec3> {
    let mut accum = vec![DVec3::ZERO; twins.len()];
    for face in mesh.indices.iter() {
        let [i0, i1, i2] = face.map(|i| twins[i as usize] as usize);
        if is_contact[i0] && is_contact[i1] && is_contact[i2] {
            let p0 = Vec3::from(mesh.positions[i0]).as_dvec3();
            let p1 = Vec3::from(mesh.positions[i1]).as_dvec3();
            let p2 = Vec3::from(mesh.positions[i2]).as_dvec3();
            let area_normal = (p1 - p0).cross(p2 - p0);
            accum[i0] += area_normal;
            accum[i1] += area_normal;
            accum[i2] += area_normal;
        }
    }
    accum
        .into_iter()
        .map(|v| v.try_normalize().unwrap_or(DVec3::ZERO))
        .collect()
}

pub(super) fn fit_global_rotation(positions: &[DVec3], contact_locals: &[usize], deltas: &[DVec3]) -> DMat3 {
    let samples: Vec<(Vec3, Vec3)> = contact_locals
        .iter()
        .map(|&u| (positions[u].as_vec3(), deltas[u].as_vec3()))
        .collect();
    let Ok(fit) = Similarity::fit(&samples) else {
        return DMat3::IDENTITY;
    };
    let stabilized = stabilized_prior(&samples, fit.matrix()) + DMat3::IDENTITY;
    let candidate = if stabilized.is_finite() && stabilized.determinant() > BLEND_DET_FLOOR {
        stabilized
    } else {
        fit.matrix()
    };
    let rot = polar_rotation(candidate);
    if rot.is_finite() { rot } else { DMat3::IDENTITY }
}

pub(super) fn contact_rotations(
    positions: &[DVec3],
    adj: &[Vec<(usize, f64)>],
    is_contact: &[bool],
    deltas: &[DVec3],
    orig_normals: &[DVec3],
    support_normals: &[DVec3],
    r_global: DMat3,
) -> Vec<DMat3> {
    let mut sign_vote = 0.0_f64;
    for (u, &contact) in is_contact.iter().enumerate() {
        if contact {
            sign_vote += (r_global * orig_normals[u]).dot(support_normals[u]);
        }
    }
    let shell_sign = if sign_vote < 0.0 { -1.0 } else { 1.0 };

    let mut rots = vec![r_global; positions.len()];
    for (u, &contact) in is_contact.iter().enumerate() {
        if !contact {
            continue;
        }
        let mut cov = DMat3::ZERO;
        let mut edge_scale = 0.0_f64;
        let pu = positions[u];
        let tu = pu + deltas[u];
        for &(v, w) in &adj[u] {
            if !is_contact[v] {
                continue;
            }
            let e_orig = positions[v] - pu;
            let e_targ = (positions[v] + deltas[v]) - tu;
            cov += outer(e_targ, e_orig) * w;
            edge_scale = (w * e_orig.length()).mul_add(e_targ.length(), edge_scale);
        }
        let n_orig = orig_normals[u];
        let n_sup = support_normals[u];
        if n_orig.length_squared() > 0.0 && n_sup.length_squared() > 0.0 {
            let nw = if edge_scale > 0.0 { edge_scale } else { 1.0 };
            cov += outer(n_sup * shell_sign, n_orig) * nw;
        } else if edge_scale > 0.0 {
            cov += r_global * (0.1 * edge_scale);
        }
        if frobenius_sq(cov) > COV_NORM_FLOOR_SQ {
            let rot = polar_rotation(cov);
            if rot.is_finite() {
                rots[u] = rot;
            }
        }
    }
    rots
}

pub(super) fn diffuse_rotations(
    edges: &[(usize, usize, f64)],
    rot_pinned: &[Option<DMat3>],
    fallback: DMat3,
) -> Vec<DMat3> {
    let n_verts = rot_pinned.len();
    let mut free_of = vec![None; n_verts];
    let mut local_of_free = Vec::new();
    for (u, rot) in rot_pinned.iter().enumerate() {
        if rot.is_none() {
            free_of[u] = Some(local_of_free.len());
            local_of_free.push(u);
        }
    }
    let mut rots: Vec<DMat3> = rot_pinned.iter().map(|r| r.unwrap_or(fallback)).collect();
    let n_free = local_of_free.len();
    if n_free == 0 {
        return rots;
    }

    let lap = FreeLaplacian::build(edges, &free_of, n_free, None);
    let mut scratch = Vec3PcgScratch::new(n_free);
    let mut rhs = vec![DVec3::ZERO; n_free];
    let mut cols = [
        vec![DVec3::ZERO; n_free],
        vec![DVec3::ZERO; n_free],
        vec![DVec3::ZERO; n_free],
    ];
    for (col_idx, col_sol) in cols.iter_mut().enumerate() {
        for (fi, slot) in rhs.iter_mut().enumerate() {
            let mut sum = DVec3::ZERO;
            for (pin_v, w) in lap.pin_neighbors(fi) {
                let mat = rot_pinned[pin_v].unwrap_or(fallback);
                let col = match col_idx {
                    0 => mat.x_axis,
                    1 => mat.y_axis,
                    _ => mat.z_axis,
                };
                sum += col * w;
            }
            *slot = sum;
        }
        lap.solve_pcg_vec3(&rhs, col_sol, &mut scratch);
    }

    for (fi, &u) in local_of_free.iter().enumerate() {
        let blend = DMat3::from_cols(cols[0][fi], cols[1][fi], cols[2][fi]);
        if blend.is_finite() && blend.determinant() > BLEND_DET_FLOOR {
            let rot = polar_rotation(blend);
            rots[u] = if rot.is_finite() { rot } else { fallback };
        }
    }
    rots
}
