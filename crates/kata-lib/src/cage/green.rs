use glam::{DMat3, DVec3};
use parry3d_f64::query::PointQueryWithLocation;
use parry3d_f64::shape::TriMesh;
use rayon::prelude::*;

use super::{
    AREA_EPS, BindStats, DEGEN_EPS, GreenBinding, ON_FACE_EPS, as_dvecs, build_trimesh, solid_angle,
    validate_closed_surface,
};

fn green_point_interior(point: DVec3, cage: &[DVec3], tris: &[[u32; 3]]) -> (Vec<f64>, Vec<f64>, f64) {
    let n_v = cage.len();
    let n_f = tris.len();
    let mut vert_w = vec![0.0_f64; n_v];
    let mut face_w = vec![0.0_f64; n_f];
    let inv_4pi = 1.0 / (4.0 * std::f64::consts::PI);

    for (f_idx, &tri) in tris.iter().enumerate() {
        let idx = tri.map(|i| i as usize);
        let rel = idx.map(|i| cage[i] - point);
        let cross = (rel[1] - rel[0]).cross(rel[2] - rel[0]);
        let two_area = cross.length();
        if two_area <= AREA_EPS {
            continue;
        }
        let normal = cross / two_area;
        let height = rel[0].dot(normal);
        let omega = solid_angle(rel[0], rel[1], rel[2]);

        let mut w_vec = normal * omega;
        let mut single_layer = -height * omega;
        for edge_idx in 0..3 {
            let va = rel[edge_idx];
            let vb = rel[(edge_idx + 1) % 3];
            let edge = vb - va;
            let e_len = edge.length();
            if e_len <= DEGEN_EPS {
                continue;
            }
            let edge_normal = edge.cross(normal) / e_len;
            let ra = va.length();
            let rb = vb.length();
            let den = ra + rb - e_len;
            if den <= 1e-14 * e_len {
                continue;
            }
            let log_term = ((ra + rb + e_len) / den).ln();
            w_vec -= edge_normal * log_term;
            single_layer = (va.dot(edge_normal)).mul_add(log_term, single_layer);
        }

        face_w[f_idx] = single_layer * inv_4pi;
        let scale = inv_4pi / two_area;
        vert_w[idx[0]] = rel[1].cross(rel[2]).dot(w_vec).mul_add(scale, vert_w[idx[0]]);
        vert_w[idx[1]] = rel[2].cross(rel[0]).dot(w_vec).mul_add(scale, vert_w[idx[1]]);
        vert_w[idx[2]] = rel[0].cross(rel[1]).dot(w_vec).mul_add(scale, vert_w[idx[2]]);
    }
    let phi_sum: f64 = vert_w.iter().sum();
    (vert_w, face_w, phi_sum)
}

fn triangle_frame(a: DVec3, b: DVec3, c: DVec3) -> Option<DMat3> {
    let e1 = (b - a).try_normalize()?;
    let n = (b - a).cross(c - a).try_normalize()?;
    let e2 = n.cross(e1);
    Some(DMat3::from_cols(e1, e2, n))
}

struct GreenPointBind {
    vert_weights: Vec<f32>,
    face_weights: Vec<f32>,
    exterior: u8,
    ext_face: u32,
    ext_bary: [f64; 3],
    ext_offset: [f64; 3],
    dist: f64,
}

fn bind_green_point(mesh: &TriMesh, cage_pts: &[DVec3], cage_tris: &[[u32; 3]], pt: DVec3) -> GreenPointBind {
    let n_v = cage_pts.len();
    let n_f = cage_tris.len();
    let (hit, (face_id, loc)) = mesh.project_local_point_and_get_location(pt, false);
    let foot = hit.point;
    let dist = pt.distance(foot);
    let bary = loc.barycentric_coordinates().expect("non-solid query");

    if dist <= ON_FACE_EPS {
        let mut vert_weights = vec![0.0_f32; n_v];
        let tri = cage_tris[face_id as usize];
        #[allow(clippy::cast_possible_truncation)]
        for k in 0..3 {
            vert_weights[tri[k] as usize] = bary[k] as f32;
        }
        return GreenPointBind {
            vert_weights,
            face_weights: vec![0.0_f32; n_f],
            exterior: 0,
            ext_face: face_id,
            ext_bary: bary,
            ext_offset: [0.0; 3],
            dist: 0.0,
        };
    }

    let (vert_w, face_w, phi_sum) = green_point_interior(pt, cage_pts, cage_tris);
    if phi_sum >= 0.5 {
        #[allow(clippy::cast_possible_truncation)]
        let vert_weights: Vec<f32> = vert_w.into_iter().map(|v| v as f32).collect();
        #[allow(clippy::cast_possible_truncation)]
        let face_weights: Vec<f32> = face_w.into_iter().map(|v| v as f32).collect();
        return GreenPointBind {
            vert_weights,
            face_weights,
            exterior: 0,
            ext_face: 0,
            ext_bary: [0.0; 3],
            ext_offset: [0.0; 3],
            dist: 0.0,
        };
    }

    GreenPointBind {
        vert_weights: vec![0.0_f32; n_v],
        face_weights: vec![0.0_f32; n_f],
        exterior: 1,
        ext_face: face_id,
        ext_bary: bary,
        ext_offset: (pt - foot).to_array(),
        dist,
    }
}

/// Bind `targets` to a closed outward-oriented surface cage using Lipman 3D Green Coordinates,
/// falling back to nearest-triangle orthonormal frame transport for exterior points.
pub fn bind_green(
    targets: &[[f64; 3]],
    cage_rest: &[[f64; 3]],
    cage_tris: &[[u32; 3]],
) -> Result<GreenBinding, String> {
    let target_pts = as_dvecs(targets, "targets")?;
    let cage_pts = as_dvecs(cage_rest, "cage_rest")?;
    validate_closed_surface(&cage_pts, cage_tris)?;
    let mesh = build_trimesh(&cage_pts, cage_tris)?;
    let n_t = target_pts.len();
    let n_v = cage_pts.len();
    let n_f = cage_tris.len();

    let rows: Vec<GreenPointBind> = target_pts
        .par_iter()
        .map(|&pt| bind_green_point(&mesh, &cage_pts, cage_tris, pt))
        .collect();

    let mut phi = Vec::with_capacity(n_t * n_v);
    let mut psi = Vec::with_capacity(n_t * n_f);
    let mut exterior = Vec::with_capacity(n_t);
    let mut ext_face = Vec::with_capacity(n_t);
    let mut ext_bary = Vec::with_capacity(n_t);
    let mut ext_offset = Vec::with_capacity(n_t);
    let mut stats = BindStats::default();
    for item in rows {
        if item.exterior == 0 {
            stats.inside += 1;
        } else {
            stats.exterior += 1;
            stats.max_exterior_m = stats.max_exterior_m.max(item.dist);
        }
        for &val in &item.vert_weights {
            stats.max_abs_weight = stats.max_abs_weight.max(f64::from(val.abs()));
        }
        phi.extend_from_slice(&item.vert_weights);
        psi.extend_from_slice(&item.face_weights);
        exterior.push(item.exterior);
        ext_face.push(item.ext_face);
        ext_bary.push(item.ext_bary);
        ext_offset.push(item.ext_offset);
    }
    Ok(GreenBinding {
        phi,
        psi,
        exterior,
        ext_face,
        ext_bary,
        ext_offset,
        stats,
    })
}

/// Evaluate deformed target positions from a Lipman 3D Green Coordinates binding.
#[allow(clippy::too_many_arguments)]
pub fn eval_green(
    cage_rest: &[[f64; 3]],
    cage_curr: &[[f64; 3]],
    cage_tris: &[[u32; 3]],
    phi: &[f32],
    psi: &[f32],
    exterior: &[u8],
    ext_face: &[u32],
    ext_bary: &[[f64; 3]],
    ext_offset: &[[f64; 3]],
) -> Result<Vec<[f64; 3]>, String> {
    if cage_rest.len() != cage_curr.len() {
        return Err(format!(
            "cage vertex count mismatch: binding has {}, current cage has {}",
            cage_rest.len(),
            cage_curr.len()
        ));
    }
    let rest_pts = as_dvecs(cage_rest, "cage_rest")?;
    let curr_pts = as_dvecs(cage_curr, "cage_curr")?;
    let n_v = rest_pts.len();
    let n_f = cage_tris.len();
    let n_t = exterior.len();
    if phi.len() != n_t * n_v
        || psi.len() != n_t * n_f
        || ext_face.len() != n_t
        || ext_bary.len() != n_t
        || ext_offset.len() != n_t
    {
        return Err("green binding array dimensions do not match".into());
    }
    for (f_idx, &tri) in cage_tris.iter().enumerate() {
        if tri.iter().any(|&v| v as usize >= n_v) {
            return Err(format!("cage_tris[{f_idx}] references out-of-range vertex {tri:?}"));
        }
    }
    for (i, &f) in ext_face.iter().enumerate() {
        if exterior[i] != 0 && f as usize >= n_f {
            return Err(format!("ext_face[{i}] = {f} is out of range for {n_f} cage triangles"));
        }
    }

    let scaled_normals: Vec<DVec3> = cage_tris
        .iter()
        .map(|&tri| {
            let [r0, r1, r2] = tri.map(|i| rest_pts[i as usize]);
            let [c0, c1, c2] = tri.map(|i| curr_pts[i as usize]);
            let (u, v) = (r1 - r0, r2 - r0);
            let (up, vp) = (c1 - c0, c2 - c0);
            let two_area_rest = u.cross(v).length();
            let cross_curr = up.cross(vp);
            let two_area_curr = cross_curr.length();
            if two_area_rest <= AREA_EPS || 0.5 * two_area_curr <= DEGEN_EPS {
                return DVec3::ZERO;
            }
            let n_curr = cross_curr / two_area_curr;
            let num = up
                .length_squared()
                .mul_add(
                    v.length_squared(),
                    (-2.0 * up.dot(vp)).mul_add(u.dot(v), vp.length_squared() * u.length_squared()),
                )
                .max(0.0)
                .sqrt();
            let s = num / (std::f64::consts::SQRT_2 * two_area_rest);
            n_curr * s
        })
        .collect();

    Ok((0..n_t)
        .into_par_iter()
        .map(|i| {
            if exterior[i] != 0 {
                let tri = cage_tris[ext_face[i] as usize];
                let b = ext_bary[i];
                let [r0, r1, r2] = tri.map(|v| rest_pts[v as usize]);
                let [c0, c1, c2] = tri.map(|v| curr_pts[v as usize]);
                let foot = c0 * b[0] + c1 * b[1] + c2 * b[2];
                let rot = match (triangle_frame(r0, r1, r2), triangle_frame(c0, c1, c2)) {
                    (Some(b0), Some(b1)) => b1 * b0.transpose(),
                    _ => DMat3::IDENTITY,
                };
                return (foot + rot * DVec3::from(ext_offset[i])).to_array();
            }
            let vert_row = &phi[i * n_v..(i + 1) * n_v];
            let face_row = &psi[i * n_f..(i + 1) * n_f];
            let mut acc = DVec3::ZERO;
            for (&w, &v) in vert_row.iter().zip(&curr_pts) {
                if w != 0.0 {
                    acc += v * f64::from(w);
                }
            }
            for (&w, &sn) in face_row.iter().zip(&scaled_normals) {
                if w != 0.0 {
                    acc += sn * f64::from(w);
                }
            }
            acc.to_array()
        })
        .collect())
}
