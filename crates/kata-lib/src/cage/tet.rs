use std::collections::BTreeMap;

use glam::{DMat3, DVec3};
use parry3d_f64::query::PointQueryWithLocation;
use parry3d_f64::shape::TriMesh;
use rayon::prelude::*;

use super::{AREA_EPS, BindStats, ExteriorMode, TetBinding, as_dvecs, build_trimesh, polar_rotation};
use crate::bvh::{Aabb, AabbBvh};

const BARY_EPS: f64 = 1e-9;

fn tet_edges(pos: &[DVec3], tet: [u32; 4]) -> DMat3 {
    let [a, b, c, d] = tet.map(|i| pos[i as usize]);
    DMat3::from_cols(b - a, c - a, d - a)
}

fn tet_barycentric(p: DVec3, a: DVec3, inv_dm: DMat3) -> [f64; 4] {
    let uvw = inv_dm * (p - a);
    [1.0 - uvw.x - uvw.y - uvw.z, uvw.x, uvw.y, uvw.z]
}

struct BoundaryFace {
    verts: [u32; 3],
    tet: usize,
    slots: [usize; 3],
}

fn extract_tet_boundary(tets: &[[u32; 4]]) -> Vec<BoundaryFace> {
    const FACE_SLOTS: [[usize; 3]; 4] = [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]];
    let mut map: BTreeMap<[u32; 3], Option<BoundaryFace>> = BTreeMap::new();
    for (tet_idx, &tet) in tets.iter().enumerate() {
        for slots in FACE_SLOTS {
            let verts = slots.map(|s| tet[s]);
            let mut key = verts;
            key.sort_unstable();
            map.entry(key)
                .and_modify(|entry| *entry = None)
                .or_insert(Some(BoundaryFace {
                    verts,
                    tet: tet_idx,
                    slots,
                }));
        }
    }
    map.into_values().flatten().collect()
}

struct TetPointBind {
    tet_verts: [u32; 4],
    weights: [f64; 4],
    exterior: u8,
    offset: [f64; 3],
    dist: f64,
}

struct TetCageQuery<'a> {
    cage_pts: &'a [DVec3],
    tets: &'a [[u32; 4]],
    inv_dms: &'a [DMat3],
    bvh: &'a AabbBvh,
    boundary: &'a [BoundaryFace],
    boundary_mesh: &'a TriMesh,
    exterior: ExteriorMode,
}

fn bind_tet_point(query: &TetCageQuery<'_>, pt: DVec3, candidates: &mut Vec<usize>) -> TetPointBind {
    query.bvh.query(pt, BARY_EPS, candidates);
    let mut best: Option<(usize, [f64; 4], f64)> = None;
    for &t_idx in candidates.iter() {
        let tet = query.tets[t_idx];
        let bary = tet_barycentric(pt, query.cage_pts[tet[0] as usize], query.inv_dms[t_idx]);
        let min_w = bary.into_iter().fold(f64::INFINITY, f64::min);
        if min_w >= -BARY_EPS {
            let better = best.is_none_or(|(bt, _, bw)| match min_w.total_cmp(&bw) {
                std::cmp::Ordering::Greater => true,
                std::cmp::Ordering::Equal => t_idx < bt,
                std::cmp::Ordering::Less => false,
            });
            if better {
                best = Some((t_idx, bary, min_w));
            }
        }
    }
    if let Some((t_idx, raw_w, _)) = best {
        let clamped = raw_w.map(|x| x.max(0.0));
        let sum: f64 = clamped.iter().sum();
        let weights = if sum > 0.0 { clamped.map(|x| x / sum) } else { raw_w };
        return TetPointBind {
            tet_verts: query.tets[t_idx],
            weights,
            exterior: 0,
            offset: [0.0; 3],
            dist: 0.0,
        };
    }
    let (hit, (face_id, loc)) = query.boundary_mesh.project_local_point_and_get_location(pt, false);
    let bf = &query.boundary[face_id as usize];
    let tet = query.tets[bf.tet];
    let foot = hit.point;
    let dist = pt.distance(foot);
    match query.exterior {
        ExteriorMode::Rigid => {
            let bary = loc.barycentric_coordinates().expect("non-solid query");
            let mut weights = [0.0; 4];
            for k in 0..3 {
                weights[bf.slots[k]] = bary[k].max(0.0);
            }
            let sum: f64 = weights.iter().sum();
            if sum > 0.0 {
                weights = weights.map(|x| x / sum);
            }
            TetPointBind {
                tet_verts: tet,
                weights,
                exterior: 1,
                offset: (pt - foot).to_array(),
                dist,
            }
        }
        ExteriorMode::Affine => TetPointBind {
            tet_verts: tet,
            weights: tet_barycentric(pt, query.cage_pts[tet[0] as usize], query.inv_dms[bf.tet]),
            exterior: 1,
            offset: [0.0; 3],
            dist,
        },
    }
}

/// Bind `targets` to a tetrahedral cage (`cage_rest`, `tets`) with BVH lookup and exterior handling.
pub fn bind_tet(
    targets: &[[f64; 3]],
    cage_rest: &[[f64; 3]],
    tets: &[[u32; 4]],
    exterior: ExteriorMode,
) -> Result<TetBinding, String> {
    let target_pts = as_dvecs(targets, "targets")?;
    let cage_pts = as_dvecs(cage_rest, "cage_rest")?;
    if tets.is_empty() {
        return Err("tet cage binding requires at least one tetrahedron".into());
    }
    let mut inv_dms = Vec::with_capacity(tets.len());
    let mut aabbs = Vec::with_capacity(tets.len());
    for (i, &tet) in tets.iter().enumerate() {
        if tet.iter().any(|&v| v as usize >= cage_pts.len()) {
            return Err(format!("tet {i} references out-of-range vertex {tet:?}"));
        }
        let dm = tet_edges(&cage_pts, tet);
        if dm.determinant().abs() <= AREA_EPS {
            return Err(format!("tet {i} is degenerate (zero volume)"));
        }
        inv_dms.push(dm.inverse());
        aabbs.push(Aabb::from_points(tet.map(|v| cage_pts[v as usize])));
    }
    let bvh = AabbBvh::build(&aabbs);
    let boundary = extract_tet_boundary(tets);
    if boundary.is_empty() {
        return Err("tet cage has no boundary faces".into());
    }
    let boundary_tris: Vec<[u32; 3]> = boundary.iter().map(|bf| bf.verts).collect();
    let boundary_mesh = build_trimesh(&cage_pts, &boundary_tris)?;
    let query = TetCageQuery {
        cage_pts: &cage_pts,
        tets,
        inv_dms: &inv_dms,
        bvh: &bvh,
        boundary: &boundary,
        boundary_mesh: &boundary_mesh,
        exterior,
    };

    let per_point: Vec<TetPointBind> = target_pts
        .par_iter()
        .map_init(Vec::new, |candidates, &pt| bind_tet_point(&query, pt, candidates))
        .collect();

    let n = target_pts.len();
    let mut tet_verts = Vec::with_capacity(n);
    let mut weights = Vec::with_capacity(n);
    let mut ext_flags = Vec::with_capacity(n);
    let mut offset = Vec::with_capacity(n);
    let mut stats = BindStats::default();
    for item in per_point {
        if item.exterior == 0 {
            stats.inside += 1;
        } else {
            stats.exterior += 1;
            stats.max_exterior_m = stats.max_exterior_m.max(item.dist);
        }
        for val in item.weights {
            stats.max_abs_weight = stats.max_abs_weight.max(val.abs());
        }
        tet_verts.push(item.tet_verts);
        weights.push(item.weights);
        ext_flags.push(item.exterior);
        offset.push(item.offset);
    }
    Ok(TetBinding {
        tet_verts,
        weights,
        exterior: ext_flags,
        offset,
        stats,
    })
}

/// Evaluate deformed target positions from a tetrahedral cage binding.
pub fn eval_tet(
    cage_rest: &[[f64; 3]],
    cage_curr: &[[f64; 3]],
    tet_verts: &[[u32; 4]],
    weights: &[[f64; 4]],
    exterior: &[u8],
    offset: &[[f64; 3]],
    mode: ExteriorMode,
) -> Result<Vec<[f64; 3]>, String> {
    if cage_rest.len() != cage_curr.len() {
        return Err(format!(
            "cage node count mismatch: binding has {}, current cage has {}",
            cage_rest.len(),
            cage_curr.len()
        ));
    }
    let n = tet_verts.len();
    if weights.len() != n || exterior.len() != n || offset.len() != n {
        return Err("tet binding arrays must share the same length".into());
    }
    let rest_pts = as_dvecs(cage_rest, "cage_rest")?;
    let curr_pts = as_dvecs(cage_curr, "cage_curr")?;
    for (i, &tv) in tet_verts.iter().enumerate() {
        if tv.iter().any(|&v| v as usize >= curr_pts.len()) {
            return Err(format!("tet_verts[{i}] references out-of-range cage node {tv:?}"));
        }
    }
    Ok((0..n)
        .into_par_iter()
        .map(|i| {
            let tv = tet_verts[i];
            let w = weights[i];
            let base = curr_pts[tv[0] as usize] * w[0]
                + curr_pts[tv[1] as usize] * w[1]
                + curr_pts[tv[2] as usize] * w[2]
                + curr_pts[tv[3] as usize] * w[3];
            let out = if exterior[i] != 0 && mode == ExteriorMode::Rigid {
                let dm = tet_edges(&rest_pts, tv);
                let ds = tet_edges(&curr_pts, tv);
                let rot = if dm.determinant().abs() > AREA_EPS {
                    polar_rotation(ds * dm.inverse())
                } else {
                    DMat3::IDENTITY
                };
                base + rot * DVec3::from(offset[i])
            } else {
                base
            };
            out.to_array()
        })
        .collect())
}
