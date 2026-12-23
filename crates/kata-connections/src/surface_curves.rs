//! Surface-guided curve tracing, volume-shell curve extraction, and L2 wrappers for `kata-geodesic` field solvers.
//!
//! All `kata-geodesic` (L1) surface-field and geodesic-tracing entry points are wrapped here so higher
//! layers (`kata-py`, domain crates) never depend on `kata-geodesic` directly.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

use glam::{DQuat, DVec3, Vec3};
use kata_geodesic::Surface as GeodesicSurface;
use kata_lib::clearance::ObstacleSet;
use kata_lib::mesh::{position_remap, vertex_normals};
use kata_lib::project::Projector;
use kata_lib::signed_surface::SignedSurface;
use kata_model::{Attribute, Carry, Level, Mesh, Values};
use serde::{Deserialize, Serialize};

const DEFAULT_WIDTH_M: f64 = 0.02;
const DEFAULT_THICKNESS_M: f64 = 0.005;
const DEFAULT_LENGTH_M: f64 = 0.2;
const DEFAULT_STEP_M: f64 = 0.02;
const DEFAULT_SPACING_M: f64 = 0.02;
const OBSTACLE_RAMP_END_U: f64 = 0.15;
const MAX_CLEARANCE_ITERS: usize = 48;
const CLEARANCE_POLISH_ITERS: usize = 6;
const CLEARANCE_SMOOTH_ALPHA: f64 = 0.35;
const CLEARANCE_SMOOTH_HALO: usize = 3;
const CLEARANCE_CONVERGE_EPS: f64 = 1e-5;
const MAX_TRACE_STEPS: usize = 4096;
const FREE_DIR_BLEND: f64 = 0.35;
const MIN_POLYLINE_LEN_M: f64 = 1e-6;

const fn default_length() -> f64 {
    DEFAULT_LENGTH_M
}
const fn default_step() -> f64 {
    DEFAULT_STEP_M
}
fn default_lift() -> Vec<f64> {
    vec![0.0]
}
const fn default_free_dir() -> [f64; 3] {
    [0.0, -1.0, 0.0]
}
const fn default_width() -> f64 {
    DEFAULT_WIDTH_M
}
const fn default_thickness() -> f64 {
    DEFAULT_THICKNESS_M
}
fn default_mode() -> String {
    "grid".to_owned()
}
const fn default_overlap() -> f64 {
    1.0
}

/// Interpolates sparse 3D tangent vector constraints across a manifold triangle mesh via Vector Heat.
pub fn vector_heat_field_vertices(
    positions: &[[f64; 3]],
    triangles: &[[u32; 3]],
    seed_vertices: &[u32],
    seed_vectors: &[[f64; 3]],
) -> Result<Vec<[f64; 3]>, String> {
    kata_geodesic::vector_heat_field(positions, triangles, seed_vertices, seed_vectors)
}

/// Computes smooth geodesic distances from `seed_vertices` across a manifold triangle mesh.
pub fn heat_distance_vertices(
    positions: &[[f64; 3]],
    triangles: &[[u32; 3]],
    seed_vertices: &[u32],
) -> Result<Vec<f64>, String> {
    kata_geodesic::heat_distance(positions, triangles, seed_vertices)
}

/// Computes the normalized `[0, 1]` Fiedler scalar field via the tufted intrinsic Delaunay Laplacian.
pub fn tufted_fiedler_vertices(positions: &[[f64; 3]], triangles: &[[u32; 3]]) -> Result<Vec<f64>, String> {
    kata_geodesic::tufted_fiedler(positions, triangles)
}

/// Extracts ordered 3D isoline polylines at each requested isovalue.
pub fn marching_isolines_vertices(
    positions: &[[f64; 3]],
    triangles: &[[u32; 3]],
    values: &[f64],
    isovalues: &[f64],
) -> Result<Vec<Vec<[f64; 3]>>, String> {
    kata_geodesic::marching_isolines(positions, triangles, values, isovalues)
}

/// Extracts evenly spaced flow-aligned surface polylines along `tangent_field` at `frequency` (cycles / m).
pub fn stripe_polylines_vertices(
    positions: &[[f64; 3]],
    triangles: &[[u32; 3]],
    tangent_field: &[[f64; 3]],
    frequency: f64,
) -> Result<Vec<Vec<[f64; 3]>>, String> {
    kata_geodesic::stripe_polylines(positions, triangles, tangent_field, frequency)
}

fn positions_f64(mesh: &Mesh) -> Result<Vec<[f64; 3]>, String> {
    if mesh.positions.is_empty() || mesh.indices.is_empty() {
        return Err("surface mesh must have vertices and triangles".into());
    }
    let mut out = Vec::with_capacity(mesh.positions.len());
    for (i, &p) in mesh.positions.iter().enumerate() {
        let d = [f64::from(p[0]), f64::from(p[1]), f64::from(p[2])];
        if !d.iter().all(|v| v.is_finite()) {
            return Err(format!("surface vertex {i} has non-finite coordinates"));
        }
        out.push(d);
    }
    Ok(out)
}

#[allow(clippy::cast_possible_truncation)]
const fn to_f32(value: f64) -> f32 {
    value as f32
}

const fn to_f32_3(value: [f64; 3]) -> [f32; 3] {
    [to_f32(value[0]), to_f32(value[1]), to_f32(value[2])]
}

fn nearest_vertex_on_surface(projector: &Projector, mesh: &Mesh, point: [f64; 3]) -> Result<u32, String> {
    if !point.iter().all(|v| v.is_finite()) {
        return Err("constraint point must be finite".into());
    }
    let hit = projector.closest(to_f32_3(point));
    let tri = mesh.indices[hit.anchor.face as usize];
    let bary = hit.anchor.barycentric;
    let best_k = if bary[0] >= bary[1] && bary[0] >= bary[2] {
        0
    } else if bary[1] >= bary[2] {
        1
    } else {
        2
    };
    Ok(tri[best_k])
}

const fn canonical_edge(a: u32, b: u32) -> [u32; 2] {
    if a <= b { [a, b] } else { [b, a] }
}

fn resolve_parting_edges(surface: &Mesh, parting_edges: &[[u64; 2]]) -> Result<BTreeSet<[u32; 2]>, String> {
    let n = surface.positions.len();
    let id_to_row: Option<HashMap<u64, u32>> = surface.point_ids.as_deref().map(|ids| {
        let mut map = HashMap::with_capacity(ids.len());
        for (row, &pid) in ids.iter().enumerate() {
            #[allow(clippy::cast_possible_truncation)]
            map.entry(pid).or_insert(row as u32);
        }
        map
    });
    let resolve = |pid: u64| -> Result<u32, String> {
        if let Some(map) = &id_to_row {
            map.get(&pid)
                .copied()
                .ok_or_else(|| format!("parting_edges references unknown point ID {pid}"))
        } else {
            let idx = u32::try_from(pid).map_err(|_| format!("parting_edges index {pid} out of range"))?;
            if (idx as usize) >= n {
                return Err(format!("parting_edges index {idx} out of range for {n} vertices"));
            }
            Ok(idx)
        }
    };

    let mut barrier = BTreeSet::new();
    for &[a_id, b_id] in parting_edges {
        let a = resolve(a_id)?;
        let b = resolve(b_id)?;
        if a == b {
            return Err(format!("parting_edges contains degenerate self-edge ({a_id}, {b_id})"));
        }
        barrier.insert(canonical_edge(a, b));
    }
    Ok(barrier)
}

struct SlitMesh {
    positions: Vec<[f64; 3]>,
    triangles: Vec<[u32; 3]>,
    orig_to_copies: Vec<Vec<u32>>,
}

/// Topologically slits a manifold triangle mesh along undirected `barrier_edges` by splitting vertex fans
/// that are disconnected when barrier edges are removed from dual edge adjacency.
fn slit_mesh_along_edges(pos: &[[f64; 3]], triangles: &[[u32; 3]], barrier_edges: &BTreeSet<[u32; 2]>) -> SlitMesh {
    let n = pos.len();
    if barrier_edges.is_empty() {
        #[allow(clippy::cast_possible_truncation)]
        let orig_to_copies = (0..n).map(|i| vec![i as u32]).collect();
        return SlitMesh {
            positions: pos.to_vec(),
            triangles: triangles.to_vec(),
            orig_to_copies,
        };
    }

    let mut vert_tris: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut edge_to_tris: HashMap<[u32; 2], Vec<usize>> = HashMap::with_capacity(triangles.len() * 2);
    for (ti, &tri) in triangles.iter().enumerate() {
        for v in tri {
            vert_tris[v as usize].push(ti);
        }
        for [a, b] in [[tri[0], tri[1]], [tri[1], tri[2]], [tri[2], tri[0]]] {
            edge_to_tris.entry(canonical_edge(a, b)).or_default().push(ti);
        }
    }

    let mut new_pos: Vec<[f64; 3]> = Vec::with_capacity(n + barrier_edges.len() * 2);
    let mut new_tris: Vec<[u32; 3]> = triangles.to_vec();
    let mut orig_to_copies: Vec<Vec<u32>> = vec![Vec::new(); n];

    for v in 0..n {
        #[allow(clippy::cast_possible_truncation)]
        let v_u32 = v as u32;
        let inc = &vert_tris[v];
        if inc.is_empty() {
            #[allow(clippy::cast_possible_truncation)]
            let copy_id = new_pos.len() as u32;
            new_pos.push(pos[v]);
            orig_to_copies[v].push(copy_id);
            continue;
        }
        let mut visited = vec![false; inc.len()];
        let tri_to_local: HashMap<usize, usize> = inc.iter().enumerate().map(|(li, &ti)| (ti, li)).collect();
        let mut queue = VecDeque::new();

        for start_li in 0..inc.len() {
            if visited[start_li] {
                continue;
            }
            #[allow(clippy::cast_possible_truncation)]
            let copy_id = new_pos.len() as u32;
            new_pos.push(pos[v]);
            orig_to_copies[v].push(copy_id);

            visited[start_li] = true;
            queue.push_back(start_li);
            while let Some(li) = queue.pop_front() {
                let ti = inc[li];
                let orig_tri = triangles[ti];
                for corner in 0..3 {
                    if orig_tri[corner] == v_u32 {
                        new_tris[ti][corner] = copy_id;
                    }
                }
                for other in orig_tri {
                    if other == v_u32 {
                        continue;
                    }
                    let key = canonical_edge(v_u32, other);
                    if barrier_edges.contains(&key) {
                        continue;
                    }
                    if let Some(adj_tris) = edge_to_tris.get(&key) {
                        for &adj_ti in adj_tris {
                            if let Some(&adj_li) = tri_to_local.get(&adj_ti)
                                && !visited[adj_li]
                            {
                                visited[adj_li] = true;
                                queue.push_back(adj_li);
                            }
                        }
                    }
                }
            }
        }
    }

    SlitMesh {
        positions: new_pos,
        triangles: new_tris,
        orig_to_copies,
    }
}

fn pick_aligned_triangle(
    pos: &[[f64; 3]],
    triangles: &[[u32; 3]],
    cands: &[usize],
    p_d: DVec3,
    unit: DVec3,
    fallback: usize,
) -> usize {
    let mut best_ti = fallback;
    let mut best_score = f64::NEG_INFINITY;
    for &cand_ti in cands {
        let t = triangles[cand_ti];
        let centroid =
            (DVec3::from(pos[t[0] as usize]) + DVec3::from(pos[t[1] as usize]) + DVec3::from(pos[t[2] as usize])) / 3.0;
        let score = (centroid - p_d).dot(unit);
        if score > best_score {
            best_score = score;
            best_ti = cand_ti;
        }
    }
    best_ti
}

#[allow(clippy::too_many_lines, clippy::type_complexity)]
fn solve_slit_submesh(
    pos: &[[f64; 3]],
    triangles: &[[u32; 3]],
    constraints: &[([f64; 3], DVec3)],
    barrier_edges: &BTreeSet<[u32; 2]>,
) -> Result<(Vec<[f64; 3]>, Vec<[[f64; 3]; 3]>), String> {
    if constraints.is_empty() {
        return Err("vector_heat_field partition has zero constraints".into());
    }
    let pos_f32: Vec<[f32; 3]> = pos.iter().map(|&p| to_f32_3(p)).collect();
    let projector = Projector::from_triangles(&pos_f32, triangles.to_vec(), None)?;
    let slit = slit_mesh_along_edges(pos, triangles, barrier_edges);

    let mut edge_to_tris: HashMap<[u32; 2], Vec<usize>> = HashMap::new();
    let mut vert_tris: Vec<Vec<usize>> = Vec::new();
    if !barrier_edges.is_empty() {
        vert_tris.resize_with(pos.len(), Vec::new);
        for (ti, &tri) in triangles.iter().enumerate() {
            for v in tri {
                vert_tris[v as usize].push(ti);
            }
            for [a, b] in [[tri[0], tri[1]], [tri[1], tri[2]], [tri[2], tri[0]]] {
                let key = canonical_edge(a, b);
                if barrier_edges.contains(&key) {
                    edge_to_tris.entry(key).or_default().push(ti);
                }
            }
        }
    }

    let mut accum: BTreeMap<u32, DVec3> = BTreeMap::new();
    for &(pt, unit) in constraints {
        if !pt.iter().all(|v| v.is_finite()) {
            return Err("constraint point must be finite".into());
        }
        let hit = projector.closest(to_f32_3(pt));
        let mut chosen_ti = hit.anchor.face as usize;
        let bary = hit.anchor.barycentric;
        let orig_tri = triangles[chosen_ti];
        let mut pinned_orig_v: Option<u32> = None;

        // If the constraint lands on a split seam vertex or barrier edge, orient into the triangle aligned with `unit`.
        if !barrier_edges.is_empty() {
            let p_d = DVec3::from(pt);
            let mut disambiguated = false;
            for (k, &v) in orig_tri.iter().enumerate() {
                if bary[k] > 1.0 - 1e-4 && slit.orig_to_copies[v as usize].len() >= 2 {
                    chosen_ti = pick_aligned_triangle(pos, triangles, &vert_tris[v as usize], p_d, unit, chosen_ti);
                    pinned_orig_v = Some(v);
                    disambiguated = true;
                    break;
                }
            }
            if !disambiguated {
                for (opp_k, [a, b]) in [
                    (2_usize, [orig_tri[0], orig_tri[1]]),
                    (0_usize, [orig_tri[1], orig_tri[2]]),
                    (1_usize, [orig_tri[2], orig_tri[0]]),
                ] {
                    let key = canonical_edge(a, b);
                    if bary[opp_k] < 1e-4
                        && let Some(cands) = edge_to_tris.get(&key)
                        && cands.len() >= 2
                    {
                        chosen_ti = pick_aligned_triangle(pos, triangles, cands, p_d, unit, chosen_ti);
                        break;
                    }
                }
            }
        }

        let slit_tri = slit.triangles[chosen_ti];
        let best_k = if let Some(ov) = pinned_orig_v {
            triangles[chosen_ti].iter().position(|&v| v == ov).unwrap_or(0)
        } else if chosen_ti == hit.anchor.face as usize {
            if bary[0] >= bary[1] && bary[0] >= bary[2] {
                0
            } else if bary[1] >= bary[2] {
                1
            } else {
                2
            }
        } else {
            // Choose the vertex of `chosen_ti` nearest to `pt`.
            let p_d = DVec3::from(pt);
            let mut best = 0_usize;
            let mut best_d2 = f64::INFINITY;
            for (k, &sv) in slit_tri.iter().enumerate() {
                let d2 = DVec3::from(slit.positions[sv as usize]).distance_squared(p_d);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best = k;
                }
            }
            best
        };
        let sv = slit_tri[best_k];
        *accum.entry(sv).or_insert(DVec3::ZERO) += unit;
    }

    let mut seed_verts = Vec::with_capacity(accum.len());
    let mut seed_vecs = Vec::with_capacity(accum.len());
    for (vi, sum) in accum {
        let Some(unit) = sum.try_normalize() else {
            return Err(format!("opposing constraints cancel at surface vertex {vi}"));
        };
        seed_verts.push(vi);
        seed_vecs.push(unit.to_array());
    }

    let slit_field = vector_heat_field_vertices(&slit.positions, &slit.triangles, &seed_verts, &seed_vecs)?;
    let mut point_out = vec![[0.0_f64; 3]; pos.len()];
    for (orig_v, copies) in slit.orig_to_copies.iter().enumerate() {
        point_out[orig_v] = slit_field[copies[0] as usize];
    }
    let corner_out: Vec<[[f64; 3]; 3]> = slit
        .triangles
        .iter()
        .map(|&st| {
            [
                slit_field[st[0] as usize],
                slit_field[st[1] as usize],
                slit_field[st[2] as usize],
            ]
        })
        .collect();
    Ok((point_out, corner_out))
}

struct CompactSubmesh {
    positions: Vec<[f64; 3]>,
    triangles: Vec<[u32; 3]>,
    local_to_orig: Vec<usize>,
    barriers: BTreeSet<[u32; 2]>,
}

fn compact_submesh(pos: &[[f64; 3]], sub_tris: &[[u32; 3]], barrier_edges: &BTreeSet<[u32; 2]>) -> CompactSubmesh {
    let mut orig_to_local: HashMap<u32, u32> = HashMap::new();
    let mut local_to_orig: Vec<usize> = Vec::new();
    let mut local_pos: Vec<[f64; 3]> = Vec::new();
    let mut local_tris: Vec<[u32; 3]> = Vec::with_capacity(sub_tris.len());

    for &tri in sub_tris {
        let mut lt = [0_u32; 3];
        for (k, &ov) in tri.iter().enumerate() {
            let lv = *orig_to_local.entry(ov).or_insert_with(|| {
                #[allow(clippy::cast_possible_truncation)]
                let idx = local_pos.len() as u32;
                local_pos.push(pos[ov as usize]);
                local_to_orig.push(ov as usize);
                idx
            });
            lt[k] = lv;
        }
        local_tris.push(lt);
    }

    let mut local_barriers = BTreeSet::new();
    for &[a, b] in barrier_edges {
        if let (Some(&la), Some(&lb)) = (orig_to_local.get(&a), orig_to_local.get(&b)) {
            local_barriers.insert(canonical_edge(la, lb));
        }
    }
    CompactSubmesh {
        positions: local_pos,
        triangles: local_tris,
        local_to_orig,
        barriers: local_barriers,
    }
}

/// Optional discrete region labels for independent per-region Vector Heat solves.
pub enum HeatRegionLabels<'a> {
    Point(&'a [i32]),
    Triangle(&'a [i32]),
}

/// Solved Vector Heat tangent field carrying both per-vertex and seam-exact per-triangle-corner vectors.
pub struct VectorHeatSolution {
    pub point_field: Vec<[f32; 3]>,
    pub corner_field: Vec<[[f32; 3]; 3]>,
}

/// Solves a smooth unit tangent vector field on `surface` with optional parting-barrier isolation,
/// returning both per-vertex vectors and side-specific per-triangle-corner vectors across slit seams.
#[allow(clippy::too_many_lines)]
pub fn vector_heat_field_solved(
    surface: &Mesh,
    constraints: &[([f64; 3], [f64; 3])],
    parting_edges: Option<&[[u64; 2]]>,
    regions: Option<HeatRegionLabels<'_>>,
) -> Result<VectorHeatSolution, String> {
    if constraints.is_empty() {
        return Err("vector_heat_field requires at least one constraint".into());
    }
    let pos = positions_f64(surface)?;
    let mut parsed_constraints: Vec<([f64; 3], DVec3)> = Vec::with_capacity(constraints.len());
    for &(pt, dir) in constraints {
        if !pt.iter().all(|v| v.is_finite()) {
            return Err("constraint point must be finite".into());
        }
        let Some(unit) = DVec3::from(dir).try_normalize() else {
            return Err("constraint direction must be finite and nonzero".into());
        };
        parsed_constraints.push((pt, unit));
    }

    let barrier_edges = match parting_edges {
        Some(edges) if !edges.is_empty() => resolve_parting_edges(surface, edges)?,
        _ => BTreeSet::new(),
    };

    let Some(region_labels) = regions else {
        let (pt_field, tri_corners) = solve_slit_submesh(&pos, &surface.indices, &parsed_constraints, &barrier_edges)?;
        return Ok(VectorHeatSolution {
            point_field: pt_field.into_iter().map(to_f32_3).collect(),
            corner_field: tri_corners.into_iter().map(|c| c.map(to_f32_3)).collect(),
        });
    };

    let projector = Projector::new(surface, None)?;
    let mut out = vec![[0.0_f32; 3]; pos.len()];
    let mut filled = vec![false; pos.len()];
    let mut corner_out = vec![[[0.0_f32; 3]; 3]; surface.indices.len()];
    let mut corner_filled = vec![false; surface.indices.len()];

    match region_labels {
        HeatRegionLabels::Triangle(tri_regs) => {
            if tri_regs.len() != surface.indices.len() {
                return Err(format!(
                    "triangle region labels length ({}) does not match triangle count ({})",
                    tri_regs.len(),
                    surface.indices.len()
                ));
            }
            let mut tris_by_reg: BTreeMap<i32, Vec<(usize, [u32; 3])>> = BTreeMap::new();
            for (ti, (&tri, &r)) in surface.indices.iter().zip(tri_regs).enumerate() {
                tris_by_reg.entry(r).or_default().push((ti, tri));
            }
            let mut edge_to_tris: HashMap<[u32; 2], Vec<usize>> = HashMap::new();
            let mut vert_tris: Vec<Vec<usize>> = vec![Vec::new(); pos.len()];
            for (ti, &tri) in surface.indices.iter().enumerate() {
                for v in tri {
                    vert_tris[v as usize].push(ti);
                }
                for [a, b] in [[tri[0], tri[1]], [tri[1], tri[2]], [tri[2], tri[0]]] {
                    edge_to_tris.entry(canonical_edge(a, b)).or_default().push(ti);
                }
            }
            let mut cons_by_reg: BTreeMap<i32, Vec<([f64; 3], DVec3)>> = BTreeMap::new();
            for &(pt, unit) in &parsed_constraints {
                let hit = projector.closest(to_f32_3(pt));
                let mut chosen_ti = hit.anchor.face as usize;
                let bary = hit.anchor.barycentric;
                let tri = surface.indices[chosen_ti];
                let p_d = DVec3::from(pt);
                let mut disambiguated = false;
                for (k, &v) in tri.iter().enumerate() {
                    if bary[k] > 1.0 - 1e-4 {
                        let cands = &vert_tris[v as usize];
                        if cands.iter().any(|&c| tri_regs[c] != tri_regs[chosen_ti]) {
                            chosen_ti = pick_aligned_triangle(&pos, &surface.indices, cands, p_d, unit, chosen_ti);
                            disambiguated = true;
                            break;
                        }
                    }
                }
                if !disambiguated {
                    for (opp_k, [a, b]) in [
                        (2_usize, [tri[0], tri[1]]),
                        (0_usize, [tri[1], tri[2]]),
                        (1_usize, [tri[2], tri[0]]),
                    ] {
                        if bary[opp_k] < 1e-4
                            && let Some(cands) = edge_to_tris.get(&canonical_edge(a, b))
                            && cands.len() >= 2
                            && cands.iter().any(|&c| tri_regs[c] != tri_regs[chosen_ti])
                        {
                            chosen_ti = pick_aligned_triangle(&pos, &surface.indices, cands, p_d, unit, chosen_ti);
                            break;
                        }
                    }
                }
                let r = tri_regs[chosen_ti];
                cons_by_reg.entry(r).or_default().push((pt, unit));
            }
            for (r, reg_tris) in tris_by_reg {
                let Some(sub_cons) = cons_by_reg.get(&r) else {
                    return Err(format!(
                        "region {r} has zero vector_heat_field constraints; provide at least one constraint per region"
                    ));
                };
                let sub_tris: Vec<[u32; 3]> = reg_tris.iter().map(|&(_, t)| t).collect();
                let sub = compact_submesh(&pos, &sub_tris, &barrier_edges);
                let (field, sub_corners) = solve_slit_submesh(&sub.positions, &sub.triangles, sub_cons, &sub.barriers)?;
                for (lv, &ov) in sub.local_to_orig.iter().enumerate() {
                    if !filled[ov] {
                        out[ov] = to_f32_3(field[lv]);
                        filled[ov] = true;
                    }
                }
                for ((orig_ti, _), corners) in reg_tris.into_iter().zip(sub_corners) {
                    corner_out[orig_ti] = corners.map(to_f32_3);
                    corner_filled[orig_ti] = true;
                }
            }
        }
        HeatRegionLabels::Point(pt_regs) => {
            if pt_regs.len() != pos.len() {
                return Err(format!(
                    "point region labels length ({}) does not match vertex count ({})",
                    pt_regs.len(),
                    pos.len()
                ));
            }
            let mut unique_regs = BTreeSet::new();
            for &r in pt_regs {
                unique_regs.insert(r);
            }
            let mut cons_by_reg: BTreeMap<i32, Vec<([f64; 3], DVec3)>> = BTreeMap::new();
            for &(pt, unit) in &parsed_constraints {
                let vi = nearest_vertex_on_surface(&projector, surface, pt)?;
                let r = pt_regs[vi as usize];
                cons_by_reg.entry(r).or_default().push((pt, unit));
            }
            for r in unique_regs {
                let Some(sub_cons) = cons_by_reg.get(&r) else {
                    return Err(format!(
                        "region {r} has zero vector_heat_field constraints; provide at least one constraint per region"
                    ));
                };
                let mut reg_tris: Vec<(usize, [u32; 3], bool)> = surface
                    .indices
                    .iter()
                    .enumerate()
                    .filter(|(_, t)| {
                        pt_regs[t[0] as usize] == r && pt_regs[t[1] as usize] == r && pt_regs[t[2] as usize] == r
                    })
                    .map(|(ti, &t)| (ti, t, true))
                    .collect();
                let mut covered = vec![false; pos.len()];
                for &(_, t, _) in &reg_tris {
                    covered[t[0] as usize] = true;
                    covered[t[1] as usize] = true;
                    covered[t[2] as usize] = true;
                }
                let needs_bridge = (0..pos.len()).any(|v| pt_regs[v] == r && !covered[v]);
                if needs_bridge {
                    for (ti, &t) in surface.indices.iter().enumerate() {
                        let any_uncovered = t.iter().any(|&v| pt_regs[v as usize] == r && !covered[v as usize]);
                        if any_uncovered {
                            reg_tris.push((ti, t, false));
                        }
                    }
                }
                if reg_tris.is_empty() {
                    return Err(format!("region {r} has no incident triangles"));
                }
                let sub_tris: Vec<[u32; 3]> = reg_tris.iter().map(|&(_, t, _)| t).collect();
                let sub = compact_submesh(&pos, &sub_tris, &barrier_edges);
                let (field, sub_corners) = solve_slit_submesh(&sub.positions, &sub.triangles, sub_cons, &sub.barriers)?;
                for (lv, &ov) in sub.local_to_orig.iter().enumerate() {
                    if pt_regs[ov] == r {
                        out[ov] = to_f32_3(field[lv]);
                        filled[ov] = true;
                    }
                }
                for ((orig_ti, _, pure_reg), corners) in reg_tris.into_iter().zip(sub_corners) {
                    if pure_reg {
                        corner_out[orig_ti] = corners.map(to_f32_3);
                        corner_filled[orig_ti] = true;
                    }
                }
            }
            for (ti, &tri) in surface.indices.iter().enumerate() {
                if !corner_filled[ti] {
                    corner_out[ti] = [out[tri[0] as usize], out[tri[1] as usize], out[tri[2] as usize]];
                    corner_filled[ti] = true;
                }
            }
        }
    }

    if let Some(missing) = filled.iter().position(|&f| !f) {
        return Err(format!(
            "surface vertex {missing} was not covered by any region partition"
        ));
    }
    Ok(VectorHeatSolution {
        point_field: out,
        corner_field: corner_out,
    })
}

/// Solves a smooth unit tangent vector field on `surface` with optional parting-barrier isolation.
///
/// Supports `parting_edges` topological slits and per-region independent Connection Laplacian solves
/// so opposing tangent constraints across a parting seam never cancel or blur across the barrier.
pub fn vector_heat_field_with_barriers(
    surface: &Mesh,
    constraints: &[([f64; 3], [f64; 3])],
    parting_edges: Option<&[[u64; 2]]>,
    regions: Option<HeatRegionLabels<'_>>,
) -> Result<Vec<[f32; 3]>, String> {
    Ok(vector_heat_field_solved(surface, constraints, parting_edges, regions)?.point_field)
}

/// Solves a smooth unit tangent vector field on `surface` from sparse `(point_xyz, direction_xyz)` constraints.
pub fn vector_heat_field(surface: &Mesh, constraints: &[([f64; 3], [f64; 3])]) -> Result<Vec<[f32; 3]>, String> {
    vector_heat_field_with_barriers(surface, constraints, None, None)
}

/// Computes smooth geodesic distances on `surface` from 3D `seeds` projected to nearest surface vertices.
pub fn heat_distance(surface: &Mesh, seeds: &[[f64; 3]]) -> Result<Vec<f64>, String> {
    if seeds.is_empty() {
        return Err("heat_distance requires at least one seed point".into());
    }
    let pos = positions_f64(surface)?;
    let projector = Projector::new(surface, None)?;
    let mut seed_verts = Vec::with_capacity(seeds.len());
    for &pt in seeds {
        seed_verts.push(nearest_vertex_on_surface(&projector, surface, pt)?);
    }
    heat_distance_vertices(&pos, &surface.indices, &seed_verts)
}

/// Computes the normalized `[0, 1]` tufted Laplacian Fiedler scalar field on `surface`.
pub fn tufted_fiedler(surface: &Mesh) -> Result<Vec<f64>, String> {
    let pos = positions_f64(surface)?;
    tufted_fiedler_vertices(&pos, &surface.indices)
}

/// Extracts ordered 3D isoline polylines on `surface` at each requested isovalue.
pub fn marching_isolines(surface: &Mesh, values: &[f64], isovalues: &[f64]) -> Result<Vec<Vec<[f64; 3]>>, String> {
    let pos = positions_f64(surface)?;
    marching_isolines_vertices(&pos, &surface.indices, values, isovalues)
}

/// Extracts evenly spaced flow-aligned surface polylines on `surface` from a per-vertex `tangent_field`.
pub fn stripe_polylines(
    surface: &Mesh,
    tangent_field: &[[f64; 3]],
    frequency: f64,
) -> Result<Vec<Vec<[f64; 3]>>, String> {
    let pos = positions_f64(surface)?;
    stripe_polylines_vertices(&pos, &surface.indices, tangent_field, frequency)
}

struct CurveChain {
    points: Vec<DVec3>,
    widths: Vec<f32>,
    thicknesses: Vec<f32>,
    twists: Vec<f32>,
    normals: Vec<DVec3>,
}

fn build_curve_mesh(chains: &[CurveChain]) -> Result<Mesh, String> {
    let total_pts: usize = chains.iter().map(|c| c.points.len()).sum();
    let total_edges: usize = chains.iter().map(|c| c.points.len().saturating_sub(1)).sum();
    if total_pts == 0 || total_edges == 0 {
        return Err("curve extraction produced zero curve segments".into());
    }
    let mut positions = Vec::with_capacity(total_pts);
    let mut widths = Vec::with_capacity(total_pts);
    let mut thicknesses = Vec::with_capacity(total_pts);
    let mut twists = Vec::with_capacity(total_pts);
    let mut normals = Vec::with_capacity(total_pts * 3);
    let mut edge_values = Vec::with_capacity(total_edges * 2);
    let mut edge_ids = Vec::with_capacity(total_edges);

    let mut base = 0_usize;
    for chain in chains {
        if chain.points.len() < 2 {
            continue;
        }
        for i in 0..chain.points.len() {
            positions.push(chain.points[i].as_vec3().to_array());
            widths.push(chain.widths[i]);
            thicknesses.push(chain.thicknesses[i]);
            twists.push(chain.twists[i]);
            let n = chain.normals[i].try_normalize().unwrap_or(DVec3::Y).as_vec3();
            normals.extend_from_slice(&n.to_array());
        }
        for i in 0..(chain.points.len() - 1) {
            let a = base + i;
            let b = base + i + 1;
            edge_values.push(i32::try_from(a).map_err(|e| e.to_string())?);
            edge_values.push(i32::try_from(b).map_err(|e| e.to_string())?);
            edge_ids.push([a as u64, b as u64]);
        }
        base += chain.points.len();
    }

    let point_ids: Vec<u64> = (0..positions.len() as u64).collect();
    let mut attributes = BTreeMap::new();
    attributes.insert(
        "point".to_owned(),
        Attribute {
            level: Level::Edge,
            carry: Carry::Derive,
            width: 2,
            values: Values::I32(edge_values.into()),
            edges: Some(edge_ids.into()),
        },
    );
    attributes.insert(
        "curve_width".to_owned(),
        Attribute {
            level: Level::Point,
            carry: Carry::Linear,
            width: 1,
            values: Values::F32(widths.into()),
            edges: None,
        },
    );
    attributes.insert(
        "curve_thickness".to_owned(),
        Attribute {
            level: Level::Point,
            carry: Carry::Linear,
            width: 1,
            values: Values::F32(thicknesses.into()),
            edges: None,
        },
    );
    attributes.insert(
        "curve_twist".to_owned(),
        Attribute {
            level: Level::Point,
            carry: Carry::Linear,
            width: 1,
            values: Values::F32(twists.into()),
            edges: None,
        },
    );
    attributes.insert(
        "curve_normal".to_owned(),
        Attribute {
            level: Level::Point,
            carry: Carry::Linear,
            width: 3,
            values: Values::F32(normals.into()),
            edges: None,
        },
    );

    let mesh = Mesh {
        positions: positions.into(),
        indices: Vec::new().into(),
        polygon_sizes: Some(Vec::new().into()),
        point_ids: Some(point_ids.into()),
        face_ids: Some(Vec::new().into()),
        attributes,
        ..Mesh::default()
    };
    mesh.validate()?;
    Ok(mesh)
}

/// Parameters for [`trace_surface_guides`].
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TraceGuidesSpec {
    pub roots: Vec<[f64; 3]>,
    #[serde(default)]
    pub field_constraints: Option<Vec<([f64; 3], [f64; 3])>>,
    #[serde(default)]
    pub field: Option<Vec<[f64; 3]>>,
    #[serde(default)]
    pub parting_edges: Option<Vec<[u64; 2]>>,
    #[serde(default)]
    pub point_regions: Option<Vec<i32>>,
    #[serde(default)]
    pub triangle_regions: Option<Vec<i32>>,
    #[serde(default = "default_length")]
    pub length_m: f64,
    #[serde(default = "default_step")]
    pub step_m: f64,
    #[serde(default = "default_lift")]
    pub lift_profile: Vec<f64>,
    #[serde(default)]
    pub detach_u: Option<f64>,
    #[serde(default = "default_free_dir")]
    pub free_dir: [f64; 3],
    #[serde(default = "default_width")]
    pub width_m: f64,
    #[serde(default = "default_thickness")]
    pub thickness_m: f64,
    #[serde(default)]
    pub clearance_m: f64,
}

/// Summary metrics returned by [`trace_surface_guides`].
#[derive(Debug, Serialize)]
pub struct TraceGuidesReport {
    pub curves: usize,
    pub points: usize,
    pub edges: usize,
    pub hit_boundary_count: usize,
    pub max_clearance_push_m: f64,
    pub max_root_error_m: f64,
}

fn sample_profile(profile: &[f64], u: f64) -> f64 {
    if profile.is_empty() {
        return 0.0;
    }
    if profile.len() == 1 {
        return profile[0];
    }
    let clamped = u.clamp(0.0, 1.0);
    #[allow(clippy::cast_precision_loss)]
    let pos = clamped * (profile.len() - 1) as f64;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let lo = (pos.floor() as usize).min(profile.len() - 1);
    let hi = (lo + 1).min(profile.len() - 1);
    #[allow(clippy::cast_precision_loss)]
    let t = pos - lo as f64;
    profile[lo].mul_add(1.0 - t, profile[hi] * t)
}

fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    if edge1 <= edge0 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * 2.0_f64.mul_add(-t, 3.0)
}

fn bary_step_in_face(tri: [DVec3; 3], dir_3d: DVec3, dist: f64) -> Option<[f64; 3]> {
    let e1 = tri[1] - tri[0];
    let e2 = tri[2] - tri[0];
    let g11 = e1.dot(e1);
    let g12 = e1.dot(e2);
    let g22 = e2.dot(e2);
    let det = g11.mul_add(g22, -(g12 * g12));
    if !det.is_finite() || det <= 1e-24 {
        return None;
    }
    let r1 = e1.dot(dir_3d);
    let r2 = e2.dot(dir_3d);
    let b1 = g22.mul_add(r1, -(g12 * r2)) / det;
    let b2 = (-g12).mul_add(r1, g11 * r2) / det;
    let proj = e1 * b1 + e2 * b2;
    let len = proj.length();
    if !len.is_finite() || len <= 1e-15 {
        return None;
    }
    let scale = dist / len;
    Some([-(b1 + b2) * scale, b1 * scale, b2 * scale])
}

fn select_start_face(
    pos_f64: &[[f64; 3]],
    indices: &[[u32; 3]],
    vert_faces: &[Vec<u32>],
    face: u32,
    bary: [f64; 3],
    dir_3d: DVec3,
    ds: f64,
) -> Option<(u32, [f64; 3], [f64; 3])> {
    let valid_wedge = |b: [f64; 3], db: [f64; 3]| -> bool { (0..3).all(|k| b[k] > 1e-6 || db[k] >= -1e-9) };
    let tri_pts = |f: u32| indices[f as usize].map(|idx| DVec3::from(pos_f64[idx as usize]));

    let cur_step = bary_step_in_face(tri_pts(face), dir_3d, ds);
    if let Some(db) = cur_step
        && valid_wedge(bary, db)
    {
        return Some((face, bary, db));
    }

    // Current point sits on a vertex or edge and `dir_3d` points outside `face`.
    // Inspect adjacent faces sharing the active vertex/edge to pick the wedge containing `dir_3d`.
    let tri = indices[face as usize];
    let active: Vec<(usize, u32)> = (0..3).filter_map(|k| (bary[k] > 1e-6).then_some((k, tri[k]))).collect();
    if active.is_empty() || active.len() == 3 {
        return cur_step.map(|db| (face, bary, db));
    }

    let candidates: Vec<u32> = if active.len() == 1 {
        vert_faces[active[0].1 as usize].clone()
    } else {
        let va = active[0].1;
        let vb = active[1].1;
        vert_faces[va as usize]
            .iter()
            .copied()
            .filter(|f| vert_faces[vb as usize].contains(f))
            .collect()
    };

    let mut best_valid: Option<(f64, u32, [f64; 3], [f64; 3])> = None;
    for cand_f in candidates {
        let ctri = indices[cand_f as usize];
        let mut cbary = [0.0_f64; 3];
        let mut matched = true;
        for &(orig_k, vid) in &active {
            if let Some(pos_k) = ctri.iter().position(|&v| v == vid) {
                cbary[pos_k] = bary[orig_k];
            } else {
                matched = false;
                break;
            }
        }
        if !matched {
            continue;
        }
        let cbary_sum: f64 = cbary.iter().sum();
        if cbary_sum > 0.0 {
            for weight in &mut cbary {
                *weight /= cbary_sum;
            }
        }
        let Some(cdb) = bary_step_in_face(tri_pts(cand_f), dir_3d, ds) else {
            continue;
        };
        if valid_wedge(cbary, cdb) {
            let margin = (0..3)
                .filter(|&k| cbary[k] <= 1e-6)
                .map(|k| cdb[k])
                .fold(f64::INFINITY, f64::min);
            if best_valid.is_none_or(|(best_m, _, _, _)| margin > best_m) {
                best_valid = Some((margin, cand_f, cbary, cdb));
            }
        }
    }

    if let Some((_, f, b, db)) = best_valid {
        Some((f, b, db))
    } else {
        cur_step.map(|db| (face, bary, db))
    }
}

fn transport_normal(normal: DVec3, from_dir: DVec3, to_dir: DVec3) -> DVec3 {
    let n = normal.try_normalize().unwrap_or(DVec3::Y);
    let Some(a) = from_dir.try_normalize() else {
        return n;
    };
    let Some(b) = to_dir.try_normalize() else {
        return n;
    };
    let rot = DQuat::from_rotation_arc(a, b);
    let moved = rot * n;
    let ortho = moved - b * moved.dot(b);
    ortho.try_normalize().or_else(|| moved.try_normalize()).unwrap_or(n)
}

fn blend_direction(cur: DVec3, target: Option<DVec3>, alpha: f64) -> DVec3 {
    let base = cur.try_normalize().unwrap_or(DVec3::NEG_Y);
    let Some(tgt) = target else {
        return base;
    };
    base.lerp(tgt, alpha).try_normalize().unwrap_or(tgt)
}

fn validate_trace_spec(spec: &TraceGuidesSpec, n_verts: usize, n_tris: usize) -> Result<(), String> {
    if spec.roots.is_empty() {
        return Err("surface_trace_guides requires at least one root point".into());
    }
    if spec.roots.iter().flatten().any(|v| !v.is_finite()) {
        return Err("roots must contain finite coordinates".into());
    }
    if !spec.length_m.is_finite() || spec.length_m <= 0.0 {
        return Err("length_m must be finite and positive".into());
    }
    if !spec.step_m.is_finite() || spec.step_m <= 0.0 {
        return Err("step_m must be finite and positive".into());
    }
    #[allow(clippy::cast_precision_loss)]
    if spec.length_m / spec.step_m > MAX_TRACE_STEPS as f64 {
        return Err(format!(
            "length_m / step_m exceeds maximum supported {MAX_TRACE_STEPS} steps per curve"
        ));
    }
    if spec.lift_profile.iter().any(|&v| !v.is_finite() || v < 0.0) {
        return Err("lift_profile values must be finite and non-negative".into());
    }
    if let Some(du) = spec.detach_u
        && (!du.is_finite() || du <= 0.0 || du > 1.0)
    {
        return Err("detach_u must be finite and in (0, 1]".into());
    }
    if spec.free_dir.iter().any(|v| !v.is_finite()) {
        return Err("free_dir must be finite".into());
    }
    if !spec.width_m.is_finite() || spec.width_m <= 0.0 {
        return Err("width_m must be finite and positive".into());
    }
    if !spec.thickness_m.is_finite() || spec.thickness_m <= 0.0 {
        return Err("thickness_m must be finite and positive".into());
    }
    if !spec.clearance_m.is_finite() || spec.clearance_m < 0.0 {
        return Err("clearance_m must be finite and non-negative".into());
    }
    if spec.point_regions.is_some() && spec.triangle_regions.is_some() {
        return Err("provide at most one of point_regions and triangle_regions".into());
    }
    match (&spec.field_constraints, &spec.field) {
        (None, None) => return Err("provide either field_constraints or field".into()),
        (Some(_), Some(_)) => return Err("provide only one of field_constraints and field".into()),
        (None, Some(f)) => {
            let n_corners = n_tris * 3;
            if f.len() != n_verts && f.len() != n_corners {
                return Err(format!(
                    "field length ({}) does not match surface vertex count ({n_verts}) or triangle corner count ({n_corners})",
                    f.len()
                ));
            }
            if f.iter().flatten().any(|v| !v.is_finite()) {
                return Err("field must contain finite vectors".into());
            }
        }
        (Some(_), None) => {}
    }
    Ok(())
}

struct TraceContext<'a> {
    surface: &'a Mesh,
    pos_f64: &'a [[f64; 3]],
    vert_faces: &'a [Vec<u32>],
    geo_surface: &'a GeodesicSurface,
    signed_surface: &'a SignedSurface,
    obstacle_set: &'a ObstacleSet,
    corner_field: &'a [[DVec3; 3]],
    spec: &'a TraceGuidesSpec,
    lift_profile: &'a [f64],
    free_dir_unit: Option<DVec3>,
    n_steps: usize,
    ds: f64,
}

fn project_point_clearance(ctx: &TraceContext<'_>, pt: &mut DVec3, u: f64) -> (f64, Option<DVec3>) {
    let mut push_mag = 0.0_f64;
    let mut push_dir = None;
    let w_obs = smoothstep(0.0, OBSTACLE_RAMP_END_U, u);
    if !ctx.obstacle_set.is_empty() && w_obs > 0.0 {
        let push = ctx
            .obstacle_set
            .resolve_point_with_hints(*pt, ctx.spec.clearance_m, &[]);
        let applied = push * w_obs;
        let mag = applied.length();
        if mag > 0.0 {
            *pt += applied;
            push_mag = push_mag.max(mag);
            push_dir = Some(applied / mag);
        }
    }
    let req_lift = sample_profile(ctx.lift_profile, u);
    if let Some((sd, foot, n_s)) = ctx.signed_surface.signed_clearance(*pt)
        && sd < req_lift
    {
        let lifted = foot + n_s * req_lift;
        let delta = lifted - *pt;
        *pt = lifted;
        if let Some(dir) = delta.try_normalize() {
            push_dir = Some(dir);
        }
    }
    (push_mag, push_dir)
}

fn project_segment_tangential(
    p_prev: DVec3,
    pt: DVec3,
    ds: f64,
    fwd: DVec3,
    lift_hint: DVec3,
    normal_opt: Option<DVec3>,
) -> DVec3 {
    let seg = pt - p_prev;
    if let Some(n_c) = normal_opt {
        let v_n = seg.dot(n_c);
        let mut tang = seg - n_c * v_n;
        // Prevent backward hairpin folds when obstacle push opposes incoming curve flow.
        if tang.dot(fwd) <= 0.0 || tang.length_squared() < 1e-12 {
            let fwd_tang = fwd - n_c * fwd.dot(n_c);
            let lift_tang = lift_hint - n_c * lift_hint.dot(n_c);
            tang = if fwd_tang.length_squared() > 1e-8 {
                fwd_tang
            } else {
                lift_tang
            };
        }
        if v_n.abs() < ds
            && let Some(t_dir) = tang.try_normalize()
        {
            let rem = v_n.mul_add(-v_n, ds * ds).max(0.0).sqrt();
            return p_prev + n_c * v_n + t_dir * rem;
        }
    }
    let dir = seg.try_normalize().filter(|d| d.dot(fwd) > 0.0).unwrap_or(fwd);
    p_prev + dir * ds
}

fn smooth_pushed_neighborhood(pts: &mut [DVec3], pushed: &[bool]) {
    let n = pts.len();
    if n < 3 {
        return;
    }
    let mut active = vec![false; n];
    for (i, &hit) in pushed.iter().enumerate() {
        if hit {
            let lo = i.saturating_sub(CLEARANCE_SMOOTH_HALO).max(1);
            let hi = (i + CLEARANCE_SMOOTH_HALO).min(n - 2);
            for slot in &mut active[lo..=hi] {
                *slot = true;
            }
        }
    }
    let prev = pts.to_vec();
    for i in 1..(n - 1) {
        if active[i] {
            let mid = (prev[i - 1] + prev[i + 1]) * 0.5;
            pts[i] = prev[i].lerp(mid, CLEARANCE_SMOOTH_ALPHA);
        }
    }
}

fn apply_clearance_and_normals(
    ctx: &TraceContext<'_>,
    pts: &mut [DVec3],
    normals: &mut [DVec3],
    p_root: DVec3,
    n0: DVec3,
) -> f64 {
    let mut max_push = 0.0_f64;
    let init_dirs: Vec<DVec3> = pts
        .windows(2)
        .map(|w| (w[1] - w[0]).try_normalize().unwrap_or(DVec3::NEG_Y))
        .collect();
    let mut obs_hit = vec![false; pts.len()];

    for iter in 0..MAX_CLEARANCE_ITERS {
        pts[0] = p_root;
        let mut max_delta = 0.0_f64;
        let allow_smooth = iter + CLEARANCE_POLISH_ITERS < MAX_CLEARANCE_ITERS;

        if allow_smooth && obs_hit.iter().any(|&h| h) {
            smooth_pushed_neighborhood(pts, &obs_hit);
        }

        for i in 1..pts.len() {
            let before = pts[i];
            #[allow(clippy::cast_precision_loss)]
            let u = (i as f64) / (ctx.n_steps as f64);
            let p_prev = pts[i - 1];
            let fwd = init_dirs[i - 1];
            let lift_hint = normals[i];
            let mut cur = project_segment_tangential(p_prev, pts[i], ctx.ds, fwd, lift_hint, None);
            let (push_a, dir_a) = project_point_clearance(ctx, &mut cur, u);
            max_push = max_push.max(push_a);
            if push_a > 0.0 {
                obs_hit[i] = true;
            }
            if dir_a.is_some() {
                cur = project_segment_tangential(p_prev, cur, ctx.ds, fwd, lift_hint, dir_a);
                let (push_b, _) = project_point_clearance(ctx, &mut cur, u);
                max_push = max_push.max(push_b);
                if push_b > 0.0 {
                    obs_hit[i] = true;
                }
            }
            pts[i] = cur;
            max_delta = max_delta.max(cur.distance(before));
        }
        if !allow_smooth && max_delta < CLEARANCE_CONVERGE_EPS {
            break;
        }
    }

    if pts.len() >= 2 {
        let mut prev_t = (pts[1] - pts[0]).try_normalize().unwrap_or(DVec3::NEG_Y);
        normals[0] = (n0 - prev_t * n0.dot(prev_t)).try_normalize().unwrap_or(n0);
        for i in 1..pts.len() {
            let seg_t = if i + 1 < pts.len() {
                ((pts[i] - pts[i - 1]).try_normalize().unwrap_or(prev_t)
                    + (pts[i + 1] - pts[i]).try_normalize().unwrap_or(prev_t))
                .try_normalize()
                .unwrap_or(prev_t)
            } else {
                (pts[i] - pts[i - 1]).try_normalize().unwrap_or(prev_t)
            };
            let transported = transport_normal(normals[i - 1], prev_t, seg_t);
            let blended = (transported + normals[i]).try_normalize().unwrap_or(transported);
            normals[i] = (blended - seg_t * blended.dot(seg_t))
                .try_normalize()
                .unwrap_or(transported);
            prev_t = seg_t;
        }
    }
    max_push
}

struct GuideCursor {
    face: u32,
    bary: [f64; 3],
    surf_pt: DVec3,
    dir: DVec3,
    normal: DVec3,
    on_surface: bool,
    hit_boundary: bool,
}

fn step_guide_on_surface(ctx: &TraceContext<'_>, cursor: &mut GuideCursor, lift_next: f64) -> Option<(DVec3, DVec3)> {
    let tri_field = ctx.corner_field[cursor.face as usize];
    let field_dir = tri_field[0] * cursor.bary[0] + tri_field[1] * cursor.bary[1] + tri_field[2] * cursor.bary[2];
    let target_dir = field_dir.try_normalize().unwrap_or(cursor.dir);
    let step_opt = select_start_face(
        ctx.pos_f64,
        &ctx.surface.indices,
        ctx.vert_faces,
        cursor.face,
        cursor.bary,
        target_dir,
        ctx.ds,
    )
    .or_else(|| {
        select_start_face(
            ctx.pos_f64,
            &ctx.surface.indices,
            ctx.vert_faces,
            cursor.face,
            cursor.bary,
            cursor.dir,
            ctx.ds,
        )
    });
    let (start_face, start_bary, dbary) = step_opt?;
    let tr = ctx.geo_surface.trace(start_face, start_bary, dbary)?;
    let end_surf = DVec3::from(tr.point);
    let exit_dir = tr
        .exit
        .map(DVec3::from)
        .and_then(DVec3::try_normalize)
        .or_else(|| (end_surf - cursor.surf_pt).try_normalize())
        .unwrap_or(target_dir);
    let (_, surf_n) = ctx.signed_surface.project_target(end_surf.as_vec3().to_array(), 0.0);

    if tr.hit_boundary {
        cursor.hit_boundary = true;
        cursor.on_surface = false;
        let rem = (ctx.ds - tr.traced).max(0.0);
        let next_dir = if rem > 1e-9 {
            blend_direction(exit_dir, ctx.free_dir_unit, FREE_DIR_BLEND)
        } else {
            exit_dir
        };
        let next_n = transport_normal(surf_n, exit_dir, next_dir);
        cursor.surf_pt = end_surf;
        cursor.dir = next_dir;
        cursor.normal = next_n;
        Some((end_surf + next_n * lift_next + next_dir * rem, next_n))
    } else {
        cursor.face = tr.face;
        cursor.bary = tr.bary;
        cursor.surf_pt = end_surf;
        cursor.dir = exit_dir;
        cursor.normal = surf_n;
        Some((end_surf + surf_n * lift_next, surf_n))
    }
}

fn trace_single_guide(ctx: &TraceContext<'_>, root_raw: [f64; 3]) -> (CurveChain, bool, f64, f64) {
    let (hit, face_n) = ctx.signed_surface.projector().oriented(to_f32_3(root_raw));
    let face = hit.anchor.face;
    let bary = hit.anchor.barycentric.map(f64::from);
    let surf_pt = Vec3::from(hit.point).as_dvec3();
    let n0 = ctx.signed_surface.smooth_normal_at(&hit, face_n);
    let p_root = surf_pt + n0 * sample_profile(ctx.lift_profile, 0.0);
    let tri_field = ctx.corner_field[face as usize];
    let init_dir = (tri_field[0] * bary[0] + tri_field[1] * bary[1] + tri_field[2] * bary[2])
        .try_normalize()
        .or(ctx.free_dir_unit)
        .unwrap_or(DVec3::NEG_Y);

    let mut cursor = GuideCursor {
        face,
        bary,
        surf_pt,
        dir: init_dir,
        normal: n0,
        on_surface: true,
        hit_boundary: false,
    };
    let mut pts = Vec::with_capacity(ctx.n_steps + 1);
    let mut normals = Vec::with_capacity(ctx.n_steps + 1);
    pts.push(p_root);
    normals.push(n0);

    for step_idx in 0..ctx.n_steps {
        #[allow(clippy::cast_precision_loss)]
        let u_cur = (step_idx as f64) / (ctx.n_steps as f64);
        #[allow(clippy::cast_precision_loss)]
        let u_next = ((step_idx + 1) as f64) / (ctx.n_steps as f64);
        let lift_next = sample_profile(ctx.lift_profile, u_next);

        if cursor.on_surface && ctx.spec.detach_u.is_some_and(|du| u_cur >= du) {
            cursor.on_surface = false;
        }
        if cursor.on_surface {
            if let Some((pt, nrm)) = step_guide_on_surface(ctx, &mut cursor, lift_next) {
                pts.push(pt);
                normals.push(nrm);
                continue;
            }
            cursor.on_surface = false;
        }
        let next_dir = blend_direction(cursor.dir, ctx.free_dir_unit, FREE_DIR_BLEND);
        let next_n = transport_normal(cursor.normal, cursor.dir, next_dir);
        let prev_pt = *pts.last().expect("non-empty");
        pts.push(prev_pt + next_dir * ctx.ds);
        normals.push(next_n);
        cursor.dir = next_dir;
        cursor.normal = next_n;
    }

    let max_push = apply_clearance_and_normals(ctx, &mut pts, &mut normals, p_root, n0);
    let root_err = pts[0].distance(p_root);
    let n_pts = pts.len();
    let chain = CurveChain {
        points: pts,
        widths: vec![to_f32(ctx.spec.width_m); n_pts],
        thicknesses: vec![to_f32(ctx.spec.thickness_m); n_pts],
        twists: vec![0.0_f32; n_pts],
        normals,
    };
    (chain, cursor.hit_boundary, max_push, root_err)
}

fn resolve_trace_corner_field(surface: &Mesh, spec: &TraceGuidesSpec) -> Result<Vec<[DVec3; 3]>, String> {
    match (&spec.field_constraints, &spec.field) {
        (Some(constraints), None) => {
            let regions = match (spec.point_regions.as_deref(), spec.triangle_regions.as_deref()) {
                (Some(p), None) => Some(HeatRegionLabels::Point(p)),
                (None, Some(t)) => Some(HeatRegionLabels::Triangle(t)),
                _ => None,
            };
            Ok(
                vector_heat_field_solved(surface, constraints, spec.parting_edges.as_deref(), regions)?
                    .corner_field
                    .into_iter()
                    .map(|c| c.map(|v| Vec3::from(v).as_dvec3()))
                    .collect(),
            )
        }
        (None, Some(explicit)) => {
            let unit_vecs: Vec<DVec3> = explicit
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    DVec3::from(v)
                        .try_normalize()
                        .ok_or_else(|| format!("field[{i}] must be nonzero"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            if unit_vecs.len() == surface.indices.len() * 3 {
                Ok(unit_vecs.as_chunks::<3>().0.to_vec())
            } else {
                Ok(surface
                    .indices
                    .iter()
                    .map(|&tri| {
                        [
                            unit_vecs[tri[0] as usize],
                            unit_vecs[tri[1] as usize],
                            unit_vecs[tri[2] as usize],
                        ]
                    })
                    .collect())
            }
        }
        _ => unreachable!("validated above"),
    }
}

/// Traces surface-hugging directed edge-curve guides with lift profile, obstacle clearance, and arc-length preservation.
pub fn trace_surface_guides(
    surface: &Mesh,
    spec: &TraceGuidesSpec,
    obstacles: &[&Mesh],
) -> Result<(Mesh, TraceGuidesReport), String> {
    let pos_f64 = positions_f64(surface)?;
    validate_trace_spec(spec, pos_f64.len(), surface.indices.len())?;

    let geo_surface = GeodesicSurface::new(&pos_f64, &surface.indices)
        .map_err(|err| format!("surface_trace_guides requires a manifold surface mesh: {err}"))?;
    let signed_surface = SignedSurface::from_region(surface, None)?.surface;
    let obstacle_set = ObstacleSet::new(obstacles)?;
    let mut vert_faces: Vec<Vec<u32>> = vec![Vec::new(); pos_f64.len()];
    for (fi, &tri) in surface.indices.iter().enumerate() {
        let f_u32 = u32::try_from(fi).map_err(|e| e.to_string())?;
        for v in tri {
            vert_faces[v as usize].push(f_u32);
        }
    }

    let corner_field = resolve_trace_corner_field(surface, spec)?;

    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let n_steps = (spec.length_m / spec.step_m).round().max(1.0) as usize;
    #[allow(clippy::cast_precision_loss)]
    let ds = spec.length_m / (n_steps as f64);
    let lift_profile: &[f64] = if spec.lift_profile.is_empty() {
        &[0.0]
    } else {
        &spec.lift_profile
    };
    let ctx = TraceContext {
        surface,
        pos_f64: &pos_f64,
        vert_faces: &vert_faces,
        geo_surface: &geo_surface,
        signed_surface: &signed_surface,
        obstacle_set: &obstacle_set,
        corner_field: &corner_field,
        spec,
        lift_profile,
        free_dir_unit: DVec3::from(spec.free_dir).try_normalize(),
        n_steps,
        ds,
    };

    let mut chains = Vec::with_capacity(spec.roots.len());
    let mut hit_boundary_count = 0_usize;
    let mut max_clearance_push_m = 0.0_f64;
    let mut max_root_error_m = 0.0_f64;
    for &root_raw in &spec.roots {
        let (chain, hit_bdy, push, root_err) = trace_single_guide(&ctx, root_raw);
        hit_boundary_count += usize::from(hit_bdy);
        max_clearance_push_m = max_clearance_push_m.max(push);
        max_root_error_m = max_root_error_m.max(root_err);
        chains.push(chain);
    }

    let mesh = build_curve_mesh(&chains)?;
    let total_pts = mesh.positions.len();
    let total_edges = chains.iter().map(|c| c.points.len().saturating_sub(1)).sum();
    Ok((
        mesh,
        TraceGuidesReport {
            curves: chains.len(),
            points: total_pts,
            edges: total_edges,
            hit_boundary_count,
            max_clearance_push_m,
            max_root_error_m,
        },
    ))
}

/// Parameters for [`surface_grid_curves`].
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GridCurvesSpec {
    #[serde(default = "default_mode")]
    pub mode: String,
    #[serde(default)]
    pub count: Option<usize>,
    #[serde(default)]
    pub steps: Option<usize>,
    #[serde(default)]
    pub root_point: Option<[f64; 3]>,
    #[serde(default = "default_overlap")]
    pub width_overlap: f64,
    #[serde(default = "default_thickness")]
    pub thickness_m: f64,
    #[serde(default)]
    pub spacing_m: Option<f64>,
    #[serde(default)]
    pub field_constraints: Option<Vec<([f64; 3], [f64; 3])>>,
    #[serde(default)]
    pub field: Option<Vec<[f64; 3]>>,
}

/// Summary metrics returned by [`surface_grid_curves`].
#[derive(Debug, Serialize)]
pub struct GridCurvesReport {
    pub mode: String,
    pub curves: usize,
    pub points: usize,
    pub edges: usize,
    pub mean_length_m: f64,
    pub mean_width_m: f64,
}

fn resample_chain(chain: &CurveChain, steps: usize) -> CurveChain {
    if steps < 2 || chain.points.len() < 2 {
        return CurveChain {
            points: chain.points.clone(),
            widths: chain.widths.clone(),
            thicknesses: chain.thicknesses.clone(),
            twists: chain.twists.clone(),
            normals: chain.normals.clone(),
        };
    }
    let mut arc = Vec::with_capacity(chain.points.len());
    arc.push(0.0_f64);
    for pair in chain.points.windows(2) {
        arc.push(*arc.last().expect("non-empty") + pair[0].distance(pair[1]));
    }
    let total = *arc.last().expect("non-empty");
    if total <= 1e-12 {
        return CurveChain {
            points: vec![chain.points[0]; steps],
            widths: vec![chain.widths[0]; steps],
            thicknesses: vec![chain.thicknesses[0]; steps],
            twists: vec![chain.twists[0]; steps],
            normals: vec![chain.normals[0]; steps],
        };
    }
    let mut points = Vec::with_capacity(steps);
    let mut widths = Vec::with_capacity(steps);
    let mut thicknesses = Vec::with_capacity(steps);
    let mut twists = Vec::with_capacity(steps);
    let mut normals = Vec::with_capacity(steps);

    let mut seg = 0_usize;
    for i in 0..steps {
        #[allow(clippy::cast_precision_loss)]
        let s = total * (i as f64) / ((steps - 1) as f64);
        while seg + 2 < arc.len() && arc[seg + 1] < s {
            seg += 1;
        }
        let seg_len = (arc[seg + 1] - arc[seg]).max(1e-15);
        let t = ((s - arc[seg]) / seg_len).clamp(0.0, 1.0);
        let tf = to_f32(t);
        points.push(chain.points[seg].lerp(chain.points[seg + 1], t));
        widths.push(chain.widths[seg].mul_add(1.0 - tf, chain.widths[seg + 1] * tf));
        thicknesses.push(chain.thicknesses[seg].mul_add(1.0 - tf, chain.thicknesses[seg + 1] * tf));
        twists.push(chain.twists[seg].mul_add(1.0 - tf, chain.twists[seg + 1] * tf));
        normals.push(
            chain.normals[seg]
                .lerp(chain.normals[seg + 1], t)
                .try_normalize()
                .unwrap_or(chain.normals[seg]),
        );
    }
    CurveChain {
        points,
        widths,
        thicknesses,
        twists,
        normals,
    }
}

struct CanonicalQuads {
    quads: Vec<[usize; 4]>,
    pos: Vec<DVec3>,
    nrm: Vec<DVec3>,
}

fn canonical_quads(surface: &Mesh) -> Result<CanonicalQuads, String> {
    let polys = surface.polygons();
    if polys.is_empty() {
        return Err("surface_grid_curves(mode='grid') requires a quad-grid surface".into());
    }
    let remap = position_remap(&surface.positions);
    let raw_normals = vertex_normals(&surface.positions, &surface.indices);
    let mut canon_id_of_raw = vec![0_usize; surface.positions.len()];
    let mut canon_pos: Vec<DVec3> = Vec::new();
    let mut canon_nrm_sum: Vec<DVec3> = Vec::new();
    let mut first_to_canon: HashMap<u32, usize> = HashMap::new();
    for (i, &r) in remap.iter().enumerate() {
        let cid = *first_to_canon.entry(r).or_insert_with(|| {
            let id = canon_pos.len();
            canon_pos.push(Vec3::from(surface.positions[r as usize]).as_dvec3());
            canon_nrm_sum.push(DVec3::ZERO);
            id
        });
        canon_id_of_raw[i] = cid;
        canon_nrm_sum[cid] += Vec3::from(raw_normals[i]).as_dvec3();
    }
    let canon_nrm: Vec<DVec3> = canon_nrm_sum
        .into_iter()
        .map(|s| s.try_normalize().unwrap_or(DVec3::Y))
        .collect();

    let mut quads = Vec::with_capacity(polys.len());
    for (qi, poly) in polys.iter().enumerate() {
        if poly.corners.len() != 4 {
            return Err(format!(
                "surface_grid_curves(mode='grid') requires all-quad faces (polygon {qi} has {} corners); use mode='stripes' for triangle meshes",
                poly.corners.len()
            ));
        }
        let q = [
            canon_id_of_raw[poly.corners[0] as usize],
            canon_id_of_raw[poly.corners[1] as usize],
            canon_id_of_raw[poly.corners[2] as usize],
            canon_id_of_raw[poly.corners[3] as usize],
        ];
        if q[0] == q[1] || q[1] == q[2] || q[2] == q[3] || q[3] == q[0] || q[0] == q[2] || q[1] == q[3] {
            return Err(format!("quad {qi} has repeated vertices"));
        }
        quads.push(q);
    }
    Ok(CanonicalQuads {
        quads,
        pos: canon_pos,
        nrm: canon_nrm,
    })
}

fn boundary_cycles(edge_quads: &BTreeMap<[usize; 2], Vec<(usize, usize)>>) -> Result<Vec<Vec<usize>>, String> {
    let mut adj: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (&[a, b], inc) in edge_quads {
        if inc.len() == 1 {
            adj.entry(a).or_default().push(b);
            adj.entry(b).or_default().push(a);
        }
    }
    if adj.is_empty() {
        return Err(
            "surface_grid_curves(mode='grid') requires an open quad-grid surface with a boundary; use mode='stripes' for closed surfaces"
                .into(),
        );
    }
    if adj.values().any(|nbs| nbs.len() != 2) {
        return Err(
            "quad-grid boundary has non-manifold vertices (degree != 2); use mode='stripes' for irregular topology"
                .into(),
        );
    }
    let mut visited = BTreeMap::<usize, bool>::new();
    let mut loops = Vec::new();
    for &start in adj.keys() {
        if *visited.get(&start).unwrap_or(&false) {
            continue;
        }
        let mut ring = vec![start];
        visited.insert(start, true);
        let mut prev = start;
        let mut cur = adj[&start][0];
        while cur != start {
            ring.push(cur);
            visited.insert(cur, true);
            let nbs = &adj[&cur];
            let next = if nbs[0] == prev { nbs[1] } else { nbs[0] };
            prev = cur;
            cur = next;
        }
        loops.push(ring);
    }
    Ok(loops)
}

fn score_chain(chain: &[usize], pos: &[DVec3], root_point: Option<DVec3>) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let centroid = chain.iter().map(|&v| pos[v]).sum::<DVec3>() / (chain.len() as f64);
    root_point.map_or(-centroid.y, |rp| centroid.distance_squared(rp))
}

fn opposite_edge(quad: [usize; 4], u: usize, v: usize) -> Result<(usize, usize), String> {
    for k in 0..4 {
        let a = quad[k];
        let b = quad[(k + 1) % 4];
        if a == u && b == v {
            return Ok((quad[(k + 3) % 4], quad[(k + 2) % 4]));
        }
        if a == v && b == u {
            return Ok((quad[(k + 2) % 4], quad[(k + 3) % 4]));
        }
    }
    Err("edge not found in quad".into())
}

struct QuadGrid {
    grid: Vec<Vec<usize>>,
    periodic_u: bool,
    pos: Vec<DVec3>,
    nrm: Vec<DVec3>,
}

fn choose_root_boundary(
    loops: Vec<Vec<usize>>,
    vert_quad_count: &[usize],
    pos: &[DVec3],
    root_pt: Option<DVec3>,
) -> Result<(Vec<usize>, bool), String> {
    match loops.len() {
        2 => {
            let best = loops
                .into_iter()
                .min_by(|a, b| score_chain(a, pos, root_pt).total_cmp(&score_chain(b, pos, root_pt)))
                .expect("2 loops");
            Ok((best, true))
        }
        1 => {
            let ring = &loops[0];
            let corners: Vec<usize> = ring
                .iter()
                .enumerate()
                .filter_map(|(idx, &v)| (vert_quad_count[v] == 1).then_some(idx))
                .collect();
            if corners.len() != 4 {
                return Err(format!(
                    "open quad sheet has {} corner(s) (expected 4 for a regular grid); use mode='stripes' for irregular topology",
                    corners.len()
                ));
            }
            let mut sides = Vec::with_capacity(4);
            for s in 0..4 {
                let start = corners[s];
                let end = corners[(s + 1) % 4];
                let mut side = Vec::new();
                let mut idx = start;
                loop {
                    side.push(ring[idx]);
                    if idx == end {
                        break;
                    }
                    idx = (idx + 1) % ring.len();
                }
                sides.push(side);
            }
            let best = sides
                .into_iter()
                .min_by(|a, b| score_chain(a, pos, root_pt).total_cmp(&score_chain(b, pos, root_pt)))
                .expect("4 sides");
            Ok((best, false))
        }
        n => Err(format!(
            "quad surface has {n} boundary loops (expected 1 or 2 for a regular quad grid); use mode='stripes'"
        )),
    }
}

fn build_quad_grid(surface: &Mesh, root_point: Option<[f64; 3]>) -> Result<QuadGrid, String> {
    let CanonicalQuads { quads, pos, nrm } = canonical_quads(surface)?;
    let mut edge_quads: BTreeMap<[usize; 2], Vec<(usize, usize)>> = BTreeMap::new();
    let mut vert_quad_count = vec![0_usize; pos.len()];
    for (qi, &q) in quads.iter().enumerate() {
        for k in 0..4 {
            vert_quad_count[q[k]] += 1;
            let a = q[k];
            let b = q[(k + 1) % 4];
            let key = [a.min(b), a.max(b)];
            let entry = edge_quads.entry(key).or_default();
            entry.push((qi, k));
            if entry.len() > 2 {
                return Err("quad surface is non-manifold along an edge".into());
            }
        }
    }

    let loops = boundary_cycles(&edge_quads)?;
    let (root_chain, periodic_u) = choose_root_boundary(loops, &vert_quad_count, &pos, root_point.map(DVec3::from))?;
    let n_u = root_chain.len();
    let n_strips = if periodic_u { n_u } else { n_u - 1 };
    let mut visited_quads = vec![false; quads.len()];
    let mut strip_rows: Vec<Vec<(usize, usize)>> = Vec::with_capacity(n_strips);

    for s in 0..n_strips {
        let mut u = root_chain[s];
        let mut v = root_chain[(s + 1) % n_u];
        let mut rows = vec![(u, v)];
        let key = [u.min(v), u.max(v)];
        let mut cur_q = edge_quads
            .get(&key)
            .and_then(|inc| (inc.len() == 1).then_some(inc[0].0))
            .ok_or_else(|| "root boundary edge is not a boundary edge".to_owned())?;
        loop {
            if visited_quads[cur_q] {
                return Err("quad strip walk encountered a cycle; use mode='stripes'".into());
            }
            visited_quads[cur_q] = true;
            let (nu, nv) = opposite_edge(quads[cur_q], u, v)?;
            rows.push((nu, nv));
            let next_key = [nu.min(nv), nu.max(nv)];
            let inc = &edge_quads[&next_key];
            if inc.len() == 1 {
                break;
            }
            cur_q = if inc[0].0 == cur_q { inc[1].0 } else { inc[0].0 };
            u = nu;
            v = nv;
        }
        strip_rows.push(rows);
    }

    if visited_quads.iter().any(|&v| !v) {
        return Err("surface is not a single regular quad grid; use mode='stripes'".into());
    }
    let n_v = strip_rows[0].len();
    if strip_rows.iter().any(|r| r.len() != n_v) {
        return Err("quad strips have inconsistent row counts; use mode='stripes'".into());
    }

    // Verify adjacent strips agree along shared lateral seams at every row.
    for r in 0..n_v {
        for s in 0..n_strips {
            if s + 1 < n_strips && strip_rows[s][r].1 != strip_rows[s + 1][r].0 {
                return Err("quad strips have mismatched lateral seam vertices; use mode='stripes'".into());
            }
        }
        if periodic_u && strip_rows[n_strips - 1][r].1 != strip_rows[0][r].0 {
            return Err("periodic quad strips fail to close along seam; use mode='stripes'".into());
        }
    }

    let mut grid = vec![vec![0_usize; n_u]; n_v];
    for r in 0..n_v {
        for s in 0..n_strips {
            grid[r][s] = strip_rows[s][r].0;
        }
        if !periodic_u {
            grid[r][n_u - 1] = strip_rows[n_strips - 1][r].1;
        }
    }

    Ok(QuadGrid {
        grid,
        periodic_u,
        pos,
        nrm,
    })
}

impl QuadGrid {
    fn sample(&self, row: usize, u_param: f64) -> (DVec3, DVec3) {
        let n_u = self.grid[0].len();
        let (lo, hi, t) = if self.periodic_u {
            #[allow(clippy::cast_precision_loss)]
            let wrapped = u_param.rem_euclid(n_u as f64);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let lo = (wrapped.floor() as usize) % n_u;
            (lo, (lo + 1) % n_u, wrapped - wrapped.floor())
        } else {
            #[allow(clippy::cast_precision_loss)]
            let clamped = u_param.clamp(0.0, (n_u - 1) as f64);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let lo = (clamped.floor() as usize).min(n_u - 1);
            #[allow(clippy::cast_precision_loss)]
            let frac = clamped - (lo as f64);
            (lo, (lo + 1).min(n_u - 1), frac)
        };
        let p = self.pos[self.grid[row][lo]].lerp(self.pos[self.grid[row][hi]], t);
        let n = self.nrm[self.grid[row][lo]]
            .lerp(self.nrm[self.grid[row][hi]], t)
            .try_normalize()
            .unwrap_or(self.nrm[self.grid[row][lo]]);
        (p, n)
    }
}

fn extract_quad_grid_curves(surface: &Mesh, spec: &GridCurvesSpec) -> Result<Vec<CurveChain>, String> {
    let qgrid = build_quad_grid(surface, spec.root_point)?;
    let n_v = qgrid.grid.len();
    let n_u = qgrid.grid[0].len();
    let n_strips = if qgrid.periodic_u { n_u } else { n_u - 1 };

    let curve_params: Vec<f64> = match spec.count {
        None => (0..n_u)
            .map(|i| {
                #[allow(clippy::cast_precision_loss)]
                let val = i as f64;
                val
            })
            .collect(),
        Some(0) => return Err("count must be positive".into()),
        Some(k) => (0..k)
            .map(|i| {
                #[allow(clippy::cast_precision_loss)]
                if qgrid.periodic_u {
                    (i as f64) * (n_u as f64) / (k as f64)
                } else {
                    ((i as f64) + 0.5) * ((n_u - 1) as f64) / (k as f64)
                }
            })
            .collect(),
    };

    let n_curves = curve_params.len();
    let mut curve_pts = vec![Vec::with_capacity(n_v); n_curves];
    let mut curve_nrms = vec![Vec::with_capacity(n_v); n_curves];
    for r in 0..n_v {
        for (c, &u_p) in curve_params.iter().enumerate() {
            let (p, n) = qgrid.sample(r, u_p);
            curve_pts[c].push(p);
            curve_nrms[c].push(n);
        }
    }

    let mut curve_widths = vec![vec![0.0_f32; n_v]; n_curves];
    for r in 0..n_v {
        let row_span: f64 = (0..n_strips)
            .map(|s| qgrid.pos[qgrid.grid[r][s]].distance(qgrid.pos[qgrid.grid[r][(s + 1) % n_u]]))
            .sum();
        for c in 0..n_curves {
            let spacing = if n_curves == 1 {
                row_span
            } else if qgrid.periodic_u {
                let prev = (c + n_curves - 1) % n_curves;
                let next = (c + 1) % n_curves;
                f64::midpoint(
                    curve_pts[c][r].distance(curve_pts[prev][r]),
                    curve_pts[c][r].distance(curve_pts[next][r]),
                )
            } else if c == 0 {
                curve_pts[0][r].distance(curve_pts[1][r])
            } else if c + 1 == n_curves {
                curve_pts[c][r].distance(curve_pts[c - 1][r])
            } else {
                f64::midpoint(
                    curve_pts[c][r].distance(curve_pts[c - 1][r]),
                    curve_pts[c][r].distance(curve_pts[c + 1][r]),
                )
            };
            curve_widths[c][r] = to_f32(spacing.max(1e-5) * spec.width_overlap);
        }
    }

    let mut chains = Vec::with_capacity(n_curves);
    for c in 0..n_curves {
        let base = CurveChain {
            points: std::mem::take(&mut curve_pts[c]),
            widths: std::mem::take(&mut curve_widths[c]),
            thicknesses: vec![to_f32(spec.thickness_m); n_v],
            twists: vec![0.0_f32; n_v],
            normals: std::mem::take(&mut curve_nrms[c]),
        };
        chains.push(match spec.steps {
            Some(s) => resample_chain(&base, s),
            None => base,
        });
    }
    Ok(chains)
}

fn scalar_gradient_field(surface: &Mesh, pos: &[[f64; 3]], values: &[f64]) -> Result<Vec<[f64; 3]>, String> {
    let mut accum = vec![DVec3::ZERO; pos.len()];
    for &[a, b, c] in surface.indices.iter() {
        let [pa, pb, pc] = [a, b, c].map(|i| DVec3::from(pos[i as usize]));
        let n = (pb - pa).cross(pc - pa);
        let two_area_sq = n.length_squared();
        if two_area_sq <= 1e-24 {
            continue;
        }
        let unit_n = n / two_area_sq.sqrt();
        let area = 0.5 * two_area_sq.sqrt();
        let [va, vb, vc] = [a, b, c].map(|i| values[i as usize]);
        let grad =
            (unit_n.cross(pc - pb) * va + unit_n.cross(pa - pc) * vb + unit_n.cross(pb - pa) * vc) / (2.0 * area);
        for idx in [a, b, c] {
            accum[idx as usize] += grad * area;
        }
    }
    let mut adj: Vec<Vec<usize>> = vec![Vec::new(); pos.len()];
    for &[a, b, c] in surface.indices.iter() {
        for [u, v] in [[a, b], [b, c], [c, a]] {
            adj[u as usize].push(v as usize);
            adj[v as usize].push(u as usize);
        }
    }
    let v_normals = vertex_normals(&surface.positions, &surface.indices);
    let mut out = Vec::with_capacity(pos.len());
    for i in 0..pos.len() {
        let vn = Vec3::from(v_normals[i]).as_dvec3().try_normalize();
        let project_tangent = |v: DVec3| -> Option<DVec3> {
            let t = vn.map_or(v, |n| v - n * v.dot(n));
            t.try_normalize()
        };
        let dir = project_tangent(accum[i])
            .or_else(|| {
                let nb_sum: DVec3 = adj[i].iter().map(|&j| accum[j]).sum();
                project_tangent(nb_sum)
            })
            .or_else(|| {
                adj[i]
                    .iter()
                    .find_map(|&j| project_tangent(DVec3::from(pos[j]) - DVec3::from(pos[i])))
            });
        let unit = dir.ok_or_else(|| format!("degenerate scalar gradient at vertex {i}"))?;
        out.push(unit.to_array());
    }
    Ok(out)
}

fn extract_stripe_curves(surface: &Mesh, spec: &GridCurvesSpec) -> Result<Vec<CurveChain>, String> {
    let pos = positions_f64(surface)?;
    let spacing = spec.spacing_m.unwrap_or(DEFAULT_SPACING_M);
    if !spacing.is_finite() || spacing <= 0.0 {
        return Err("spacing_m must be finite and positive".into());
    }
    let frequency = 1.0 / spacing;

    let tangent_field: Vec<[f64; 3]> = match (&spec.field_constraints, &spec.field) {
        (Some(_), Some(_)) => return Err("provide only one of field_constraints and field".into()),
        (Some(constraints), None) => vector_heat_field(surface, constraints)?
            .into_iter()
            .map(|v| [f64::from(v[0]), f64::from(v[1]), f64::from(v[2])])
            .collect(),
        (None, Some(explicit)) => {
            if explicit.len() != pos.len() {
                return Err(format!(
                    "field length ({}) does not match surface vertex count ({})",
                    explicit.len(),
                    pos.len()
                ));
            }
            explicit.clone()
        }
        (None, None) => {
            // Default radial flow away from root_point (or highest +Y vertex) via geodesic heat distance gradient.
            let seed_idx = spec.root_point.map_or_else(
                || {
                    pos.iter()
                        .enumerate()
                        .max_by(|(_, a), (_, b)| a[1].total_cmp(&b[1]))
                        .map_or(0, |(i, _)| i)
                },
                |rp| {
                    let target = DVec3::from(rp);
                    pos.iter()
                        .enumerate()
                        .min_by(|(_, a), (_, b)| {
                            DVec3::from(**a)
                                .distance_squared(target)
                                .total_cmp(&DVec3::from(**b).distance_squared(target))
                        })
                        .map_or(0, |(i, _)| i)
                },
            );
            let dist = heat_distance_vertices(&pos, &surface.indices, &[u32::try_from(seed_idx).expect("idx")])?;
            scalar_gradient_field(surface, &pos, &dist)?
        }
    };

    let raw_lines = stripe_polylines_vertices(&pos, &surface.indices, &tangent_field, frequency)?;
    let signed_surface = SignedSurface::from_region(surface, None)?.surface;
    let width_val = to_f32(spacing * spec.width_overlap);
    let thickness_val = to_f32(spec.thickness_m);

    let mut chains = Vec::new();
    for line in raw_lines {
        if line.len() < 2 {
            continue;
        }
        let mut pts: Vec<DVec3> = line.into_iter().map(DVec3::from).collect();
        let total_len: f64 = pts.windows(2).map(|w| w[0].distance(w[1])).sum();
        if total_len < MIN_POLYLINE_LEN_M {
            continue;
        }

        // Orient polyline root -> tip to align with the surface tangent field.
        let mut align_dot = 0.0_f64;
        for pair in pts.windows(2) {
            let mid = (pair[0] + pair[1]) * 0.5;
            let hit = signed_surface.projector().closest(mid.as_vec3().to_array());
            let tri = surface.indices[hit.anchor.face as usize];
            let bary = hit.anchor.barycentric.map(f64::from);
            let field_dir = DVec3::from(tangent_field[tri[0] as usize]) * bary[0]
                + DVec3::from(tangent_field[tri[1] as usize]) * bary[1]
                + DVec3::from(tangent_field[tri[2] as usize]) * bary[2];
            align_dot += (pair[1] - pair[0]).dot(field_dir);
        }
        if align_dot < 0.0 {
            pts.reverse();
        }

        let normals: Vec<DVec3> = pts
            .iter()
            .map(|p| signed_surface.project_target(p.as_vec3().to_array(), 0.0).1)
            .collect();
        let n_pts = pts.len();
        let base = CurveChain {
            points: pts,
            widths: vec![width_val; n_pts],
            thicknesses: vec![thickness_val; n_pts],
            twists: vec![0.0_f32; n_pts],
            normals,
        };
        chains.push(match spec.steps {
            Some(s) => resample_chain(&base, s),
            None => base,
        });
    }

    if chains.is_empty() {
        return Err("stripe_polylines extracted zero polylines; try a smaller spacing_m".into());
    }
    Ok(chains)
}

/// Extracts editable directed edge-curve `Geometry` from a quad-grid surface (`mode="grid"`) or
/// an arbitrary sculpted manifold surface (`mode="stripes"`).
pub fn surface_grid_curves(surface: &Mesh, spec: &GridCurvesSpec) -> Result<(Mesh, GridCurvesReport), String> {
    if !spec.width_overlap.is_finite() || spec.width_overlap <= 0.0 {
        return Err("width_overlap must be finite and positive".into());
    }
    if !spec.thickness_m.is_finite() || spec.thickness_m <= 0.0 {
        return Err("thickness_m must be finite and positive".into());
    }
    if let Some(s) = spec.steps
        && s < 2
    {
        return Err("steps must be at least 2".into());
    }
    if let Some(rp) = spec.root_point
        && rp.iter().any(|v| !v.is_finite())
    {
        return Err("root_point must be finite".into());
    }

    let chains = match spec.mode.as_str() {
        "grid" => extract_quad_grid_curves(surface, spec)?,
        "stripes" => extract_stripe_curves(surface, spec)?,
        other => {
            return Err(format!(
                "unknown surface_grid_curves mode {other:?}; expected 'grid' or 'stripes'"
            ));
        }
    };

    let mesh = build_curve_mesh(&chains)?;
    let n_curves = chains.len();
    #[allow(clippy::cast_precision_loss)]
    let mean_length_m = chains
        .iter()
        .map(|c| c.points.windows(2).map(|w| w[0].distance(w[1])).sum::<f64>())
        .sum::<f64>()
        / (n_curves as f64);
    let total_pts = mesh.positions.len();
    #[allow(clippy::cast_precision_loss)]
    let mean_width_m = chains
        .iter()
        .flat_map(|c| c.widths.iter().map(|&w| f64::from(w)))
        .sum::<f64>()
        / (total_pts as f64);
    let total_edges = chains.iter().map(|c| c.points.len().saturating_sub(1)).sum();

    Ok((
        mesh,
        GridCurvesReport {
            mode: spec.mode.clone(),
            curves: n_curves,
            points: total_pts,
            edges: total_edges,
            mean_length_m,
            mean_width_m,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::f64::consts::PI;

    fn dome_mesh(rings: usize, sectors: usize, radius: f64) -> Mesh {
        let mut positions = vec![[0.0_f32, to_f32(radius), 0.0]];
        for r in 1..=rings {
            #[allow(clippy::cast_precision_loss)]
            let theta = (0.5 * PI) * (r as f64) / (rings as f64);
            let st = theta.sin();
            let ct = theta.cos();
            for s in 0..sectors {
                #[allow(clippy::cast_precision_loss)]
                let phi = 2.0 * PI * (s as f64) / (sectors as f64);
                positions.push(to_f32_3([
                    radius * st * phi.cos(),
                    radius * ct,
                    radius * st * phi.sin(),
                ]));
            }
        }
        let mut indices = Vec::new();
        for s in 0..sectors {
            let next = (s + 1) % sectors;
            #[allow(clippy::cast_possible_truncation)]
            indices.push([0_u32, (1 + next) as u32, (1 + s) as u32]);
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
                indices.push([a, b, c]);
                indices.push([a, c, d]);
            }
        }
        Mesh {
            positions: positions.into(),
            indices: indices.into(),
            ..Mesh::default()
        }
    }

    fn sphere_obstacle(center: DVec3, radius: f64) -> Mesh {
        let rings = 8_usize;
        let sectors = 16_usize;
        let mut positions = vec![(center + DVec3::new(0.0, radius, 0.0)).as_vec3().to_array()];
        for r in 1..rings {
            #[allow(clippy::cast_precision_loss)]
            let theta = PI * (r as f64) / (rings as f64);
            let st = theta.sin();
            let ct = theta.cos();
            for s in 0..sectors {
                #[allow(clippy::cast_precision_loss)]
                let phi = 2.0 * PI * (s as f64) / (sectors as f64);
                let p = center + DVec3::new(radius * st * phi.cos(), radius * ct, radius * st * phi.sin());
                positions.push(p.as_vec3().to_array());
            }
        }
        let south = u32::try_from(positions.len()).expect("idx");
        positions.push((center + DVec3::new(0.0, -radius, 0.0)).as_vec3().to_array());

        let mut indices = Vec::new();
        for s in 0..sectors {
            let next = (s + 1) % sectors;
            #[allow(clippy::cast_possible_truncation)]
            indices.push([0_u32, (1 + next) as u32, (1 + s) as u32]);
        }
        for r in 1..(rings - 1) {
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
                indices.push([a, b, c]);
                indices.push([a, c, d]);
            }
        }
        let last_row = 1 + (rings - 2) * sectors;
        for s in 0..sectors {
            let next = (s + 1) % sectors;
            #[allow(clippy::cast_possible_truncation)]
            indices.push([(last_row + s) as u32, (last_row + next) as u32, south]);
        }
        Mesh {
            positions: positions.into(),
            indices: indices.into(),
            ..Mesh::default()
        }
    }

    fn quad_grid_sheet(nu: usize, nv: usize) -> Mesh {
        let mut positions = Vec::new();
        for v in 0..=nv {
            #[allow(clippy::cast_precision_loss)]
            let y = 1.0 - (v as f64) / (nv as f64);
            for u in 0..=nu {
                #[allow(clippy::cast_precision_loss)]
                let x = (u as f64) / (nu as f64);
                positions.push(to_f32_3([x, y, 0.0]));
            }
        }
        let mut indices = Vec::new();
        let mut polygon_sizes = Vec::new();
        for v in 0..nv {
            for u in 0..nu {
                #[allow(clippy::cast_possible_truncation)]
                let a = (v * (nu + 1) + u) as u32;
                let b = a + 1;
                #[allow(clippy::cast_possible_truncation)]
                let c = ((v + 1) * (nu + 1) + u + 1) as u32;
                let d = c - 1;
                indices.push([a, b, c]);
                indices.push([a, c, d]);
                polygon_sizes.push(4_u32);
            }
        }
        Mesh {
            positions: positions.into(),
            indices: indices.into(),
            polygon_sizes: Some(polygon_sizes.into()),
            ..Mesh::default()
        }
    }

    #[test]
    fn trace_guides_hugs_dome_exits_boundary_and_preserves_length_around_obstacle() {
        let radius = 0.12;
        let dome = dome_mesh(12, 24, radius);
        // Obstacle placed directly in the path of the curve near mid-meridian.
        let obstacle = sphere_obstacle(DVec3::new(radius * 0.85, radius * 0.55, 0.0), 0.035);
        let root_near_apex = [0.02, 0.02_f64.mul_add(-0.02_f64, radius * radius).sqrt(), 0.0];
        let spec = TraceGuidesSpec {
            roots: vec![root_near_apex],
            field_constraints: Some(vec![([0.04, 0.11, 0.0], [1.0, -0.4, 0.0])]),
            field: None,
            parting_edges: None,
            point_regions: None,
            triangle_regions: None,
            length_m: 0.25,
            step_m: 0.01,
            lift_profile: vec![0.0, 0.004, 0.008],
            detach_u: None,
            free_dir: [0.0, -1.0, 0.0],
            width_m: 0.015,
            thickness_m: 0.004,
            clearance_m: 0.003,
        };
        let (curves, report) = trace_surface_guides(&dome, &spec, &[&obstacle]).expect("trace guides");
        assert_eq!(report.curves, 1);
        assert_eq!(report.hit_boundary_count, 1);
        assert!(report.max_clearance_push_m > 0.001, "expected obstacle push");
        assert!(report.max_root_error_m < 1e-6);

        // Verify root p_0 stays strictly on dome (lift(0) == 0).
        let p0 = Vec3::from(curves.positions[0]).as_dvec3();
        assert!((p0.length() - radius).abs() < 1e-3, "root detached: {}", p0.length());

        // Verify total arc length preserved within 1% of target length_m.
        let arc_len: f64 = curves
            .positions
            .windows(2)
            .map(|w| Vec3::from(w[0]).as_dvec3().distance(Vec3::from(w[1]).as_dvec3()))
            .sum();
        let rel_err = (arc_len - spec.length_m).abs() / spec.length_m;
        assert!(rel_err < 0.01, "arc length drift = {:.4}%", rel_err * 100.0);
    }

    #[test]
    fn trace_guides_rejects_non_manifold_surface() {
        let bad = Mesh {
            positions: vec![
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0],
                [0.0, 0.0, 1.0],
            ]
            .into(),
            indices: vec![[0, 1, 2], [0, 1, 3], [0, 1, 4]].into(),
            ..Mesh::default()
        };
        let spec = TraceGuidesSpec {
            roots: vec![[0.2, 0.2, 0.0]],
            field_constraints: Some(vec![([0.2, 0.2, 0.0], [1.0, 0.0, 0.0])]),
            field: None,
            parting_edges: None,
            point_regions: None,
            triangle_regions: None,
            length_m: 0.2,
            step_m: 0.05,
            lift_profile: vec![0.0],
            detach_u: None,
            free_dir: [0.0, -1.0, 0.0],
            width_m: 0.02,
            thickness_m: 0.005,
            clearance_m: 0.0,
        };
        assert!(trace_surface_guides(&bad, &spec, &[]).is_err());
    }

    #[test]
    fn grid_curves_extracts_quad_grid_and_stripes_modes() {
        let sheet = quad_grid_sheet(4, 5);
        let grid_spec = GridCurvesSpec {
            mode: "grid".into(),
            count: Some(4),
            steps: Some(6),
            root_point: Some([0.5, 1.0, 0.0]),
            width_overlap: 1.0,
            thickness_m: 0.004,
            spacing_m: None,
            field_constraints: None,
            field: None,
        };
        let (grid_curves, grid_report) = surface_grid_curves(&sheet, &grid_spec).expect("grid mode");
        assert_eq!(grid_report.curves, 4);
        assert_eq!(grid_report.points, 24);
        assert_eq!(grid_report.edges, 20);
        assert!((grid_report.mean_length_m - 1.0).abs() < 1e-4);
        assert!((grid_report.mean_width_m - 0.25).abs() < 1e-4);
        assert!(grid_curves.attributes.contains_key("curve_width"));
        assert!(grid_curves.attributes.contains_key("curve_thickness"));
        assert!(grid_curves.attributes.contains_key("curve_twist"));
        assert!(grid_curves.attributes.contains_key("curve_normal"));

        let dome = dome_mesh(12, 24, 0.15);
        let stripe_spec = GridCurvesSpec {
            mode: "stripes".into(),
            count: None,
            steps: Some(8),
            root_point: Some([0.0, 0.15, 0.0]),
            width_overlap: 1.0,
            thickness_m: 0.004,
            spacing_m: Some(0.05),
            field_constraints: None,
            field: None,
        };
        let (stripe_curves, stripe_report) = surface_grid_curves(&dome, &stripe_spec).expect("stripes mode");
        assert!(stripe_report.curves >= 2, "got {} stripe curves", stripe_report.curves);
        assert!(stripe_curves.attributes.contains_key("curve_normal"));
    }

    #[test]
    fn vector_heat_field_parting_edges_and_regions_prevent_cross_seam_blur() {
        // Build a 6x4 planar grid spanning x in [0, 6], y in [0, 4]; parting seam along x = 3 (col 3).
        let nx = 6_usize;
        let ny = 4_usize;
        let mut positions = Vec::new();
        for j in 0..=ny {
            for i in 0..=nx {
                #[allow(clippy::cast_precision_loss)]
                positions.push([i as f32, j as f32, 0.0]);
            }
        }
        let mut indices = Vec::new();
        for j in 0..ny {
            for i in 0..nx {
                #[allow(clippy::cast_possible_truncation)]
                let a = (j * (nx + 1) + i) as u32;
                let b = a + 1;
                #[allow(clippy::cast_possible_truncation)]
                let c = ((j + 1) * (nx + 1) + i + 1) as u32;
                let d = c - 1;
                indices.push([a, b, c]);
                indices.push([a, c, d]);
            }
        }
        let point_ids: Vec<u64> = (0..positions.len() as u64).collect();
        let sheet = Mesh {
            positions: positions.into(),
            indices: indices.into(),
            point_ids: Some(point_ids.into()),
            ..Mesh::default()
        };

        // Opposite tangent constraints on left (x=1.5 -> -X) and right (x=4.5 -> +X).
        let constraints = [
            ([1.5_f64, 2.0, 0.0], [-1.0_f64, 0.0, 0.0]),
            ([4.5_f64, 2.0, 0.0], [1.0_f64, 0.0, 0.0]),
        ];

        // 1. Topological slit along vertical seam col = 3.
        let parting_edges: Vec<[u64; 2]> = (0..ny)
            .map(|j| {
                let u = (j * (nx + 1) + 3) as u64;
                let v = ((j + 1) * (nx + 1) + 3) as u64;
                [u, v]
            })
            .collect();
        let slit_field =
            vector_heat_field_with_barriers(&sheet, &constraints, Some(&parting_edges), None).expect("slit heat");
        for j in 0..=ny {
            for i in 0..=nx {
                let idx = j * (nx + 1) + i;
                let v = slit_field[idx];
                if i < 3 {
                    assert!(v[0] < -0.95, "left side ({i},{j}) blurred: {v:?}");
                } else if i > 3 {
                    assert!(v[0] > 0.95, "right side ({i},{j}) blurred: {v:?}");
                }
            }
        }

        // 2. Point-level region partition: left cols <= 2 -> region 0, right cols >= 3 -> region 1.
        let pt_regs: Vec<i32> = (0..sheet.positions.len())
            .map(|idx| i32::from((idx % (nx + 1)) > 2))
            .collect();
        let reg_field =
            vector_heat_field_with_barriers(&sheet, &constraints, None, Some(HeatRegionLabels::Point(&pt_regs)))
                .expect("point region heat");
        for (idx, &v) in reg_field.iter().enumerate() {
            let col = idx % (nx + 1);
            let row = idx / (nx + 1);
            let is_interior = row > 0 && row < ny && col > 0 && col < nx;
            if col <= 2 {
                let thresh = if is_interior { -0.98 } else { -0.80 };
                assert!(v[0] < thresh, "point-region left ({col},{row}) blurred: {v:?}");
            } else {
                let thresh = if is_interior { 0.98 } else { 0.80 };
                assert!(v[0] > thresh, "point-region right ({col},{row}) blurred: {v:?}");
            }
        }

        // 3. Triangle-level region partition: left quads (i < 3) -> 0, right quads (i >= 3) -> 1.
        let tri_regs: Vec<i32> = (0..ny)
            .flat_map(|_| {
                (0..nx).flat_map(|i| {
                    let r = i32::from(i >= 3);
                    [r, r]
                })
            })
            .collect();
        let tri_field =
            vector_heat_field_with_barriers(&sheet, &constraints, None, Some(HeatRegionLabels::Triangle(&tri_regs)))
                .expect("tri region heat");
        for j in 0..=ny {
            for i in 0..=nx {
                let idx = j * (nx + 1) + i;
                let v = tri_field[idx];
                if i < 3 {
                    assert!(v[0] < -0.95, "tri-region left ({i},{j}) blurred: {v:?}");
                } else if i > 3 {
                    assert!(v[0] > 0.95, "tri-region right ({i},{j}) blurred: {v:?}");
                }
            }
        }
    }
}
