//! Surface-guided curve tracing, volume-shell curve extraction, and wrappers for `kata-geodesic` field solvers.
//!
//! All `kata-geodesic` (L1) surface-field and geodesic-tracing entry points are wrapped here so higher
//! layers (`kata-py`, domain crates) never depend on `kata-geodesic` directly.

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};
use std::f64::consts::{FRAC_1_SQRT_2, FRAC_PI_2};

use glam::{DQuat, DVec3, FloatExt, Vec3};
use kata_geodesic::Surface as GeodesicSurface;
use kata_lib::clearance::{ObstacleSet, open_back_depth};
use kata_lib::curve::{CUT, CUT_CORNERS, OUTSIDE, TAPER_FROM, TIP_WIDTH, UNTAPERED, natural_thickness};
use kata_lib::mesh::vertex_normals;
use kata_lib::project::Projector;
use kata_lib::signed_surface::SignedSurface;
use kata_model::{Attribute, Carry, Level, Mesh, Values, insert_column};
use serde::{Deserialize, Serialize};

use crate::outside::Wearer;
use crate::strips::{self, Along, Cut, Layer, Strip, StripsReport};

const DEFAULT_WIDTH_M: f64 = 0.02;
const DEFAULT_THICKNESS_M: f64 = 0.005;
const DEFAULT_LENGTH_M: f64 = 0.2;
const DEFAULT_STEP_M: f64 = 0.02;
const DEFAULT_SPACING_M: f64 = 0.02;
const DEFAULT_STRIP_STEPS: usize = 17;
const OBSTACLE_RAMP_END_U: f64 = 0.15;
const MAX_TRACE_STEPS: usize = 4096;
// How far a guide goes before it looks around again. Anything much smaller can slip between two looks.
const WALK_M: f64 = 1e-3;
// A share of a walk. What is left before a guide lets go can be a rounding error, too short for a direction.
const LEAST_WALK: f64 = 1e-6;
// Where a guide stands still while its foot moves, in the middle of a hollow, the foot does not run away.
const MAX_STRETCH: f64 = 2.0;
// How far a guide can get through an open sheet before it is held. What it is further behind, it came around.
const SLIP_M: f64 = 2.0 * WALK_M;
// A guide that slides along an obstacle is too near by less than this, as the obstacle is made of flat faces.
const FACETS_M: f64 = 1e-4;
// How wide a way beside an obstacle has to be, in clearances.
const WIDER: f64 = 1.5;
const LIMIT_EPS: f64 = 1e-9;
// Distances to a mesh are in single precision.
const TOUCH_M: f64 = 1e-5;
// How far a guide climbs or turns aside to get past an obstacle, in lengths of what it sees.
const HIGHEST: f64 = 8.0;
// A guide steeper than this follows the course that it had before.
const STILL_ON_COURSE: f64 = 0.3;
// A guide is stuck that stays within the first for as many times that as the second says.
const STUCK_M: f64 = 3.0 * WALK_M;
const STUCK_LENGTHS: f64 = 4.0;
// Below this sine to the normal of a side, the way past it would come from rounding.
const HEAD_ON: f64 = 1e-4;
// Below this one, a guide that goes around an obstacle keeps to the side that it chose.
const NEARLY_HEAD_ON: f64 = 0.1;
// The arc in which a guide bends aside, in lengths of its free turn. In a wider one it would shy at what it only passes.
const ASIDE_ARC: f64 = 0.5;
const DEFAULT_FREE_TURN_M: f64 = 0.035;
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
const fn default_free_turn() -> f64 {
    DEFAULT_FREE_TURN_M
}
const fn default_width() -> f64 {
    DEFAULT_WIDTH_M
}
const fn default_thickness() -> f64 {
    DEFAULT_THICKNESS_M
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
    let p_d = DVec3::from(point);
    let mut best_v = tri[0];
    let mut best_d2 = f64::INFINITY;
    for &v in &tri {
        let d2 = Vec3::from(mesh.positions[v as usize]).as_dvec3().distance_squared(p_d);
        if d2 < best_d2 {
            best_d2 = d2;
            best_v = v;
        }
    }
    Ok(best_v)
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
        } else {
            // Choose the vertex of `chosen_ti` nearest to `pt` in Euclidean distance.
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

#[derive(Clone, Default)]
pub struct CurveChain {
    pub points: Vec<DVec3>,
    pub widths: Vec<f32>,
    pub thicknesses: Vec<f32>,
    pub twists: Vec<f32>,
    pub normals: Vec<DVec3>,
    /// Edge region that holds the curve.
    pub name: Option<String>,
    /// Point IDs, or `None` to number the points through.
    pub ids: Option<Vec<u64>>,
    /// Whether `widths` are those of the surface, still to be narrowed towards the tip.
    pub untapered: bool,
    /// Whether the points lie on the outside of the strand and not in its middle.
    pub outside: bool,
    /// What the strand says of its own tip, as `TAPER_FROM` and `TIP_WIDTH` have it.
    pub taper_from: Option<f64>,
    pub tip_width: Option<f64>,
    /// The outline of its end from left to right as seen from outside.
    pub cut: Option<Vec<[f64; 2]>>,
}

fn point_column(width: usize, values: Vec<f32>) -> Attribute {
    Attribute {
        level: Level::Point,
        carry: Carry::Linear,
        width,
        values: Values::F32(values.into()),
        edges: None,
    }
}

/// Writes how each strip ends, for the strips that say so.
fn mark_ends(chains: &[CurveChain], attributes: &mut BTreeMap<String, Attribute>) {
    if chains.iter().any(|chain| chain.outside) {
        let marks = chains
            .iter()
            .flat_map(|chain| std::iter::repeat_n(f32::from(u8::from(chain.outside)), chain.points.len()))
            .collect();
        attributes.insert(OUTSIDE.to_owned(), point_column(1, marks));
    }
    if chains.iter().any(|chain| chain.untapered) {
        let marks = chains
            .iter()
            .flat_map(|chain| std::iter::repeat_n(f32::from(u8::from(chain.untapered)), chain.points.len()))
            .collect();
        attributes.insert(UNTAPERED.to_owned(), point_column(1, marks));
    }
    for (name, own) in [
        (TAPER_FROM, (|chain| chain.taper_from) as fn(&CurveChain) -> Option<f64>),
        (TIP_WIDTH, |chain| chain.tip_width),
    ] {
        if chains.iter().any(|chain| own(chain).is_some()) {
            let values = chains
                .iter()
                .flat_map(|chain| {
                    std::iter::repeat_n(to_f32(own(chain).map_or(0.0, |own| own + 1.0)), chain.points.len())
                })
                .collect();
            attributes.insert(name.to_owned(), point_column(1, values));
        }
    }

    if chains.iter().any(|chain| chain.cut.is_some()) {
        let mut values =
            Vec::with_capacity(2 * CUT_CORNERS * chains.iter().map(|chain| chain.points.len()).sum::<usize>());
        for chain in chains {
            let mut own: Vec<f32> = chain.cut.iter().flatten().flatten().copied().map(to_f32).collect();
            own.resize(2 * CUT_CORNERS, 0.0);
            for _ in &chain.points {
                values.extend_from_slice(&own);
            }
        }
        attributes.insert(CUT.to_owned(), point_column(2 * CUT_CORNERS, values));
    }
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
    let mut point_ids = Vec::with_capacity(total_pts);
    let mut regions: BTreeMap<&str, Vec<[u64; 2]>> = BTreeMap::new();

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
            point_ids.push(chain.ids.as_ref().map_or((base + i) as u64, |ids| ids[i]));
        }
        for i in 0..(chain.points.len() - 1) {
            let a = base + i;
            let b = base + i + 1;
            edge_values.push(i32::try_from(a).map_err(|e| e.to_string())?);
            edge_values.push(i32::try_from(b).map_err(|e| e.to_string())?);
            edge_ids.push([point_ids[a], point_ids[b]]);
        }
        if let Some(name) = &chain.name {
            regions
                .entry(name)
                .or_default()
                .extend(&edge_ids[edge_ids.len() + 1 - chain.points.len()..]);
        }
        base += chain.points.len();
    }

    let edge_column = |carry: Carry, width: usize, values: Vec<i32>, edges: Vec<[u64; 2]>| Attribute {
        level: Level::Edge,
        carry,
        width,
        values: Values::I32(values.into()),
        edges: Some(edges.into()),
    };
    let mut attributes = BTreeMap::from([
        (
            "point".to_owned(),
            edge_column(Carry::Topology, 2, edge_values, edge_ids),
        ),
        ("curve_width".to_owned(), point_column(1, widths)),
        ("curve_thickness".to_owned(), point_column(1, thicknesses)),
        ("curve_twist".to_owned(), point_column(1, twists)),
        ("curve_normal".to_owned(), point_column(3, normals)),
    ]);
    for (name, edges) in regions {
        let marks = vec![1; edges.len()];
        let column = edge_column(Carry::EdgeSplit, 1, marks, edges);
        insert_column(&mut attributes, &format!("region/{name}"), column);
    }
    mark_ends(chains, &mut attributes);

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
    /// Length in which the angle between a free guide and `free_dir` falls to about 40%.
    #[serde(default = "default_free_turn")]
    pub free_turn_m: f64,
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
    /// The furthest that obstacles moved a point of a guide. What comes after an obstacle moves along with it.
    pub max_clearance_push_m: f64,
    /// Guides that ran on without getting anywhere.
    pub stuck: Vec<usize>,
    /// Guides that went through an obstacle.
    pub through: Vec<usize>,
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

/// The direction of a free guide `length` further on. The angle `a` to `free_dir` follows `da/ds = -sin(a) / free_turn_m`,
/// solved exactly, so one long step turns the guide as far as many short ones.
fn turned_free(ctx: &TraceContext<'_>, dir: DVec3, length: f64) -> DVec3 {
    let Some(target) = ctx.free_dir_unit else {
        return dir;
    };
    let Some(aside) = (dir - target * dir.dot(target)).try_normalize() else {
        return dir;
    };
    let angle = 2.0 * ((0.5 * dir.angle_between(target)).tan() * (-length / ctx.spec.free_turn_m).exp()).atan();
    target * angle.cos() + aside * angle.sin()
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
    if !spec.free_turn_m.is_finite() || spec.free_turn_m <= 0.0 {
        return Err("free_turn_m must be finite and positive".into());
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
}

impl TraceContext<'_> {
    fn lift_at(&self, along: f64) -> f64 {
        sample_profile(self.lift_profile, along / self.spec.length_m)
    }

    fn field_at(&self, face: u32, bary: [f64; 3]) -> Option<DVec3> {
        let [a, b, c] = self.corner_field[face as usize];
        (a * bary[0] + b * bary[1] + c * bary[2]).try_normalize()
    }

    /// The arc in which a guide bends aside. What is further off than the rest of the guide is out of its reach.
    fn radius_at(&self, along: f64) -> f64 {
        (ASIDE_ARC * self.spec.free_turn_m).min(self.spec.length_m - along)
    }
}

/// A side that a guide may not cross.
struct Limit {
    out: DVec3,
    /// The least share of the next stretch that must lead outwards.
    mean: f64,
    /// The same at the end of the stretch.
    end: f64,
    /// The way back for a guide that is over the side already.
    back: DVec3,
}

/// What a guide may do that lands along a side in an arc of `radius`: how much of `gap` is left after `length` if it comes
/// in as steeply as it can, and how steeply it then still goes in. The arc is solved exactly. It is a tighter one if the
/// guide already heads in too steeply for `radius`. Steepness is the sine of the angle to the side, `sink` that of now.
fn landing(gap: f64, sink: f64, length: f64, radius: f64) -> [f64; 2] {
    if gap <= 0.0 {
        return [0.0; 2];
    }
    let sink = sink.clamp(0.0, 1.0);
    let radius = radius.min(gap * (1.0 + sink.mul_add(-sink, 1.0).sqrt()) / (sink * sink));
    let straight = (gap - radius).max(0.0);
    let angle = 2.0 * (0.5 * gap / radius).sqrt().min(FRAC_1_SQRT_2).asin();
    let angle = (angle - (length - straight).max(0.0) / radius).max(0.0);
    let left = (0.5 * angle).sin();
    [
        (2.0 * radius * left).mul_add(left, (straight - length).max(0.0)),
        angle.sin(),
    ]
}

/// Where a guide turns that meets a side head on, and below which sine to the normal of the side that is.
#[derive(Clone, Copy)]
struct Aside {
    way: DVec3,
    head_on: f64,
}

/// `dir` turned as little as the limits ask. A guide that meets a side head on turns to `aside`.
fn turned_aside(dir: DVec3, limits: &[Limit], least: impl Fn(&Limit) -> f64, aside: Aside) -> DVec3 {
    let broken = |way: DVec3| {
        let short = |limit: &&Limit| way.dot(limit.out) - least(limit);
        let worst = limits.iter().min_by(|a, b| short(a).total_cmp(&short(b)));
        worst.filter(|limit| short(limit) < -LIMIT_EPS)
    };
    let along = |limit: &Limit| {
        let flat = dir.reject_from_normalized(limit.out);
        let flat = if flat.length() > aside.head_on {
            flat
        } else {
            aside.way.reject_from_normalized(limit.out)
        };
        let least = least(limit);
        limit.out * least + flat.normalize_or_zero() * least.mul_add(-least, 1.0).sqrt()
    };
    let Some(first) = broken(dir) else { return dir };
    let way = along(first);
    let Some(second) = broken(way) else { return way };
    let other = along(second);
    if broken(other).is_none() {
        return other;
    }
    // Both hold it, so it goes on where they meet.
    let Some(crease) = first.out.cross(second.out).try_normalize() else {
        return way;
    };
    let dot = first.out.dot(second.out);
    let (one, two) = (least(first), least(second));
    let flat = (first.out * dot.mul_add(-two, one) + second.out * dot.mul_add(-one, two)) / dot.mul_add(-dot, 1.0);
    let forward = [dir, aside.way]
        .map(|way| way.dot(crease))
        .into_iter()
        .find(|forward| forward.abs() > aside.head_on)
        .unwrap_or_else(|| aside.way.cross(dir).dot(crease));
    let rest = (1.0 - flat.length_squared()).max(0.0).sqrt();
    (flat + crease * rest.copysign(forward)).normalize()
}

/// `way` for `length`, and what it takes to get back from over a side. That moves a guide without turning it: a mesh
/// is rounded only roughly, and its sides jump a little.
fn moved(way: DVec3, length: f64, limits: &[Limit]) -> DVec3 {
    let back = limits.iter().fold(DVec3::ZERO, |back, limit| {
        let far = limit.back.length();
        limit
            .back
            .try_normalize()
            .map_or(back, |out| back + out * (far - back.dot(out)).max(0.0))
    });
    (way * length + back.clamp_length_max(length)).normalize_or(way) * length
}

/// The course of a guide along the surface, and the way out of the surface.
#[derive(Clone, Copy)]
struct Course {
    along: DVec3,
    up: DVec3,
    /// Height at the midpoint where obstacle distances are sampled.
    height: f64,
    /// Whether it follows the field, and turns with it.
    combed: bool,
}

/// What is in the way of a guide that follows the surface.
enum Ahead {
    Clear,
    Over(Pass),
    TooHigh,
}

/// How a guide gets past an obstacle that it does not fit under.
#[derive(Clone, Copy)]
enum Detour {
    Over,
    /// On its left, or with -1 on its right.
    Beside(f64),
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Progress {
    Free,
    /// It got stuck on its way around an obstacle, and now goes over all of them.
    OverAll,
    /// It runs on without getting anywhere.
    Stuck,
}

/// How a guide gets over an obstacle in its way.
struct Pass {
    /// The angle to the surface at which it just clears the obstacle.
    angle: f64,
    /// How far ahead the obstacle begins.
    ahead: f64,
}

/// Where a guide stands on the surface, and how high above it.
struct Foot {
    face: u32,
    bary: [f64; 3],
    up: DVec3,
    height: f64,
}

/// A guide at the end of a stretch along the surface.
struct Placed {
    at: DVec3,
    foot: Foot,
    /// Its direction along the surface.
    heading: DVec3,
    /// How much of the stretch the surface was long enough for.
    share: f64,
    hit_boundary: bool,
}

/// The end of a guide as it grows. Its way follows laws per length, so `step_m` only says where to put the points.
struct GuideTip<'a> {
    ctx: &'a TraceContext<'a>,
    along: f64,
    at: DVec3,
    dir: DVec3,
    normal: DVec3,
    /// `None` once the guide has left the surface.
    foot: Option<Foot>,
    hit_boundary: bool,
    /// How near each obstacle may be at the root.
    starts: Vec<f64>,
    /// How it gets past each obstacle that is in its way. It decides once.
    detours: Vec<Option<Detour>>,
    /// Its last course along the surface. While it climbs straight up it has none of its own.
    course: DVec3,
    /// Where it last got away from, and how long it was there.
    left: (DVec3, f64),
    progress: Progress,
    /// Whether it went through an obstacle.
    through: bool,
    /// Rotation about the guide as it lies flat against a support, independent of its course.
    roll: f64,
}

impl<'a> GuideTip<'a> {
    fn new(ctx: &'a TraceContext<'a>, root: [f64; 3]) -> Self {
        let (hit, face_n) = ctx.signed_surface.projector().oriented(to_f32_3(root));
        let up = ctx.signed_surface.smooth_normal_at(&hit, face_n);
        let foot = Foot {
            face: hit.anchor.face,
            bary: hit.anchor.barycentric.map(f64::from),
            up,
            height: ctx.lift_at(0.0),
        };
        let at = Vec3::from(hit.point).as_dvec3() + up * foot.height;
        let clearance = ctx.spec.clearance_m;
        let behind = open_back_depth(clearance);
        let mut starts = vec![clearance; ctx.obstacle_set.len()];
        for idx in ctx.obstacle_set.near(at, clearance.max(behind)) {
            if let Some((signed, _)) = ctx.obstacle_set.side(idx, at, behind) {
                starts[idx] = signed.min(clearance);
            }
        }
        Self {
            ctx,
            along: 0.0,
            at,
            dir: ctx
                .field_at(foot.face, foot.bary)
                .or(ctx.free_dir_unit)
                .unwrap_or(DVec3::NEG_Y),
            normal: up,
            foot: Some(foot),
            hit_boundary: false,
            detours: vec![None; starts.len()],
            starts,
            course: DVec3::ZERO,
            left: (at, 0.0),
            progress: Progress::Free,
            through: false,
            roll: 0.0,
        }
    }

    /// The limit of a side that is `signed` away halfway along the next stretch, if the guide goes on in `dir`. The
    /// guide must keep `clear` of it, and `next` at the end of the stretch.
    fn limit(&self, dir: DVec3, length: f64, (signed, out): (f64, DVec3), [clear, next]: [f64; 2]) -> Limit {
        let gap = (0.5 * length).mul_add(-dir.dot(out), signed) - clear;
        let [left, sink] = landing(gap, -self.dir.dot(out), length, self.ctx.radius_at(self.along));
        let rise = (next - clear) / length;
        Limit {
            out,
            mean: ((left - gap.max(0.0)) / length + rise).clamp(-1.0, 1.0),
            end: (rise - sink).clamp(-1.0, 1.0),
            back: out * (-gap).max(0.0),
        }
    }

    /// How far behind an open obstacle the guide can be and still have to get back.
    fn behind(&self, idx: usize) -> f64 {
        (-self.starts[idx]).max(0.0) + SLIP_M
    }

    /// The height at which an obstacle leaves room for a guide, from `height` upwards. `None` if that is above `highest`.
    fn clear_above(&self, idx: usize, foot: DVec3, up: DVec3, height: f64, clear: f64, highest: f64) -> Option<f64> {
        let mut level = height;
        loop {
            let side = self.ctx.obstacle_set.side(idx, foot + up * level, self.behind(idx));
            let short = side.map_or(f64::NEG_INFINITY, |(signed, _)| clear - signed);
            if short <= TOUCH_M {
                return Some(level);
            }
            level += short.max(WALK_M);
            if level > highest {
                return None;
            }
        }
    }

    /// What an obstacle means for a guide that wishes to go on at `angle` to the surface.
    fn look_ahead(&self, idx: usize, course: Course, angle: f64, clear: f64, reach: f64) -> Ahead {
        let ctx = self.ctx;
        let foot = |ahead: f64| {
            let at = self.at + course.along * ahead;
            ctx.signed_surface.project_target(at.as_vec3().to_array(), 0.0)
        };
        let height = (self.at - foot(0.0).0).dot(course.up);
        let least = ctx.lift_at(self.along).min(height);
        let mut pass: Option<Pass> = None;
        let mut ahead = WALK_M;
        while ahead.total_cmp(&reach).is_lt() {
            let (foot, up) = foot(ahead);
            let angle = pass.as_ref().map_or(angle, |pass| pass.angle);
            let level = ahead.mul_add(angle.tan(), height).max(least);
            let Some(free) = self.clear_above(idx, foot, up, level, clear, HIGHEST.mul_add(reach, height)) else {
                return Ahead::TooHigh;
            };
            if free > level {
                pass = Some(Pass {
                    angle: (free - height).atan2(ahead),
                    ahead: pass.map_or(ahead, |pass| pass.ahead),
                });
            }
            ahead += WALK_M;
        }
        pass.map_or(Ahead::Clear, Ahead::Over)
    }

    fn detour(&self, idx: usize, course: Course, clear: f64, reach: f64) -> Detour {
        if self.progress != Progress::Free {
            return Detour::Over;
        }
        let Some((side, aside)) = self.way_around(idx, course, clear, reach) else {
            return Detour::Over;
        };
        let low = aside.min(self.ctx.radius_at(self.along));
        if self.is_lower(idx, course, clear, reach, low) {
            Detour::Over
        } else {
            Detour::Beside(side)
        }
    }

    /// Whether a guide that goes over an obstacle in its way nowhere has to rise by `low`.
    fn is_lower(&self, idx: usize, course: Course, clear: f64, reach: f64, low: f64) -> bool {
        let foot = |ahead: f64| {
            let at = self.at + course.along * ahead;
            self.ctx.signed_surface.project_target(at.as_vec3().to_array(), 0.0)
        };
        let height = (self.at - foot(0.0).0).dot(course.up);
        let mut ahead = WALK_M;
        let mut begun = false;
        while ahead.total_cmp(&(HIGHEST * reach)).is_lt() {
            let (foot, up) = foot(ahead);
            match self.clear_above(idx, foot, up, height, clear, height + low) {
                None => return false,
                Some(free) if free > height => begun = true,
                Some(_) if begun => break,
                Some(_) => {}
            }
            ahead += WALK_M;
        }
        true
    }

    /// The side on which a lane beside the course leads past an obstacle, and how far aside there is still none. There is
    /// one beside an ear, but not around the brim of a hat.
    fn way_around(&self, idx: usize, course: Course, clear: f64, reach: f64) -> Option<(f64, f64)> {
        let ctx = self.ctx;
        let onto = |at: DVec3, along: DVec3| {
            let (hit, face_n) = ctx.signed_surface.projector().oriented(at.as_vec3().to_array());
            let up = ctx.signed_surface.smooth_normal_at(&hit, face_n);
            let field = ctx.field_at(hit.anchor.face, hit.anchor.barycentric.map(f64::from));
            let along = field.filter(|_| course.combed).unwrap_or(along);
            let along = along.reject_from_normalized(up).try_normalize()?;
            Some((Vec3::from(hit.point).as_dvec3(), Course { along, up, ..course }))
        };
        let start = onto(self.at, course.along)?;
        let height = (self.at - start.0).dot(course.up);
        let far = HIGHEST * reach;
        // The distance to the obstacle. What is below the guide carries it, and is none.
        let away = |(foot, course): (DVec3, Course)| {
            let side = ctx.obstacle_set.side(idx, foot + course.up * height, self.behind(idx));
            side.filter(|(signed, out)| *signed < -FACETS_M || out.dot(course.up) < FRAC_1_SQRT_2)
                .map(|(signed, _)| signed)
        };
        // How far a guide can go in any direction and stay further away than `least`. `None` if it is not here.
        let room = |lane: (DVec3, Course), least: f64| {
            let room = away(lane).map_or(2.0 * WALK_M, |signed| signed - least);
            (room > 0.0).then(|| room.clamp(WALK_M, 0.5 * reach))
        };
        let leads_past = |mut lane: (DVec3, Course)| {
            let mut gone = 0.0;
            // What only just leaves room is a gap under the obstacle, and no way beside it.
            while let Some(hop) = room(lane, WIDER.mul_add(clear, FACETS_M)) {
                gone += hop;
                let Some(next) = onto(lane.0 + lane.1.along * hop, lane.1.along) else {
                    return true;
                };
                // Past the end of the surface the foot stays where it is.
                if gone > 2.0 * far || next.0.distance(lane.0) < 0.5 * hop {
                    return true;
                }
                lane = next;
            }
            false
        };
        // At this height it is past already, and only must not come down on the obstacle.
        if leads_past(start) {
            return None;
        }
        let least = away(start).map_or(clear, |signed| signed.min(clear)) - FACETS_M;
        let mut lanes = [1.0, -1.0].map(|side| (side, Some(start), 0.0, 0.0));
        while lanes.iter().any(|(_, lane, ..)| lane.is_some()) {
            for (side, lane, gone, aside) in &mut lanes {
                *lane = lane.and_then(|(foot, here)| {
                    let hop = room((foot, here), least)?.min(0.25 * reach);
                    *aside = *gone;
                    *gone += hop;
                    onto(foot + here.up.cross(here.along) * (*side * hop), here.along).filter(|_| *gone < 0.5 * far)
                });
                if lane.is_some_and(leads_past) {
                    return Some((*side, *aside));
                }
            }
        }
        None
    }

    /// A wide strip can cut into the support even when its centre stays clear. Turn the strip about
    /// its tangent at the same rate as it bends, leaving the transported frame for steering.
    fn lie_flat(&mut self, signed: f64, out: DVec3, length: f64) {
        let spec = self.ctx.spec;
        let half = 0.5 * spec.width_m;
        if half <= spec.clearance_m
            || signed >= half + spec.clearance_m
            || self.normal.dot(out) <= 0.0
            || self.ctx.free_dir_unit.is_none_or(|down| down.dot(out) >= 0.0)
        {
            return;
        }
        let target = self.dir.cross(self.normal).dot(out).atan2(self.normal.dot(out));
        let turn = -(-length / (ASIDE_ARC * spec.free_turn_m)).exp_m1();
        self.roll = self.roll.lerp(target, turn);
    }

    /// The limits of the obstacles for a guide that heads in `dir`. With a `course` it goes under what leaves room and
    /// over what is low and wide, as hair does over a band. Else it goes around, if there is a way.
    /// Also gives the turn for a head-on meeting and how much lift the surface can insist on.
    fn obstacle_limits(&mut self, dir: DVec3, length: f64, course: Option<Course>) -> (Vec<Limit>, Option<Aside>, f64) {
        let ctx = self.ctx;
        let spec = ctx.spec;
        let shares = [self.along, self.along + length].map(|along| along / spec.length_m);
        let held = shares.map(|share| smoothstep(0.0, OBSTACLE_RAMP_END_U, share));
        let radius = ctx.radius_at(self.along);
        let at = self.at + dir * (0.5 * length);
        let reach = radius + spec.clearance_m + length;
        let mut limits = Vec::new();
        let mut roofs = Vec::new();
        let mut lift_cap = f64::INFINITY;
        let mut climbing = false;
        let mut support: Option<(f64, DVec3)> = None;
        let mut aside = None;
        for idx in ctx.obstacle_set.near(at, reach) {
            let Some((signed, out)) = ctx.obstacle_set.side(idx, at, self.behind(idx)) else {
                continue;
            };
            if signed > reach {
                continue;
            }
            self.through |= signed < -FACETS_M && shares[1] > OBSTACLE_RAMP_END_U;
            let clear = held.map(|share| self.starts[idx].lerp(spec.clearance_m, share));
            let limit = self.limit(dir, length, (signed, out), clear);
            // A guide may clear the roof on its current course but hit it when pushed up to the lift.
            let roof = course.filter(|c| out.dot(c.up) < -FRAC_1_SQRT_2);
            if let Some(c) = roof {
                let available = c.height + (signed - clear[1]) / -out.dot(c.up);
                let half = 0.5 * spec.thickness_m;
                lift_cap = lift_cap.min((available - half).max(half));
            }
            let blocks = |course: &Course| out.dot(course.along) < 0.0 && out.dot(course.up) < FRAC_1_SQRT_2;
            let Some(course) = course.filter(blocks) else {
                if course.is_none() && support.is_none_or(|(gap, ..)| signed < gap) {
                    support = Some((signed, out));
                }
                self.detours[idx] = None;
                limits.push(limit);
                continue;
            };
            let under = out.dot(course.up) < 0.0;
            let rising = |dir: DVec3| dir.dot(course.up).clamp(-1.0, 1.0).asin();
            match self.look_ahead(idx, course, rising(dir), clear[1], reach) {
                Ahead::Over(pass) if roof.is_none() => {
                    let known = self.detours[idx].filter(|_| self.progress == Progress::Free);
                    let detour = known.unwrap_or_else(|| self.detour(idx, course, clear[1], reach));
                    self.detours[idx] = Some(detour);
                    if let Detour::Beside(side) = detour {
                        // To go around, it takes the obstacle for a wall. A slope would lead it up.
                        let level = out.reject_from_normalized(course.up).normalize();
                        limits.push(self.limit(dir, length, (signed * level.dot(out), level), clear));
                        aside = Some(Aside {
                            way: course.up.cross(course.along) * side,
                            head_on: NEARLY_HEAD_ON,
                        });
                        continue;
                    }
                    let radius = radius.min(pass.ahead);
                    let now = rising(self.dir);
                    climbing = true;
                    let [mean, end] = [0.5 * length, length].map(|length| pass.angle.min(now + length / radius));
                    limits.push(Limit {
                        out: course.up * mean.cos() - course.along * mean.sin(),
                        mean: 0.0,
                        end: (end - mean).sin(),
                        back: if under {
                            // The climb moves into the overhang. Make room for it along the surface.
                            let across = out.reject_from_normalized(course.up);
                            let climb = course.along * mean.cos() + course.up * mean.sin();
                            let gap = (climb - dir).dot(out).mul_add(0.5 * length, signed);
                            across * ((clear[0] - gap).max(0.0) / across.length_squared())
                        } else {
                            limit.back
                        },
                    });
                }
                Ahead::Clear => {
                    self.detours[idx] = None;
                    if under { &mut roofs } else { &mut limits }.push(limit);
                }
                _ => limits.push(limit),
            }
        }
        // There is room under these on the course, but not for a guide that climbs over something else.
        if climbing {
            limits.append(&mut roofs);
        }
        if let Some((signed, out)) = support {
            self.lie_flat(signed, out, length);
        }
        (limits, aside, lift_cap)
    }

    fn compressed(&self, height: f64, lift: f64) -> bool {
        height >= 0.5 * self.ctx.spec.thickness_m && height < lift - TOUCH_M
    }

    /// Return to the profile in the same arc from above an obstacle or from under a roof.
    fn recovery(&self, up: DVec3, gap: f64, length: f64) -> [f64; 2] {
        let radius = self.ctx.radius_at(self.along);
        let toward = -gap.signum();
        let [remaining, sink] = landing(gap.abs(), 0.0, length, radius);
        let angle = (toward * self.dir.dot(up)).clamp(-1.0, 1.0).asin();
        let steepest = |length: f64| (angle + length / radius).clamp(0.0, FRAC_PI_2).sin();
        [
            toward * steepest(0.5 * length).min((gap.abs() - remaining) / length),
            toward * steepest(length).min(sink),
        ]
    }

    /// Goes on along the surface at the height of the lift, by `length` or up to where the surface ends. Returns how far.
    fn walk(&mut self, length: f64) -> f64 {
        let ctx = self.ctx;
        let Some(foot) = self.foot.take() else { return 0.0 };
        let up = foot.up;
        let field = ctx.field_at(foot.face, foot.bary).unwrap_or(self.dir);
        let lift = ctx.lift_at(self.along + length);
        let gap = foot.height - lift;
        let [mean, end] = if gap > 0.0 || self.compressed(foot.height, ctx.lift_at(self.along)) {
            self.recovery(up, gap, length)
        } else {
            [(-gap / length).min(1.0); 2]
        };
        let level = field.reject_from_normalized(up).normalize_or_zero();
        let wish = |rise: f64| level * rise.mul_add(-rise, 1.0).sqrt() + up * rise;
        self.course = level;
        let (mut limits, aside, lift_cap) = self.obstacle_limits(
            wish(mean),
            length,
            Some(Course {
                along: level,
                up,
                height: (0.5 * length).mul_add(mean, foot.height),
                combed: true,
            }),
        );
        let floor = lift.min(lift_cap);
        let least = ((floor - foot.height) / length).min(mean).max(-1.0);
        limits.push(Limit {
            out: up,
            mean: least,
            end: least,
            back: DVec3::ZERO,
        });
        let aside = aside.unwrap_or(Aside {
            way: up,
            head_on: HEAD_ON,
        });
        let way = turned_aside(wish(mean), &limits, |limit| limit.mean, aside);
        let dir = turned_aside(wish(end), &limits, |limit| limit.end, aside);
        let step = moved(way, length, &limits) / length;

        let rise = step.dot(up);
        let level = step - up * rise;
        let across = level.length() * length;
        if across < LEAST_WALK * length {
            self.at += step * length;
            self.dir = dir;
            self.foot = Some(Foot {
                height: rise.mul_add(length, foot.height),
                ..foot
            });
            return length;
        }
        let Some(mut next) = self.placed(&foot, level, across, rise * length) else {
            return 0.0;
        };
        if !next.hit_boundary {
            // Above a rounded surface a guide goes further than its foot does, and less far in a hollow.
            let went = (next.at - self.at).reject_from_normalized(up).length();
            let reach = across * (across / went).min(MAX_STRETCH);
            next = self.placed(&foot, level, reach, rise * length).unwrap_or(next);
        }
        self.at = next.at;
        self.dir = DQuat::from_rotation_arc(level.normalize(), next.heading) * dir;
        self.normal = next.foot.up;
        self.hit_boundary = next.hit_boundary;
        self.foot = (!next.hit_boundary).then_some(next.foot);
        next.share * length
    }

    /// Where the guide is once its foot has gone `reach` along `level` and it has risen by `rise`.
    fn placed(&self, foot: &Foot, level: DVec3, reach: f64, rise: f64) -> Option<Placed> {
        let ctx = self.ctx;
        let start = |dir| {
            let (indices, faces) = (&ctx.surface.indices, ctx.vert_faces);
            select_start_face(ctx.pos_f64, indices, faces, foot.face, foot.bary, dir, reach)
        };
        let (face, bary, step) = start(level).or_else(|| start(self.dir))?;
        let trace = ctx.geo_surface.trace(face, bary, step)?;
        let end = DVec3::from(trace.point);
        let (_, up) = ctx.signed_surface.project_target(end.as_vec3().to_array(), 0.0);
        let share = if trace.hit_boundary { trace.traced / reach } else { 1.0 };
        let height = share.mul_add(rise, foot.height);
        Some(Placed {
            at: end + up * height,
            heading: trace
                .exit
                .map_or(level, DVec3::from)
                .reject_from_normalized(up)
                .normalize_or(level.normalize()),
            share,
            hit_boundary: trace.hit_boundary,
            foot: Foot {
                face: trace.face,
                bary: trace.bary,
                up,
                height,
            },
        })
    }

    /// Goes on through the air. The surface stays a side to land on, at the height of the lift.
    fn hang(&mut self, length: f64) {
        let ctx = self.ctx;
        let half = 0.5 * length;
        let wish = turned_free(ctx, self.dir, half);
        let lift = [self.along, self.along + length].map(|along| ctx.lift_at(along));
        let side = ctx.signed_surface.signed_clearance(self.at + wish * half);
        let near = side.filter(|(signed, ..)| signed - lift[0] < ctx.radius_at(self.along));
        let course = near.and_then(|(height, _, up)| {
            let level = self.dir.reject_from_normalized(up);
            if level.length() > STILL_ON_COURSE {
                self.course = level;
            }
            let along = self.course.reject_from_normalized(up).try_normalize()?;
            Some(Course {
                along,
                up,
                height,
                combed: false,
            })
        });
        let (mut limits, aside, lift_cap) = self.obstacle_limits(wish, length, course);
        if let Some((signed, _, up)) = side {
            let floor = lift.map(|height| height.min(lift_cap));
            let height = half.mul_add(-wish.dot(up), signed);
            if self.compressed(height, floor[0]) {
                let [mean, end] = self.recovery(up, height - floor[1], length);
                limits.push(Limit {
                    out: up,
                    mean,
                    end,
                    back: DVec3::ZERO,
                });
            } else {
                limits.push(self.limit(wish, length, (signed, up), floor));
            }
        }
        let aside = aside.unwrap_or(Aside {
            way: self.normal,
            head_on: HEAD_ON,
        });
        let way = turned_aside(wish, &limits, |limit| limit.mean, aside);
        let dir = turned_aside(turned_free(ctx, way, half), &limits, |limit| limit.end, aside);
        self.normal = transport_normal(self.normal, self.dir, dir);
        self.at += moved(way, length, &limits);
        self.dir = dir;
    }

    fn upright(&self) -> DVec3 {
        let up = self.normal.reject_from_normalized(self.dir).normalize_or(self.normal);
        if self.roll == 0.0 {
            up
        } else {
            DQuat::from_axis_angle(self.dir, self.roll) * up
        }
    }

    fn advance(&mut self, length: f64) {
        let held = self
            .ctx
            .spec
            .detach_u
            .map_or(length, |du| du.mul_add(self.ctx.spec.length_m, -self.along))
            .min(length);
        let mut walked = 0.0;
        if held < LEAST_WALK * length {
            self.foot = None;
        } else if self.foot.is_some() {
            walked = self.walk(held);
            self.along += walked;
        }
        let rest = length - walked;
        if rest > LEAST_WALK * length {
            self.foot = None;
            self.hang(rest);
            self.along += rest;
        }
        if self.at.distance(self.left.0) > STUCK_M {
            self.left = (self.at, self.along);
        }
        if self.along - self.left.1 > STUCK_LENGTHS * STUCK_M {
            let beside = self
                .detours
                .iter()
                .any(|detour| matches!(detour, Some(Detour::Beside(_))));
            let next = if beside { Progress::OverAll } else { Progress::Stuck };
            self.progress = if self.progress == Progress::Free {
                next
            } else {
                Progress::Stuck
            };
            self.left.1 = self.along;
        }
    }
}

/// The guide, and its tip for what the report says of it.
fn trace_single_guide<'a>(ctx: &'a TraceContext<'a>, root: [f64; 3]) -> (CurveChain, GuideTip<'a>) {
    let mut tip = GuideTip::new(ctx, root);
    let mut points = Vec::with_capacity(ctx.n_steps + 1);
    let mut normals = Vec::with_capacity(ctx.n_steps + 1);
    let mut at = tip.at;
    let mut normal = tip.upright();
    // Keep the walk on a fixed lattice. Only the last interval depends on the tip;
    // rescaling all the others would move an earlier contact when the length changes.
    let mut done = 0.0_f64;
    let mut span = WALK_M;
    for i in 0..=ctx.n_steps {
        #[allow(clippy::cast_precision_loss)]
        let station = (i as f64 / ctx.n_steps as f64) * ctx.spec.length_m;
        while done.total_cmp(&station).is_lt() {
            let left = ctx.spec.length_m - done;
            span = if left <= WALK_M * (1.0 + LEAST_WALK) {
                left
            } else {
                WALK_M
            };
            done += span;
            if done >= station {
                at = tip.at;
                normal = tip.upright();
            }
            tip.advance(span);
        }
        let back = (done - station) / span;
        points.push(tip.at.lerp(at, back));
        normals.push(tip.upright().lerp(normal, back).normalize_or(normal));
    }
    let count = points.len();
    let chain = CurveChain {
        points,
        widths: vec![to_f32(ctx.spec.width_m); count],
        thicknesses: vec![to_f32(ctx.spec.thickness_m); count],
        twists: vec![0.0_f32; count],
        normals,
        ..CurveChain::default()
    };
    (chain, tip)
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
    };
    let nothing = ObstacleSet::new(&[])?;
    let unhindered = TraceContext {
        obstacle_set: &nothing,
        ..ctx
    };

    let mut chains = Vec::with_capacity(spec.roots.len());
    let mut hit_boundary_count = 0_usize;
    let mut max_clearance_push_m = 0.0_f64;
    let mut stuck = Vec::new();
    let mut through = Vec::new();
    for (guide, &root) in spec.roots.iter().enumerate() {
        let (chain, tip) = trace_single_guide(&ctx, root);
        hit_boundary_count += usize::from(tip.hit_boundary);
        stuck.extend((tip.progress == Progress::Stuck).then_some(guide));
        through.extend(tip.through.then_some(guide));
        if !obstacle_set.is_empty() {
            let (alone, _) = trace_single_guide(&unhindered, root);
            let pushed = chain.points.iter().zip(&alone.points).map(|(a, b)| a.distance(*b));
            max_clearance_push_m = pushed.fold(max_clearance_push_m, f64::max);
        }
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
            stuck,
            through,
        },
    ))
}

/// Parameters for [`surface_grid_curves`]. Without `strips` and `count`, curves follow the flow of the surface.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GridCurvesSpec {
    /// Named strips of a quad grid.
    #[serde(default)]
    pub strips: Option<BTreeMap<String, Strip>>,
    /// Number of equal strips of a quad grid.
    #[serde(default)]
    pub count: Option<usize>,
    #[serde(default)]
    pub steps: Option<usize>,
    pub lift_m: f64,
    pub tilt_deg: f64,
    #[serde(default)]
    pub root_point: Option<[f64; 3]>,
    /// A point that the strips face away from.
    #[serde(default)]
    pub away_from: Option<[f64; 3]>,
    pub width_overlap: f64,
    /// Height of a curve's card as a share of its width.
    #[serde(default)]
    pub thickness: Option<Along>,
    #[serde(default)]
    pub spacing_m: Option<f64>,
    #[serde(default)]
    pub field_constraints: Option<Vec<([f64; 3], [f64; 3])>>,
    #[serde(default)]
    pub field: Option<Vec<[f64; 3]>>,
}

impl GridCurvesSpec {
    fn stripe_thickness(&self, width: f64) -> f64 {
        self.thickness
            .as_ref()
            .map_or_else(|| natural_thickness(width), |thickness| thickness.at(0.5) * width)
    }
}

/// Summary metrics returned by [`surface_grid_curves`].
#[derive(Debug, Serialize)]
pub struct GridCurvesReport {
    pub curves: usize,
    pub points: usize,
    pub edges: usize,
    pub mean_length_m: f64,
    pub mean_width_m: f64,
    #[serde(flatten)]
    pub cut: StripsReport,
}

fn resample_chain(chain: &CurveChain, steps: usize) -> CurveChain {
    if steps < 2 || chain.points.len() < 2 {
        return chain.clone();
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
            ..CurveChain::default()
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
        ..CurveChain::default()
    }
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
    let thickness_val = to_f32(spec.stripe_thickness(spacing * spec.width_overlap));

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
            outside: true,
            ..CurveChain::default()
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

/// Extracts editable directed edge-curve `Geometry`: strips of a quad-grid surface, or curves along the flow of any
/// manifold surface.
///
/// Strips face away from `body`.
pub fn surface_grid_curves(
    surface: &Mesh,
    spec: &GridCurvesSpec,
    body: Option<&Mesh>,
) -> Result<(Mesh, GridCurvesReport), String> {
    if !spec.width_overlap.is_finite() || spec.width_overlap <= 0.0 {
        return Err("width_overlap must be finite and positive".into());
    }
    spec.thickness
        .as_ref()
        .map_or(Ok(()), |thickness| thickness.check("thickness"))?;
    if !spec.lift_m.is_finite() || !spec.tilt_deg.is_finite() {
        return Err("lift_m and tilt_deg must be finite".into());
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
    if spec.away_from.is_some_and(|point| point.iter().any(|v| !v.is_finite())) {
        return Err("away_from must be finite".into());
    }

    let layer = Layer {
        steps: spec.steps.unwrap_or(DEFAULT_STRIP_STEPS),
        width_overlap: spec.width_overlap,
        thickness: spec.thickness.clone(),
        lift_m: spec.lift_m,
        tilt_deg: spec.tilt_deg,
    };
    let wearer = Wearer {
        body,
        away_from: spec.away_from,
    };
    let (chains, report) = match (&spec.strips, spec.count) {
        (Some(named), _) => strips::cut(surface, spec.root_point, wearer, &Cut::Named(named), &layer)?,
        (None, Some(count)) => strips::cut(surface, spec.root_point, wearer, &Cut::Equal(count), &layer)?,
        (None, None) => (extract_stripe_curves(surface, spec)?, StripsReport::default()),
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
            curves: n_curves,
            points: total_pts,
            edges: total_edges,
            mean_length_m,
            mean_width_m,
            cut: report,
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
            free_turn_m: DEFAULT_FREE_TURN_M,
            width_m: 0.015,
            thickness_m: 0.004,
            clearance_m: 0.003,
        };
        let (curves, report) = trace_surface_guides(&dome, &spec, &[&obstacle]).expect("trace guides");
        assert_eq!(report.curves, 1);
        assert_eq!(report.hit_boundary_count, 1);
        assert!(report.max_clearance_push_m > 0.001, "expected obstacle push");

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
    fn one_long_landing_is_many_short_ones() {
        let radius = 0.0175;
        for (gap, sink, length) in [(0.03, 1.0, 0.025), (0.01, 0.9, 0.01), (0.002, 0.2, 0.004)] {
            let [left, steep] = landing(gap, sink, length, radius);
            let short = (0..100).fold([gap, sink], |[gap, sink], _| landing(gap, sink, length / 100.0, radius));
            assert!(
                (left - short[0]).abs() < 1e-9 && (steep - short[1]).abs() < 1e-6,
                "{left} {steep} {short:?}"
            );
        }
        assert_eq!(landing(0.002, 0.2, 0.1, radius), [0.0; 2]);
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
            free_turn_m: DEFAULT_FREE_TURN_M,
            width_m: 0.02,
            thickness_m: 0.005,
            clearance_m: 0.0,
        };
        assert!(trace_surface_guides(&bad, &spec, &[]).is_err());
    }

    #[test]
    fn grid_curves_extracts_strips_and_flow() {
        let sheet = quad_grid_sheet(4, 5);
        let grid_spec = GridCurvesSpec {
            strips: None,
            count: Some(4),
            lift_m: 0.0,
            tilt_deg: 8.0,
            steps: Some(6),
            root_point: Some([0.5, 1.0, 0.0]),
            away_from: None,
            width_overlap: 1.0,
            thickness: None,
            spacing_m: None,
            field_constraints: None,
            field: None,
        };
        let (grid_curves, grid_report) = surface_grid_curves(&sheet, &grid_spec, None).expect("grid mode");
        assert_eq!(grid_report.curves, 4);
        assert_eq!(grid_report.points, 24);
        assert_eq!(grid_report.edges, 20);
        // The sheet is 1 m long, and a strip starts 2 mm above it.
        assert!((grid_report.mean_length_m - 1.002).abs() < 1e-4);
        assert!((grid_report.mean_width_m - 0.25).abs() < 1e-4);
        assert!(grid_curves.attributes.contains_key("curve_width"));
        assert!(grid_curves.attributes.contains_key("curve_thickness"));
        assert!(grid_curves.attributes.contains_key("curve_twist"));
        assert!(grid_curves.attributes.contains_key("curve_normal"));

        let dome = dome_mesh(12, 24, 0.15);
        let stripe_spec = GridCurvesSpec {
            strips: None,
            count: None,
            lift_m: 0.0,
            tilt_deg: 8.0,
            steps: Some(8),
            root_point: Some([0.0, 0.15, 0.0]),
            away_from: None,
            width_overlap: 1.0,
            thickness: None,
            spacing_m: Some(0.05),
            field_constraints: None,
            field: None,
        };
        let (stripe_curves, stripe_report) = surface_grid_curves(&dome, &stripe_spec, None).expect("stripes mode");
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
