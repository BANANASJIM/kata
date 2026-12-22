//! Deterministic BVH-accelerated layered PBD curve-to-curve overlap clearance solver.

use std::cmp::Ordering;

use glam::DVec3;
use kata_model::Mesh;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use crate::bvh::{Aabb, AabbBvh};

use super::rmf::{RmfFrame, compute_vertex_rmf, transport_graph_normals};
use super::{CurveGraph, smoothstep, stable_orthogonal};

const MIN_LEN_SQ: f64 = 1e-24;

const fn default_min_clearance_m() -> f64 {
    0.001
}
fn default_radius_mode() -> String {
    "thickness".to_owned()
}
const fn default_iterations() -> usize {
    24
}
const fn default_stiffness() -> f64 {
    0.75
}
const fn default_root_pin_u() -> f64 {
    0.15
}
const fn default_true() -> bool {
    true
}
const fn default_adjacent_skip() -> usize {
    2
}
const fn default_convergence_tol_m() -> f64 {
    1e-5
}

/// Parameters for [`curve_resolve_overlap`].
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ResolveOverlapSpec {
    #[serde(default = "default_min_clearance_m")]
    pub min_clearance_m: f64,
    #[serde(default)]
    pub layer_order: Vec<String>,
    #[serde(default = "default_radius_mode")]
    pub radius_mode: String,
    #[serde(default = "default_iterations")]
    pub iterations: usize,
    #[serde(default = "default_stiffness")]
    pub stiffness: f64,
    #[serde(default = "default_root_pin_u")]
    pub root_pin_u: f64,
    #[serde(default = "default_true")]
    pub pin_root: bool,
    #[serde(default = "default_true")]
    pub preserve_length: bool,
    #[serde(default)]
    pub max_push_m: Option<f64>,
    #[serde(default = "default_adjacent_skip")]
    pub adjacent_skip: usize,
    #[serde(default = "default_convergence_tol_m")]
    pub convergence_tol_m: f64,
}

/// Structured convergence receipt returned by [`curve_resolve_overlap`].
#[derive(Clone, Debug, Serialize)]
pub struct ResolveOverlapReport {
    pub vertices: usize,
    pub edges: usize,
    pub overlaps_before: usize,
    pub overlaps_after: usize,
    pub max_penetration_before_m: f64,
    pub max_penetration_after_m: f64,
    pub max_push_m: f64,
    pub iterations: usize,
    pub converged: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RadiusMode {
    Thickness,
    Width,
    Anisotropic,
}

fn parse_radius_mode(mode: &str) -> Result<RadiusMode, String> {
    match mode {
        "thickness" => Ok(RadiusMode::Thickness),
        "width" => Ok(RadiusMode::Width),
        "anisotropic" => Ok(RadiusMode::Anisotropic),
        other => Err(format!(
            "radius_mode must be 'thickness', 'width', or 'anisotropic', got {other:?}"
        )),
    }
}

fn validate_spec(spec: &ResolveOverlapSpec) -> Result<RadiusMode, String> {
    let mode = parse_radius_mode(&spec.radius_mode)?;
    if !spec.min_clearance_m.is_finite() || spec.min_clearance_m < 0.0 {
        return Err(format!(
            "min_clearance_m must be finite and nonnegative, got {}",
            spec.min_clearance_m
        ));
    }
    if spec.iterations == 0 {
        return Err("iterations must be at least 1".into());
    }
    if !spec.stiffness.is_finite() || spec.stiffness <= 0.0 || spec.stiffness > 1.0 {
        return Err(format!("stiffness must be in (0, 1], got {}", spec.stiffness));
    }
    if !spec.root_pin_u.is_finite() || !(0.0..=1.0).contains(&spec.root_pin_u) {
        return Err(format!("root_pin_u must be in [0, 1], got {}", spec.root_pin_u));
    }
    if let Some(limit) = spec.max_push_m
        && (!limit.is_finite() || limit <= 0.0)
    {
        return Err(format!("max_push_m must be finite and positive, got {limit}"));
    }
    if spec.adjacent_skip == 0 {
        return Err("adjacent_skip must be at least 1".into());
    }
    if !spec.convergence_tol_m.is_finite() || spec.convergence_tol_m < 0.0 {
        return Err(format!(
            "convergence_tol_m must be finite and nonnegative, got {}",
            spec.convergence_tol_m
        ));
    }
    Ok(mode)
}

/// Closest parameters `(s, t)` on segments `(p0, p1)` and `(q0, q1)` (Ericson, Real-Time Collision Detection 5.1.9).
#[allow(clippy::similar_names)]
fn closest_segment_params(p0: DVec3, p1: DVec3, q0: DVec3, q1: DVec3) -> (f64, f64) {
    let dir_a = p1 - p0;
    let dir_b = q1 - q0;
    let offset = p0 - q0;
    let len_a_sq = dir_a.length_squared();
    let len_b_sq = dir_b.length_squared();
    let dot_b_off = dir_b.dot(offset);

    if len_a_sq <= MIN_LEN_SQ && len_b_sq <= MIN_LEN_SQ {
        return (0.0, 0.0);
    }
    if len_a_sq <= MIN_LEN_SQ {
        return (0.0, (dot_b_off / len_b_sq).clamp(0.0, 1.0));
    }
    let dot_a_off = dir_a.dot(offset);
    if len_b_sq <= MIN_LEN_SQ {
        return ((-dot_a_off / len_a_sq).clamp(0.0, 1.0), 0.0);
    }

    let dot_ab = dir_a.dot(dir_b);
    let denom = dot_ab.mul_add(-dot_ab, len_a_sq * len_b_sq);
    let mut param_a = if denom > MIN_LEN_SQ {
        dot_a_off.mul_add(-len_b_sq, dot_ab * dot_b_off) / denom
    } else {
        0.0
    };
    param_a = param_a.clamp(0.0, 1.0);

    let mut param_b = dot_ab.mul_add(param_a, dot_b_off) / len_b_sq;
    if param_b < 0.0 {
        param_b = 0.0;
        param_a = (-dot_a_off / len_a_sq).clamp(0.0, 1.0);
    } else if param_b > 1.0 {
        param_b = 1.0;
        param_a = ((dot_ab - dot_a_off) / len_a_sq).clamp(0.0, 1.0);
    }
    (param_a, param_b)
}

/// Computes tree metadata: per-vertex root id, parent vertex, and depth from root.
fn tree_ancestry(graph: &CurveGraph) -> (Vec<usize>, Vec<Option<usize>>, Vec<usize>) {
    let n = graph.positions.len();
    let mut root_id = vec![0_usize; n];
    let mut parent = vec![None; n];
    let mut depth = vec![0_usize; n];
    let mut stack: Vec<(usize, usize, Option<usize>, usize)> = graph
        .roots
        .iter()
        .enumerate()
        .map(|(ri, &r)| (r, ri, None, 0))
        .collect();
    while let Some((u, ri, p, d)) = stack.pop() {
        root_id[u] = ri;
        parent[u] = p;
        depth[u] = d;
        for &v in graph.out_children(u) {
            stack.push((v, ri, Some(u), d + 1));
        }
    }
    (root_id, parent, depth)
}

/// Checks whether two vertices in the same tree are separated by strictly fewer than `max_dist` edges.
const fn tree_within_distance(
    mut a: usize,
    mut b: usize,
    parent: &[Option<usize>],
    depth: &[usize],
    max_dist: usize,
) -> bool {
    let diff = depth[a].abs_diff(depth[b]);
    if diff >= max_dist {
        return false;
    }
    let mut steps = 0_usize;
    while depth[a] > depth[b] {
        let Some(p) = parent[a] else { return false };
        a = p;
        steps += 1;
    }
    while depth[b] > depth[a] {
        let Some(p) = parent[b] else { return false };
        b = p;
        steps += 1;
    }
    while a != b {
        steps += 2;
        if steps >= max_dist {
            return false;
        }
        let (Some(pa), Some(pb)) = (parent[a], parent[b]) else {
            return false;
        };
        a = pa;
        b = pb;
    }
    steps < max_dist
}

fn edge_pair_adjacent(
    ea: [usize; 2],
    eb: [usize; 2],
    root_id: &[usize],
    parent: &[Option<usize>],
    depth: &[usize],
    adjacent_skip: usize,
) -> bool {
    if root_id[ea[0]] != root_id[eb[0]] {
        return false;
    }
    for &va in &ea {
        for &vb in &eb {
            if tree_within_distance(va, vb, parent, depth, adjacent_skip) {
                return true;
            }
        }
    }
    false
}

/// Assigns each edge a priority rank: smaller rank = higher priority (outer layer).
fn compute_edge_ranks(graph: &CurveGraph, layer_order: &[String]) -> Vec<usize> {
    let default_rank = layer_order.len();
    let mut ranks = vec![default_rank; graph.edges.len()];
    for (rank, raw_name) in layer_order.iter().enumerate() {
        let region_key = if raw_name.starts_with("region/") {
            raw_name.clone()
        } else {
            format!("region/{raw_name}")
        };
        if let Some(mask) = graph.edge_regions.get(&region_key) {
            for (ei, &active) in mask.iter().enumerate() {
                if active && rank < ranks[ei] {
                    ranks[ei] = rank;
                }
            }
        }
    }
    ranks
}

fn directional_radius(mode: RadiusMode, thickness: f64, width: f64, tangent: DVec3, normal: DVec3, dir: DVec3) -> f64 {
    match mode {
        RadiusMode::Thickness => 0.5 * thickness,
        RadiusMode::Width => 0.5 * width,
        RadiusMode::Anisotropic => {
            let half_th = 0.5 * thickness;
            let half_w = 0.5 * width;
            let n = (normal - tangent * normal.dot(tangent))
                .try_normalize()
                .unwrap_or_else(|| stable_orthogonal(tangent));
            let s = n
                .cross(tangent)
                .try_normalize()
                .unwrap_or_else(|| stable_orthogonal(tangent));
            let d_perp = dir - tangent * dir.dot(tangent);
            let dn = d_perp.dot(n);
            let ds = d_perp.dot(s);
            let len_sq = dn.mul_add(dn, ds * ds);
            if len_sq <= 1e-18 {
                half_th
            } else {
                let cos_sq = (dn * dn) / len_sq;
                let sin_sq = (ds * ds) / len_sq;
                (half_th * half_th).mul_add(cos_sq, half_w * half_w * sin_sq).sqrt()
            }
        }
    }
}

struct ContactCorrection {
    ua: usize,
    va: usize,
    ub: usize,
    vb: usize,
    d_ua: DVec3,
    d_va: DVec3,
    d_ub: DVec3,
    d_vb: DVec3,
    pen: f64,
}

struct SolverContext<'a> {
    edges: &'a [[usize; 2]],
    widths: &'a [f32],
    thicknesses: &'a [f32],
    edge_ranks: &'a [usize],
    mobility: &'a [f64],
    root_id: &'a [usize],
    parent: &'a [Option<usize>],
    depth: &'a [usize],
    mode: RadiusMode,
    min_clearance_m: f64,
    adjacent_skip: usize,
    convergence_tol_m: f64,
}

impl SolverContext<'_> {
    fn edge_max_radius(&self, ei: usize) -> f64 {
        let [u, v] = self.edges[ei];
        let th = f64::from(self.thicknesses[u].max(self.thicknesses[v]));
        let w = f64::from(self.widths[u].max(self.widths[v]));
        match self.mode {
            RadiusMode::Thickness => 0.5 * th,
            RadiusMode::Width => 0.5 * w,
            RadiusMode::Anisotropic => 0.5 * th.max(w),
        }
    }

    #[allow(clippy::similar_names)]
    fn evaluate_pair(
        &self,
        ea_idx: usize,
        eb_idx: usize,
        positions: &[DVec3],
        normals: &[DVec3],
    ) -> Option<ContactCorrection> {
        let ea = self.edges[ea_idx];
        let eb = self.edges[eb_idx];
        if edge_pair_adjacent(ea, eb, self.root_id, self.parent, self.depth, self.adjacent_skip) {
            return None;
        }
        let [ua, va] = ea;
        let [ub, vb] = eb;
        let (p0, p1) = (positions[ua], positions[va]);
        let (q0, q1) = (positions[ub], positions[vb]);
        let (s, t) = closest_segment_params(p0, p1, q0, q1);

        let mob_a = (self.mobility[va] - self.mobility[ua]).mul_add(s, self.mobility[ua]);
        let mob_b = (self.mobility[vb] - self.mobility[ub]).mul_add(t, self.mobility[ub]);
        let ra_rank = self.edge_ranks[ea_idx];
        let rb_rank = self.edge_ranks[eb_idx];

        // Scale target clearance by the movable side's root-pin mobility so convergent roots do not deadlock.
        let clearance_scale = match ra_rank.cmp(&rb_rank) {
            Ordering::Less => mob_b,
            Ordering::Greater => mob_a,
            Ordering::Equal => mob_a.max(mob_b),
        };
        if clearance_scale <= 1e-9 {
            return None;
        }

        let ca = p0.lerp(p1, s);
        let cb = q0.lerp(q1, t);
        let delta = cb - ca;
        let dist = delta.length();

        let ta = (p1 - p0).try_normalize().unwrap_or(DVec3::NEG_Y);
        let tb = (q1 - q0).try_normalize().unwrap_or(DVec3::NEG_Y);
        let na = normals[ua]
            .lerp(normals[va], s)
            .try_normalize()
            .unwrap_or_else(|| stable_orthogonal(ta));
        let nb = normals[ub]
            .lerp(normals[vb], t)
            .try_normalize()
            .unwrap_or_else(|| stable_orthogonal(tb));

        let dir = if dist > 1e-12 {
            delta / dist
        } else if ra_rank < rb_rank {
            // Outer A pushes coincident inner B inward along -na.
            -na
        } else if rb_rank < ra_rank {
            // Outer B pushes coincident inner A inward along -nb (A moves along -dir).
            nb
        } else {
            na
        };

        let th_a = (f64::from(self.thicknesses[va]) - f64::from(self.thicknesses[ua]))
            .mul_add(s, f64::from(self.thicknesses[ua]));
        let w_a = (f64::from(self.widths[va]) - f64::from(self.widths[ua])).mul_add(s, f64::from(self.widths[ua]));
        let th_b = (f64::from(self.thicknesses[vb]) - f64::from(self.thicknesses[ub]))
            .mul_add(t, f64::from(self.thicknesses[ub]));
        let w_b = (f64::from(self.widths[vb]) - f64::from(self.widths[ub])).mul_add(t, f64::from(self.widths[ub]));

        let r_a = directional_radius(self.mode, th_a, w_a, ta, na, dir);
        let r_b = directional_radius(self.mode, th_b, w_b, tb, nb, dir);

        let target_dist = (r_a + r_b + self.min_clearance_m) * clearance_scale;
        let pen = target_dist - dist;
        if pen <= self.convergence_tol_m {
            return None;
        }

        // Layer priority split: outer (smaller rank) pushes inner cleanly; equal rank splits 50/50.
        let (share_a, share_b) = match ra_rank.cmp(&rb_rank) {
            Ordering::Less => (0.0, 1.0),
            Ordering::Greater => (1.0, 0.0),
            Ordering::Equal => {
                let sum = mob_a + mob_b;
                (mob_a / sum, mob_b / sum)
            }
        };

        let disp_a = -dir * (pen * share_a);
        let disp_b = dir * (pen * share_b);

        let (d_ua, d_va) = distribute_segment_shift(disp_a, s, self.mobility[ua], self.mobility[va]);
        let (d_ub, d_vb) = distribute_segment_shift(disp_b, t, self.mobility[ub], self.mobility[vb]);

        Some(ContactCorrection {
            ua,
            va,
            ub,
            vb,
            d_ua,
            d_va,
            d_ub,
            d_vb,
            pen,
        })
    }

    fn detect_contacts(&self, positions: &[DVec3], normals: &[DVec3]) -> Vec<ContactCorrection> {
        let e_count = self.edges.len();
        let aabbs: Vec<Aabb> = (0..e_count)
            .map(|ei| {
                let [u, v] = self.edges[ei];
                let pad = 0.5f64.mul_add(self.min_clearance_m, self.edge_max_radius(ei)).max(0.0);
                Aabb::from_points([positions[u], positions[v]]).padded(pad)
            })
            .collect();
        let bvh = AabbBvh::build(&aabbs);

        // Parallel per-edge BVH query followed by deterministic ordering by `(ea_idx, eb_idx)`.
        let per_edge: Vec<Vec<ContactCorrection>> = (0..e_count)
            .into_par_iter()
            .map(|ea_idx| {
                let mut candidates = Vec::new();
                bvh.query_aabb(aabbs[ea_idx], &mut candidates);
                candidates.sort_unstable();
                let mut local = Vec::new();
                for eb_idx in candidates {
                    if eb_idx <= ea_idx {
                        continue;
                    }
                    if let Some(contact) = self.evaluate_pair(ea_idx, eb_idx, positions, normals) {
                        local.push(contact);
                    }
                }
                local
            })
            .collect();

        let total: usize = per_edge.iter().map(Vec::len).sum();
        let mut out = Vec::with_capacity(total);
        for chunk in per_edge {
            out.extend(chunk);
        }
        out
    }
}

fn distribute_segment_shift(shift: DVec3, param: f64, mob_u: f64, mob_v: f64) -> (DVec3, DVec3) {
    if shift.length_squared() <= MIN_LEN_SQ {
        return (DVec3::ZERO, DVec3::ZERO);
    }
    let wu = 1.0 - param;
    let wv = param;
    let denom = (wu * wu).mul_add(mob_u, wv * wv * mob_v);
    if denom <= 1e-12 {
        return (DVec3::ZERO, DVec3::ZERO);
    }
    (shift * (wu * mob_u / denom), shift * (wv * mob_v / denom))
}

fn measure_overlaps(contacts: &[ContactCorrection]) -> (usize, f64) {
    let max_pen = contacts.iter().map(|c| c.pen).fold(0.0_f64, f64::max);
    (contacts.len(), max_pen)
}

/// Projects `cand` on sphere `S(p_u, rest)` into the intersection with ball `B(orig_v, limit)` when it exceeds `limit`.
fn project_sphere_ball(p_u: DVec3, cand: DVec3, rest: f64, orig_v: DVec3, limit: f64) -> DVec3 {
    let offset = cand - orig_v;
    if offset.length_squared() <= limit * limit {
        return cand;
    }
    let to_orig = orig_v - p_u;
    let dist = to_orig.length();
    if dist <= 1e-12 || dist >= rest + limit || dist <= (rest - limit).abs() {
        return offset.try_normalize().map_or(orig_v, |dir| orig_v + dir * limit);
    }
    let axis = to_orig / dist;
    let axial = dist.mul_add(dist, rest.mul_add(rest, -(limit * limit))) / (2.0 * dist);
    let radial = axial.mul_add(-axial, rest * rest).max(0.0).sqrt();
    let cand_rel = cand - p_u;
    let perp = cand_rel - axis * cand_rel.dot(axis);
    let radial_dir = perp.try_normalize().unwrap_or_else(|| stable_orthogonal(axis));
    let projected = p_u + axis * axial + radial_dir * radial;
    let final_off = projected - orig_v;
    let final_mag = final_off.length();
    if final_mag > limit && final_mag > 1e-12 {
        orig_v + final_off * (limit / final_mag)
    } else {
        projected
    }
}

/// Resolves curve-to-curve overlaps with deterministic BVH PBD clearance, layer priority, root pinning, and arc-length preservation.
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
pub fn curve_resolve_overlap(mesh: &Mesh, spec: &ResolveOverlapSpec) -> Result<(Mesh, ResolveOverlapReport), String> {
    let mode = validate_spec(spec)?;

    let mut graph = CurveGraph::from_mesh(mesh)?;
    let n = graph.positions.len();
    let e_count = graph.edges.len();
    let orig_positions = graph.positions.clone();
    let rest_lengths = graph.edge_lengths();
    let (_, u_norm) = graph.vertex_arc_parameters();
    let orig_frames: Vec<RmfFrame> = compute_vertex_rmf(&graph);
    if !graph.has_normals {
        for (i, frame) in orig_frames.iter().enumerate() {
            graph.normals[i] = frame.normal;
        }
        graph.has_normals = true;
    }

    let (root_id, parent, depth) = tree_ancestry(&graph);
    let topo_order = graph.topological_order();
    let edge_ranks = compute_edge_ranks(&graph, &spec.layer_order);
    let mobility: Vec<f64> = (0..n)
        .map(|i| {
            if !spec.pin_root {
                1.0
            } else if u_norm[i] <= 1e-12 {
                0.0
            } else if spec.root_pin_u <= 1e-12 {
                1.0
            } else {
                smoothstep(0.0, spec.root_pin_u, u_norm[i])
            }
        })
        .collect();

    let ctx = SolverContext {
        edges: &graph.edges,
        widths: &graph.widths,
        thicknesses: &graph.thicknesses,
        edge_ranks: &edge_ranks,
        mobility: &mobility,
        root_id: &root_id,
        parent: &parent,
        depth: &depth,
        mode,
        min_clearance_m: spec.min_clearance_m,
        adjacent_skip: spec.adjacent_skip,
        convergence_tol_m: spec.convergence_tol_m,
    };

    let mut positions = graph.positions.clone();
    let mut normals = graph.normals.clone();
    let initial_contacts = ctx.detect_contacts(&positions, &normals);
    let (overlaps_before, max_pen_before) = measure_overlaps(&initial_contacts);

    let mut contacts = initial_contacts;
    let mut iterations_done = 0_usize;
    let mut delta_sum = vec![DVec3::ZERO; n];
    let mut delta_count = vec![0_usize; n];

    while iterations_done < spec.iterations && !contacts.is_empty() {
        iterations_done += 1;
        delta_sum.fill(DVec3::ZERO);
        delta_count.fill(0);

        let mut add = |v: usize, d: DVec3| {
            if d.length_squared() > MIN_LEN_SQ {
                delta_sum[v] += d;
                delta_count[v] += 1;
            }
        };
        for c in &contacts {
            add(c.ua, c.d_ua);
            add(c.va, c.d_va);
            add(c.ub, c.d_ub);
            add(c.vb, c.d_vb);
        }

        let mut any_moved = false;
        for v in 0..n {
            if delta_count[v] == 0 {
                continue;
            }
            let avg = delta_sum[v] / (delta_count[v] as f64);
            let mut next_p = positions[v] + avg * spec.stiffness;
            if let Some(limit) = spec.max_push_m {
                let offset = next_p - orig_positions[v];
                let mag = offset.length();
                if mag > limit {
                    next_p = orig_positions[v] + offset * (limit / mag);
                }
            }
            if next_p.distance_squared(positions[v]) > MIN_LEN_SQ {
                positions[v] = next_p;
                any_moved = true;
            }
        }

        if spec.preserve_length {
            for &u in &topo_order {
                let p_u = positions[u];
                for (&v, &eid) in graph.out_children(u).iter().zip(graph.out_edges_of(u).iter()) {
                    let rest = rest_lengths[eid];
                    if rest <= 1e-9 {
                        positions[v] = p_u;
                        continue;
                    }
                    let dir = positions[v] - p_u;
                    let mut cand = dir.try_normalize().map_or(positions[v], |unit| p_u + unit * rest);
                    if let Some(limit) = spec.max_push_m {
                        cand = project_sphere_ball(p_u, cand, rest, orig_positions[v], limit);
                    }
                    positions[v] = cand;
                }
            }
        }

        if any_moved && mode == RadiusMode::Anisotropic {
            for &[u, v] in &graph.edges {
                if let Some(t) = (positions[v] - positions[u]).try_normalize() {
                    if let Some(n_u) = (normals[u] - t * normals[u].dot(t)).try_normalize() {
                        normals[u] = n_u;
                    }
                    if let Some(n_v) = (normals[v] - t * normals[v].dot(t)).try_normalize() {
                        normals[v] = n_v;
                    }
                }
            }
        }

        contacts = ctx.detect_contacts(&positions, &normals);
        if !any_moved {
            break;
        }
    }

    graph.positions = positions;
    transport_graph_normals(&mut graph, &orig_frames);

    let (overlaps_after, max_pen_after) = measure_overlaps(&contacts);
    let max_push = orig_positions
        .iter()
        .zip(&graph.positions)
        .map(|(a, b)| a.distance(*b))
        .fold(0.0_f64, f64::max);

    let report = ResolveOverlapReport {
        vertices: n,
        edges: e_count,
        overlaps_before,
        overlaps_after,
        max_penetration_before_m: max_pen_before,
        max_penetration_after_m: max_pen_after,
        max_push_m: max_push,
        iterations: iterations_done,
        converged: overlaps_after == 0,
    };
    Ok((graph.to_mesh()?, report))
}
