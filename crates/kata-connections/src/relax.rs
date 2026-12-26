//! Connectivity-preserving tangential on-surface relaxation with plane/curve slides,
//! normal-alignment cone guarding, and per-step triangle fold backtracking.

use crate::clearance::restore_frozen_vertices;
use crate::feature_curves::{FeatureCurve, FeatureGraphInput, FeatureNetwork, FeatureVertexRole, SlideHint};
use crate::tmop::TmopTargets;
use crate::{FIELD_TOOLS, labels};
use glam::{DVec3, Vec3};
use kata_kernel::field::{MeshReport, Transport, Unclosed, displace_mesh_arrays, referenced};
use kata_kernel::fit::rows_by_id;
use kata_kernel::fold::{MeshFolds, Policy};
use kata_lib::mesh::position_remap;
use kata_lib::signed_surface::{RegionSurface, SignedSurface};
use kata_lib::topology::quad_quality;
use kata_model::Mesh;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

const CONVERGENCE_M: f64 = 1e-7;
const MIN_STEP_AREA_RATIO: f64 = 1e-4;
const AREA_EPS: f64 = 1e-18;
const DIR_EPS: f64 = 1e-12;
const PLANE_PARALLEL_DOT: f64 = 0.95;
const MAX_NORMAL_BACKTRACKS: usize = 4;
const MAX_FOLD_BACKTRACKS: usize = 5;
const TARGET_BDY_TOL_FACTOR: f64 = 0.25;
const TARGET_BDY_TOL_ABS: f64 = 1e-4;
const BOUNDARY_CORNER_MAX_DOT: f64 = -0.5;
const SEARCH_MIN_M: f64 = 1e-3;
const CURVE_VERTEX_T_EPS: f64 = 1e-6;
const CURVE_NEIGHBOR_TOL_FACTOR: f64 = 0.05;
const CURVE_NEIGHBOR_TOL_ABS: f64 = 1e-4;
const CLAMP_BISECT_ITERS: usize = 12;
const CLAMP_TOL_M: f64 = 1e-9;

/// Policy for open polygon boundary loops during [`relax`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoundaryMode {
    #[default]
    Fix,
    Slide,
    Free,
}

/// Tangential displacement objective for [`relax`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RelaxMode {
    #[default]
    Laplacian,
    Equalize,
    Isotropic,
}

/// Optional per-vertex slide manifold constraint for [`relax`].
#[derive(Clone, Debug, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
pub enum SlideConstraint {
    Plane {
        ids: Vec<u64>,
        origin: [f64; 3],
        normal: [f64; 3],
    },
    Curve {
        ids: Vec<u64>,
        points: Vec<[f64; 3]>,
        #[serde(default)]
        closed: bool,
    },
}

/// Solver and transport options for [`relax`].
#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub iterations: usize,
    pub step: f64,
    pub mode: RelaxMode,
    pub mirror: bool,
    pub max_aspect: f64,
    pub corner_angle_deg: f64,
    pub boundary: BoundaryMode,
    pub max_slide_m: Option<f64>,
    pub min_normal_dot: f64,
    pub transport: Transport,
    pub update_rest: bool,
    pub folds: Policy,
    pub gap: f32,
}

/// Diagnostic summary returned by [`relax`].
#[derive(Debug, Serialize)]
pub struct RelaxReport {
    pub iterations_run: usize,
    pub moved: usize,
    pub peak_move_m: f64,
    pub mean_move_m: f64,
    pub max_target_error_m: f64,
    pub mean_target_error_m: f64,
    pub edge_length_cv_before: f64,
    pub edge_length_cv_after: f64,
    pub quad_aspect_max_before: f64,
    pub quad_aspect_max_after: f64,
    pub quad_skew_max_deg_before: f64,
    pub quad_skew_max_deg_after: f64,
    pub feature_vertices_sliding: usize,
    pub feature_vertices_pinned: usize,
    pub feature_max_curve_deviation_m: f64,
    pub normal_guard_rejections: usize,
    pub fold_guard_rejections: usize,
    pub folds: MeshFolds,
    pub unclosed: Vec<Unclosed>,
    pub warnings: Vec<String>,
}

struct CurvePolyline {
    points: Vec<DVec3>,
    closed: bool,
    seg_tangents: Vec<DVec3>,
}

impl CurvePolyline {
    fn new(raw: &[[f64; 3]], closed: bool) -> Result<Self, String> {
        if raw.len() < 2 {
            return Err("curve slide constraint requires at least 2 points".into());
        }
        let mut points = Vec::with_capacity(raw.len());
        for &p in raw {
            let v = DVec3::from(p);
            if !v.is_finite() {
                return Err("curve slide constraint points must be finite".into());
            }
            if points.last().is_none_or(|&prev: &DVec3| prev.distance(v) > DIR_EPS) {
                points.push(v);
            }
        }
        if closed {
            while points.len() > 1 && points.last().is_some_and(|&last| last.distance(points[0]) <= DIR_EPS) {
                points.pop();
            }
        }
        if points.len() < 2 {
            return Err("curve slide constraint must have positive total length".into());
        }
        let seg_count = if closed { points.len() } else { points.len() - 1 };
        let mut seg_tangents = Vec::with_capacity(seg_count);
        let mut total_len = 0.0_f64;
        for i in 0..seg_count {
            let a = points[i];
            let b = points[(i + 1) % points.len()];
            let diff = b - a;
            let len = diff.length();
            total_len += len;
            seg_tangents.push(if len > DIR_EPS { diff / len } else { DVec3::ZERO });
        }
        if total_len <= DIR_EPS {
            return Err("curve slide constraint must have positive total length".into());
        }
        Ok(Self {
            points,
            closed,
            seg_tangents,
        })
    }

    fn vertex_tangent(&self, v_idx: usize, fallback_seg: usize) -> DVec3 {
        let seg_count = self.seg_tangents.len();
        let prev = if v_idx > 0 {
            Some(v_idx - 1)
        } else if self.closed {
            Some(seg_count - 1)
        } else {
            None
        };
        let next = (v_idx < seg_count).then_some(v_idx);
        let sum =
            prev.map_or(DVec3::ZERO, |s| self.seg_tangents[s]) + next.map_or(DVec3::ZERO, |s| self.seg_tangents[s]);
        sum.try_normalize().unwrap_or_else(|| self.seg_tangents[fallback_seg])
    }

    fn closest(&self, query: DVec3) -> (DVec3, DVec3) {
        let count = self.points.len();
        let seg_count = self.seg_tangents.len();
        let mut best_dist_sq = f64::INFINITY;
        let mut best_pt = self.points[0];
        let mut best_seg = 0_usize;
        let mut best_param = 0.0_f64;
        for seg_idx in 0..seg_count {
            let start = self.points[seg_idx];
            let end = self.points[(seg_idx + 1) % count];
            let ab = end - start;
            let len_sq = ab.length_squared();
            if len_sq <= DIR_EPS * DIR_EPS {
                continue;
            }
            let param = ((query - start).dot(ab) / len_sq).clamp(0.0, 1.0);
            let cand = start + ab * param;
            let d2 = cand.distance_squared(query);
            if d2 < best_dist_sq {
                best_dist_sq = d2;
                best_pt = cand;
                best_seg = seg_idx;
                best_param = param;
            }
        }
        let tangent = if best_param <= CURVE_VERTEX_T_EPS {
            self.vertex_tangent(best_seg, best_seg)
        } else if best_param >= 1.0 - CURVE_VERTEX_T_EPS {
            self.vertex_tangent((best_seg + 1) % count, best_seg)
        } else {
            self.seg_tangents[best_seg]
        };
        (best_pt, tangent)
    }
}

struct RelaxTarget {
    surface: SignedSurface,
    boundary_segments: Vec<[DVec3; 2]>,
}

impl RelaxTarget {
    fn new(target: &Mesh, target_region: Option<&str>) -> Result<Self, String> {
        if target.positions.is_empty() || target.indices.is_empty() {
            return Err("target geometry must have at least one triangle".into());
        }
        if target.positions.iter().flatten().any(|c| !c.is_finite()) {
            return Err("target geometry positions must be finite".into());
        }
        let RegionSurface {
            surface, selected_tris, ..
        } = SignedSurface::from_region(target, target_region)?;
        let boundary_segments = if surface.projector().is_closed() {
            Vec::new()
        } else {
            extract_target_boundary(&target.positions, &selected_tris)
        };
        Ok(Self {
            surface,
            boundary_segments,
        })
    }

    fn closest_unconstrained_dist(&self, p: DVec3) -> f64 {
        f64::from(self.surface.projector().closest(p.as_vec3().to_array()).distance)
    }

    #[allow(clippy::cast_possible_truncation)]
    fn project_surface(&self, q: DVec3, n_src: DVec3, min_normal_dot: f64, max_dist: f64) -> Option<(DVec3, DVec3)> {
        let (hit, face_n) = self.surface.projector().closest_aligned(
            q.as_vec3().to_array(),
            n_src.as_vec3(),
            min_normal_dot as f32,
            max_dist as f32,
        )?;
        let foot = Vec3::from(hit.point).as_dvec3();
        let normal = face_n.map_or_else(|| self.surface.smooth_normal_at(&hit, None), Vec3::as_dvec3);
        Some((foot, normal))
    }

    fn closest_boundary(&self, p: DVec3) -> Option<(DVec3, f64)> {
        if self.boundary_segments.is_empty() {
            return None;
        }
        let mut best_d2 = f64::INFINITY;
        let mut best_pt = DVec3::ZERO;
        for &[a, b] in &self.boundary_segments {
            let ab = b - a;
            let len_sq = ab.length_squared();
            let t = if len_sq > DIR_EPS * DIR_EPS {
                ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0)
            } else {
                0.0
            };
            let cand = a + ab * t;
            let d2 = cand.distance_squared(p);
            if d2 < best_d2 {
                best_d2 = d2;
                best_pt = cand;
            }
        }
        Some((best_pt, best_d2.sqrt()))
    }
}

fn extract_target_boundary(positions: &[[f32; 3]], tris: &[[u32; 3]]) -> Vec<[DVec3; 2]> {
    let remap = position_remap(positions);
    let mut counts: BTreeMap<[u32; 2], u32> = BTreeMap::new();
    for face in tris {
        let [v0, v1, v2] = face.map(|idx| remap[idx as usize]);
        for [a, b] in [[v0, v1], [v1, v2], [v2, v0]] {
            if a != b {
                *counts.entry([a.min(b), a.max(b)]).or_insert(0) += 1;
            }
        }
    }
    counts
        .into_iter()
        .filter(|&(_, count)| count == 1)
        .map(|([a, b], _)| {
            [
                Vec3::from(positions[a as usize]).as_dvec3(),
                Vec3::from(positions[b as usize]).as_dvec3(),
            ]
        })
        .collect()
}

struct PolygonTopology {
    unique_edges: Vec<(usize, usize)>,
    poly_adj: Vec<Vec<usize>>,
    is_boundary: Vec<bool>,
    bdy_adj: Vec<Vec<usize>>,
    canon_tris: Vec<[usize; 3]>,
    quads: Vec<[usize; 4]>,
    non_quad_polys: Vec<Vec<usize>>,
    mean_edge_len: Vec<f64>,
    max_edge_len: Vec<f64>,
}

impl PolygonTopology {
    fn build(mesh: &Mesh, twins: &[u32], positions: &[DVec3]) -> Self {
        let n = twins.len();
        let mut raw_edges = Vec::new();
        let mut quads = Vec::new();
        let mut non_quad_polys = Vec::new();
        for poly in mesh.polygons() {
            let k = poly.corners.len();
            if k < 3 {
                continue;
            }
            if k == 4 {
                quads.push([0, 1, 2, 3].map(|i| twins[poly.corners[i] as usize] as usize));
            } else {
                non_quad_polys.push(poly.corners.iter().map(|&c| twins[c as usize] as usize).collect());
            }
            for i in 0..k {
                let a = twins[poly.corners[i] as usize] as usize;
                let b = twins[poly.corners[(i + 1) % k] as usize] as usize;
                if a != b {
                    raw_edges.push((a.min(b), a.max(b)));
                }
            }
        }
        raw_edges.sort_unstable();

        let mut unique_edges = Vec::new();
        let mut poly_adj = vec![Vec::new(); n];
        let mut is_boundary = vec![false; n];
        let mut bdy_adj = vec![Vec::new(); n];
        let mut idx = 0;
        while idx < raw_edges.len() {
            let edge = raw_edges[idx];
            let mut end = idx + 1;
            while end < raw_edges.len() && raw_edges[end] == edge {
                end += 1;
            }
            unique_edges.push(edge);
            poly_adj[edge.0].push(edge.1);
            poly_adj[edge.1].push(edge.0);
            if end - idx == 1 {
                is_boundary[edge.0] = true;
                is_boundary[edge.1] = true;
                bdy_adj[edge.0].push(edge.1);
                bdy_adj[edge.1].push(edge.0);
            }
            idx = end;
        }

        let canon_tris: Vec<[usize; 3]> = mesh
            .indices
            .iter()
            .filter_map(|face| {
                let [a, b, c] = face.map(|v| twins[v as usize] as usize);
                (a != b && b != c && c != a).then_some([a, b, c])
            })
            .collect();

        let mut mean_edge_len = vec![0.0_f64; n];
        let mut max_edge_len = vec![0.0_f64; n];
        for u in 0..n {
            if !poly_adj[u].is_empty() {
                let mut sum = 0.0_f64;
                let mut max_l = 0.0_f64;
                for &v in &poly_adj[u] {
                    let len = positions[u].distance(positions[v]);
                    sum += len;
                    max_l = max_l.max(len);
                }
                let deg = u32::try_from(poly_adj[u].len()).unwrap_or(u32::MAX);
                mean_edge_len[u] = sum / f64::from(deg);
                max_edge_len[u] = max_l;
            }
        }

        Self {
            unique_edges,
            poly_adj,
            is_boundary,
            bdy_adj,
            canon_tris,
            quads,
            non_quad_polys,
            mean_edge_len,
            max_edge_len,
        }
    }
}

#[derive(Clone, Copy)]
enum VertexConstraint {
    Fixed,
    FreeSurface,
    BoundarySlide {
        target_boundary_bound: bool,
    },
    PlaneSlide {
        origin: DVec3,
        normal: DVec3,
    },
    CurveSlide {
        curve_idx: usize,
    },
    FeatureCurveSlide {
        curve_idx: usize,
        plane: Option<(DVec3, DVec3)>,
        s_range: Option<(f64, f64)>,
    },
}

impl VertexConstraint {
    const fn is_fixed(self) -> bool {
        matches!(self, Self::Fixed)
    }
}

fn edge_length_cv(positions: &[DVec3], edges: &[(usize, usize)]) -> f64 {
    if edges.is_empty() {
        return 0.0;
    }
    let count = u32::try_from(edges.len()).unwrap_or(u32::MAX);
    let mut sum = 0.0_f64;
    let mut lengths = Vec::with_capacity(edges.len());
    for &(a, b) in edges {
        let len = positions[a].distance(positions[b]);
        sum += len;
        lengths.push(len);
    }
    let mean = sum / f64::from(count);
    if mean <= DIR_EPS {
        return 0.0;
    }
    let var: f64 = lengths
        .iter()
        .map(|&l| {
            let d = l - mean;
            d * d
        })
        .sum::<f64>()
        / f64::from(count);
    var.sqrt() / mean
}

fn canonical_weights(twins: &[u32], weights: Option<&[f64]>) -> Vec<f64> {
    let Some(ws) = weights else {
        return vec![1.0; twins.len()];
    };
    let mut canon = vec![f64::INFINITY; twins.len()];
    for (&twin, &w) in twins.iter().zip(ws) {
        let idx = twin as usize;
        if w < canon[idx] {
            canon[idx] = w;
        }
    }
    for slot in &mut canon {
        if !slot.is_finite() {
            *slot = 0.0;
        }
    }
    canon
}

fn quad_metrics(positions: &[DVec3], quads: &[[usize; 4]]) -> (f64, f64) {
    let mut max_aspect = 0.0_f64;
    let mut max_skew_deg = 0.0_f64;
    for &corners in quads {
        let (aspect, skew) = quad_quality(corners.map(|v| positions[v]));
        max_aspect = max_aspect.max(aspect);
        max_skew_deg = max_skew_deg.max(skew);
    }
    (max_aspect, max_skew_deg)
}

fn validate_inputs(mesh: &Mesh, weights: Option<&[f64]>, opts: Options) -> Result<(), String> {
    if !opts.step.is_finite() || !(0.0..=1.0).contains(&opts.step) {
        return Err("step must be finite and in [0, 1]".into());
    }
    if !opts.max_aspect.is_finite() || opts.max_aspect < 1.0 {
        return Err("max_aspect must be finite and >= 1.0".into());
    }
    if !opts.corner_angle_deg.is_finite() || !(0.0..=180.0).contains(&opts.corner_angle_deg) {
        return Err("corner_angle_deg must be finite and in [0, 180]".into());
    }
    if let Some(cap) = opts.max_slide_m
        && (!cap.is_finite() || cap <= 0.0)
    {
        return Err("max_slide_m must be finite and positive".into());
    }
    if !opts.min_normal_dot.is_finite() || !(-1.0..=1.0).contains(&opts.min_normal_dot) {
        return Err("min_normal_dot must be finite and in [-1, 1]".into());
    }
    if !opts.gap.is_finite() || opts.gap < 0.0 {
        return Err("gap must be finite and non-negative".into());
    }
    if mesh.positions.iter().flatten().any(|c| !c.is_finite()) {
        return Err("mesh positions must be finite".into());
    }
    if let Some(ws) = weights {
        if ws.len() != mesh.positions.len() {
            return Err(format!(
                "weights length {} does not match mesh vertex count {}",
                ws.len(),
                mesh.positions.len()
            ));
        }
        if !ws.iter().all(|&w| w.is_finite() && (0.0..=1.0).contains(&w)) {
            return Err("weights must be finite and in [0, 1]".into());
        }
    }
    Ok(())
}

fn parse_slide_constraints(
    slides: &[SlideConstraint],
    lookup: &crate::Rows,
    twins: &[u32],
    used: &[bool],
) -> Result<(BTreeMap<usize, VertexConstraint>, Vec<CurvePolyline>), String> {
    let mut map = BTreeMap::new();
    let mut curves = Vec::new();
    for (idx, spec) in slides.iter().enumerate() {
        let (ids, constraint) = match spec {
            SlideConstraint::Plane { ids, origin, normal } => {
                let o = DVec3::from(*origin);
                let n_raw = DVec3::from(*normal);
                if !o.is_finite() || !n_raw.is_finite() {
                    return Err(format!("slides[{idx}] plane origin and normal must be finite"));
                }
                let n = n_raw
                    .try_normalize()
                    .ok_or_else(|| format!("slides[{idx}] plane normal must be nonzero"))?;
                (ids.as_slice(), VertexConstraint::PlaneSlide { origin: o, normal: n })
            }
            SlideConstraint::Curve { ids, points, closed } => {
                let curve = CurvePolyline::new(points, *closed).map_err(|e| format!("slides[{idx}]: {e}"))?;
                let curve_idx = curves.len();
                curves.push(curve);
                (ids.as_slice(), VertexConstraint::CurveSlide { curve_idx })
            }
        };
        let mut seen_local = BTreeSet::new();
        for &id in ids {
            let rows = lookup
                .get(&id)
                .ok_or_else(|| format!("slides[{idx}] references unknown point ID {id}"))?;
            let canon = twins[rows[0]] as usize;
            if !used[canon] {
                return Err(format!("slides[{idx}] point ID {id} is unused on the surface"));
            }
            if !seen_local.insert(canon) {
                return Err(format!("slides[{idx}] contains duplicate point ID {id}"));
            }
            if map.insert(canon, constraint).is_some() {
                return Err(format!("point ID {id} appears in multiple slide constraints"));
            }
        }
    }
    Ok((map, curves))
}

fn is_smooth_boundary_vertex(u: usize, topo: &PolygonTopology, orig_pos: &[DVec3]) -> bool {
    if topo.bdy_adj[u].len() != 2 {
        return false;
    }
    let b0 = topo.bdy_adj[u][0];
    let b1 = topo.bdy_adj[u][1];
    let Some(d0) = (orig_pos[b0] - orig_pos[u]).try_normalize() else {
        return false;
    };
    let Some(d1) = (orig_pos[b1] - orig_pos[u]).try_normalize() else {
        return false;
    };
    d0.dot(d1) <= BOUNDARY_CORNER_MAX_DOT
}

#[allow(clippy::too_many_arguments)]
fn build_constraints(
    twins: &[u32],
    used: &[bool],
    fixed_canon: &[bool],
    canon_w: &[f64],
    topo: &PolygonTopology,
    slide_map: &BTreeMap<usize, VertexConstraint>,
    features: &FeatureNetwork,
    orig_pos: &[DVec3],
    target: &RelaxTarget,
    boundary: BoundaryMode,
) -> (Vec<VertexConstraint>, Vec<f64>) {
    let mut constraints = vec![VertexConstraint::Fixed; twins.len()];
    let mut initial_s = vec![0.0_f64; twins.len()];
    for u in 0..twins.len() {
        if twins[u] as usize != u || !used[u] || fixed_canon[u] || canon_w[u] <= 0.0 || topo.poly_adj[u].is_empty() {
            continue;
        }
        if let Some(&role) = features.roles.get(&u) {
            match role {
                FeatureVertexRole::Pinned => {
                    constraints[u] = VertexConstraint::Fixed;
                    continue;
                }
                FeatureVertexRole::Slide {
                    curve_idx,
                    initial_s: s0,
                    plane,
                    s_range,
                } => {
                    constraints[u] = VertexConstraint::FeatureCurveSlide {
                        curve_idx,
                        plane,
                        s_range,
                    };
                    initial_s[u] = s0;
                    continue;
                }
                FeatureVertexRole::ExternalSlide => {}
            }
        }
        if let Some(&slide) = slide_map.get(&u) {
            constraints[u] = slide;
            continue;
        }
        if topo.is_boundary[u] {
            constraints[u] = match boundary {
                BoundaryMode::Fix => VertexConstraint::Fixed,
                BoundaryMode::Free => VertexConstraint::FreeSurface,
                BoundaryMode::Slide => {
                    if is_smooth_boundary_vertex(u, topo, orig_pos) {
                        let d_surf = target.closest_unconstrained_dist(orig_pos[u]);
                        let tol = TARGET_BDY_TOL_FACTOR.mul_add(topo.mean_edge_len[u], d_surf + TARGET_BDY_TOL_ABS);
                        let bound = target
                            .closest_boundary(orig_pos[u])
                            .is_some_and(|(_, d_bdy)| d_bdy <= tol);
                        VertexConstraint::BoundarySlide {
                            target_boundary_bound: bound,
                        }
                    } else {
                        VertexConstraint::Fixed
                    }
                }
            };
        } else {
            constraints[u] = VertexConstraint::FreeSurface;
        }
    }
    (constraints, initial_s)
}

fn compute_vertex_normals(positions: &[DVec3], canon_tris: &[[usize; 3]], prev: &[DVec3]) -> Vec<DVec3> {
    let mut sums = vec![DVec3::ZERO; positions.len()];
    for &[a, b, c] in canon_tris {
        let cross = (positions[b] - positions[a]).cross(positions[c] - positions[a]);
        sums[a] += cross;
        sums[b] += cross;
        sums[c] += cross;
    }
    sums.into_iter()
        .zip(prev)
        .map(|(s, &fallback)| s.try_normalize().unwrap_or(fallback))
        .collect()
}

fn mean_neighbors(positions: &[DVec3], neighbors: &[usize]) -> DVec3 {
    let sum = neighbors.iter().fold(DVec3::ZERO, |acc, &v| acc + positions[v]);
    let count = u32::try_from(neighbors.len()).unwrap_or(u32::MAX);
    sum / f64::from(count)
}

fn intersect_plane_and_target(q: DVec3, origin: DVec3, plane_n: DVec3, hit_pt: DVec3, hit_n: DVec3) -> DVec3 {
    let c = plane_n.dot(hit_n);
    let raw = if c.abs() < PLANE_PARALLEL_DOT {
        let det = c.mul_add(-c, 1.0);
        let r_p = (origin - q).dot(plane_n);
        let r_h = (hit_pt - q).dot(hit_n);
        let alpha = c.mul_add(-r_h, r_p) / det;
        let beta = c.mul_add(-r_p, r_h) / det;
        q + plane_n * alpha + hit_n * beta
    } else {
        hit_pt
    };
    raw - plane_n * (raw - origin).dot(plane_n)
}

struct RelaxContext<'a> {
    pairs: &'a [(usize, usize)],
    orig_pos: &'a [DVec3],
    initial_s: &'a [f64],
    canon_w: &'a [f64],
    stiffness: Option<&'a [f32]>,
    topo: &'a PolygonTopology,
    constraints: &'a [VertexConstraint],
    curves: &'a [CurvePolyline],
    feature_curves: &'a [FeatureCurve],
    curve_adj: &'a [Vec<usize>],
    target: &'a RelaxTarget,
    base_dist: &'a [f64],
    tmop: Option<TmopTargets>,
    opts: Options,
}

impl RelaxContext<'_> {
    fn project_onto_manifold(
        &self,
        constraint: VertexConstraint,
        q: DVec3,
        n_src: DVec3,
        search_r: f64,
    ) -> Option<DVec3> {
        match constraint {
            VertexConstraint::Fixed | VertexConstraint::FeatureCurveSlide { .. } => Some(q),
            VertexConstraint::CurveSlide { curve_idx } => Some(self.curves[curve_idx].closest(q).0),
            VertexConstraint::BoundarySlide {
                target_boundary_bound: true,
            } => self
                .target
                .closest_boundary(q)
                .filter(|&(_, dist)| dist <= search_r)
                .map(|(pt, _)| pt),
            VertexConstraint::FreeSurface
            | VertexConstraint::BoundarySlide {
                target_boundary_bound: false,
            } => self
                .target
                .project_surface(q, n_src, self.opts.min_normal_dot, search_r)
                .map(|(pt, _)| pt),
            VertexConstraint::PlaneSlide { origin, normal } => self
                .target
                .project_surface(q, n_src, self.opts.min_normal_dot, search_r)
                .map(|(hit_pt, hit_n)| intersect_plane_and_target(q, origin, normal, hit_pt, hit_n)),
        }
    }

    fn clamp_max_slide(&self, u: usize, cur: DVec3, cand: DVec3, n_src: DVec3, search_r: f64) -> DVec3 {
        let Some(cap) = self.opts.max_slide_m else {
            return cand;
        };
        let orig = self.orig_pos[u];
        let disp = cand - orig;
        let len = disp.length();
        if len <= cap {
            return cand;
        }
        let constraint = self.constraints[u];
        let clamped = orig + disp * (cap / len);
        let clamp_r = search_r.max(cur.distance(cand).mul_add(2.0, cap));
        if let Some(proj) = self.project_onto_manifold(constraint, clamped, n_src, clamp_r)
            && proj.distance(orig) <= cap + CLAMP_TOL_M
        {
            return proj;
        }
        // Binary search along cur -> cand, projecting onto the active manifold so clamped vertices
        // stay on-surface (or on-curve / plane-surface intersection) within cap.
        let mut lo = 0.0_f64;
        let mut hi = 1.0_f64;
        let mut best = cur;
        for _ in 0..CLAMP_BISECT_ITERS {
            let mid = f64::midpoint(lo, hi);
            if let Some(p_mid) = self.project_onto_manifold(constraint, cur.lerp(cand, mid), n_src, clamp_r)
                && p_mid.distance(orig) <= cap + CLAMP_TOL_M
            {
                best = p_mid;
                lo = mid;
            } else {
                hi = mid;
            }
        }
        best
    }

    fn project_step_to_constraint(
        &self,
        u: usize,
        delta: DVec3,
        cur_pos: &[DVec3],
        cur_s: &[f64],
        normals: &[DVec3],
    ) -> DVec3 {
        match self.constraints[u] {
            VertexConstraint::Fixed => DVec3::ZERO,
            VertexConstraint::FreeSurface => {
                let n = normals[u];
                delta - n * delta.dot(n)
            }
            VertexConstraint::PlaneSlide { normal: plane_n, .. } => {
                normals[u].cross(plane_n).try_normalize().map_or_else(
                    || delta - plane_n * delta.dot(plane_n),
                    |line_dir| line_dir * delta.dot(line_dir),
                )
            }
            VertexConstraint::CurveSlide { curve_idx } => {
                let (_, tangent) = self.curves[curve_idx].closest(cur_pos[u]);
                tangent * delta.dot(tangent)
            }
            VertexConstraint::FeatureCurveSlide { curve_idx, .. } => {
                let (_, tangent) = self.feature_curves[curve_idx].eval_at_s(cur_s[u]);
                tangent * delta.dot(tangent)
            }
            VertexConstraint::BoundarySlide { .. } => {
                let b0 = self.topo.bdy_adj[u][0];
                let b1 = self.topo.bdy_adj[u][1];
                (cur_pos[b1] - cur_pos[b0])
                    .try_normalize()
                    .map_or(DVec3::ZERO, |tangent| tangent * delta.dot(tangent))
            }
        }
    }

    fn compute_step_dirs(&self, cur_pos: &[DVec3], cur_s: &[f64], normals: &[DVec3]) -> Vec<DVec3> {
        let n = cur_pos.len();
        if let Some(tmop) = &self.tmop {
            return tmop.compute_projected_deltas(cur_pos, normals, &self.topo.max_edge_len, |u, raw| {
                self.project_step_to_constraint(u, raw, cur_pos, cur_s, normals)
            });
        }
        (0..n)
            .map(|u| self.tangential_delta(u, cur_pos, cur_s, normals))
            .collect()
    }

    fn tangential_delta(&self, u: usize, cur_pos: &[DVec3], cur_s: &[f64], normals: &[DVec3]) -> DVec3 {
        let p = cur_pos[u];
        match self.constraints[u] {
            VertexConstraint::Fixed => DVec3::ZERO,
            VertexConstraint::FreeSurface => {
                let delta = mean_neighbors(cur_pos, &self.topo.poly_adj[u]) - p;
                let n = normals[u];
                delta - n * delta.dot(n)
            }
            VertexConstraint::PlaneSlide { normal: plane_n, .. } => {
                let delta = mean_neighbors(cur_pos, &self.topo.poly_adj[u]) - p;
                normals[u].cross(plane_n).try_normalize().map_or_else(
                    || delta - plane_n * delta.dot(plane_n),
                    |line_dir| line_dir * delta.dot(line_dir),
                )
            }
            VertexConstraint::CurveSlide { curve_idx } => {
                let neighbors = if self.curve_adj[u].len() == 2 {
                    &self.curve_adj[u]
                } else {
                    &self.topo.poly_adj[u]
                };
                let delta = mean_neighbors(cur_pos, neighbors) - p;
                let (_, tangent) = self.curves[curve_idx].closest(p);
                tangent * delta.dot(tangent)
            }
            VertexConstraint::FeatureCurveSlide { curve_idx, .. } => {
                let delta = mean_neighbors(cur_pos, &self.topo.poly_adj[u]) - p;
                let (_, tangent) = self.feature_curves[curve_idx].eval_at_s(cur_s[u]);
                tangent * delta.dot(tangent)
            }
            VertexConstraint::BoundarySlide { .. } => {
                let b0 = self.topo.bdy_adj[u][0];
                let b1 = self.topo.bdy_adj[u][1];
                let Some(tangent) = (cur_pos[b1] - cur_pos[b0]).try_normalize() else {
                    return DVec3::ZERO;
                };
                let delta = (cur_pos[b0] + cur_pos[b1]) * 0.5 - p;
                tangent * delta.dot(tangent)
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn project_candidate(
        &self,
        u: usize,
        cur_p: DVec3,
        cur_s: f64,
        delta_tan: DVec3,
        n_src: DVec3,
        alpha: f64,
    ) -> (DVec3, f64, bool) {
        let constraint = self.constraints[u];
        let step_scale = self.opts.step * self.canon_w[u];
        // Dampen the projected step once. Feature curves advance directly in arc length.
        let compliance = self.stiffness.map_or(1., |s| 1. - f64::from(s[u]));
        let w = self.canon_w[u] * compliance;
        let max_base = self.base_dist[u]
            .mul_add(2.0, self.topo.mean_edge_len[u])
            .max(SEARCH_MIN_M);

        match constraint {
            VertexConstraint::Fixed => (cur_p, cur_s, false),
            VertexConstraint::FeatureCurveSlide {
                curve_idx,
                plane,
                s_range,
            } => {
                let curve = &self.feature_curves[curve_idx];
                let (_, tangent) = curve.eval_at_s(cur_s);
                let delta_s = delta_tan.dot(tangent) * (alpha * step_scale * compliance);
                let (cand, next_s) =
                    curve.advance(cur_s, delta_s, self.orig_pos[u], plane, s_range, self.opts.max_slide_m);
                (cand, next_s, false)
            }
            VertexConstraint::CurveSlide { curve_idx } => {
                let q = cur_p + delta_tan * (alpha * step_scale);
                let (proj, _) = self.curves[curve_idx].closest(q);
                let cand = if w < 1.0 {
                    let (blended, _) = self.curves[curve_idx].closest(cur_p.lerp(proj, w));
                    blended
                } else {
                    proj
                };
                let clamped = self.clamp_max_slide(u, cur_p, cand, n_src, max_base);
                (clamped, cur_s, false)
            }
            VertexConstraint::BoundarySlide {
                target_boundary_bound: true,
            } => {
                let q = cur_p + delta_tan * (alpha * step_scale);
                let search_r = q.distance(cur_p).mul_add(2.0, max_base).max(SEARCH_MIN_M);
                let Some((bdy_pt, dist)) = self.target.closest_boundary(q) else {
                    return (cur_p, cur_s, false);
                };
                if dist > search_r {
                    return (cur_p, cur_s, false);
                }
                let cand = if w < 1.0 { cur_p.lerp(bdy_pt, w) } else { bdy_pt };
                let clamped = self.clamp_max_slide(u, cur_p, cand, n_src, search_r);
                (clamped, cur_s, false)
            }
            VertexConstraint::FreeSurface
            | VertexConstraint::BoundarySlide {
                target_boundary_bound: false,
            }
            | VertexConstraint::PlaneSlide { .. } => {
                let mut cur_alpha = alpha;
                for attempt in 0..=MAX_NORMAL_BACKTRACKS {
                    let q = cur_p + delta_tan * (cur_alpha * step_scale);
                    let search_r = q.distance(cur_p).mul_add(2.0, max_base).max(SEARCH_MIN_M);
                    if let Some((hit_pt, hit_n)) =
                        self.target
                            .project_surface(q, n_src, self.opts.min_normal_dot, search_r)
                    {
                        let projected = match constraint {
                            VertexConstraint::PlaneSlide { origin, normal } => {
                                intersect_plane_and_target(q, origin, normal, hit_pt, hit_n)
                            }
                            _ => hit_pt,
                        };
                        let cand = if w < 1.0 {
                            let blended = cur_p.lerp(projected, w);
                            if let VertexConstraint::PlaneSlide { origin, normal } = constraint {
                                blended - normal * (blended - origin).dot(normal)
                            } else {
                                blended
                            }
                        } else {
                            projected
                        };
                        let clamped = self.clamp_max_slide(u, cur_p, cand, n_src, search_r);
                        return (clamped, cur_s, attempt > 0);
                    }
                    cur_alpha *= 0.5;
                }
                (cur_p, cur_s, true)
            }
        }
    }
}

fn triangle_folded(old_pos: &[DVec3], new_pos: &[DVec3], [a, b, c]: [usize; 3]) -> bool {
    if old_pos[a] == new_pos[a] && old_pos[b] == new_pos[b] && old_pos[c] == new_pos[c] {
        return false;
    }
    let n_old = (old_pos[b] - old_pos[a]).cross(old_pos[c] - old_pos[a]);
    let area_old = n_old.length();
    if area_old <= AREA_EPS {
        return false;
    }
    let n_new = (new_pos[b] - new_pos[a]).cross(new_pos[c] - new_pos[a]);
    let area_new = n_new.length();
    area_new <= area_old * MIN_STEP_AREA_RATIO || n_old.dot(n_new) <= 0.0
}

fn mark_folded_vertices(
    ctx: &RelaxContext<'_>,
    cur_pos: &[DVec3],
    proposed: &[DVec3],
    only_moved: bool,
    offending: &mut [bool],
) -> bool {
    offending.fill(false);
    let mut any_bad = false;
    for &tri in &ctx.topo.canon_tris {
        if triangle_folded(cur_pos, proposed, tri) {
            any_bad = true;
            for v in tri {
                if !ctx.constraints[v].is_fixed() && (!only_moved || proposed[v] != cur_pos[v]) {
                    offending[v] = true;
                }
            }
        }
    }
    if any_bad {
        for &(a, b) in ctx.pairs {
            offending[a] |= offending[b];
            offending[b] = offending[a];
        }
    }
    any_bad
}

fn mirror_positions(pairs: &[(usize, usize)], positions: &mut [DVec3]) {
    for &(a, b) in pairs {
        let p = (positions[a] + positions[b].with_x(-positions[b].x)) * 0.5;
        positions[a] = p;
        positions[b] = p.with_x(-p.x);
    }
}

#[allow(clippy::too_many_arguments)]
fn guard_step_folds(
    ctx: &RelaxContext<'_>,
    cur_pos: &[DVec3],
    cur_s: &[f64],
    step_dirs: &[DVec3],
    normals: &[DVec3],
    proposed: &mut [DVec3],
    proposed_s: &mut [f64],
) -> usize {
    let n = cur_pos.len();
    let mut alphas = vec![1.0_f64; n];
    let mut offending = vec![false; n];
    let mut rejections = 0_usize;

    mirror_positions(ctx.pairs, proposed);
    for _ in 0..MAX_FOLD_BACKTRACKS {
        if !mark_folded_vertices(ctx, cur_pos, proposed, false, &mut offending) {
            return rejections;
        }
        for (u, &bad) in offending.iter().enumerate() {
            if bad {
                alphas[u] *= 0.5;
                let (cand, next_s, _) =
                    ctx.project_candidate(u, cur_pos[u], cur_s[u], step_dirs[u], normals[u], alphas[u]);
                proposed[u] = cand;
                proposed_s[u] = next_s;
            }
        }
        mirror_positions(ctx.pairs, proposed);
    }

    // Monotonic fixed-point rollback cascade: reverting an offending vertex can fold an adjacent
    // triangle whose other vertices moved, so repeat until no triangle is folded (<= |V| passes).
    while mark_folded_vertices(ctx, cur_pos, proposed, true, &mut offending) {
        let mut any_reverted = false;
        for (u, &bad) in offending.iter().enumerate() {
            if bad {
                proposed[u] = cur_pos[u];
                proposed_s[u] = cur_s[u];
                rejections += 1;
                any_reverted = true;
            }
        }
        if !any_reverted {
            break;
        }
    }
    rejections
}

struct SolveStats {
    iterations_run: usize,
    normal_guard_rejections: usize,
    fold_guard_rejections: usize,
}

fn run_relax_iterations(ctx: &RelaxContext<'_>) -> (Vec<DVec3>, SolveStats) {
    let n = ctx.orig_pos.len();
    let mut cur_pos = ctx.orig_pos.to_vec();
    mirror_positions(ctx.pairs, &mut cur_pos);
    let mut cur_s = ctx.initial_s.to_vec();
    let mut proposed = cur_pos.clone();
    let mut proposed_s = cur_s.clone();
    let mut normals = vec![DVec3::Y; n];
    let mut iterations_run = 0_usize;
    let mut normal_guard_rejections = 0_usize;
    let mut fold_guard_rejections = 0_usize;

    for _ in 0..ctx.opts.iterations {
        normals = compute_vertex_normals(&cur_pos, &ctx.topo.canon_tris, &normals);
        let step_dirs = ctx.compute_step_dirs(&cur_pos, &cur_s, &normals);

        for u in 0..n {
            if ctx.constraints[u].is_fixed() {
                proposed[u] = cur_pos[u];
                proposed_s[u] = cur_s[u];
                continue;
            }
            let (cand, next_s, rejected) =
                ctx.project_candidate(u, cur_pos[u], cur_s[u], step_dirs[u], normals[u], 1.0);
            if rejected {
                normal_guard_rejections += 1;
            }
            proposed[u] = cand;
            proposed_s[u] = next_s;
        }

        fold_guard_rejections += guard_step_folds(
            ctx,
            &cur_pos,
            &cur_s,
            &step_dirs,
            &normals,
            &mut proposed,
            &mut proposed_s,
        );

        let mut max_step = 0.0_f64;
        for (cur, &next) in cur_pos.iter_mut().zip(&proposed) {
            max_step = max_step.max(cur.distance(next));
            *cur = next;
        }
        cur_s.copy_from_slice(&proposed_s);
        iterations_run += 1;
        if max_step < CONVERGENCE_M {
            break;
        }
    }

    (
        cur_pos,
        SolveStats {
            iterations_run,
            normal_guard_rejections,
            fold_guard_rejections,
        },
    )
}

fn target_errors(out_pos: &[DVec3], constraints: &[VertexConstraint], target: &RelaxTarget) -> (f64, f64) {
    let mut max_err = 0.0_f64;
    let mut sum_err = 0.0_f64;
    let mut count = 0_u32;
    for (u, &c) in constraints.iter().enumerate() {
        if matches!(
            c,
            VertexConstraint::FreeSurface
                | VertexConstraint::PlaneSlide { .. }
                | VertexConstraint::BoundarySlide { .. }
        ) {
            let err = target.closest_unconstrained_dist(out_pos[u]);
            max_err = max_err.max(err);
            sum_err += err;
            count += 1;
        }
    }
    let mean_err = if count > 0 { sum_err / f64::from(count) } else { 0.0 };
    (max_err, mean_err)
}

fn empty_report(cv: f64, quad: (f64, f64), target_err: (f64, f64), feature_counts: (usize, usize)) -> RelaxReport {
    RelaxReport {
        iterations_run: 0,
        moved: 0,
        peak_move_m: 0.0,
        mean_move_m: 0.0,
        max_target_error_m: target_err.0,
        mean_target_error_m: target_err.1,
        edge_length_cv_before: cv,
        edge_length_cv_after: cv,
        quad_aspect_max_before: quad.0,
        quad_aspect_max_after: quad.0,
        quad_skew_max_deg_before: quad.1,
        quad_skew_max_deg_after: quad.1,
        feature_vertices_sliding: feature_counts.0,
        feature_vertices_pinned: feature_counts.1,
        feature_max_curve_deviation_m: 0.0,
        normal_guard_rejections: 0,
        fold_guard_rejections: 0,
        folds: MeshFolds::default(),
        unclosed: Vec::new(),
        warnings: Vec::new(),
    }
}

struct ShiftSummary {
    shifts: Vec<[f32; 3]>,
    frozen_row: Vec<bool>,
    moved: usize,
    peak_move_m: f64,
    mean_move_m: f64,
}

fn build_relax_shifts(
    mesh: &Mesh,
    twins: &[u32],
    constraints: &[VertexConstraint],
    orig_pos: &[DVec3],
    final_pos: &[DVec3],
) -> ShiftSummary {
    let frozen_row: Vec<bool> = twins.iter().map(|&t| constraints[t as usize].is_fixed()).collect();
    let keys = mesh.point_keys();
    let mut moved_ids = BTreeSet::new();
    let mut peak_move_m = 0.0_f64;
    let mut sum_move_m = 0.0_f64;
    let mut moved_canon = 0_u32;
    let shifts: Vec<[f32; 3]> = twins
        .iter()
        .zip(&frozen_row)
        .zip(keys.iter())
        .map(|((&t, &is_frozen), &key)| {
            if is_frozen {
                return [0.0; 3];
            }
            let delta = final_pos[t as usize] - orig_pos[t as usize];
            let arr = delta.as_vec3().to_array();
            if arr.iter().any(|&c| c.to_bits() != 0) && moved_ids.insert(key) {
                let len = Vec3::from(arr).as_dvec3().length();
                peak_move_m = peak_move_m.max(len);
                sum_move_m += len;
                moved_canon += 1;
            }
            arr
        })
        .collect();
    let mean_move_m = if moved_canon > 0 {
        sum_move_m / f64::from(moved_canon)
    } else {
        0.0
    };
    ShiftSummary {
        shifts,
        frozen_row,
        moved: moved_ids.len(),
        peak_move_m,
        mean_move_m,
    }
}

fn build_curve_adjacency(
    orig_pos: &[DVec3],
    topo: &PolygonTopology,
    constraints: &[VertexConstraint],
    curves: &[CurvePolyline],
) -> Vec<Vec<usize>> {
    let mut curve_adj = vec![Vec::new(); orig_pos.len()];
    for (u, &constraint) in constraints.iter().enumerate() {
        let VertexConstraint::CurveSlide { curve_idx } = constraint else {
            continue;
        };
        let curve = &curves[curve_idx];
        let tol = CURVE_NEIGHBOR_TOL_FACTOR.mul_add(topo.mean_edge_len[u], CURVE_NEIGHBOR_TOL_ABS);
        for &v in &topo.poly_adj[u] {
            let same_curve =
                matches!(constraints[v], VertexConstraint::CurveSlide { curve_idx: idx } if idx == curve_idx);
            let fixed_on_curve = constraints[v].is_fixed() && curve.closest(orig_pos[v]).0.distance(orig_pos[v]) <= tol;
            if same_curve || fixed_on_curve {
                curve_adj[u].push(v);
            }
        }
    }
    curve_adj
}

fn build_tmop_targets(opts: Options, topo: &PolygonTopology, orig_pos: &[DVec3]) -> Option<TmopTargets> {
    match opts.mode {
        RelaxMode::Laplacian => None,
        RelaxMode::Equalize => Some(TmopTargets::build(
            &topo.quads,
            &topo.non_quad_polys,
            orig_pos,
            false,
            opts.max_aspect,
        )),
        RelaxMode::Isotropic => Some(TmopTargets::build(
            &topo.quads,
            &topo.non_quad_polys,
            orig_pos,
            true,
            opts.max_aspect,
        )),
    }
}

fn apply_relax_shifts(mesh: &Mesh, summary: &ShiftSummary, opts: Options) -> Result<(Mesh, MeshReport), String> {
    let mut working = mesh.clone();
    let saved_rest = (!opts.update_rest).then(|| working.attributes.remove("rest")).flatten();
    let (mut out, mesh_report): (Mesh, MeshReport) = displace_mesh_arrays(
        &working,
        &summary.shifts,
        opts.transport,
        opts.folds,
        opts.gap,
        FIELD_TOOLS,
    )
    .map_err(|e| e.to_string())?;
    restore_frozen_vertices(&mut out, mesh, &summary.frozen_row);
    if let Some(rest) = saved_rest {
        out.attributes.insert("rest".into(), rest);
    }
    Ok((out, mesh_report))
}

fn build_slide_hints(slide_map: &BTreeMap<usize, VertexConstraint>) -> BTreeMap<usize, SlideHint> {
    slide_map
        .iter()
        .filter_map(|(&u, &c)| match c {
            VertexConstraint::PlaneSlide { origin, normal } => Some((u, SlideHint::Plane { origin, normal })),
            VertexConstraint::CurveSlide { .. } => Some((u, SlideHint::ExternalCurve)),
            VertexConstraint::Fixed
            | VertexConstraint::FreeSurface
            | VertexConstraint::BoundarySlide { .. }
            | VertexConstraint::FeatureCurveSlide { .. } => None,
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn build_relax_report(
    stats: &SolveStats,
    summary: &ShiftSummary,
    mesh_report: MeshReport,
    orig_pos: &[DVec3],
    out_pos: &[DVec3],
    topo: &PolygonTopology,
    constraints: &[VertexConstraint],
    features: &FeatureNetwork,
    relax_target: &RelaxTarget,
    cv_before: f64,
    quad_before: (f64, f64),
) -> RelaxReport {
    let cv_after = edge_length_cv(out_pos, &topo.unique_edges);
    let (quad_aspect_max_after, quad_skew_max_deg_after) = quad_metrics(out_pos, &topo.quads);
    let (max_target_error_m, mean_target_error_m) = target_errors(out_pos, constraints, relax_target);
    let feature_max_curve_deviation_m = features.max_curve_deviation_m(orig_pos, out_pos);
    RelaxReport {
        iterations_run: stats.iterations_run,
        moved: summary.moved,
        peak_move_m: summary.peak_move_m,
        mean_move_m: summary.mean_move_m,
        max_target_error_m,
        mean_target_error_m,
        edge_length_cv_before: cv_before,
        edge_length_cv_after: cv_after,
        quad_aspect_max_before: quad_before.0,
        quad_aspect_max_after,
        quad_skew_max_deg_before: quad_before.1,
        quad_skew_max_deg_after,
        feature_vertices_sliding: features.sliding_count,
        feature_vertices_pinned: features.pinned_count,
        feature_max_curve_deviation_m,
        normal_guard_rejections: stats.normal_guard_rejections,
        fold_guard_rejections: stats.fold_guard_rejections,
        folds: mesh_report.folds,
        unclosed: mesh_report.unclosed,
        warnings: mesh_report.warnings,
    }
}

#[allow(clippy::too_many_arguments)]
fn build_feature_network(
    feature_edges: &[[u64; 2]],
    lookup: &crate::Rows,
    twins: &[u32],
    used: &[bool],
    fixed_canon: &[bool],
    canon_w: &[f64],
    topo: &PolygonTopology,
    slide_map: &BTreeMap<usize, VertexConstraint>,
    orig_pos: &[DVec3],
    opts: Options,
) -> Result<FeatureNetwork, String> {
    let slide_hints = build_slide_hints(slide_map);
    FeatureNetwork::build(
        feature_edges,
        &FeatureGraphInput {
            lookup,
            twins,
            used,
            fixed_canon,
            canon_w,
            unique_edges: &topo.unique_edges,
            is_boundary: &topo.is_boundary,
            bdy_adj: &topo.bdy_adj,
            boundary_mode: opts.boundary,
            slide_hints: &slide_hints,
            orig_pos,
            corner_angle_deg: opts.corner_angle_deg,
        },
    )
}

fn compute_base_dist(orig_pos: &[DVec3], constraints: &[VertexConstraint], target: &RelaxTarget) -> Vec<f64> {
    orig_pos
        .iter()
        .zip(constraints)
        .map(|(&p, c)| {
            if c.is_fixed() {
                0.0
            } else {
                target.closest_unconstrained_dist(p)
            }
        })
        .collect()
}

#[allow(clippy::too_many_arguments)]
fn solve_and_apply(
    mesh: &Mesh,
    pairs: &[(usize, usize)],
    twins: &[u32],
    orig_pos: &[DVec3],
    initial_s: &[f64],
    canon_w: &[f64],
    stiffness: Option<&[f32]>,
    topo: &PolygonTopology,
    constraints: &[VertexConstraint],
    curves: &[CurvePolyline],
    features: &FeatureNetwork,
    relax_target: &RelaxTarget,
    cv_before: f64,
    quad_before: (f64, f64),
    opts: Options,
) -> Result<(Mesh, RelaxReport), String> {
    let base_dist = compute_base_dist(orig_pos, constraints, relax_target);
    let curve_adj = build_curve_adjacency(orig_pos, topo, constraints, curves);
    let ctx = RelaxContext {
        pairs,
        orig_pos,
        initial_s,
        canon_w,
        stiffness,
        topo,
        constraints,
        curves,
        feature_curves: &features.curves,
        curve_adj: &curve_adj,
        target: relax_target,
        base_dist: &base_dist,
        tmop: build_tmop_targets(opts, topo, orig_pos),
        opts,
    };
    let (final_pos, stats) = run_relax_iterations(&ctx);
    let summary = build_relax_shifts(mesh, twins, constraints, orig_pos, &final_pos);
    let (mut out, mesh_report) = apply_relax_shifts(mesh, &summary, opts)?;
    // Adding a rounded f32 shift to almost mirrored inputs can round the two sides differently.
    if opts.mirror {
        let positions = std::sync::Arc::make_mut(&mut out.positions);
        for (row, &t) in twins.iter().enumerate() {
            if !summary.frozen_row[row] {
                positions[row] = final_pos[t as usize].as_vec3().to_array();
            }
        }
    }
    let out_pos: Vec<DVec3> = out.positions.iter().map(|&p| Vec3::from(p).as_dvec3()).collect();
    let report = build_relax_report(
        &stats,
        &summary,
        mesh_report,
        orig_pos,
        &out_pos,
        topo,
        constraints,
        features,
        relax_target,
        cv_before,
        quad_before,
    );
    Ok((out, report))
}

fn paired_rows(mesh: &Mesh, twins: &[u32], mut stiffness: Option<&mut [f32]>) -> Result<Vec<(usize, usize)>, String> {
    let mut pairs = kata_lib::subd::mirror_pairs(mesh)?;
    for (i, j) in &mut pairs {
        *i = twins[*i] as usize;
        *j = twins[*j] as usize;
        if let Some(field) = &mut stiffness {
            field[*i] = field[*i].max(field[*j]);
            field[*j] = field[*i];
        }
    }
    Ok(pairs)
}

fn share_pins(
    pairs: &[(usize, usize)],
    constraints: &mut [VertexConstraint],
    orig_pos: &[DVec3],
    ids: &[u64],
) -> Result<(), String> {
    for &(a, b) in pairs {
        if constraints[a].is_fixed() || constraints[b].is_fixed() {
            if orig_pos[a] != orig_pos[b].with_x(-orig_pos[b].x) {
                return Err(format!(
                    "mirror needs exact symmetry at pinned points {} and {}; symmetrize before pinning",
                    ids[a], ids[b]
                ));
            }
            constraints[a] = VertexConstraint::Fixed;
            constraints[b] = VertexConstraint::Fixed;
        }
    }
    Ok(())
}

/// Connectivity-preserving tangential on-surface relaxation of `mesh` onto `target`.
#[allow(clippy::too_many_arguments)]
pub fn relax(
    mesh: &Mesh,
    target: &Mesh,
    target_region: Option<&str>,
    fixed_ids: &[u64],
    slides: &[SlideConstraint],
    feature_edges: &[[u64; 2]],
    weights: Option<&[f64]>,
    opts: Options,
) -> Result<(Mesh, RelaxReport), String> {
    validate_inputs(mesh, weights, opts)?;
    let relax_target = RelaxTarget::new(target, target_region)?;
    if mesh.positions.is_empty() || mesh.indices.is_empty() {
        if !feature_edges.is_empty() {
            return Err("feature_edges cannot be used on an empty mesh".into());
        }
        return Ok((mesh.clone(), empty_report(0.0, (0.0, 0.0), (0.0, 0.0), (0, 0))));
    }

    let lookup = rows_by_id(mesh);
    let (twins, fixed_canon) = labels(fixed_ids, mesh, &lookup)?;
    let used = referenced(mesh);
    let orig_pos: Vec<DVec3> = mesh.positions.iter().map(|&p| Vec3::from(p).as_dvec3()).collect();
    let topo = PolygonTopology::build(mesh, &twins, &orig_pos);
    let cv_before = edge_length_cv(&orig_pos, &topo.unique_edges);
    let quad_before = quad_metrics(&orig_pos, &topo.quads);
    let mut canon_w = canonical_weights(&twins, weights);
    let mut stiffness = mesh.stiffness();
    let pairs = if opts.mirror {
        paired_rows(
            mesh,
            &twins,
            stiffness.as_mut().map(|field| field.to_mut().as_mut_slice()),
        )?
    } else {
        Vec::new()
    };
    if let Some(field) = stiffness.as_deref() {
        for (w, &s) in canon_w.iter_mut().zip(field) {
            if s >= 1. {
                *w = 0.;
            }
        }
    }
    let (slide_map, curves) = parse_slide_constraints(slides, &lookup, &twins, &used)?;
    let features = build_feature_network(
        feature_edges,
        &lookup,
        &twins,
        &used,
        &fixed_canon,
        &canon_w,
        &topo,
        &slide_map,
        &orig_pos,
        opts,
    )?;
    let (mut constraints, initial_s) = build_constraints(
        &twins,
        &used,
        &fixed_canon,
        &canon_w,
        &topo,
        &slide_map,
        &features,
        &orig_pos,
        &relax_target,
        opts.boundary,
    );

    share_pins(&pairs, &mut constraints, &orig_pos, &mesh.point_keys())?;
    if opts.iterations == 0 || opts.step == 0.0 || constraints.iter().all(|c| c.is_fixed()) {
        let target_err = target_errors(&orig_pos, &constraints, &relax_target);
        let counts = (features.sliding_count, features.pinned_count);
        return Ok((mesh.clone(), empty_report(cv_before, quad_before, target_err, counts)));
    }

    solve_and_apply(
        mesh,
        &pairs,
        &twins,
        &orig_pos,
        &initial_s,
        &canon_w,
        stiffness.as_deref(),
        &topo,
        &constraints,
        &curves,
        &features,
        &relax_target,
        cv_before,
        quad_before,
        opts,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use kata_kernel::field::DEFAULT_GAP;
    use kata_model::{Attribute, Carry, Level, Morph, Values};

    fn quad_grid_mesh(xs: &[f64], ys: &[f64], z_fn: impl Fn(f64, f64) -> f64) -> Mesh {
        let nx = xs.len();
        let ny = ys.len();
        let mut positions = Vec::with_capacity(nx * ny);
        for &y in ys {
            for &x in xs {
                positions.push(DVec3::new(x, y, z_fn(x, y)).as_vec3().to_array());
            }
        }
        let mut indices = Vec::new();
        let mut polygon_sizes = Vec::new();
        for r in 0..(ny - 1) {
            for c in 0..(nx - 1) {
                let i00 = u32::try_from(r * nx + c).expect("i00");
                let i10 = i00 + 1;
                let i11 = u32::try_from((r + 1) * nx + c + 1).expect("i11");
                let i01 = i11 - 1;
                indices.push([i00, i10, i11]);
                indices.push([i00, i11, i01]);
                polygon_sizes.push(4);
            }
        }
        let n = positions.len();
        Mesh {
            point_ids: Some((100..).take(n).collect()),
            face_ids: Some((500..).take(polygon_sizes.len()).collect()),
            positions: positions.into(),
            indices: indices.into(),
            polygon_sizes: Some(polygon_sizes.into()),
            normals: Some(vec![[0.0, 0.0, 1.0]; n].into()),
            ..Mesh::default()
        }
    }

    fn default_opts() -> Options {
        Options {
            iterations: 25,
            step: 0.4,
            mode: RelaxMode::Laplacian,
            mirror: false,
            max_aspect: 3.5,
            corner_angle_deg: 45.0,
            boundary: BoundaryMode::Fix,
            max_slide_m: None,
            min_normal_dot: 0.2,
            transport: Transport::Surface,
            update_rest: true,
            folds: Policy::default(),
            gap: DEFAULT_GAP,
        }
    }

    fn dome_mesh(nx: usize, ny: usize, radius: f64, bunched: bool) -> Mesh {
        let half_span = radius * 0.62;
        let grid_vals: Vec<f64> = (0..nx)
            .map(|i| {
                let t = f64::from(u32::try_from(i).expect("i")) / f64::from(u32::try_from(nx - 1).expect("nx"));
                t.mul_add(2.0, -1.0) * half_span
            })
            .collect();
        let grid_y: Vec<f64> = (0..ny)
            .map(|i| {
                let t = f64::from(u32::try_from(i).expect("i")) / f64::from(u32::try_from(ny - 1).expect("ny"));
                t.mul_add(2.0, -1.0) * half_span
            })
            .collect();
        let mut mesh = quad_grid_mesh(&grid_vals, &grid_y, |x, y| {
            x.mul_add(-x, y.mul_add(-y, radius * radius)).max(0.0).sqrt()
        });
        if bunched {
            let mut pos = mesh.positions.to_vec();
            for r in 1..(ny - 1) {
                let ty = f64::from(u32::try_from(r).expect("r")) / f64::from(u32::try_from(ny - 1).expect("ny"));
                let sy = (std::f64::consts::PI * ty).sin();
                for c in 1..(nx - 1) {
                    let tx = f64::from(u32::try_from(c).expect("c")) / f64::from(u32::try_from(nx - 1).expect("nx"));
                    let sx = (std::f64::consts::PI * tx).sin();
                    let bx = 0.26_f64.mul_add(-(sx * sy), tx);
                    let by = 0.26_f64.mul_add(-(sy * sx), ty);
                    let x = bx.mul_add(2.0, -1.0) * half_span;
                    let y = by.mul_add(2.0, -1.0) * half_span;
                    let z = x.mul_add(-x, y.mul_add(-y, radius * radius)).max(0.0).sqrt();
                    pos[r * nx + c] = DVec3::new(x, y, z).as_vec3().to_array();
                }
            }
            mesh.positions = pos.into();
        }
        mesh
    }

    #[test]
    fn curved_dome_reduces_bunching_without_tip_amputation() {
        let radius = 0.20;
        let target = dome_mesh(25, 25, radius, false);
        let bunched = dome_mesh(11, 11, radius, true);

        let opts = Options {
            iterations: 40,
            ..default_opts()
        };
        let (out, report) = relax(&bunched, &target, None, &[], &[], &[], None, opts).expect("relax");
        assert!(report.moved > 0);
        assert!(
            report.edge_length_cv_after < report.edge_length_cv_before * 0.65,
            "cv {} -> {}",
            report.edge_length_cv_before,
            report.edge_length_cv_after
        );
        assert!(
            report.max_target_error_m < 1e-3,
            "max err {}",
            report.max_target_error_m
        );
        assert_eq!(report.folds.inverted, 0);

        // Tip stays anchored near radius (zero dome amputation).
        let max_z = out.positions.iter().map(|p| f64::from(p[2])).fold(0.0_f64, f64::max);
        assert!((max_z - radius).abs() < 3e-3, "dome tip dropped to {max_z} vs {radius}");
    }

    #[test]
    fn plane_slide_keeps_midline_exact_while_relaxing_along_plane() {
        let xs_t = [-0.2, -0.1, 0.0, 0.1, 0.2];
        let ys_t = [0.0, 0.1, 0.2, 0.3, 0.4];
        let arch = |x: f64, _: f64| {
            let u = x / 0.25;
            0.1 * u.mul_add(-u, 1.0)
        };
        let target = quad_grid_mesh(&xs_t, &ys_t, arch);
        // Bunched along Y while symmetric across X=0.
        let xs = [-0.2, -0.1, 0.0, 0.1, 0.2];
        let ys = [0.0, 0.02, 0.06, 0.15, 0.4];
        let src = quad_grid_mesh(&xs, &ys, arch);
        let keys = src.point_keys();
        // Middle column (col=2, x=0) rows 1..4 are interior midline vertices.
        let midline_ids: Vec<u64> = (1..4).map(|r| keys[r * 5 + 2]).collect();
        let slides = vec![SlideConstraint::Plane {
            ids: midline_ids,
            origin: [0.0, 0.0, 0.0],
            normal: [1.0, 0.0, 0.0],
        }];

        let (out, report) = relax(&src, &target, None, &[], &slides, &[], None, default_opts()).expect("relax");
        assert!(report.edge_length_cv_after < report.edge_length_cv_before);
        for r in 1..4 {
            let idx = r * 5 + 2;
            assert!(
                out.positions[idx][0].abs() < 1e-6,
                "x drifted to {}",
                out.positions[idx][0]
            );
            assert!((out.positions[idx][1] - src.positions[idx][1]).abs() > 1e-3);
        }
    }

    #[test]
    fn curve_slide_stays_on_curve_and_equalizes_spacing() {
        let target = quad_grid_mesh(&[-0.5, 0.5], &[-0.5, 0.5], |_, _| 0.0);
        // 5x3 quad strip whose bottom row (r=0) lies on a circular arc in XY, bunched to the left.
        let angles_bunched = [0.0_f64, 0.08, 0.20, 0.45, std::f64::consts::FRAC_PI_2];
        let radii = [0.3, 0.4, 0.5];
        let nx = angles_bunched.len();
        let ny = radii.len();
        let mut positions = Vec::new();
        for &rad in &radii {
            for &a in &angles_bunched {
                positions.push(DVec3::new(rad * a.cos(), rad * a.sin(), 0.0).as_vec3().to_array());
            }
        }
        let mut indices = Vec::new();
        let mut polygon_sizes = Vec::new();
        for r in 0..(ny - 1) {
            for c in 0..(nx - 1) {
                let i00 = u32::try_from(r * nx + c).expect("i00");
                let i10 = i00 + 1;
                let i11 = u32::try_from((r + 1) * nx + c + 1).expect("i11");
                let i01 = i11 - 1;
                indices.push([i00, i10, i11]);
                indices.push([i00, i11, i01]);
                polygon_sizes.push(4);
            }
        }
        let src = Mesh {
            point_ids: Some((0..).take(positions.len()).collect()),
            face_ids: Some((0..).take(polygon_sizes.len()).collect()),
            positions: positions.into(),
            indices: indices.into(),
            polygon_sizes: Some(polygon_sizes.into()),
            ..Mesh::default()
        };
        let curve_pts: Vec<[f64; 3]> = (0..=64)
            .map(|i| {
                let a = std::f64::consts::FRAC_PI_2 * f64::from(i) / 64.0;
                [0.3 * a.cos(), 0.3 * a.sin(), 0.0]
            })
            .collect();
        // Pin arc endpoints (0 and 4), slide interior arc vertices (1, 2, 3) along the arc.
        let slides = vec![SlideConstraint::Curve {
            ids: vec![1, 2, 3],
            points: curve_pts,
            closed: false,
        }];
        let (out, _) = relax(&src, &target, None, &[0, 4], &slides, &[], None, default_opts()).expect("relax");
        let angles_out: Vec<f64> = (0..5)
            .map(|i| f64::from(out.positions[i][1]).atan2(f64::from(out.positions[i][0])))
            .collect();
        for i in 1..4 {
            let r = DVec3::new(f64::from(out.positions[i][0]), f64::from(out.positions[i][1]), 0.0).length();
            assert!((r - 0.3).abs() < 5e-4, "radius drifted to {r}");
        }
        let spread_before = (angles_bunched[4] - angles_bunched[3]) - (angles_bunched[1] - angles_bunched[0]);
        let spread_after = (angles_out[4] - angles_out[3]).abs() - (angles_out[1] - angles_out[0]).abs();
        assert!(spread_after.abs() < spread_before * 0.5);
    }

    #[test]
    fn normal_guard_prevents_thin_slab_opposite_side_snap_and_fixed_stays_bit_exact() {
        // Thin double-sided slab target: top at z=+0.002 (+Z), bottom at z=-0.002 (-Z).
        let target = Mesh {
            positions: [
                [-1.0, -1.0, 0.002],
                [1.0, -1.0, 0.002],
                [1.0, 1.0, 0.002],
                [-1.0, 1.0, 0.002],
                [-1.0, -1.0, -0.002],
                [1.0, -1.0, -0.002],
                [1.0, 1.0, -0.002],
                [-1.0, 1.0, -0.002],
            ]
            .into(),
            indices: [[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6]].into(),
            ..Mesh::default()
        };
        // Source sits at z=-0.0005 (closer to bottom -Z sheet!), with +Z winding and a morph + rest.
        let mut src = quad_grid_mesh(&[-0.2, -0.15, 0.05, 0.2], &[-0.2, -0.15, 0.05, 0.2], |_, _| -0.0005);
        let n = src.positions.len();
        src.morphs.push((
            "lift".into(),
            Morph {
                positions: vec![[0.0, 0.0, 0.01]; n].into(),
                normals: None,
            },
        ));
        src.attributes.insert(
            "rest".into(),
            Attribute {
                level: Level::Point,
                carry: Carry::Linear,
                width: 3,
                values: Values::F32(src.positions.as_flattened().into()),
                edges: None,
            },
        );
        let fixed_id = src.point_keys()[5]; // interior vertex pinned bit-exact
        let opts = Options {
            iterations: 10,
            update_rest: false,
            ..default_opts()
        };
        let (out, _) = relax(&src, &target, None, &[fixed_id], &[], &[], None, opts).expect("relax");
        // Fixed interior vertex stays bit-exact.
        assert_eq!(out.positions[5].map(f32::to_bits), src.positions[5].map(f32::to_bits));
        // Free interior vertices (6, 9, 10) snap to TOP sheet (+0.002), NOT bottom (-0.002)!
        for &idx in &[6_usize, 9, 10] {
            assert!(
                (out.positions[idx][2] - 0.002).abs() < 1e-4,
                "vertex {idx} snapped to wrong side: z={}",
                out.positions[idx][2]
            );
        }
        // update_rest=false keeps rest untouched.
        assert_eq!(out.attributes.get("rest"), src.attributes.get("rest"));
    }

    #[test]
    fn fold_rollback_cascade_prevents_inversion_on_tilted_plane() {
        // 6-triangle strip (3 quads on z=0) with left edge pinned, snapped toward a 55-deg-tilted plane
        // offset below z=0 so col 1 projects behind col 0 while cols 2..3 move in order on the plane.
        let src = quad_grid_mesh(&[0.0, 0.1, 0.2, 0.3], &[0.0, 0.1], |_, _| 0.0);
        assert_eq!(src.indices.len(), 6);
        let theta = 55.0_f64.to_radians();
        let p0 = DVec3::new(0.0, 0.0, -0.20);
        let t_x = DVec3::new(theta.cos(), 0.0, -theta.sin());
        let t_y = DVec3::Y;
        let corners = [
            p0 - t_x * 2.0 - t_y * 2.0,
            p0 + t_x * 2.0 - t_y * 2.0,
            p0 + t_x * 2.0 + t_y * 2.0,
            p0 - t_x * 2.0 + t_y * 2.0,
        ];
        let target = Mesh {
            positions: corners.map(|p| p.as_vec3().to_array()).into(),
            indices: [[0, 1, 2], [0, 2, 3]].into(),
            ..Mesh::default()
        };
        let keys = src.point_keys();
        let fixed_left = [keys[0], keys[4]];
        let opts = Options {
            iterations: 5,
            step: 0.4,
            boundary: BoundaryMode::Free,
            ..default_opts()
        };
        let (_, report) = relax(&src, &target, None, &fixed_left, &[], &[], None, opts).expect("relax");
        assert!(report.fold_guard_rejections > 0);
        assert_eq!(report.folds.inverted, 0);
    }

    #[test]
    fn boundary_slide_pins_sharp_corners_and_slides_smooth_rims() {
        // 1. Rectangular patch with bunched boundary edges: 90-deg corners stay bit-exact while edges slide.
        let target_plane = quad_grid_mesh(&[-0.5, 0.5], &[-0.5, 0.5], |_, _| 0.0);
        let src_rect = quad_grid_mesh(&[0.0, 0.04, 0.12, 0.40], &[0.0, 0.05, 0.15, 0.40], |_, _| 0.0);
        let opts = Options {
            iterations: 20,
            boundary: BoundaryMode::Slide,
            ..default_opts()
        };
        let (out_rect, _) = relax(&src_rect, &target_plane, None, &[], &[], &[], None, opts).expect("relax rect");
        for corner in [0_usize, 3, 12, 15] {
            assert_eq!(
                out_rect.positions[corner].map(f32::to_bits),
                src_rect.positions[corner].map(f32::to_bits),
                "corner {corner} moved under boundary=slide"
            );
        }
        // Mid-edge boundary vertices slide along the straight boundary edges.
        assert!((out_rect.positions[1][0] - src_rect.positions[1][0]).abs() > 1e-2);
        assert!(out_rect.positions[1][1].abs() < 1e-6);

        // 2. Smooth 12-vertex circular open rim slides cleanly and equalizes rim edge lengths.
        let n_seg = 12_usize;
        let mut rim_pos = Vec::with_capacity(n_seg * 2);
        for rad in [0.2_f64, 0.3] {
            for i in 0..n_seg {
                let u = f64::from(u32::try_from(i).expect("i")) / f64::from(u32::try_from(n_seg).expect("n"));
                let a = 0.08_f64.mul_add((std::f64::consts::TAU * u).sin(), u) * std::f64::consts::TAU;
                rim_pos.push(DVec3::new(rad * a.cos(), rad * a.sin(), 0.0).as_vec3().to_array());
            }
        }
        let mut rim_idx = Vec::with_capacity(n_seg * 2);
        let mut rim_sizes = Vec::with_capacity(n_seg);
        for i in 0..n_seg {
            let i0 = u32::try_from(i).expect("i0");
            let i1 = u32::try_from((i + 1) % n_seg).expect("i1");
            let j0 = u32::try_from(n_seg + i).expect("j0");
            let j1 = u32::try_from(n_seg + (i + 1) % n_seg).expect("j1");
            rim_idx.push([i0, j0, j1]);
            rim_idx.push([i0, j1, i1]);
            rim_sizes.push(4);
        }
        let rim = Mesh {
            point_ids: Some((0..).take(rim_pos.len()).collect()),
            face_ids: Some((0..).take(rim_sizes.len()).collect()),
            positions: rim_pos.into(),
            indices: rim_idx.into(),
            polygon_sizes: Some(rim_sizes.into()),
            ..Mesh::default()
        };
        let (out_rim, rep_rim) = relax(&rim, &target_plane, None, &[], &[], &[], None, opts).expect("relax rim");
        assert!(rep_rim.moved > 0);
        let inner_edges: Vec<(usize, usize)> = (0..n_seg).map(|i| (i, (i + 1) % n_seg)).collect();
        let before_pos: Vec<DVec3> = rim.positions.iter().map(|&p| Vec3::from(p).as_dvec3()).collect();
        let after_pos: Vec<DVec3> = out_rim.positions.iter().map(|&p| Vec3::from(p).as_dvec3()).collect();
        assert!(edge_length_cv(&after_pos, &inner_edges) < edge_length_cv(&before_pos, &inner_edges) * 0.7);
    }

    #[test]
    fn clamp_max_slide_keeps_curved_dome_on_surface() {
        let radius = 0.20;
        let target = dome_mesh(25, 25, radius, false);
        let bunched = dome_mesh(11, 11, radius, true);
        let opts = Options {
            iterations: 30,
            step: 0.5,
            max_slide_m: Some(0.01),
            ..default_opts()
        };
        let (_, report) = relax(&bunched, &target, None, &[], &[], &[], None, opts).expect("relax");
        assert!(report.moved > 0);
        assert!(report.peak_move_m <= 0.01 + 1e-5, "peak {}", report.peak_move_m);
        assert!(
            report.max_target_error_m < 1e-6,
            "clamped vertex left curved target surface: max_target_error_m={}",
            report.max_target_error_m
        );
    }

    #[test]
    fn curve_slide_handles_consecutive_duplicate_points() {
        let target = quad_grid_mesh(&[-0.5, 1.5], &[-0.5, 1.5], |_, _| 0.0);
        // 3x2 grid whose bottom-middle vertex sits at [0, 0, 0] (matching the duplicated curve start).
        let src = quad_grid_mesh(&[-0.2, 0.0, 1.0], &[0.0, 0.4], |_, _| 0.0);
        let keys = src.point_keys();
        let slides = vec![SlideConstraint::Curve {
            ids: vec![keys[1]],
            points: vec![[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [1.0, 0.0, 0.0]],
            closed: false,
        }];
        let (out, report) = relax(&src, &target, None, &[], &slides, &[], None, default_opts()).expect("relax");
        assert!(report.moved > 0);
        assert!(
            out.positions[1][0] > 0.05,
            "vertex froze at duplicate curve point: {:?}",
            out.positions[1]
        );
        assert!(out.positions[1][1].abs() < 1e-6);

        // Closed curve with a closing seam duplicate also deduplicates cleanly.
        let closed_curve = CurvePolyline::new(
            &[
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 0.0, 0.0],
            ],
            true,
        )
        .expect("closed curve");
        let (_, tangent) = closed_curve.closest(DVec3::ZERO);
        assert!(tangent.length() > 0.9);
    }

    #[test]
    fn zero_iterations_or_zero_step_reports_real_target_error() {
        let target = quad_grid_mesh(&[-0.5, 0.5], &[-0.5, 0.5], |_, _| 0.0);
        let src = quad_grid_mesh(&[-0.2, 0.0, 0.2], &[-0.2, 0.0, 0.2], |_, _| 0.02);

        for opts in [
            Options {
                iterations: 0,
                ..default_opts()
            },
            Options {
                step: 0.0,
                ..default_opts()
            },
        ] {
            let (_, report) = relax(&src, &target, None, &[], &[], &[], None, opts).expect("relax");
            assert_eq!(report.iterations_run, 0);
            assert!((report.max_target_error_m - 0.02).abs() < 1e-5);
            assert!((report.mean_target_error_m - 0.02).abs() < 1e-5);
            assert!((report.quad_aspect_max_before - 1.0).abs() < 1e-5);
            assert!((report.quad_aspect_max_after - report.quad_aspect_max_before).abs() < 1e-12);
            assert!(report.quad_skew_max_deg_before < 1e-5);
        }
    }

    #[test]
    fn equalize_reduces_severe_skew_on_fixed_and_free_patches() {
        let target = quad_grid_mesh(&[-2.0, 2.0], &[-2.0, 2.0], |_, _| 0.0);

        // 1. Severely skewed 5x5 quad grid (interior shear > 55 deg): equalize drives skew < 12 deg.
        let mut skewed = quad_grid_mesh(&[0.0, 0.25, 0.5, 0.75, 1.0], &[0.0, 0.25, 0.5, 0.75, 1.0], |_, _| 0.0);
        let mut pos = skewed.positions.to_vec();
        for r in 1..4 {
            let shift = if r % 2 == 1 { 0.19_f32 } else { -0.19_f32 };
            for c in 1..4 {
                pos[r * 5 + c][0] += shift;
            }
        }
        skewed.positions = pos.into();
        let opts_eq = Options {
            iterations: 40,
            step: 0.5,
            mode: RelaxMode::Equalize,
            max_aspect: 3.5,
            ..default_opts()
        };
        let (_, rep_skew) = relax(&skewed, &target, None, &[], &[], &[], None, opts_eq).expect("equalize skewed");
        assert!(
            rep_skew.quad_skew_max_deg_before > 55.0,
            "before skew={}",
            rep_skew.quad_skew_max_deg_before
        );
        assert!(
            rep_skew.quad_skew_max_deg_after < 12.0,
            "after skew={}",
            rep_skew.quad_skew_max_deg_after
        );
        assert_eq!(rep_skew.folds.inverted, 0);
        let (_, rep_skew_iso) = relax(
            &skewed,
            &target,
            None,
            &[],
            &[],
            &[],
            None,
            Options {
                mode: RelaxMode::Isotropic,
                ..opts_eq
            },
        )
        .expect("isotropic skewed");
        assert!(
            rep_skew_iso.quad_skew_max_deg_after < 1.0,
            "isotropic after skew={}",
            rep_skew_iso.quad_skew_max_deg_after
        );

        // 2. Uniformly sheared 60-deg parallelogram patch (free boundary): equalize drives skew < 1 deg.
        let shear = 60.0_f64.to_radians().tan();
        let mut sheared = quad_grid_mesh(&[0.0, 0.25, 0.5, 0.75], &[0.0, 0.25, 0.5, 0.75], |_, _| 0.0);
        let mut s_pos = sheared.positions.to_vec();
        for p in &mut s_pos {
            #[allow(clippy::cast_possible_truncation)]
            {
                p[0] += (f64::from(p[1]) * shear) as f32;
            }
        }
        sheared.positions = s_pos.into();
        let (_, rep_para) = relax(
            &sheared,
            &target,
            None,
            &[],
            &[],
            &[],
            None,
            Options {
                iterations: 50,
                step: 0.5,
                mode: RelaxMode::Equalize,
                max_aspect: 3.5,
                boundary: BoundaryMode::Free,
                ..default_opts()
            },
        )
        .expect("equalize parallelogram");
        assert!(rep_para.quad_skew_max_deg_before > 59.0);
        assert!(
            rep_para.quad_skew_max_deg_after < 1.0,
            "parallelogram after skew={}",
            rep_para.quad_skew_max_deg_after
        );
    }

    #[test]
    fn equalize_preserves_clamped_anisotropy_and_fixes_slivers() {
        let target = quad_grid_mesh(&[-2.0, 2.0], &[-2.0, 2.0], |_, _| 0.0);

        // 1. Intentional 2:1 grid with free boundary: equalize preserves ~2:1, isotropic drives toward 1:1.
        let rect_2_1 = quad_grid_mesh(&[0.0, 0.2, 0.4, 0.6], &[0.0, 0.1, 0.2, 0.3], |_, _| 0.0);
        let (_, rep_keep) = relax(
            &rect_2_1,
            &target,
            None,
            &[],
            &[],
            &[],
            None,
            Options {
                iterations: 30,
                step: 0.5,
                mode: RelaxMode::Equalize,
                max_aspect: 3.5,
                boundary: BoundaryMode::Free,
                ..default_opts()
            },
        )
        .expect("equalize 2:1");
        assert!(
            (rep_keep.quad_aspect_max_after - 2.0).abs() < 0.05,
            "equalize drifted 2:1 aspect to {}",
            rep_keep.quad_aspect_max_after
        );
        let (_, rep_iso) = relax(
            &rect_2_1,
            &target,
            None,
            &[],
            &[],
            &[],
            None,
            Options {
                iterations: 30,
                step: 0.5,
                mode: RelaxMode::Isotropic,
                max_aspect: 3.5,
                boundary: BoundaryMode::Free,
                ..default_opts()
            },
        )
        .expect("isotropic 2:1");
        assert!(
            rep_iso.quad_aspect_max_after < 1.15,
            "isotropic failed to equalize 2:1 aspect: {}",
            rep_iso.quad_aspect_max_after
        );

        // 2. Severe 8:1 sliver strip with free boundary: equalize (max_aspect=3.5) pulls aspect down to <= 3.55.
        let sliver = quad_grid_mesh(&[0.0, 0.4, 0.8, 1.2], &[0.0, 0.05, 0.10], |_, _| 0.0);
        let (_, rep_sliver) = relax(
            &sliver,
            &target,
            None,
            &[],
            &[],
            &[],
            None,
            Options {
                iterations: 50,
                step: 0.5,
                mode: RelaxMode::Equalize,
                max_aspect: 3.5,
                boundary: BoundaryMode::Free,
                ..default_opts()
            },
        )
        .expect("equalize sliver");
        assert!(rep_sliver.quad_aspect_max_before > 7.9);
        assert!(
            rep_sliver.quad_aspect_max_after <= 3.55,
            "sliver aspect stayed high: {}",
            rep_sliver.quad_aspect_max_after
        );
        assert!(rep_sliver.quad_skew_max_deg_after < 1.0);
    }

    #[test]
    fn equalize_is_scale_invariant_across_millimeters_and_meters() {
        let mut results = Vec::new();
        for scale in [1e-3_f64, 1.0_f64] {
            let target = quad_grid_mesh(&[-2.0 * scale, 2.0 * scale], &[-2.0 * scale, 2.0 * scale], |_, _| 0.0);
            let xs: Vec<f64> = [0.0, 0.25, 0.5, 0.75, 1.0].map(|v| v * scale).to_vec();
            let mut src = quad_grid_mesh(&xs, &xs, |_, _| 0.0);
            let mut pos = src.positions.to_vec();
            for r in 1..4 {
                #[allow(clippy::cast_possible_truncation)]
                let shift = (if r % 2 == 1 { 0.18 } else { -0.18 } * scale) as f32;
                for c in 1..4 {
                    pos[r * 5 + c][0] += shift;
                }
            }
            src.positions = pos.into();
            let (_, rep) = relax(
                &src,
                &target,
                None,
                &[],
                &[],
                &[],
                None,
                Options {
                    iterations: 25,
                    step: 0.5,
                    mode: RelaxMode::Equalize,
                    max_aspect: 3.5,
                    ..default_opts()
                },
            )
            .expect("scaled equalize");
            results.push((rep.quad_skew_max_deg_after, rep.quad_aspect_max_after));
        }
        assert!((results[0].0 - results[1].0).abs() < 0.1, "skew differed: {results:?}");
        assert!(
            (results[0].1 - results[1].1).abs() < 1e-3,
            "aspect differed: {results:?}"
        );
    }

    #[test]
    fn pure_triangle_mesh_reports_zero_quad_metrics() {
        let target = quad_grid_mesh(&[-1.0, 1.0], &[-1.0, 1.0], |_, _| 0.0);
        let tri_mesh = Mesh {
            point_ids: Some(vec![1, 2, 3, 4].into()),
            face_ids: Some(vec![10, 11].into()),
            positions: vec![[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.5, 0.5, 0.0], [0.0, 0.5, 0.0]].into(),
            indices: vec![[0, 1, 2], [0, 2, 3]].into(),
            ..Mesh::default()
        };
        let (_, rep) = relax(&tri_mesh, &target, None, &[], &[], &[], None, default_opts()).expect("tri relax");
        assert_eq!(rep.quad_aspect_max_before, 0.0);
        assert_eq!(rep.quad_aspect_max_after, 0.0);
        assert_eq!(rep.quad_skew_max_deg_before, 0.0);
        assert_eq!(rep.quad_skew_max_deg_after, 0.0);
    }

    #[test]
    fn multiscale_fine_quad_patch_retains_size_under_equalize_and_isotropic() {
        let target = quad_grid_mesh(&[-1.0, 2.0], &[-1.0, 2.0], |_, _| 0.0);
        // Coarse 2x2 grid of 0.1 m quads + separate fine 2x2 grid of 0.001 m square quads (2.0 mm span).
        let mut positions = Vec::new();
        let mut indices = Vec::new();
        let mut polygon_sizes = Vec::new();

        for r in 0..3_u16 {
            for c in 0..3_u16 {
                positions.push([f32::from(c) * 0.1, f32::from(r) * 0.1, 0.0]);
            }
        }
        for r in 0..2_u32 {
            for c in 0..2_u32 {
                let i00 = r * 3 + c;
                indices.push([i00, i00 + 1, i00 + 4]);
                indices.push([i00, i00 + 4, i00 + 3]);
                polygon_sizes.push(4);
            }
        }

        let fine_start = positions.len();
        for r in 0..3_u16 {
            for c in 0..3_u16 {
                positions.push([f32::from(c).mul_add(0.001, 0.5), f32::from(r) * 0.001, 0.0]);
            }
        }
        for r in 0..2_u32 {
            for c in 0..2_u32 {
                let base = u32::try_from(fine_start).expect("fine_start");
                let i00 = base + r * 3 + c;
                indices.push([i00, i00 + 1, i00 + 4]);
                indices.push([i00, i00 + 4, i00 + 3]);
                polygon_sizes.push(4);
            }
        }

        let n = positions.len();
        let mesh = Mesh {
            point_ids: Some((100..).take(n).collect()),
            face_ids: Some((500..).take(polygon_sizes.len()).collect()),
            positions: positions.into(),
            indices: indices.into(),
            polygon_sizes: Some(polygon_sizes.into()),
            normals: Some(vec![[0.0, 0.0, 1.0]; n].into()),
            ..Mesh::default()
        };

        for mode in [RelaxMode::Equalize, RelaxMode::Isotropic] {
            let (out, rep) = relax(
                &mesh,
                &target,
                None,
                &[],
                &[],
                &[],
                None,
                Options {
                    iterations: 20,
                    step: 0.4,
                    mode,
                    boundary: BoundaryMode::Free,
                    ..default_opts()
                },
            )
            .expect("multiscale relax");
            assert_eq!(rep.folds.inverted, 0);
            let fine = &out.positions[fine_start..];
            let min_x = fine.iter().map(|p| f64::from(p[0])).fold(f64::INFINITY, f64::min);
            let max_x = fine.iter().map(|p| f64::from(p[0])).fold(f64::NEG_INFINITY, f64::max);
            let min_y = fine.iter().map(|p| f64::from(p[1])).fold(f64::INFINITY, f64::min);
            let max_y = fine.iter().map(|p| f64::from(p[1])).fold(f64::NEG_INFINITY, f64::max);
            let width = max_x - min_x;
            let height = max_y - min_y;
            assert!(
                width > 0.002 * 0.999 && height > 0.002 * 0.999,
                "mode={mode:?} fine patch imploded: width={width} height={height}"
            );
        }
    }

    #[test]
    fn pure_triangle_equalize_is_scale_invariant() {
        let mut normalized_positions = Vec::new();
        for scale in [1e-3_f64, 10.0_f64] {
            let target = quad_grid_mesh(&[-2.0 * scale, 3.0 * scale], &[-2.0 * scale, 3.0 * scale], |_, _| 0.0);
            let xs = [0.0, 0.12 * scale, 0.55 * scale, scale];
            let ys = [0.0, 0.15 * scale, 0.60 * scale, scale];
            let mut positions = Vec::with_capacity(16);
            for &y in &ys {
                for &x in &xs {
                    positions.push(DVec3::new(x, y, 0.0).as_vec3().to_array());
                }
            }
            let mut indices = Vec::with_capacity(18);
            for r in 0..3_u32 {
                for c in 0..3_u32 {
                    let i00 = r * 4 + c;
                    indices.push([i00, i00 + 1, i00 + 5]);
                    indices.push([i00, i00 + 5, i00 + 4]);
                }
            }
            let tri_mesh = Mesh {
                point_ids: Some((1..=16).collect()),
                face_ids: Some((1..=18).collect()),
                positions: positions.into(),
                indices: indices.into(),
                normals: Some(vec![[0.0, 0.0, 1.0]; 16].into()),
                ..Mesh::default()
            };
            let (out, rep) = relax(
                &tri_mesh,
                &target,
                None,
                &[],
                &[],
                &[],
                None,
                Options {
                    iterations: 15,
                    step: 0.4,
                    mode: RelaxMode::Equalize,
                    boundary: BoundaryMode::Fix,
                    ..default_opts()
                },
            )
            .expect("pure tri equalize");
            assert!(rep.moved > 0);
            let norm_pos: Vec<[f64; 3]> = out
                .positions
                .iter()
                .map(|p| {
                    [
                        f64::from(p[0]) / scale,
                        f64::from(p[1]) / scale,
                        f64::from(p[2]) / scale,
                    ]
                })
                .collect();
            normalized_positions.push(norm_pos);
        }
        let max_diff = normalized_positions[0]
            .iter()
            .zip(&normalized_positions[1])
            .flat_map(|(a, b)| [(a[0] - b[0]).abs(), (a[1] - b[1]).abs(), (a[2] - b[2]).abs()])
            .fold(0.0_f64, f64::max);
        assert!(max_diff < 1e-6, "pure-triangle scale drift: max_diff={max_diff}");
    }

    #[test]
    fn equalize_uv_seam_twins_stay_bit_identical_to_unsplit_mesh() {
        let target = quad_grid_mesh(&[-1.0, 2.0], &[-1.0, 2.0], |_, _| 0.0);
        let mut unsplit = quad_grid_mesh(&[0.0, 0.25, 0.5, 0.75, 1.0], &[0.0, 0.25, 0.5, 0.75, 1.0], |_, _| 0.0);
        let mut pos = unsplit.positions.to_vec();
        for r in 1..4 {
            let shift = if r % 2 == 1 { 0.14_f32 } else { -0.14_f32 };
            for c in 1..4 {
                pos[r * 5 + c][0] += shift;
            }
        }
        unsplit.positions = pos.clone().into();

        // Split column 2 (x ~ 0.5) into seam twin rows sharing identical point_ids for columns 2..4 quads.
        let mut split_pos = pos;
        let mut split_ids = unsplit.point_keys().into_owned();
        let mut split_uvs: Vec<[f32; 2]> = split_pos.iter().map(|p| [p[0], p[1]]).collect();
        let mut seam_twin = BTreeMap::new();
        for r in 0..5_usize {
            let orig_row = r * 5 + 2;
            let twin_row = split_pos.len();
            split_pos.push(split_pos[orig_row]);
            split_ids.push(split_ids[orig_row]);
            split_uvs.push([split_uvs[orig_row][0] + 0.5, split_uvs[orig_row][1]]);
            seam_twin.insert(orig_row, twin_row);
        }
        let mut split_indices = unsplit.indices.to_vec();
        for (q_idx, tri_pair) in split_indices.as_chunks_mut::<2>().0.iter_mut().enumerate() {
            let col = q_idx % 4;
            if col >= 2 {
                for tri in tri_pair {
                    for corner in tri {
                        if let Some(&twin) = seam_twin.get(&(*corner as usize)) {
                            *corner = u32::try_from(twin).expect("twin");
                        }
                    }
                }
            }
        }
        let split_mesh = Mesh {
            point_ids: Some(split_ids.into()),
            face_ids: unsplit.face_ids.clone(),
            positions: split_pos.into(),
            indices: split_indices.into(),
            polygon_sizes: unsplit.polygon_sizes.clone(),
            normals: Some(vec![[0.0, 0.0, 1.0]; 30].into()),
            uvs: Some(split_uvs.into()),
            ..Mesh::default()
        };

        let opts = Options {
            iterations: 20,
            step: 0.4,
            mode: RelaxMode::Equalize,
            ..default_opts()
        };
        let (out_unsplit, _) = relax(&unsplit, &target, None, &[], &[], &[], None, opts).expect("unsplit");
        let (out_split, _) = relax(&split_mesh, &target, None, &[], &[], &[], None, opts).expect("split");

        for row in 0..25 {
            assert_eq!(
                out_split.positions[row].map(f32::to_bits),
                out_unsplit.positions[row].map(f32::to_bits),
                "row {row} diverged from unsplit"
            );
        }
        for (orig_row, twin_row) in seam_twin {
            assert_eq!(
                out_split.positions[twin_row].map(f32::to_bits),
                out_split.positions[orig_row].map(f32::to_bits),
                "seam twin {twin_row} separated from {orig_row}"
            );
        }
    }

    #[test]
    fn feature_curve_lock_preserves_3d_ridge_across_all_modes() {
        let z_fn = |x: f64, y: f64| {
            let u = x / 0.4;
            0.02_f64.mul_add(u.mul_add(-u, 1.0), 0.08 * (1.0 - y.abs() / 0.2))
        };
        let target = quad_grid_mesh(
            &[-0.4, -0.3, -0.2, -0.1, 0.0, 0.1, 0.2, 0.3, 0.4],
            &[-0.2, -0.15, -0.1, -0.05, 0.0, 0.05, 0.1, 0.15, 0.2],
            z_fn,
        );
        let xs = [-0.4, -0.24, -0.08, 0.08, 0.24, 0.4];
        let ys = [-0.2, -0.1, 0.0, 0.1, 0.2];
        let mut src = quad_grid_mesh(&xs, &ys, z_fn);
        // Bunch interior ridge vertices and shear interior slope rows along the exact surface.
        let mut pos = src.positions.to_vec();
        let row_xs = [
            xs,
            [-0.4, -0.14, 0.02, 0.18, 0.32, 0.4],
            [-0.4, -0.34, -0.24, -0.06, 0.24, 0.4],
            [-0.4, -0.32, -0.18, -0.02, 0.14, 0.4],
            xs,
        ];
        for (r, &y) in ys.iter().enumerate() {
            for (c, &x) in row_xs[r].iter().enumerate() {
                pos[r * 6 + c] = DVec3::new(x, y, z_fn(x, y)).as_vec3().to_array();
            }
        }
        src.positions = pos.into();
        let keys = src.point_keys();
        let ridge_edges: Vec<[u64; 2]> = (0..5).map(|c| [keys[2 * 6 + c], keys[2 * 6 + c + 1]]).collect();

        for mode in [RelaxMode::Laplacian, RelaxMode::Equalize, RelaxMode::Isotropic] {
            let opts = Options {
                iterations: 35,
                step: 0.45,
                mode,
                ..default_opts()
            };
            let (out, rep) = relax(&src, &target, None, &[], &[], &ridge_edges, None, opts).expect("feature relax");
            assert_eq!(rep.feature_vertices_sliding, 4);
            assert_eq!(rep.feature_vertices_pinned, 2);
            assert!(
                rep.feature_max_curve_deviation_m < 1e-6,
                "mode={mode:?} deviation={}",
                rep.feature_max_curve_deviation_m
            );
            assert_eq!(rep.folds.inverted, 0);
            assert!(
                rep.quad_skew_max_deg_after < rep.quad_skew_max_deg_before * 0.5,
                "mode={mode:?} skew {} -> {}",
                rep.quad_skew_max_deg_before,
                rep.quad_skew_max_deg_after
            );
            // Endpoints stay bit-exact.
            for end in [2 * 6, 2 * 6 + 5] {
                assert_eq!(
                    out.positions[end].map(f32::to_bits),
                    src.positions[end].map(f32::to_bits)
                );
            }
        }
    }

    #[test]
    fn mirrored_steps_pin_both_sides_and_center_the_midline() {
        let xs = [-0.2, -0.05, 0., 0.05, 0.2];
        let src = quad_grid_mesh(&xs, &xs, |x, y| x.mul_add(x, y * y));
        let target = quad_grid_mesh(&xs, &xs, |x, _| x * 0.1);
        for mode in [RelaxMode::Laplacian, RelaxMode::Equalize] {
            let opts = Options {
                mirror: true,
                mode,
                ..default_opts()
            };
            let (out, report) = relax(&src, &target, None, &[106], &[], &[], None, opts).expect("mirror");
            assert!(report.moved > 0);
            for i in [6, 8] {
                assert_eq!(src.positions[i], out.positions[i]);
            }
            for row in out.positions.as_chunks::<5>().0 {
                for (a, b) in row.iter().zip(row.iter().rev()) {
                    assert_eq!(*a, [-b[0], b[1], b[2]]);
                }
            }
        }
    }

    #[test]
    fn mirror_rejects_asymmetric_boundary_and_feature_pins_before_averaging() {
        let xs = [-0.2, -0.1, 0., 0.1, 0.2];
        let target = quad_grid_mesh(&xs, &xs, |_, _| 0.);
        for (row, boundary, edges) in [
            (1, BoundaryMode::Fix, vec![]),
            (11, BoundaryMode::Free, vec![[111, 112]]),
        ] {
            let mut mesh = target.clone();
            std::sync::Arc::make_mut(&mut mesh.positions)[row][2] += 0.0003;
            let opts = Options {
                mirror: true,
                boundary,
                ..default_opts()
            };
            let error = relax(&mesh, &target, None, &[], &[], &edges, None, opts)
                .expect_err("a hard pin cannot move to make a pair symmetric");
            assert!(error.contains("exact symmetry at pinned point"), "{error}");
        }
    }
}
