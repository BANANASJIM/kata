//! 1D feature-curve graph partitioning and arc-length polyline sliding for surface relaxation.

use crate::relax::BoundaryMode;
use glam::DVec3;
use std::collections::{BTreeMap, BTreeSet};

const DIR_EPS: f64 = 1e-12;
const PLANE_COPLANAR_TOL_M: f64 = 1e-5;
const CORNER_COS_TOL: f64 = 1e-12;
const CLAMP_BISECT_ITERS: usize = 16;
const CLAMP_TOL_M: f64 = 1e-9;

/// Existing slide-constraint classification needed when intersecting with feature curves.
#[derive(Clone, Copy)]
pub enum SlideHint {
    Plane { origin: DVec3, normal: DVec3 },
    ExternalCurve,
}

/// Inputs required to validate and decompose a set of feature edges into 1D chains.
pub struct FeatureGraphInput<'a> {
    pub lookup: &'a crate::Rows,
    pub twins: &'a [u32],
    pub used: &'a [bool],
    pub fixed_canon: &'a [bool],
    pub canon_w: &'a [f64],
    pub unique_edges: &'a [(usize, usize)],
    pub is_boundary: &'a [bool],
    pub bdy_adj: &'a [Vec<usize>],
    pub boundary_mode: BoundaryMode,
    pub slide_hints: &'a BTreeMap<usize, SlideHint>,
    pub orig_pos: &'a [DVec3],
    pub corner_angle_deg: f64,
}

/// Arc-length parameterized 1D piecewise-linear feature curve.
pub struct FeatureCurve {
    points: Vec<DVec3>,
    closed: bool,
    seg_tangents: Vec<DVec3>,
    cum_len: Vec<f64>,
    total_len: f64,
}

impl FeatureCurve {
    pub fn new(points: Vec<DVec3>, closed: bool) -> Result<Self, String> {
        let count = points.len();
        let seg_count = if closed { count } else { count.saturating_sub(1) };
        if count < 2 || seg_count == 0 {
            return Err("feature curve requires at least 2 points".into());
        }
        let mut seg_tangents = Vec::with_capacity(seg_count);
        let mut cum_len = Vec::with_capacity(seg_count + 1);
        cum_len.push(0.0);
        let mut total_len = 0.0_f64;
        for i in 0..seg_count {
            let a = points[i];
            let b = points[(i + 1) % count];
            let diff = b - a;
            let len = diff.length();
            if len <= DIR_EPS {
                return Err("feature curve segment must have positive length".into());
            }
            total_len += len;
            cum_len.push(total_len);
            seg_tangents.push(diff / len);
        }
        Ok(Self {
            points,
            closed,
            seg_tangents,
            cum_len,
            total_len,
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
        let next = if v_idx < seg_count {
            Some(v_idx)
        } else if self.closed {
            Some(0)
        } else {
            None
        };
        let sum =
            prev.map_or(DVec3::ZERO, |s| self.seg_tangents[s]) + next.map_or(DVec3::ZERO, |s| self.seg_tangents[s]);
        sum.try_normalize().unwrap_or_else(|| self.seg_tangents[fallback_seg])
    }

    pub fn wrap_or_clamp_s(&self, s: f64) -> f64 {
        if self.closed {
            s.rem_euclid(self.total_len)
        } else {
            s.clamp(0.0, self.total_len)
        }
    }

    /// Evaluate position and unit curve tangent at arc-length `raw_s`.
    pub fn eval_at_s(&self, raw_s: f64) -> (DVec3, DVec3) {
        let s = self.wrap_or_clamp_s(raw_s);
        let seg_count = self.seg_tangents.len();
        let seg_idx = self
            .cum_len
            .partition_point(|&cl| cl <= s)
            .saturating_sub(1)
            .min(seg_count - 1);
        let s0 = self.cum_len[seg_idx];
        let seg_len = self.cum_len[seg_idx + 1] - s0;
        let param = ((s - s0) / seg_len).clamp(0.0, 1.0);
        let a = self.points[seg_idx];
        let b = self.points[(seg_idx + 1) % self.points.len()];
        let pt = a.lerp(b, param);
        let next_v = if self.closed {
            (seg_idx + 1) % self.points.len()
        } else {
            seg_idx + 1
        };
        let t0 = self.vertex_tangent(seg_idx, seg_idx);
        let t1 = self.vertex_tangent(next_v, seg_idx);
        let tangent = t0
            .lerp(t1, param)
            .try_normalize()
            .unwrap_or_else(|| self.seg_tangents[seg_idx]);
        (pt, tangent)
    }

    /// Compute the maximal contiguous coplanar arc-length sub-interval containing vertex `v_idx`.
    /// Returns `None` when a closed loop is entirely coplanar so it may wrap freely.
    pub fn coplanar_s_range(&self, v_idx: usize, origin: DVec3, normal: DVec3) -> Option<(f64, f64)> {
        let count = self.points.len();
        let seg_count = self.seg_tangents.len();
        let seg_coplanar = |seg: usize| -> bool {
            let a = self.points[seg];
            let b = self.points[(seg + 1) % count];
            (a - origin).dot(normal).abs() <= PLANE_COPLANAR_TOL_M
                && (b - origin).dot(normal).abs() <= PLANE_COPLANAR_TOL_M
        };
        if self.closed && (0..seg_count).all(seg_coplanar) {
            return None;
        }
        let s0 = self.cum_len[v_idx];
        let mut s_lo = s0;
        let mut s_hi = s0;
        if self.closed {
            let mut steps = 0;
            let mut seg = if v_idx == 0 { seg_count - 1 } else { v_idx - 1 };
            while steps < seg_count && seg_coplanar(seg) {
                s_lo -= self.cum_len[seg + 1] - self.cum_len[seg];
                seg = if seg == 0 { seg_count - 1 } else { seg - 1 };
                steps += 1;
            }
            let mut f_steps = 0;
            let mut f_seg = v_idx % seg_count;
            while f_steps < seg_count && seg_coplanar(f_seg) {
                s_hi += self.cum_len[f_seg + 1] - self.cum_len[f_seg];
                f_seg = (f_seg + 1) % seg_count;
                f_steps += 1;
            }
        } else {
            let mut seg = v_idx;
            while seg > 0 && seg_coplanar(seg - 1) {
                seg -= 1;
                s_lo = self.cum_len[seg];
            }
            let mut f_seg = v_idx;
            while f_seg < seg_count && seg_coplanar(f_seg) {
                f_seg += 1;
                s_hi = self.cum_len[f_seg];
            }
        }
        Some((s_lo, s_hi))
    }

    /// Advance along the 1D curve by signed arc-length `delta_s`, enforcing optional plane/sub-interval and `max_slide_m`.
    pub fn advance(
        &self,
        cur_s: f64,
        delta_s: f64,
        orig: DVec3,
        plane: Option<(DVec3, DVec3)>,
        s_range: Option<(f64, f64)>,
        max_slide_m: Option<f64>,
    ) -> (DVec3, f64) {
        let target_s = if let Some((s_lo, s_hi)) = s_range {
            (cur_s + delta_s).clamp(s_lo, s_hi)
        } else if self.closed {
            cur_s + delta_s
        } else {
            (cur_s + delta_s).clamp(0.0, self.total_len)
        };
        let finalize_s = |s: f64| -> f64 {
            if let Some((s_lo, s_hi)) = s_range {
                s.clamp(s_lo, s_hi)
            } else {
                self.wrap_or_clamp_s(s)
            }
        };
        let eval_pt = |s: f64| -> DVec3 {
            let mut p = self.eval_at_s(s).0;
            if let Some((origin, normal)) = plane {
                p -= normal * (p - origin).dot(normal);
            }
            p
        };
        let cand = eval_pt(target_s);
        let Some(cap) = max_slide_m else {
            return (cand, finalize_s(target_s));
        };
        if cand.distance(orig) <= cap {
            return (cand, finalize_s(target_s));
        }
        let mut lo = 0.0_f64;
        let mut hi = 1.0_f64;
        let mut best_s = cur_s;
        let mut best_p = eval_pt(cur_s);
        for _ in 0..CLAMP_BISECT_ITERS {
            let mid = f64::midpoint(lo, hi);
            let s_mid = (target_s - cur_s).mul_add(mid, cur_s);
            let p_mid = eval_pt(s_mid);
            if p_mid.distance(orig) <= cap + CLAMP_TOL_M {
                best_s = s_mid;
                best_p = p_mid;
                lo = mid;
            } else {
                hi = mid;
            }
        }
        (best_p, finalize_s(best_s))
    }

    /// Minimum Euclidean distance from `query` to the original 1D polyline.
    pub fn closest_dist(&self, query: DVec3) -> f64 {
        let count = self.points.len();
        let seg_count = self.seg_tangents.len();
        let mut best_d2 = f64::INFINITY;
        for seg_idx in 0..seg_count {
            let a = self.points[seg_idx];
            let b = self.points[(seg_idx + 1) % count];
            let ab = b - a;
            let len_sq = ab.length_squared();
            if len_sq <= DIR_EPS * DIR_EPS {
                continue;
            }
            let t = ((query - a).dot(ab) / len_sq).clamp(0.0, 1.0);
            let cand = a + ab * t;
            best_d2 = best_d2.min(cand.distance_squared(query));
        }
        best_d2.sqrt()
    }
}

/// Per-vertex role inside a decomposed [`FeatureNetwork`].
#[derive(Clone, Copy)]
pub enum FeatureVertexRole {
    Pinned,
    Slide {
        curve_idx: usize,
        initial_s: f64,
        plane: Option<(DVec3, DVec3)>,
        s_range: Option<(f64, f64)>,
    },
    ExternalSlide,
}

/// Decomposed 1D feature curves and vertex roles for [`crate::relax::relax`].
pub struct FeatureNetwork {
    pub curves: Vec<FeatureCurve>,
    pub roles: BTreeMap<usize, FeatureVertexRole>,
    pub sliding_count: usize,
    pub pinned_count: usize,
}

#[derive(Clone, Copy)]
enum RawVertexClass {
    Pinned,
    ExternalSlide,
    Smooth { plane: Option<(DVec3, DVec3)> },
}

fn canon_edge(a: usize, b: usize) -> (usize, usize) {
    (a.min(b), a.max(b))
}

fn validate_feature_edges(
    feature_edges: &[[u64; 2]],
    input: &FeatureGraphInput<'_>,
) -> Result<BTreeSet<(usize, usize)>, String> {
    let mesh_edges: BTreeSet<(usize, usize)> = input.unique_edges.iter().copied().collect();
    let mut feat_edges = BTreeSet::new();
    for (idx, &[id_a, id_b]) in feature_edges.iter().enumerate() {
        let rows_a = input
            .lookup
            .get(&id_a)
            .ok_or_else(|| format!("feature_edges[{idx}] references unknown point ID {id_a}"))?;
        let rows_b = input
            .lookup
            .get(&id_b)
            .ok_or_else(|| format!("feature_edges[{idx}] references unknown point ID {id_b}"))?;
        let cu = input.twins[rows_a[0]] as usize;
        let cv = input.twins[rows_b[0]] as usize;
        if !input.used[cu] {
            return Err(format!("feature_edges[{idx}] point ID {id_a} is unused on the surface"));
        }
        if !input.used[cv] {
            return Err(format!("feature_edges[{idx}] point ID {id_b} is unused on the surface"));
        }
        if cu == cv {
            return Err(format!("feature_edges[{idx}] endpoints must be distinct, got {id_a}"));
        }
        let edge = canon_edge(cu, cv);
        if !mesh_edges.contains(&edge) {
            return Err(format!(
                "feature_edges[{idx}] ({id_a}, {id_b}) is not a polygon edge of the mesh"
            ));
        }
        feat_edges.insert(edge);
    }
    Ok(feat_edges)
}

fn classify_vertex(u: usize, nbrs: &[usize], input: &FeatureGraphInput<'_>, cos_corner: f64) -> RawVertexClass {
    if input.fixed_canon[u] || input.canon_w[u] <= 0.0 || nbrs.len() != 2 {
        return RawVertexClass::Pinned;
    }
    let a = nbrs[0];
    let b = nbrs[1];
    let in_vec = input.orig_pos[u] - input.orig_pos[a];
    let out_vec = input.orig_pos[b] - input.orig_pos[u];
    let in_len = in_vec.length();
    let out_len = out_vec.length();
    if in_len <= DIR_EPS || out_len <= DIR_EPS {
        return RawVertexClass::Pinned;
    }
    let d_in = in_vec / in_len;
    let d_out = out_vec / out_len;
    let cos_bend = d_in.dot(d_out).clamp(-1.0, 1.0);
    if cos_bend <= cos_corner + CORNER_COS_TOL {
        return RawVertexClass::Pinned;
    }
    let plane = match input.slide_hints.get(&u) {
        Some(&SlideHint::Plane { origin, normal }) => {
            let coplanar = [a, u, b]
                .into_iter()
                .all(|v| (input.orig_pos[v] - origin).dot(normal).abs() <= PLANE_COPLANAR_TOL_M);
            if !coplanar {
                return RawVertexClass::Pinned;
            }
            Some((origin, normal))
        }
        Some(SlideHint::ExternalCurve) => return RawVertexClass::ExternalSlide,
        None => None,
    };
    if input.is_boundary[u]
        && input.boundary_mode != BoundaryMode::Free
        && !(input.bdy_adj[u].contains(&a) && input.bdy_adj[u].contains(&b))
    {
        return RawVertexClass::Pinned;
    }
    RawVertexClass::Smooth { plane }
}

fn trace_open_chains(
    feat_adj: &BTreeMap<usize, Vec<usize>>,
    classes: &BTreeMap<usize, RawVertexClass>,
    orig_pos: &[DVec3],
    visited: &mut BTreeSet<(usize, usize)>,
    curves: &mut Vec<FeatureCurve>,
    roles: &mut BTreeMap<usize, FeatureVertexRole>,
) -> Result<(), String> {
    for (&start, &cls) in classes {
        if matches!(cls, RawVertexClass::Smooth { .. }) {
            continue;
        }
        for &next in &feat_adj[&start] {
            if !visited.insert(canon_edge(start, next)) {
                continue;
            }
            let mut verts = vec![start, next];
            let mut prev = start;
            let mut curr = next;
            while matches!(classes[&curr], RawVertexClass::Smooth { .. }) {
                let nbrs = &feat_adj[&curr];
                let nxt = if nbrs[0] == prev { nbrs[1] } else { nbrs[0] };
                visited.insert(canon_edge(curr, nxt));
                verts.push(nxt);
                prev = curr;
                curr = nxt;
            }
            if verts.len() > 2 {
                let pts: Vec<DVec3> = verts.iter().map(|&v| orig_pos[v]).collect();
                let curve = FeatureCurve::new(pts, false)?;
                let curve_idx = curves.len();
                for (i, &v) in verts.iter().enumerate().take(verts.len() - 1).skip(1) {
                    let plane = match classes[&v] {
                        RawVertexClass::Smooth { plane } => plane,
                        RawVertexClass::Pinned | RawVertexClass::ExternalSlide => None,
                    };
                    let s_range = plane.and_then(|(origin, normal)| curve.coplanar_s_range(i, origin, normal));
                    roles.insert(
                        v,
                        FeatureVertexRole::Slide {
                            curve_idx,
                            initial_s: curve.cum_len[i],
                            plane,
                            s_range,
                        },
                    );
                }
                curves.push(curve);
            }
        }
    }
    Ok(())
}

fn trace_closed_loops(
    feat_edges: &BTreeSet<(usize, usize)>,
    feat_adj: &BTreeMap<usize, Vec<usize>>,
    classes: &BTreeMap<usize, RawVertexClass>,
    orig_pos: &[DVec3],
    visited: &mut BTreeSet<(usize, usize)>,
    curves: &mut Vec<FeatureCurve>,
    roles: &mut BTreeMap<usize, FeatureVertexRole>,
) -> Result<(), String> {
    for &(u0, v0) in feat_edges {
        if !visited.insert((u0, v0)) {
            continue;
        }
        let mut verts = vec![u0, v0];
        let mut prev = u0;
        let mut curr = v0;
        loop {
            let nbrs = &feat_adj[&curr];
            let nxt = if nbrs[0] == prev { nbrs[1] } else { nbrs[0] };
            visited.insert(canon_edge(curr, nxt));
            if nxt == u0 {
                break;
            }
            verts.push(nxt);
            prev = curr;
            curr = nxt;
        }
        let pts: Vec<DVec3> = verts.iter().map(|&v| orig_pos[v]).collect();
        let curve = FeatureCurve::new(pts, true)?;
        let curve_idx = curves.len();
        for (i, &v) in verts.iter().enumerate() {
            let plane = match classes[&v] {
                RawVertexClass::Smooth { plane } => plane,
                RawVertexClass::Pinned | RawVertexClass::ExternalSlide => None,
            };
            let s_range = plane.and_then(|(origin, normal)| curve.coplanar_s_range(i, origin, normal));
            roles.insert(
                v,
                FeatureVertexRole::Slide {
                    curve_idx,
                    initial_s: curve.cum_len[i],
                    plane,
                    s_range,
                },
            );
        }
        curves.push(curve);
    }
    Ok(())
}

impl FeatureNetwork {
    pub fn build(feature_edges: &[[u64; 2]], input: &FeatureGraphInput<'_>) -> Result<Self, String> {
        if feature_edges.is_empty() {
            return Ok(Self {
                curves: Vec::new(),
                roles: BTreeMap::new(),
                sliding_count: 0,
                pinned_count: 0,
            });
        }
        let feat_edges = validate_feature_edges(feature_edges, input)?;
        let mut feat_adj: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for &(u, v) in &feat_edges {
            feat_adj.entry(u).or_default().push(v);
            feat_adj.entry(v).or_default().push(u);
        }
        let cos_corner = input.corner_angle_deg.to_radians().cos();
        let classes: BTreeMap<usize, RawVertexClass> = feat_adj
            .iter()
            .map(|(&u, nbrs)| (u, classify_vertex(u, nbrs, input, cos_corner)))
            .collect();

        let mut visited = BTreeSet::new();
        let mut curves = Vec::new();
        let mut roles = BTreeMap::new();
        trace_open_chains(
            &feat_adj,
            &classes,
            input.orig_pos,
            &mut visited,
            &mut curves,
            &mut roles,
        )?;
        trace_closed_loops(
            &feat_edges,
            &feat_adj,
            &classes,
            input.orig_pos,
            &mut visited,
            &mut curves,
            &mut roles,
        )?;

        let mut sliding_count = 0_usize;
        let mut pinned_count = 0_usize;
        for (&u, &cls) in &classes {
            match cls {
                RawVertexClass::Pinned => {
                    roles.insert(u, FeatureVertexRole::Pinned);
                    pinned_count += 1;
                }
                RawVertexClass::ExternalSlide => {
                    roles.insert(u, FeatureVertexRole::ExternalSlide);
                }
                RawVertexClass::Smooth { .. } => {
                    sliding_count += 1;
                }
            }
        }
        Ok(Self {
            curves,
            roles,
            sliding_count,
            pinned_count,
        })
    }

    pub fn max_curve_deviation_m(&self, orig_pos: &[DVec3], out_pos: &[DVec3]) -> f64 {
        let mut max_dev = 0.0_f64;
        for (&u, &role) in &self.roles {
            let dev = match role {
                FeatureVertexRole::Pinned => out_pos[u].distance(orig_pos[u]),
                FeatureVertexRole::Slide { curve_idx, .. } => self.curves[curve_idx].closest_dist(out_pos[u]),
                FeatureVertexRole::ExternalSlide => continue,
            };
            max_dev = max_dev.max(dev);
        }
        max_dev
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn feature_curve_open_closed_and_orientation_invariance() {
        let pts = vec![
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(0.1, 0.0, 0.0),
            DVec3::new(0.2, 0.05, 0.0),
            DVec3::new(0.3, 0.12, 0.02),
        ];
        let fwd = FeatureCurve::new(pts.clone(), false).expect("fwd");
        let mut rev_pts = pts;
        rev_pts.reverse();
        let rev = FeatureCurve::new(rev_pts, false).expect("rev");

        let s_fwd = fwd.cum_len[1];
        let s_rev = rev.total_len - s_fwd;
        let (p_fwd, t_fwd) = fwd.eval_at_s(s_fwd);
        let (p_rev, t_rev) = rev.eval_at_s(s_rev);
        assert!(p_fwd.distance(p_rev) < 1e-12);
        assert!((t_fwd + t_rev).length() < 1e-12);

        let delta = DVec3::new(0.03, 0.02, 0.005);
        let (p1, _) = fwd.advance(s_fwd, delta.dot(t_fwd), p_fwd, None, None, None);
        let (p2, _) = rev.advance(s_rev, delta.dot(t_rev), p_rev, None, None, None);
        assert!(p1.distance(p2) < 1e-12);
        assert!(fwd.closest_dist(p1) < 1e-12);

        // Closed square loop wraps cleanly around total_len.
        let sq = vec![
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(1.0, 0.0, 0.0),
            DVec3::new(1.0, 1.0, 0.0),
            DVec3::new(0.0, 1.0, 0.0),
        ];
        let closed = FeatureCurve::new(sq, true).expect("closed");
        let (p_wrap, _) = closed.eval_at_s(-0.25);
        assert!(p_wrap.distance(DVec3::new(0.0, 0.25, 0.0)) < 1e-12);
    }

    #[test]
    fn teardrop_loop_with_single_sharp_corner_pins_corner_and_slides_interior() {
        // 16-vertex closed teardrop with one sharp apex at vertex 0 (~90 deg corner) and 15 smooth interior vertices.
        let n = 16_usize;
        let mut pts = Vec::with_capacity(n);
        for i in 0..n {
            let t = std::f64::consts::TAU * f64::from(u32::try_from(i).expect("i"))
                / f64::from(u32::try_from(n).expect("n"));
            // Parametric teardrop: x = sin(t) * sin(t/2), y = 1 - cos(t) (smooth everywhere except sharp apex at t=0).
            let x = t.sin() * (0.5 * t).sin();
            let y = 1.0 - t.cos();
            pts.push(DVec3::new(x, y, 0.0));
        }
        let lookup: crate::Rows = (0..n).map(|i| (u64::try_from(i).expect("id"), vec![i])).collect();
        let twins: Vec<u32> = (0..n).map(|i| u32::try_from(i).expect("i")).collect();
        let used = vec![true; n];
        let fixed = vec![false; n];
        let canon_w = vec![1.0; n];
        let edges: Vec<(usize, usize)> = (0..n).map(|i| canon_edge(i, (i + 1) % n)).collect();
        let feat_edges: Vec<[u64; 2]> = (0..n)
            .map(|i| [u64::try_from(i).expect("i"), u64::try_from((i + 1) % n).expect("j")])
            .collect();
        let is_bdy = vec![false; n];
        let bdy_adj = vec![Vec::new(); n];
        let hints = BTreeMap::new();

        let net = FeatureNetwork::build(
            &feat_edges,
            &FeatureGraphInput {
                lookup: &lookup,
                twins: &twins,
                used: &used,
                fixed_canon: &fixed,
                canon_w: &canon_w,
                unique_edges: &edges,
                is_boundary: &is_bdy,
                bdy_adj: &bdy_adj,
                boundary_mode: BoundaryMode::Fix,
                slide_hints: &hints,
                orig_pos: &pts,
                corner_angle_deg: 45.0,
            },
        )
        .expect("teardrop");
        assert_eq!(net.pinned_count, 1);
        assert_eq!(net.sliding_count, n - 1);
        assert_eq!(net.curves.len(), 1);
        assert!(matches!(net.roles[&0], FeatureVertexRole::Pinned));
    }

    #[test]
    fn degenerate_micro_edge_pins_adjacent_vertices_without_error() {
        let pts = vec![
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(0.1, 0.0, 0.0),
            DVec3::new(0.1 + 1e-14, 0.0, 0.0),
            DVec3::new(0.2, 0.0, 0.0),
        ];
        let lookup: crate::Rows = (0..4_u64)
            .map(|id| (id, vec![usize::try_from(id).expect("id")]))
            .collect();
        let twins: Vec<u32> = (0..4).collect();
        let used = vec![true; 4];
        let fixed = vec![false; 4];
        let canon_w = vec![1.0; 4];
        let edges = vec![(0, 1), (1, 2), (2, 3)];
        let feat_edges = vec![[0, 1], [1, 2], [2, 3]];
        let is_bdy = vec![false; 4];
        let bdy_adj = vec![Vec::new(); 4];
        let hints = BTreeMap::new();

        let net = FeatureNetwork::build(
            &feat_edges,
            &FeatureGraphInput {
                lookup: &lookup,
                twins: &twins,
                used: &used,
                fixed_canon: &fixed,
                canon_w: &canon_w,
                unique_edges: &edges,
                is_boundary: &is_bdy,
                bdy_adj: &bdy_adj,
                boundary_mode: BoundaryMode::Fix,
                slide_hints: &hints,
                orig_pos: &pts,
                corner_angle_deg: 45.0,
            },
        )
        .expect("micro edge");
        assert_eq!(net.pinned_count, 4);
        assert_eq!(net.sliding_count, 0);
        assert!(net.curves.is_empty());
    }

    #[test]
    fn coplanar_s_range_clamps_partial_inplane_open_and_closed_curves() {
        // Open chain: segments 0 and 1 lie in X=0, segment 2 leaves X=0.
        let open = FeatureCurve::new(
            vec![
                DVec3::new(0.0, 0.0, 0.0),
                DVec3::new(0.0, 0.03, 0.0),
                DVec3::new(0.0, 0.06, 0.0),
                DVec3::new(0.09, 0.21, 0.0),
            ],
            false,
        )
        .expect("open");
        let range = open.coplanar_s_range(1, DVec3::ZERO, DVec3::X).expect("open range");
        assert!((range.0 - 0.0).abs() < 1e-12);
        assert!((range.1 - 0.06).abs() < 1e-12);
        let (pt, next_s) = open.advance(
            0.03,
            0.5,
            DVec3::new(0.0, 0.03, 0.0),
            Some((DVec3::ZERO, DVec3::X)),
            Some(range),
            None,
        );
        assert!((next_s - 0.06).abs() < 1e-12);
        assert!(pt.distance(DVec3::new(0.0, 0.06, 0.0)) < 1e-12);
        assert!(open.closest_dist(pt) < 1e-12);

        // Closed loop where segments 5 (v5->v0) and 0 (v0->v1) lie in X=0 while the rest bows into +X.
        let closed = FeatureCurve::new(
            vec![
                DVec3::new(0.0, 0.0, 0.0),
                DVec3::new(0.0, 0.1, 0.0),
                DVec3::new(0.1, 0.2, 0.0),
                DVec3::new(0.2, 0.1, 0.0),
                DVec3::new(0.2, -0.1, 0.0),
                DVec3::new(0.0, -0.1, 0.0),
            ],
            true,
        )
        .expect("closed");
        let c_range = closed.coplanar_s_range(0, DVec3::ZERO, DVec3::X).expect("closed range");
        assert!((c_range.0 - (-0.1)).abs() < 1e-12);
        assert!((c_range.1 - 0.1).abs() < 1e-12);
        let (pt_back, s_back) = closed.advance(
            0.0,
            -0.5,
            DVec3::ZERO,
            Some((DVec3::ZERO, DVec3::X)),
            Some(c_range),
            None,
        );
        assert!((s_back - (-0.1)).abs() < 1e-12);
        assert!(pt_back.distance(DVec3::new(0.0, -0.1, 0.0)) < 1e-12);
        assert!(closed.closest_dist(pt_back) < 1e-12);
    }
}
