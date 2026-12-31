//! Multi-obstacle `Parry3D` BVH clearance queries with smooth obstacle normals and non-double-pushing envelopes.

use crate::bvh::{Aabb, AabbBvh};
use crate::signed_surface::SignedSurface;
use glam::{DVec3, Vec3};
use kata_model::Mesh;
use rayon::prelude::*;
use std::sync::Arc;

const AABB_PAD: f64 = 1e-4;
const CLEARANCE_EPS: f64 = 1e-6;
const CLEARANCE_MARGIN: f64 = 1e-6;
const PENETRATION_EPS: f64 = 1e-5;
const OPEN_BACK_DEPTH_MIN: f64 = 0.012;
const OPEN_BACK_DEPTH_FACTOR: f64 = 2.0;
const MAX_RESOLVE_ITERS: usize = 6;
const PUSH_LEN_EPS: f64 = 1e-12;
const STEP_SQ_EPS: f64 = 1e-24;
const MAX_SMOOTH_MIN_TOP_K: usize = 3;

/// Whether translating the first triangle by `push` meets the second after leaving its starting position.
#[must_use]
pub fn swept_contact(moving: [DVec3; 3], other: [DVec3; 3], push: DVec3) -> bool {
    use parry3d_f64::{
        math::Pose,
        query::{ShapeCastOptions, details::cast_shapes_support_map_support_map},
        shape::Triangle,
    };
    let triangle = |[a, b, c]: [DVec3; 3]| Triangle::new(a, b, c);
    cast_shapes_support_map_support_map(
        &Pose::identity(),
        -push,
        &triangle(moving),
        &triangle(other),
        ShapeCastOptions::with_max_time_of_impact(1.0),
    )
    .is_some_and(|hit| hit.time_of_impact > 0.0)
}

fn cubic_smin(a: f64, b: f64, blend_m: f64) -> f64 {
    if blend_m <= 0.0 {
        return a.min(b);
    }
    let h = (blend_m - (a - b).abs()).max(0.0) / blend_m;
    ((blend_m / 6.0) * h * h).mul_add(-h, a.min(b))
}

fn insert_top_k(best: &mut [f64; MAX_SMOOTH_MIN_TOP_K], count: &mut usize, cap: usize, value: f64) {
    let mut pos = *count;
    if pos == cap && value >= best[cap - 1] {
        return;
    }
    if pos < cap {
        *count += 1;
    } else {
        pos = cap - 1;
    }
    while pos > 0 && value < best[pos - 1] {
        best[pos] = best[pos - 1];
        pos -= 1;
    }
    best[pos] = value;
}

/// How far behind an open sheet a point still counts as inside.
#[must_use]
pub fn open_back_depth(clearance_m: f64) -> f64 {
    (clearance_m * OPEN_BACK_DEPTH_FACTOR).max(OPEN_BACK_DEPTH_MIN)
}

fn push_from_clearance(
    cur: DVec3,
    signed: f64,
    foot: DVec3,
    n_smooth: DVec3,
    target_clearance: f64,
) -> Option<(DVec3, f64)> {
    if signed < 0.0 {
        let full_push = (foot - cur) + n_smooth * target_clearance;
        let len = full_push.length();
        (len > PUSH_LEN_EPS).then(|| (full_push / len, len))
    } else {
        let dir = if signed > 0.0 {
            (cur - foot).try_normalize().unwrap_or(n_smooth)
        } else {
            n_smooth
        };
        let amount = (target_clearance - signed).max(0.0);
        (amount > PUSH_LEN_EPS).then_some((dir, amount))
    }
}

fn combine_pushes(pushes: &mut [(DVec3, f64)]) -> DVec3 {
    pushes.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut step = DVec3::ZERO;
    for &(unit_dir, amount) in pushes.iter() {
        let rem = amount - step.dot(unit_dir).max(0.0);
        if rem > 0.0 {
            step += unit_dir * rem;
        }
    }
    step
}

struct PointAudit {
    penetrating: bool,
    below: bool,
    push: DVec3,
    closed_pens: Vec<(usize, DVec3)>,
}

/// Combined single-pass audit and initial clearance resolution result.
pub struct AuditResolve {
    pub penetrating: usize,
    pub below_clearance: usize,
    pub pushes: Vec<DVec3>,
    pub below_mask: Vec<bool>,
    /// `(point_index, obstacle_index, smooth_normal)` for each penetration against a closed obstacle.
    pub closed_penetrations: Vec<(usize, usize, DVec3)>,
}

/// BVH-accelerated collection of closed or open obstacle surfaces for fast multi-obstacle clearance queries.
pub struct ObstacleSet {
    obstacles: Vec<Arc<SignedSurface>>,
    bvh: AabbBvh,
}

impl ObstacleSet {
    /// Builds or reuses cached per-obstacle `Parry3D` BVHs in parallel and indexes them in an obstacle-level AABB BVH.
    pub fn new(meshes: &[&Mesh]) -> Result<Self, String> {
        let built: Vec<Option<(Arc<SignedSurface>, Aabb)>> = meshes
            .par_iter()
            .map(|mesh| SignedSurface::from_obstacle_cached(mesh, AABB_PAD))
            .collect::<Result<Vec<_>, _>>()?;
        let mut obstacles = Vec::with_capacity(built.len());
        let mut aabbs = Vec::with_capacity(built.len());
        for (surface, aabb) in built.into_iter().flatten() {
            obstacles.push(surface);
            aabbs.push(aabb);
        }
        let bvh = AabbBvh::build(&aabbs);
        Ok(Self { obstacles, bvh })
    }

    /// Number of non-empty obstacle surfaces indexed.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.obstacles.len()
    }

    /// Obstacles whose sign uses local winding and a bounded reach behind the surface.
    #[must_use]
    pub fn open_count(&self) -> usize {
        self.obstacles.iter().filter(|surface| !surface.is_closed()).count()
    }

    /// Returns `true` when no non-empty obstacle surfaces were indexed.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.obstacles.is_empty()
    }

    /// Returns `(signed_distance, outward_unit_dir)` for `point` relative to obstacle `obs_idx`.
    #[must_use]
    pub fn obstacle_side_dir(&self, obs_idx: usize, point: DVec3) -> Option<(f64, DVec3)> {
        let (signed, foot, n_smooth) = self.obstacles[obs_idx].signed_clearance(point)?;
        let dir = if signed > 0.0 {
            (point - foot).try_normalize().unwrap_or(n_smooth)
        } else {
            n_smooth
        };
        Some((signed, dir))
    }

    /// Returns `(signed_distance, outward_unit_dir)` for `point` relative to obstacle `idx`. The distance is the one to the
    /// nearest point, also beside an edge, where the one along the smooth normal can be near zero. A point further than
    /// `behind_m` behind an open obstacle is not inside, but on its other side, and gets `None`.
    #[must_use]
    pub fn side(&self, idx: usize, point: DVec3, behind_m: f64) -> Option<(f64, DVec3)> {
        let obstacle = &self.obstacles[idx];
        let (signed, foot, n_smooth) = obstacle.signed_clearance(point)?;
        let far = point.distance(foot);
        // This near to the foot, the way from it is a rounding error.
        let outward = if signed > PENETRATION_EPS {
            (point - foot) / far
        } else {
            n_smooth
        };
        (signed > 0.0 || obstacle.is_closed() || far <= behind_m).then_some((far.copysign(signed), outward))
    }

    /// Obstacles whose bounds come within `reach_m` of `point`.
    #[must_use]
    pub fn near(&self, point: DVec3, reach_m: f64) -> Vec<usize> {
        let mut found = Vec::new();
        self.bvh.query(point, reach_m, &mut found);
        found
    }

    /// Counts `(penetrating, below_clearance)` across active points in parallel.
    #[must_use]
    pub fn audit_points(&self, points: &[DVec3], active: &[bool], clearance_m: f64) -> (usize, usize) {
        if self.is_empty() {
            return (0, 0);
        }
        let max_open_depth = open_back_depth(clearance_m);
        let query_pad = max_open_depth.max(clearance_m) + AABB_PAD;
        let flags: Vec<(bool, bool)> = points
            .par_iter()
            .zip(active.par_iter())
            .map_init(Vec::new, |candidates, (&pt, &is_active)| {
                if !is_active {
                    return (false, false);
                }
                self.bvh.query(pt, query_pad, candidates);
                let mut pen = false;
                let mut below = false;
                for &obs_idx in candidates.iter() {
                    if let Some((signed, _, _)) = self.obstacles[obs_idx].signed_clearance_bounded(pt, max_open_depth) {
                        if signed < -PENETRATION_EPS {
                            pen = true;
                            below = true;
                            break;
                        }
                        if signed < clearance_m - CLEARANCE_EPS {
                            below = true;
                        }
                    }
                }
                (pen, below)
            })
            .collect();
        let mut penetrating = 0_usize;
        let mut below_clearance = 0_usize;
        for (pen, below) in flags {
            penetrating += usize::from(pen);
            below_clearance += usize::from(below);
        }
        (penetrating, below_clearance)
    }

    fn audit_and_resolve_point(
        &self,
        pt: DVec3,
        clearance_m: f64,
        candidates: &mut Vec<usize>,
        pushes: &mut Vec<(DVec3, f64)>,
    ) -> PointAudit {
        let target_clearance = clearance_m + CLEARANCE_MARGIN;
        let max_open_depth = open_back_depth(clearance_m);
        let query_pad = max_open_depth.max(target_clearance) + AABB_PAD;
        self.bvh.query(pt, query_pad, candidates);
        if candidates.is_empty() {
            return PointAudit {
                penetrating: false,
                below: false,
                push: DVec3::ZERO,
                closed_pens: Vec::new(),
            };
        }
        pushes.clear();
        let mut penetrating = false;
        let mut below = false;
        let mut closed_pens = Vec::new();
        for &obs_idx in candidates.iter() {
            let obs = &self.obstacles[obs_idx];
            let Some((signed, foot, n_smooth)) = obs.signed_clearance_bounded(pt, max_open_depth) else {
                continue;
            };
            if signed < -PENETRATION_EPS {
                penetrating = true;
            }
            if signed < 0.0 && obs.is_closed() {
                closed_pens.push((obs_idx, n_smooth));
            }
            if signed >= clearance_m - CLEARANCE_EPS {
                continue;
            }
            below = true;
            if let Some(push) = push_from_clearance(pt, signed, foot, n_smooth, target_clearance) {
                pushes.push(push);
            }
        }
        if pushes.is_empty() {
            return PointAudit {
                penetrating,
                below,
                push: DVec3::ZERO,
                closed_pens,
            };
        }
        let step0 = combine_pushes(pushes);
        if step0.length_squared() <= STEP_SQ_EPS {
            return PointAudit {
                penetrating,
                below,
                push: DVec3::ZERO,
                closed_pens,
            };
        }
        let mut cur = pt + step0;
        for _ in 1..MAX_RESOLVE_ITERS {
            self.bvh.query(cur, query_pad, candidates);
            pushes.clear();
            for &obs_idx in candidates.iter() {
                let Some((signed, foot, n_smooth)) =
                    self.obstacles[obs_idx].signed_clearance_bounded(cur, max_open_depth)
                else {
                    continue;
                };
                if signed >= clearance_m - CLEARANCE_EPS {
                    continue;
                }
                if let Some(push) = push_from_clearance(cur, signed, foot, n_smooth, target_clearance) {
                    pushes.push(push);
                }
            }
            if pushes.is_empty() {
                break;
            }
            let step = combine_pushes(pushes);
            if step.length_squared() <= STEP_SQ_EPS {
                break;
            }
            cur += step;
        }
        PointAudit {
            penetrating,
            below,
            push: cur - pt,
            closed_pens,
        }
    }

    /// Audits active points and computes initial outward clearance pushes in a single BVH pass.
    #[must_use]
    pub fn audit_and_resolve(&self, points: &[DVec3], active: &[bool], clearance_m: f64) -> AuditResolve {
        if self.is_empty() {
            return AuditResolve {
                penetrating: 0,
                below_clearance: 0,
                pushes: vec![DVec3::ZERO; points.len()],
                below_mask: vec![false; points.len()],
                closed_penetrations: Vec::new(),
            };
        }
        let rows: Vec<PointAudit> = points
            .par_iter()
            .zip(active.par_iter())
            .map_init(
                || (Vec::new(), Vec::new()),
                |(candidates, pushes), (&pt, &is_active)| {
                    if !is_active {
                        return PointAudit {
                            penetrating: false,
                            below: false,
                            push: DVec3::ZERO,
                            closed_pens: Vec::new(),
                        };
                    }
                    self.audit_and_resolve_point(pt, clearance_m, candidates, pushes)
                },
            )
            .collect();

        let mut penetrating = 0_usize;
        let mut below_clearance = 0_usize;
        let mut pushes = Vec::with_capacity(points.len());
        let mut below_mask = Vec::with_capacity(points.len());
        let mut closed_penetrations = Vec::new();
        for (idx, row) in rows.into_iter().enumerate() {
            penetrating += usize::from(row.penetrating);
            below_clearance += usize::from(row.below);
            pushes.push(row.push);
            below_mask.push(row.below);
            for (obs_idx, n_smooth) in row.closed_pens {
                closed_penetrations.push((idx, obs_idx, n_smooth));
            }
        }
        AuditResolve {
            penetrating,
            below_clearance,
            pushes,
            below_mask,
            closed_penetrations,
        }
    }

    /// Computes the minimum outward push vector needed for `start` to clear all obstacles by `clearance_m`,
    /// optionally enforcing same-side projections for closed obstacles via `hint_for_obs`.
    fn resolve_single_inner(
        &self,
        start: DVec3,
        clearance_m: f64,
        candidates: &mut Vec<usize>,
        hint_for_obs: impl Fn(usize) -> Option<DVec3>,
    ) -> DVec3 {
        let target_clearance = clearance_m + CLEARANCE_MARGIN;
        let max_open_depth = open_back_depth(clearance_m);
        let query_pad = max_open_depth.max(target_clearance) + AABB_PAD;
        let mut cur = start;
        let mut pushes: Vec<(DVec3, f64)> = Vec::new();
        for _ in 0..MAX_RESOLVE_ITERS {
            self.bvh.query(cur, query_pad, candidates);
            pushes.clear();
            for &obs_idx in candidates.iter() {
                let obs = &self.obstacles[obs_idx];
                let cleared = hint_for_obs(obs_idx).map_or_else(
                    || obs.signed_clearance_bounded(cur, max_open_depth),
                    |ref_dir| obs.signed_clearance_aligned(cur, ref_dir, max_open_depth),
                );
                let Some((signed, foot, n_smooth)) = cleared else {
                    continue;
                };
                if signed >= clearance_m - CLEARANCE_EPS {
                    continue;
                }
                if let Some(push) = push_from_clearance(cur, signed, foot, n_smooth, target_clearance) {
                    pushes.push(push);
                }
            }
            if pushes.is_empty() {
                break;
            }
            let step = combine_pushes(&mut pushes);
            if step.length_squared() <= STEP_SQ_EPS {
                break;
            }
            cur += step;
        }
        cur - start
    }

    /// Computes a single point's outward push vector using per-obstacle same-side reference hints.
    #[must_use]
    pub fn resolve_point_with_hints(&self, start: DVec3, clearance_m: f64, hints: &[(usize, DVec3)]) -> DVec3 {
        if self.is_empty() {
            return DVec3::ZERO;
        }
        let mut candidates = Vec::new();
        self.resolve_single_inner(start, clearance_m, &mut candidates, |obs_idx| {
            hints.iter().find_map(|&(idx, dir)| (idx == obs_idx).then_some(dir))
        })
    }

    /// Computes per-point outward clearance push vectors in parallel for all active points.
    #[must_use]
    pub fn resolve_points(&self, points: &[DVec3], active: &[bool], clearance_m: f64) -> Vec<DVec3> {
        self.resolve_points_with_hints(points, active, clearance_m, &[])
    }

    /// Computes per-point outward clearance push vectors in parallel, applying optional per-obstacle side hints.
    #[must_use]
    pub fn resolve_points_with_hints(
        &self,
        points: &[DVec3],
        active: &[bool],
        clearance_m: f64,
        side_hints: &[(usize, Vec<Option<DVec3>>)],
    ) -> Vec<DVec3> {
        if self.is_empty() {
            return vec![DVec3::ZERO; points.len()];
        }
        points
            .par_iter()
            .zip(active.par_iter())
            .enumerate()
            .map_init(Vec::new, |candidates, (pt_idx, (&pt, &is_active))| {
                if !is_active {
                    return DVec3::ZERO;
                }
                self.resolve_single_inner(pt, clearance_m, candidates, |obs_idx| {
                    side_hints
                        .iter()
                        .find_map(|(idx, per_pt)| (*idx == obs_idx).then(|| per_pt[pt_idx]).flatten())
                })
            })
            .collect()
    }

    /// Evaluates overlap-capped `C^2` cubic polynomial smooth-min signed distances to the nearest `top_k`
    /// (`1..=3`) obstacles within `reach_m` for each active point in parallel.
    #[must_use]
    pub fn smooth_min_signed_distances(
        &self,
        points: &[[f32; 3]],
        active: &[bool],
        reach_m: f64,
        blend_m: f64,
        top_k: usize,
    ) -> Vec<Option<f64>> {
        if self.is_empty() || points.is_empty() {
            return vec![None; points.len()];
        }
        let k_cap = top_k.clamp(1, MAX_SMOOTH_MIN_TOP_K);
        let blend = blend_m.max(0.0);
        let max_open_depth = open_back_depth(reach_m);
        let query_pad = max_open_depth.max(reach_m + blend) + AABB_PAD;

        points
            .par_iter()
            .zip(active.par_iter())
            .map_init(Vec::new, |candidates, (&raw_pt, &is_active)| {
                if !is_active {
                    return None;
                }
                let pt = Vec3::from(raw_pt).as_dvec3();
                self.bvh.query(pt, query_pad, candidates);
                if candidates.is_empty() {
                    return None;
                }
                let mut best = [f64::INFINITY; MAX_SMOOTH_MIN_TOP_K];
                let mut count = 0_usize;
                for &obs_idx in candidates.iter() {
                    if let Some((signed, _, _)) = self.obstacles[obs_idx].signed_clearance_bounded(pt, max_open_depth) {
                        insert_top_k(&mut best, &mut count, k_cap, signed);
                    }
                }
                if count == 0 {
                    return None;
                }
                let mut dist = best[0];
                if blend > 0.0 && count >= 2 {
                    for &next in &best[1..count] {
                        if next - best[0] < blend {
                            dist = cubic_smin(dist, next, blend);
                        }
                    }
                }
                (dist <= reach_m).then_some(dist)
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn box_mesh(min: DVec3, max: DVec3) -> Mesh {
        let corners = [
            DVec3::new(min.x, min.y, min.z),
            DVec3::new(max.x, min.y, min.z),
            DVec3::new(max.x, max.y, min.z),
            DVec3::new(min.x, max.y, min.z),
            DVec3::new(min.x, min.y, max.z),
            DVec3::new(max.x, min.y, max.z),
            DVec3::new(max.x, max.y, max.z),
            DVec3::new(min.x, max.y, max.z),
        ];
        let positions: Vec<[f32; 3]> = corners.iter().map(|p| p.as_vec3().to_array()).collect();
        let indices: Vec<[u32; 3]> = vec![
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ];
        Mesh {
            positions: positions.into(),
            indices: indices.into(),
            ..Mesh::default()
        }
    }

    #[test]
    fn swept_faces_touch_at_crossed_edges_before_their_final_positions() {
        let moving = [
            DVec3::new(-1., -3., 0.),
            DVec3::new(1., -3., 0.),
            DVec3::new(0., 3., 0.),
        ];
        let other = [
            DVec3::new(-3., -1., 0.2),
            DVec3::new(3., -1., 0.2),
            DVec3::new(0., 1., 0.2),
        ];
        assert!(swept_contact(moving, other, DVec3::Z));
        assert!(!swept_contact(moving, other, DVec3::Z * 0.1));
        assert!(!swept_contact(moving, other, -DVec3::Z));
    }

    #[test]
    fn resolves_overlapping_boxes_without_double_push() {
        let box_a = box_mesh(DVec3::new(-0.1, -0.1, -0.1), DVec3::new(0.1, 0.1, 0.1));
        let box_b = box_mesh(DVec3::new(-0.1, -0.1, -0.1), DVec3::new(0.1, 0.1, 0.1));
        let set = ObstacleSet::new(&[&box_a, &box_b]).expect("obstacle set");
        assert_eq!(set.len(), 2);

        let pts = [
            DVec3::new(0.08, 0.0, 0.0),
            DVec3::new(0.1005, 0.0, 0.0),
            DVec3::new(0.5, 0.0, 0.0),
        ];
        let active = [true, true, true];
        let (pen, below) = set.audit_points(&pts, &active, 0.005);
        assert_eq!(pen, 1);
        assert_eq!(below, 2);

        let pushes = set.resolve_points(&pts, &active, 0.005);
        let moved: Vec<DVec3> = pts.iter().zip(&pushes).map(|(&p, &d)| p + d).collect();
        assert!((moved[0].x - 0.105).abs() < 1e-4, "got {:?}", moved[0]);
        assert!((moved[1].x - 0.105).abs() < 1e-4, "got {:?}", moved[1]);
        assert_eq!(pushes[2], DVec3::ZERO);

        let (pen_after, below_after) = set.audit_points(&moved, &active, 0.005);
        assert_eq!(pen_after, 0);
        assert_eq!(below_after, 0);
    }

    #[test]
    fn inward_wound_closed_obstacle_pushes_outward() {
        let mut inward = box_mesh(DVec3::new(-0.1, -0.1, -0.1), DVec3::new(0.1, 0.1, 0.1));
        let flipped: Vec<[u32; 3]> = inward.indices.iter().map(|&[a, b, c]| [a, c, b]).collect();
        inward.indices = flipped.into();

        let set = ObstacleSet::new(&[&inward]).expect("obstacle set");
        let pts = [DVec3::new(0.08, 0.0, 0.0), DVec3::new(0.5, 0.0, 0.0)];
        let active = [true, true];
        let (pen, _) = set.audit_points(&pts, &active, 0.005);
        assert_eq!(pen, 1);

        let pushes = set.resolve_points(&pts, &active, 0.005);
        assert!((pts[0].x + pushes[0].x - 0.105).abs() < 1e-4);
        assert_eq!(pushes[1], DVec3::ZERO);
    }

    #[test]
    fn smooth_min_top_k_caps_multi_overlap_and_fillets_adjacent_seams() {
        let box_a = box_mesh(DVec3::new(-0.04, -0.04, -0.04), DVec3::new(0.0, 0.04, 0.0));
        let box_b = box_mesh(DVec3::new(0.0, -0.04, -0.04), DVec3::new(0.04, 0.04, 0.0));
        let pair_set = ObstacleSet::new(&[&box_a, &box_b]).expect("pair set");

        // Point directly above the seam x=0, z=0.01 has equal distance 0.01 to both boxes.
        let pts = [
            [0.0_f32, 0.0, 0.01],
            [-0.03, 0.0, 0.01],
            [0.0, 0.0, 0.01],
            [0.5, 0.0, 0.5],
        ];
        let active = [true, true, false, true];
        let blend_m = 0.006;

        let hard = pair_set.smooth_min_signed_distances(&pts, &active, 0.05, 0.0, 2);
        let smooth = pair_set.smooth_min_signed_distances(&pts, &active, 0.05, blend_m, 2);

        // Seam point gets exact cubic smin fillet: d - blend_m / 6.
        let d_hard = hard[0].expect("hard seam");
        let d_smooth = smooth[0].expect("smooth seam");
        assert!((d_hard - 0.01).abs() < 1e-5, "d_hard = {d_hard}");
        assert!(
            (d_smooth - (0.01 - blend_m / 6.0)).abs() < 1e-5,
            "d_smooth = {d_smooth}"
        );

        // Far from box_b (x=-0.03, d_a=0.01, d_b=hypot(0.03, 0.01)=0.0316 > d_a + blend_m), no fillet shift.
        let d_single = smooth[1].expect("single side");
        assert!((d_single - 0.01).abs() < 1e-5, "d_single = {d_single}");

        // Inactive point and out-of-reach point both return None.
        assert!(smooth[2].is_none());
        assert!(smooth[3].is_none());

        // Overlap-capped stability: 12 identical overlapping boxes with top_k=2 must match 2 overlapping boxes.
        let duplicates: Vec<Mesh> = (0..12)
            .map(|_| box_mesh(DVec3::new(-0.04, -0.04, -0.04), DVec3::new(0.04, 0.04, 0.0)))
            .collect();
        let pair_refs: Vec<&Mesh> = duplicates.iter().take(2).collect();
        let crowd_refs: Vec<&Mesh> = duplicates.iter().collect();
        let set_pair = ObstacleSet::new(&pair_refs).expect("set pair");
        let set_crowd = ObstacleSet::new(&crowd_refs).expect("set crowd");
        let probe = [[0.0_f32, 0.0, 0.01]];
        let d_pair = set_pair.smooth_min_signed_distances(&probe, &[true], 0.05, blend_m, 2)[0].expect("d_pair");
        let d_crowd = set_crowd.smooth_min_signed_distances(&probe, &[true], 0.05, blend_m, 2)[0].expect("d_crowd");
        assert!(
            (d_pair - d_crowd).abs() < 1e-12,
            "d_pair = {d_pair}, d_crowd = {d_crowd}"
        );
        assert!((d_crowd - (0.01 - blend_m / 6.0)).abs() < 1e-5);
    }
}
