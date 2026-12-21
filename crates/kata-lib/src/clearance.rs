//! Multi-obstacle `Parry3D` BVH clearance queries with smooth obstacle normals and non-double-pushing envelopes.

use crate::bvh::{Aabb, AabbBvh};
use crate::signed_surface::SignedSurface;
use glam::DVec3;
use kata_model::Mesh;
use rayon::prelude::*;

const AABB_PAD: f64 = 1e-4;
const CLEARANCE_EPS: f64 = 1e-6;
const CLEARANCE_MARGIN: f64 = 1e-6;
const PENETRATION_EPS: f64 = 1e-5;
const OPEN_BACK_DEPTH_MIN: f64 = 0.012;
const OPEN_BACK_DEPTH_FACTOR: f64 = 2.0;
const MAX_RESOLVE_ITERS: usize = 6;
const PUSH_LEN_EPS: f64 = 1e-12;
const STEP_SQ_EPS: f64 = 1e-24;

fn open_back_depth(clearance_m: f64) -> f64 {
    (clearance_m * OPEN_BACK_DEPTH_FACTOR).max(OPEN_BACK_DEPTH_MIN)
}

/// BVH-accelerated collection of closed or open obstacle surfaces for fast multi-obstacle clearance queries.
pub struct ObstacleSet {
    obstacles: Vec<SignedSurface>,
    bvh: AabbBvh,
}

impl ObstacleSet {
    /// Builds per-obstacle `Parry3D` BVHs in parallel and indexes them in an obstacle-level AABB BVH.
    pub fn new(meshes: &[&Mesh]) -> Result<Self, String> {
        let built: Vec<Option<(SignedSurface, Aabb)>> = meshes
            .par_iter()
            .map(|mesh| SignedSurface::from_obstacle(mesh, AABB_PAD))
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

    /// Returns `true` when no non-empty obstacle surfaces were indexed.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.obstacles.is_empty()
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

    /// Computes the minimum outward push vector needed for `start` to clear all obstacles by `clearance_m`.
    fn resolve_single(&self, start: DVec3, clearance_m: f64, candidates: &mut Vec<usize>) -> DVec3 {
        let target_clearance = clearance_m + CLEARANCE_MARGIN;
        let max_open_depth = open_back_depth(clearance_m);
        let query_pad = max_open_depth.max(target_clearance) + AABB_PAD;
        let mut cur = start;
        let mut pushes: Vec<(DVec3, f64)> = Vec::new();
        for _ in 0..MAX_RESOLVE_ITERS {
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
                if signed < 0.0 {
                    let full_push = (foot - cur) + n_smooth * target_clearance;
                    let len = full_push.length();
                    if len > PUSH_LEN_EPS {
                        pushes.push((full_push / len, len));
                    }
                } else {
                    let dir = if signed > 0.0 {
                        (cur - foot).try_normalize().unwrap_or(n_smooth)
                    } else {
                        n_smooth
                    };
                    let amount = (target_clearance - signed).max(0.0);
                    if amount > PUSH_LEN_EPS {
                        pushes.push((dir, amount));
                    }
                }
            }
            if pushes.is_empty() {
                break;
            }
            pushes.sort_by(|a, b| b.1.total_cmp(&a.1));
            let mut step = DVec3::ZERO;
            for &(unit_dir, amount) in &pushes {
                let rem = amount - step.dot(unit_dir).max(0.0);
                if rem > 0.0 {
                    step += unit_dir * rem;
                }
            }
            if step.length_squared() <= STEP_SQ_EPS {
                break;
            }
            cur += step;
        }
        cur - start
    }

    /// Computes per-point outward clearance push vectors in parallel for all active points.
    #[must_use]
    pub fn resolve_points(&self, points: &[DVec3], active: &[bool], clearance_m: f64) -> Vec<DVec3> {
        if self.is_empty() {
            return vec![DVec3::ZERO; points.len()];
        }
        points
            .par_iter()
            .zip(active.par_iter())
            .map_init(Vec::new, |candidates, (&pt, &is_active)| {
                if is_active {
                    self.resolve_single(pt, clearance_m, candidates)
                } else {
                    DVec3::ZERO
                }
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
}
