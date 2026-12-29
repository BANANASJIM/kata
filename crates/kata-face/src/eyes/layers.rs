use std::collections::BTreeSet;

use glam::{DVec2, DVec3};
use kata_lib::intersect::{intersecting_faces, surface};
use kata_model::Mesh;

use super::frame::Eye;
use super::patch::{Follow, Patch, strip};

fn plane_slice(tri: [DVec3; 3], axis: usize, value: f64, [lo, hi]: [f64; 2]) -> Option<[(f64, f64); 2]> {
    let other = 1 - axis;
    let mut hits = [DVec2::ZERO; 4];
    let mut count = 0;
    for (u, v) in [(tri[0], tri[1]), (tri[1], tri[2]), (tri[2], tri[0])] {
        let (du, dv) = (u[axis] - value, v[axis] - value);
        if du == 0. && dv == 0. {
            if count + 2 <= hits.len() {
                hits[count] = DVec2::new(u[other], u.z);
                hits[count + 1] = DVec2::new(v[other], v.z);
                count += 2;
            }
        } else if du * dv <= 0. {
            let t = (value - u[axis]) / (v[axis] - u[axis]);
            let p = u.lerp(v, t);
            if count < hits.len() {
                hits[count] = DVec2::new(p[other], p.z);
                count += 1;
            }
        }
    }
    if count < 2 {
        return None;
    }
    let mut p0 = hits[0];
    let mut p1 = hits[0];
    for &p in &hits[1..count] {
        if p.x < p0.x || (p.x == p0.x && p.y < p0.y) {
            p0 = p;
        }
        if p.x > p1.x || (p.x == p1.x && p.y < p1.y) {
            p1 = p;
        }
    }
    if p1.x < lo || p0.x > hi {
        return None;
    }
    let clip = |coord: f64| {
        if (p1.x - p0.x).abs() <= f64::EPSILON {
            p0.y.min(p1.y)
        } else {
            let s = ((coord - p0.x) / (p1.x - p0.x)).clamp(0., 1.);
            p0.y + (p1.y - p0.y) * s
        }
    };
    let a = p0.x.max(lo);
    let b = p1.x.min(hi);
    Some([(a, clip(a)), (b, clip(b))])
}

fn clip_segment_z([(a_c, a_z), (b_c, b_z)]: [(f64, f64); 2], z_min: f64) -> Option<[(f64, f64); 2]> {
    if a_z < z_min && b_z < z_min {
        return None;
    }
    if a_z >= z_min && b_z >= z_min {
        return Some([(a_c, a_z), (b_c, b_z)]);
    }
    let t = ((z_min - a_z) / (b_z - a_z)).clamp(0., 1.);
    let mid = (a_c + (b_c - a_c) * t, z_min);
    if a_z < z_min {
        Some([mid, (b_c, b_z)])
    } else {
        Some([(a_c, a_z), mid])
    }
}

fn clip_poly_plane(poly: &mut Vec<DVec3>, axis: usize, bound: f64, keep_above: bool) {
    if poly.is_empty() {
        return;
    }
    let inside = |p: DVec3| if keep_above { p[axis] >= bound } else { p[axis] <= bound };
    let mut out = Vec::with_capacity(poly.len() + 1);
    let mut prev = *poly.last().expect("non-empty polygon");
    let mut prev_in = inside(prev);
    for &curr in poly.iter() {
        let curr_in = inside(curr);
        if curr_in != prev_in {
            let denom = curr[axis] - prev[axis];
            if denom.abs() > f64::EPSILON {
                let t = ((bound - prev[axis]) / denom).clamp(0., 1.);
                out.push(prev.lerp(curr, t));
            }
        }
        if curr_in {
            out.push(curr);
        }
        prev = curr;
        prev_in = curr_in;
    }
    *poly = out;
}

fn clip_tri_box(tri: [DVec3; 3], x: [f64; 2], y: [f64; 2], z: [f64; 2]) -> Vec<DVec3> {
    let mut poly = tri.to_vec();
    clip_poly_plane(&mut poly, 0, x[0], true);
    clip_poly_plane(&mut poly, 0, x[1], false);
    clip_poly_plane(&mut poly, 1, y[0], true);
    clip_poly_plane(&mut poly, 1, y[1], false);
    if z[0].is_finite() {
        clip_poly_plane(&mut poly, 2, z[0], true);
    }
    if z[1].is_finite() {
        clip_poly_plane(&mut poly, 2, z[1], false);
    }
    poly
}

fn eval_segment([(c0, z0), (c1, z1)]: [(f64, f64); 2], coord: f64) -> Option<f64> {
    if coord < c0 - 1e-9 || coord > c1 + 1e-9 {
        return None;
    }
    if (c1 - c0).abs() <= f64::EPSILON {
        return Some(z0.max(z1));
    }
    let s = ((coord - c0) / (c1 - c0)).clamp(0., 1.);
    Some(z0 + (z1 - z0) * s)
}

const BACKING_COLS: usize = 10;

struct BackingBox {
    x: [f64; 2],
    height: f64,
    orbit_floor: f64,
    margin: f64,
}

struct BackingRowSpec<'a> {
    left: f64,
    right: f64,
    left_target: f64,
    right_target: f64,
    far: f64,
    lateral_rear_z: Option<f64>,
    optics: &'a [[DVec3; 3]],
    margin: f64,
    skin_clear: f64,
}

fn clears_optics(optics: &[[DVec3; 3]], xy: DVec2, z: f64, margin: f64) -> bool {
    super::frame::skin_hit(optics, xy).is_none_or(|(oz, _, _)| z > oz + margin)
}

struct PoseCollider {
    positions: Vec<[f32; 3]>,
    indices: Vec<[u32; 3]>,
    is_rear: Vec<bool>,
}

fn nondegenerate_strip(xyz: &[DVec3], rows: usize, cols: usize) -> Vec<[u32; 3]> {
    strip(rows, cols, false)
        .into_iter()
        .filter(|&[a, b, c]| {
            let (pa, pb, pc) = (xyz[a as usize], xyz[b as usize], xyz[c as usize]);
            (pb - pa).cross(pc - pa).length_squared() > 1e-20
        })
        .collect()
}

fn shrink_skirt_x(poses: &[Vec<[DVec3; 3]>], anchor: f64, target: f64, y: f64, skin_clear: f64, floor_z: f64) -> f64 {
    let mut x = target;
    for _ in 0..24 {
        if (x - anchor).abs() <= 1e-4 {
            return anchor;
        }
        let ok_end = Eye::min_anterior_z(poses, DVec2::new(x, y)).is_some_and(|z| z - skin_clear > floor_z);
        let ok_mid = Eye::min_anterior_z(poses, DVec2::new(f64::midpoint(anchor, x), y))
            .is_some_and(|z| z - skin_clear > floor_z);
        if ok_end && ok_mid {
            return x;
        }
        x = anchor + 0.7 * (x - anchor);
    }
    anchor
}

impl Eye<'_> {
    pub(super) fn moving(&self, role: &str) -> bool {
        self.t.moving.iter().any(|m| m == role) && (role != "sclera" || self.support.moving_white())
    }

    /// The patches of each enabled role in the face's own frame, in a fixed order.
    #[must_use]
    pub fn layers(&self, face: &Mesh, groups: &BTreeSet<String>, backing: bool) -> Vec<(String, Vec<Patch>)> {
        let d = self.d;
        let mut layers: Vec<(&str, Vec<Patch>)> = Vec::new();
        if groups.contains("socket") {
            let white = self.sclera();
            if backing && !self.support.moving_white() {
                layers.push(("backing", vec![self.backing(face, &white)]));
            }
            layers.push(("sclera", vec![white]));
            if d.lid_depth > 0. {
                layers.push(("lid", vec![self.wall()]));
            }
            if d.lid_shadow != 0. {
                layers.push(("lid_shadow", vec![self.shadow()]));
            }
        }
        if groups.contains("optics") {
            layers.push(("cornea", vec![self.optics("cornea", None)]));
            layers.push(("iris", vec![self.optics("iris", None)]));
            layers.push(("pupil", vec![self.optics("pupil", None)]));
            if !d.glints.is_empty() {
                let glints = d.glints.iter().map(|g| self.optics("highlight", Some(g)));
                layers.push(("highlight", glints.collect()));
            }
        }
        layers
            .into_iter()
            .map(|(role, mut patches)| {
                let moving = self.moving(role);
                for patch in &mut patches {
                    patch.xyz.iter_mut().for_each(|p| *p = self.center + *p * self.scale);
                    if self.o.sign < 0. && !moving {
                        patch.flip();
                    }
                }
                (role.to_owned(), patches)
            })
            .collect()
    }

    fn backing_pose_shifts(&self, face: &Mesh) -> Vec<Vec<DVec3>> {
        let other = format!(".{}", if self.o.side == "L" { "R" } else { "L" });
        let n = self.xyz.len();
        let inv = DVec3::ONE / self.scale;
        let to_local = |positions: &[[f32; 3]]| -> Vec<DVec3> {
            positions.iter().map(|p| DVec3::from(p.map(f64::from)) * inv).collect()
        };
        let mut shifts = vec![vec![DVec3::ZERO; n]];
        let blink_name = super::lids::sided(super::lids::BLINK, self.o.side);
        let arc_name = super::lids::sided("eye.blink_arc", self.o.side);
        let mut blink_pos: Option<&[[f32; 3]]> = None;
        let mut arc_pos: Option<&[[f32; 3]]> = None;
        for (name, morph) in &face.morphs {
            if !name.starts_with("eye.") || name.ends_with(&other) {
                continue;
            }
            if *name == blink_name {
                blink_pos = Some(&morph.positions);
            } else if *name == arc_name {
                arc_pos = Some(&morph.positions);
                continue;
            }
            shifts.push(to_local(&morph.positions));
        }
        if let (Some(blink), Some(arc)) = (blink_pos, arc_pos) {
            shifts.push(
                blink
                    .iter()
                    .zip(arc)
                    .map(|(b, a)| (DVec3::from(b.map(f64::from)) * 0.5 + DVec3::from(a.map(f64::from))) * inv)
                    .collect(),
            );
        }
        shifts
    }

    fn backing_poses(&self, face: &Mesh, shifts: &[Vec<DVec3>], bounds: &BackingBox) -> Vec<Vec<[DVec3; 3]>> {
        let [left, right] = bounds.x;
        shifts
            .iter()
            .map(|shift| {
                let mut tris = Vec::new();
                for tri in face.indices.iter() {
                    let pts = tri.map(|v| self.xyz[v as usize] + shift[v as usize]);
                    let [a, b, c] = pts;
                    if a.x.max(b.x).max(c.x) < left
                        || a.x.min(b.x).min(c.x) > right
                        || a.y.max(b.y).max(c.y) < -bounds.height
                        || a.y.min(b.y).min(c.y) > bounds.height
                        || a.z.max(b.z).max(c.z) < bounds.orbit_floor
                    {
                        continue;
                    }
                    let det = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
                    if det * self.o.sign > 0. {
                        tris.push(pts);
                    }
                }
                tris
            })
            .collect()
    }

    fn rear_obstacle_z(
        &self,
        face: &Mesh,
        shifts: &[Vec<DVec3>],
        poses: &[Vec<[DVec3; 3]>],
        bounds: &BackingBox,
        z_range: [f64; 2],
    ) -> Option<f64> {
        let [left, right] = bounds.x;
        let [z_lo, z_hi] = z_range;
        let mut highest: Option<f64> = None;
        for (pose_tris, shift) in poses.iter().zip(shifts) {
            for tri in face.indices.iter() {
                let pts = tri.map(|v| self.xyz[v as usize] + shift[v as usize]);
                let [a, b, c] = pts;
                if a.x.max(b.x).max(c.x) < left
                    || a.x.min(b.x).min(c.x) > right
                    || a.y.max(b.y).max(c.y) < -bounds.height
                    || a.y.min(b.y).min(c.y) > bounds.height
                    || a.z.max(b.z).max(c.z) <= z_lo
                    || a.z.min(b.z).min(c.z) >= z_hi
                {
                    continue;
                }
                let clipped = clip_tri_box(pts, [left, right], [-bounds.height, bounds.height], [z_lo, z_hi]);
                if clipped.is_empty()
                    || !clipped.iter().any(|p| p.z < z_hi - 1e-9)
                    || !clipped.iter().any(|p| p.z > z_lo + 1e-9)
                {
                    continue;
                }
                let det = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
                let front_facing = det * self.o.sign > 0.;
                for p in clipped {
                    if p.z <= z_lo + 1e-9 {
                        continue;
                    }
                    // Ignore unoccluded front-facing anterior face skin; only back-facing skull/ear triangles
                    // or layers strictly occluded behind the frontmost anterior sheet are rear obstacles.
                    let is_rear = !front_facing
                        || match super::frame::skin_hit(pose_tris, p.truncate()) {
                            Some((top, _, _)) => top > p.z + 1e-4,
                            None => p.z < bounds.orbit_floor,
                        };
                    if is_rear {
                        highest = Some(highest.map_or(p.z, |h| h.max(p.z)));
                    }
                }
            }
        }
        highest
    }

    fn min_anterior_z(poses: &[Vec<[DVec3; 3]>], xy: DVec2) -> Option<f64> {
        let mut z_min = f64::INFINITY;
        for pose_tris in poses {
            let (z, _, _) = super::frame::skin_hit(pose_tris, xy)?;
            z_min = z_min.min(z);
        }
        z_min.is_finite().then_some(z_min)
    }

    fn column_front_z(
        &self,
        poses: &[Vec<[DVec3; 3]>],
        x: f64,
        ys: &[f64],
        offset: f64,
        margin: f64,
        orbit_floor: f64,
    ) -> Vec<f64> {
        let plane_z = |y: f64| offset + self.slope.dot(DVec2::new(x, y)) - self.clearance.setback - self.d.sclera_depth;
        let mut zs: Vec<f64> = ys
            .iter()
            .map(|&y| Self::min_anterior_z(poses, DVec2::new(x, y)).map_or_else(|| plane_z(y), |z| z - margin))
            .collect();
        let y_lo = ys[0];
        let y_hi = *ys.last().expect("rows");
        for pose_tris in poses {
            let segs: Vec<[(f64, f64); 2]> = pose_tris
                .iter()
                .filter_map(|&tri| {
                    let ends = plane_slice(tri, 0, x, [y_lo, y_hi])?;
                    clip_segment_z(ends, orbit_floor)
                })
                .collect();
            let mut probe_ys: Vec<f64> = segs.iter().flat_map(|&[(y0, _), (y1, _)]| [y0, y1]).collect();
            for (i, &a) in segs.iter().enumerate() {
                for &b in &segs[i + 1..] {
                    let lo = a[0].0.max(b[0].0);
                    let hi = a[1].0.min(b[1].0);
                    if hi - lo <= f64::EPSILON {
                        continue;
                    }
                    if let (Some(za0), Some(za1), Some(zb0), Some(zb1)) = (
                        eval_segment(a, lo),
                        eval_segment(a, hi),
                        eval_segment(b, lo),
                        eval_segment(b, hi),
                    ) {
                        let d0 = za0 - zb0;
                        let d1 = za1 - zb1;
                        if d0 * d1 < 0. {
                            let s = d0 / (d0 - d1);
                            probe_ys.push(lo + (hi - lo) * s);
                        }
                    }
                }
            }
            for y in probe_ys {
                let Some(z_front) = segs.iter().filter_map(|&seg| eval_segment(seg, y)).reduce(f64::max) else {
                    continue;
                };
                let lim = z_front - margin;
                let idx = ys.partition_point(|&yr| yr < y);
                if idx == 0 {
                    zs[0] = zs[0].min(lim);
                } else if idx >= ys.len() {
                    let last = ys.len() - 1;
                    zs[last] = zs[last].min(lim);
                } else {
                    let (y0, y1) = (ys[idx - 1], ys[idx]);
                    let t = ((y - y0) / (y1 - y0).max(f64::EPSILON)).clamp(0., 1.);
                    let interp = (1. - t) * zs[idx - 1] + t * zs[idx];
                    if interp > lim {
                        let shift = interp - lim;
                        zs[idx - 1] -= shift;
                        zs[idx] -= shift;
                    }
                }
            }
        }
        zs
    }

    fn tuck_lateral_lip(poses: &[Vec<[DVec3; 3]>], spec: &BackingRowSpec<'_>, y: f64) -> f64 {
        let edge_pad = super::motion::CLEAR;
        let Some(z_at_right) = Self::min_anterior_z(poses, DVec2::new(spec.right, y)) else {
            return spec.right;
        };
        if !clears_optics(
            spec.optics,
            DVec2::new(spec.right, y),
            z_at_right - spec.skin_clear,
            spec.margin,
        ) {
            return spec.right;
        }
        // Only tuck inside `right` when the resting eye opening sits strictly to the left at this row.
        let Some(rest) = poses.first() else {
            return spec.right;
        };
        let Some(start_x) = [0.5 * spec.right, 0.25 * spec.right, 0.]
            .into_iter()
            .find(|&x| super::frame::skin_hit(rest, DVec2::new(x, y)).is_none())
        else {
            return spec.right;
        };
        let (mut lo, mut hi) = (start_x, spec.right);
        for _ in 0..16 {
            let mid = f64::midpoint(lo, hi);
            if Self::min_anterior_z(poses, DVec2::new(mid, y)).is_some() {
                hi = mid;
            } else {
                lo = mid;
            }
        }
        let tucked = (hi + edge_pad).min(spec.right);
        let mid_x = f64::midpoint(tucked, spec.right);
        let ok_tucked = Self::min_anterior_z(poses, DVec2::new(tucked, y))
            .is_some_and(|z| clears_optics(spec.optics, DVec2::new(tucked, y), z - spec.skin_clear, spec.margin));
        let ok_mid = Self::min_anterior_z(poses, DVec2::new(mid_x, y))
            .is_some_and(|z| clears_optics(spec.optics, DVec2::new(mid_x, y), z - spec.skin_clear, spec.margin));
        if ok_tucked && ok_mid { tucked } else { spec.right }
    }

    fn tuck_lateral_lips(poses: &[Vec<[DVec3; 3]>], spec: &BackingRowSpec<'_>, ys: &[f64]) -> Vec<f64> {
        let mut lips: Vec<f64> = ys.iter().map(|&y| Self::tuck_lateral_lip(poses, spec, y)).collect();
        // Prevent a straight segment between tucked rows from cutting inside a convex outer rim.
        for r in 0..ys.len().saturating_sub(1) {
            for t in [0.25, 0.5, 0.75] {
                let ym = ys[r] + t * (ys[r + 1] - ys[r]);
                let xm = lips[r] + t * (lips[r + 1] - lips[r]);
                if Self::min_anterior_z(poses, DVec2::new(xm, ym)).is_none() {
                    let needed = Self::tuck_lateral_lip(poses, spec, ym);
                    let bump = (needed - xm).max(0.);
                    lips[r] = (lips[r] + bump).min(spec.right);
                    lips[r + 1] = (lips[r + 1] + bump).min(spec.right);
                }
            }
        }
        for (x, &y) in lips.iter_mut().zip(ys) {
            if *x < spec.right
                && !Self::min_anterior_z(poses, DVec2::new(*x, y))
                    .is_some_and(|z| clears_optics(spec.optics, DVec2::new(*x, y), z - spec.skin_clear, spec.margin))
            {
                *x = spec.right;
            }
        }
        lips
    }

    fn backing_row_profile(
        poses: &[Vec<[DVec3; 3]>],
        spec: &BackingRowSpec<'_>,
        y: f64,
        right_lip: f64,
        z_left: f64,
        z_right: f64,
    ) -> [(f64, f64); BACKING_COLS] {
        let z_floor = spec.far + 2e-4;
        let left_z = z_left.max(z_floor);
        let right_z = z_right.max(z_floor);

        let medial_x = shrink_skirt_x(
            poses,
            spec.left,
            spec.left_target,
            y,
            spec.skin_clear,
            spec.far + spec.skin_clear,
        );
        let medial_mid = f64::midpoint(medial_x, spec.left);
        let medial_z = Self::min_anterior_z(poses, DVec2::new(medial_x, y))
            .map_or(left_z, |z| z - spec.skin_clear)
            .max(z_floor);
        let medial_mid_z = Self::min_anterior_z(poses, DVec2::new(medial_mid, y))
            .map_or_else(|| f64::midpoint(medial_z, left_z), |z| z - spec.skin_clear)
            .max(z_floor);

        let lat_rear = spec
            .lateral_rear_z
            .map_or(spec.far, |rz| spec.far.max(rz + spec.margin));
        let lateral_x = shrink_skirt_x(
            poses,
            spec.right,
            spec.right_target,
            y,
            spec.skin_clear,
            lat_rear + spec.skin_clear,
        );
        let lip_z = Self::min_anterior_z(poses, DVec2::new(right_lip, y))
            .map_or(right_z, |z| z - spec.skin_clear)
            .max(z_floor);
        let lateral_z = Self::min_anterior_z(poses, DVec2::new(lateral_x, y))
            .map_or(right_z, |z| z - spec.skin_clear)
            .max(z_floor);
        let outer_third_x = lateral_x + (right_lip - lateral_x) / 3.;
        let inner_third_x = lateral_x + 2. * (right_lip - lateral_x) / 3.;
        let outer_third_z = Self::min_anterior_z(poses, DVec2::new(outer_third_x, y))
            .map_or_else(|| lateral_z + (lip_z - lateral_z) / 3., |z| z - spec.skin_clear)
            .max(z_floor);
        let inner_third_z = Self::min_anterior_z(poses, DVec2::new(inner_third_x, y))
            .map_or_else(|| lateral_z + 2. * (lip_z - lateral_z) / 3., |z| z - spec.skin_clear)
            .max(z_floor);
        let far_lat = lat_rear.min(lateral_z - 2e-4).max(spec.far);

        [
            (medial_x, medial_z),
            (medial_mid, medial_mid_z),
            (spec.left, left_z),
            (spec.left, spec.far),
            (spec.right, spec.far),
            (lateral_x, far_lat),
            (lateral_x, lateral_z),
            (outer_third_x, outer_third_z),
            (inner_third_x, inner_third_z),
            (right_lip, lip_z),
        ]
    }

    fn backing_colliders(
        &self,
        face: &Mesh,
        shifts: &[Vec<DVec3>],
        poses: &[Vec<[DVec3; 3]>],
        xyz: &[DVec3],
        far: f64,
        bounds: &BackingBox,
    ) -> Vec<PoseCollider> {
        let m = bounds.margin;
        let x_lo = xyz.iter().map(|p| p.x).fold(f64::INFINITY, f64::min) - m;
        let x_hi = xyz.iter().map(|p| p.x).fold(f64::NEG_INFINITY, f64::max) + m;
        let y_lo = xyz.iter().map(|p| p.y).fold(f64::INFINITY, f64::min) - m;
        let y_hi = xyz.iter().map(|p| p.y).fold(f64::NEG_INFINITY, f64::max) + m;
        let z_lo = far - 2. * m;
        let z_hi = xyz.iter().map(|p| p.z).fold(f64::NEG_INFINITY, f64::max) + m;

        shifts
            .iter()
            .zip(poses)
            .map(|(shift, ant_tris)| {
                let mut positions = Vec::new();
                let mut indices = Vec::new();
                let mut is_rear = Vec::new();
                for tri in face.indices.iter() {
                    let pts = tri.map(|v| self.xyz[v as usize] + shift[v as usize]);
                    let [a, b, c] = pts;
                    if a.x.max(b.x).max(c.x) < x_lo
                        || a.x.min(b.x).min(c.x) > x_hi
                        || a.y.max(b.y).max(c.y) < y_lo
                        || a.y.min(b.y).min(c.y) > y_hi
                        || a.z.max(b.z).max(c.z) < z_lo
                        || a.z.min(b.z).min(c.z) > z_hi
                    {
                        continue;
                    }
                    let base = u32::try_from(positions.len()).expect("face box fits u32");
                    positions.extend(pts.map(|p| p.as_vec3().to_array()));
                    indices.push([base, base + 1, base + 2]);
                    let det = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
                    let centroid = (a + b + c) / 3.;
                    is_rear.push(
                        det * self.o.sign <= 0.
                            || match super::frame::skin_hit(ant_tris, centroid.truncate()) {
                                Some((top, _, _)) => top > centroid.z + 1e-4,
                                None => centroid.z < bounds.orbit_floor,
                            },
                    );
                }
                PoseCollider {
                    positions,
                    indices,
                    is_rear,
                }
            })
            .collect()
    }

    fn clear_backing_crossings(
        colliders: &[PoseCollider],
        xyz: &mut [DVec3],
        rows: usize,
        [left, right]: [f64; 2],
        margin: f64,
    ) {
        let cols = BACKING_COLS;
        let pose_surfs: Vec<_> = colliders.iter().map(|c| surface(&c.positions, &c.indices)).collect();
        let step = super::motion::CLEAR.min(margin * 0.5).max(5e-4);
        for _ in 0..24 {
            let active_tris = nondegenerate_strip(xyz, rows, cols);
            let b_pos: Vec<[f32; 3]> = xyz.iter().map(|p| p.as_vec3().to_array()).collect();
            let Some(b_surf) = surface(&b_pos, &active_tris) else {
                break;
            };
            let mut pull_back = vec![false; xyz.len()];
            let mut pull_forward = vec![false; xyz.len()];
            let mut pull_inward = vec![false; xyz.len()];
            let mut any_hit = false;
            for (surf_opt, collider) in pose_surfs.iter().zip(colliders) {
                let Some(f_surf) = surf_opt.as_ref() else {
                    continue;
                };
                for [bi, fi] in intersecting_faces(&b_surf, f_surf, 0.0).crossing {
                    any_hit = true;
                    let is_rear = collider.is_rear[fi as usize];
                    for v in active_tris[bi as usize] {
                        let vi = v as usize;
                        let col = vi % cols;
                        if is_rear {
                            if (3..=5).contains(&col) {
                                pull_forward[vi] = true;
                            }
                            if (5..=8).contains(&col) {
                                pull_inward[vi] = true;
                            }
                        } else if col != 3 && col != 4 {
                            pull_back[vi] = true;
                        }
                    }
                }
            }
            if !any_hit {
                break;
            }
            for r in 0..rows {
                let row_far = xyz[r * cols + 3].z;
                for c in 0..cols {
                    let vi = r * cols + c;
                    if pull_back[vi] {
                        let floor_z = if c == 5 { row_far } else { row_far + 2e-4 };
                        if xyz[vi].z - step > floor_z {
                            xyz[vi].z -= step;
                        } else {
                            xyz[vi].z = floor_z;
                            if c < 2 {
                                xyz[vi].x += 0.3 * (left - xyz[vi].x);
                            } else if (5..=8).contains(&c) {
                                xyz[vi].x += 0.3 * (right - xyz[vi].x);
                            }
                        }
                    }
                    if pull_forward[vi] {
                        let ceiling = if c == 5 {
                            xyz[r * cols + 6].z - 2e-4
                        } else {
                            xyz[r * cols + 2].z.min(xyz[r * cols + 9].z) - 2e-4
                        };
                        xyz[vi].z = (xyz[vi].z + step).min(ceiling);
                    }
                    if pull_inward[vi] && (5..=8).contains(&c) {
                        xyz[vi].x += 0.3 * (right - xyz[vi].x);
                    }
                }
                let rx = xyz[r * cols + 5].x.min(xyz[r * cols + 6].x).max(right);
                xyz[r * cols + 5].x = rx;
                xyz[r * cols + 6].x = rx;
                xyz[r * cols + 5].z = xyz[r * cols + 5].z.min(xyz[r * cols + 6].z - 1e-4);
            }
        }
    }

    fn optics_envelope(&self, white: &Patch, rim: &[DVec3]) -> (DVec3, f64, Vec<[DVec3; 3]>) {
        let mut low = white.xyz.iter().chain(rim).copied().reduce(DVec3::min).expect("white");
        let mut right = white
            .xyz
            .iter()
            .chain(rim)
            .map(|p| p.x)
            .fold(f64::NEG_INFINITY, f64::max);
        let mut tris: Vec<[DVec3; 3]> = white
            .triangles
            .iter()
            .map(|tri| tri.map(|v| white.xyz[v as usize]))
            .collect();
        let iris = self.optics("iris", None);
        let cornea = self.optics("cornea", None);
        let angles = super::gaze::TRAVEL.map(|v| v * self.d.turn_deg);
        for yaw in angles {
            for pitch in angles {
                let turn = self.gaze_transform(yaw, pitch);
                for patch in [&iris, &cornea] {
                    let turned: Vec<DVec3> = patch
                        .xyz
                        .iter()
                        .map(|p| (turn(self.center + *p * self.scale) - self.center) / self.scale)
                        .collect();
                    for &q in &turned {
                        low = low.min(q);
                        right = right.max(q.x);
                    }
                    tris.extend(patch.triangles.iter().map(|tri| tri.map(|v| turned[v as usize])));
                }
            }
        }
        (low, right, tris)
    }

    fn anterior_box_min(poses: &[Vec<[DVec3; 3]>], bounds: &BackingBox, initial: f64) -> f64 {
        let mut anterior_min = initial;
        for pose_tris in poses {
            let unoccluded =
                |xy: DVec2, z: f64| super::frame::skin_hit(pose_tris, xy).is_none_or(|(top, _, _)| top <= z + 1e-4);
            for &tri in pose_tris {
                for p in clip_tri_box(
                    tri,
                    bounds.x,
                    [-bounds.height, bounds.height],
                    [bounds.orbit_floor, f64::INFINITY],
                ) {
                    if unoccluded(p.truncate(), p.z) {
                        anterior_min = anterior_min.min(p.z);
                    }
                }
            }
        }
        anterior_min
    }

    // Recessed curved socket cup with medial/lateral skirts that intercept 3/4 and profile sightlines
    // while staying strictly behind anterior facial skin and ahead of rear-skull/ear obstacles.
    fn backing(&self, face: &Mesh, white: &Patch) -> Patch {
        let d = self.d;
        let rim = self.rim();
        let (low, raw_right, optics_tris) = self.optics_envelope(white, &rim);
        let margin = d.lid_depth.max(super::motion::CLEAR);
        let skin_clear = 2. * super::motion::CLEAR;
        let mut far = low.z - d.sclera_depth.max(margin);
        let (left, right) = (low.x - margin, raw_right + margin);
        let follow = d.lid_follow.upper.max(d.lid_follow.lower);
        let height = rim.iter().map(|p| p.y.abs()).fold(0., f64::max) + follow * self.gaze_rise() + margin;
        let rim_back = rim.iter().map(|p| p.z).fold(f64::INFINITY, f64::min);
        let orbit_depth = (2. * d.sclera_depth).max(self.t.motion.spread * 0.75);
        let orbit_floor = low.z.min(rim_back) - orbit_depth;

        let x_midline = -self.center.x / self.scale.x;
        let left_target = (left - 0.35).max(x_midline + margin).min(left);
        let right_target = right + 0.35;
        let box_for = |x: [f64; 2]| BackingBox {
            x,
            height,
            orbit_floor,
            margin,
        };
        let wide_box = box_for([left_target - margin, right_target + margin]);
        let core_box = box_for([left, right]);

        let shifts = self.backing_pose_shifts(face);
        let poses = self.backing_poses(face, &shifts, &wide_box);
        let (offset, _) = super::frame::surface_plane(&rim);
        let rows = self.t.mesh.socket_rows.max(7);
        let ys: Vec<f64> = (0..rows)
            .map(|r| -height + 2. * height * r as f64 / (rows - 1) as f64)
            .collect();
        let z_left_col = self.column_front_z(&poses, left, &ys, offset, skin_clear, orbit_floor);
        let z_right_col = self.column_front_z(&poses, right, &ys, offset, skin_clear, orbit_floor);
        let col_min = z_left_col
            .iter()
            .chain(&z_right_col)
            .copied()
            .fold(f64::INFINITY, f64::min);
        let anterior_min = Self::anterior_box_min(&poses, &core_box, col_min);
        let front_limit = low.z.min(anterior_min);
        far = far.min(anterior_min - margin);
        let far_ceiling = front_limit - margin;
        if far < front_limit - 1e-4
            && let Some(rear_z) =
                self.rear_obstacle_z(face, &shifts, &poses, &core_box, [far - margin, front_limit - 1e-4])
        {
            far = far.max(if rear_z + margin <= far_ceiling {
                rear_z + margin
            } else {
                f64::midpoint(rear_z, front_limit)
            });
        }
        let lat_box = box_for([right, right_target]);
        let lateral_rear_z = self.rear_obstacle_z(face, &shifts, &poses, &lat_box, [far - margin, front_limit - 1e-4]);

        let spec = BackingRowSpec {
            left,
            right,
            left_target,
            right_target,
            far,
            lateral_rear_z,
            optics: &optics_tris,
            margin,
            skin_clear,
        };
        let right_lips = Self::tuck_lateral_lips(&poses, &spec, &ys);
        let mut xyz = Vec::with_capacity(rows * BACKING_COLS);
        let mut uv = Vec::with_capacity(rows * BACKING_COLS);
        for (r, &y) in ys.iter().enumerate() {
            for (c, (x, z)) in Self::backing_row_profile(&poses, &spec, y, right_lips[r], z_left_col[r], z_right_col[r])
                .into_iter()
                .enumerate()
            {
                xyz.push(DVec3::new(x, y, z));
                uv.push(DVec2::new(
                    c as f64 / (BACKING_COLS - 1) as f64,
                    0.5 - y / (2. * height),
                ));
            }
        }
        let colliders = self.backing_colliders(face, &shifts, &poses, &xyz, far, &wide_box);
        Self::clear_backing_crossings(&colliders, &mut xyz, rows, [left, right], margin);
        Patch {
            follow: Follow::Vertex(vec![None; xyz.len()]),
            triangles: nondegenerate_strip(&xyz, rows, BACKING_COLS),
            xyz,
            uv,
        }
    }

    /// A translucent bridge between the lid chains at matching arc fractions.
    fn shadow(&self) -> Patch {
        let s = &self.t.shadow;
        let samples = self.t.mesh.shadow_samples;
        let u: Vec<f64> = (0..samples)
            .map(|i| s.margin + (1. - 2. * s.margin) * i as f64 / (samples - 1) as f64)
            .collect();
        let (top, bottom) = (self.basis(&self.o.upper, &u), self.basis(&self.o.lower, &u));
        let ids: Vec<usize> = self.o.upper.iter().chain(&self.o.lower).copied().collect();
        let weights: Vec<Vec<f64>> = [0., self.d.lid_shadow]
            .iter()
            .flat_map(|&f| {
                top.iter()
                    .zip(&bottom)
                    .map(move |(a, b)| a.iter().map(|w| w * (1. - f)).chain(b.iter().map(|w| w * f)).collect())
            })
            .collect();
        let points: Vec<DVec3> = weights
            .iter()
            .map(|row| {
                let mut p: DVec3 = row.iter().zip(&ids).map(|(&w, &v)| self.xyz[v] * w).sum();
                p.z -= self.d.lid_depth * s.depth;
                p
            })
            .collect();
        let uv = [s.margin, 1. - s.margin]
            .iter()
            .flat_map(|&v| u.iter().map(move |&u| DVec2::new(u, v)))
            .collect();
        let mut patch = Patch {
            xyz: points,
            triangles: strip(2, samples, false),
            uv,
            follow: Follow::Curve { ids, weights },
        };
        patch.flip();
        patch
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn clip_segment_z_bounds_segments_to_orbit_floor() {
        assert_eq!(clip_segment_z([(0., -2.), (1., -1.5)], -1.), None);
        assert_eq!(
            clip_segment_z([(0., -0.5), (1., -0.2)], -1.),
            Some([(0., -0.5), (1., -0.2)])
        );
        let clipped = clip_segment_z([(0., -2.), (2., 0.)], -1.).expect("straddling segment");
        assert!((clipped[0].0 - 1.).abs() < 1e-12 && (clipped[0].1 + 1.).abs() < 1e-12);
        assert!((clipped[1].0 - 2.).abs() < 1e-12 && clipped[1].1.abs() < 1e-12);
    }

    #[test]
    fn clip_tri_box_catches_z_straddling_and_interior_extrema() {
        let fin = [
            DVec3::new(0., 0., -2.0),
            DVec3::new(0.2, 0., -2.0),
            DVec3::new(0.1, 0., 0.5),
        ];
        let clipped = clip_tri_box(fin, [-1., 1.], [-1., 1.], [-1.0, -0.2]);
        assert_ne!(clipped, [] as [DVec3; 0]);
        let z_min = clipped.iter().map(|p| p.z).fold(f64::INFINITY, f64::min);
        let z_max = clipped.iter().map(|p| p.z).fold(f64::NEG_INFINITY, f64::max);
        assert!((z_min - (-1.0)).abs() < 1e-12);
        assert!((z_max - (-0.2)).abs() < 1e-12);

        let outside = [
            DVec3::new(2., 0., -0.5),
            DVec3::new(3., 0., -0.5),
            DVec3::new(2.5, 1., -0.5),
        ];
        assert_eq!(
            clip_tri_box(outside, [-1., 1.], [-1., 1.], [-1.0, 0.0]),
            [] as [DVec3; 0]
        );
    }
}
