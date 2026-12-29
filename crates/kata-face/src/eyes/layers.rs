use std::collections::BTreeSet;

use glam::{DVec2, DVec3};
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

    fn backing_poses(
        &self,
        face: &Mesh,
        [left, right]: [f64; 2],
        height: f64,
        orbit_floor: f64,
    ) -> Vec<Vec<[DVec3; 3]>> {
        let blink = face
            .morphs
            .iter()
            .find(|(n, _)| *n == super::lids::sided(super::lids::BLINK, self.o.side))
            .map(|(_, m)| m);
        let gather = |shift: &dyn Fn(usize) -> DVec3| {
            let mut tris = Vec::new();
            for tri in face.indices.iter() {
                let pts = tri.map(|v| self.xyz[v as usize] + shift(v as usize));
                let [a, b, c] = pts;
                if a.x.max(b.x).max(c.x) < left
                    || a.x.min(b.x).min(c.x) > right
                    || a.y.max(b.y).max(c.y) < -height
                    || a.y.min(b.y).min(c.y) > height
                    || a.z.max(b.z).max(c.z) < orbit_floor
                {
                    continue;
                }
                let det = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
                if det * self.o.sign > 0. {
                    tris.push(pts);
                }
            }
            tris
        };
        let mut poses = vec![gather(&|_| DVec3::ZERO)];
        if let Some(m) = blink {
            poses.push(gather(&|v| DVec3::from(m.positions[v].map(f64::from)) / self.scale));
        }
        poses
    }

    fn rear_obstacle_z(
        &self,
        face: &Mesh,
        poses: &[Vec<[DVec3; 3]>],
        [left, right]: [f64; 2],
        height: f64,
        z_range: [f64; 2],
        orbit_floor: f64,
    ) -> Option<f64> {
        let [z_lo, z_hi] = z_range;
        let blink = face
            .morphs
            .iter()
            .find(|(n, _)| *n == super::lids::sided(super::lids::BLINK, self.o.side))
            .map(|(_, m)| m);
        let mut highest: Option<f64> = None;
        let mut scan = |pose_tris: &[[DVec3; 3]], shift: &dyn Fn(usize) -> DVec3| {
            for tri in face.indices.iter() {
                let pts = tri.map(|v| self.xyz[v as usize] + shift(v as usize));
                let [a, b, c] = pts;
                if a.x.max(b.x).max(c.x) < left
                    || a.x.min(b.x).min(c.x) > right
                    || a.y.max(b.y).max(c.y) < -height
                    || a.y.min(b.y).min(c.y) > height
                    || a.z.max(b.z).max(c.z) <= z_lo
                    || a.z.min(b.z).min(c.z) >= z_hi
                {
                    continue;
                }
                let clipped = clip_tri_box(pts, [left, right], [-height, height], [z_lo, z_hi]);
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
                            None => p.z < orbit_floor,
                        };
                    if is_rear {
                        highest = Some(highest.map_or(p.z, |h| h.max(p.z)));
                    }
                }
            }
        };
        if let Some(rest_tris) = poses.first() {
            scan(rest_tris, &|_| DVec3::ZERO);
        }
        if let (Some(m), Some(blink_tris)) = (blink, poses.get(1)) {
            scan(blink_tris, &|v| DVec3::from(m.positions[v].map(f64::from)) / self.scale);
        }
        highest
    }

    fn side_front_z(
        &self,
        poses: &[Vec<[DVec3; 3]>],
        x: f64,
        offset: f64,
        height: f64,
        margin: f64,
        orbit_floor: f64,
    ) -> [f64; 2] {
        let plane_z = |y: f64| offset + self.slope.dot(DVec2::new(x, y)) - self.clearance.setback - self.d.sclera_depth;
        let (mut z_bot, mut z_top) = (plane_z(-height), plane_z(height));
        let mut limits = Vec::new();
        for pose_tris in poses {
            let segs: Vec<[(f64, f64); 2]> = pose_tris
                .iter()
                .filter_map(|&tri| {
                    let ends = plane_slice(tri, 0, x, [-height, height])?;
                    clip_segment_z(ends, orbit_floor)
                })
                .collect();
            let mut ys: Vec<f64> = segs.iter().flat_map(|&[(y0, _), (y1, _)]| [y0, y1]).collect();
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
                            ys.push(lo + (hi - lo) * s);
                        }
                    }
                }
            }
            for y in ys {
                // Keep the frontmost anterior skin sheet so occluded ear or cavity layers behind the face do not pull the wall back.
                let Some(z_front) = segs.iter().filter_map(|&seg| eval_segment(seg, y)).reduce(f64::max) else {
                    continue;
                };
                let t = ((y + height) / (2. * height)).clamp(0., 1.);
                let lim = z_front - margin;
                if t <= 1e-6 {
                    z_bot = z_bot.min(lim);
                }
                if t >= 1. - 1e-6 {
                    z_top = z_top.min(lim);
                }
                limits.push((t, lim));
            }
        }
        let shift = limits
            .iter()
            .map(|&(t, lim)| ((1. - t) * z_bot + t * z_top - lim).max(0.))
            .fold(0., f64::max);
        [z_bot - shift, z_top - shift]
    }

    // The two side returns intercept profile rays parallel to the rear quad.
    fn backing(&self, face: &Mesh, white: &Patch) -> Patch {
        let d = self.d;
        let rim = self.rim();
        let mut low = white.xyz.iter().chain(&rim).copied().reduce(DVec3::min).expect("white");
        let mut right = white
            .xyz
            .iter()
            .chain(&rim)
            .map(|p| p.x)
            .fold(f64::NEG_INFINITY, f64::max);
        let iris = self.optics("iris", None);
        let cornea = self.optics("cornea", None);
        let angles = super::gaze::TRAVEL.map(|v| v * d.turn_deg);
        for yaw in angles {
            for pitch in angles {
                let turn = self.gaze_transform(yaw, pitch);
                for p in iris.xyz.iter().chain(&cornea.xyz) {
                    let q = (turn(self.center + *p * self.scale) - self.center) / self.scale;
                    low = low.min(q);
                    right = right.max(q.x);
                }
            }
        }
        let margin = d.lid_depth.max(super::motion::CLEAR);
        let mut far = low.z - d.sclera_depth.max(margin);
        let (left, right) = (low.x - margin, right + margin);
        let follow = d.lid_follow.upper.max(d.lid_follow.lower);
        let height = rim.iter().map(|p| p.y.abs()).fold(0., f64::max) + follow * self.gaze_rise() + margin;
        let rim_back = rim.iter().map(|p| p.z).fold(f64::INFINITY, f64::min);
        let orbit_depth = (2. * d.sclera_depth).max(self.t.motion.spread * 0.75);
        let orbit_floor = low.z.min(rim_back) - orbit_depth;
        let poses = self.backing_poses(face, [left, right], height, orbit_floor);
        let (offset, _) = super::frame::surface_plane(&rim);
        let [z_bot_left, z_top_left] = self.side_front_z(&poses, left, offset, height, margin, orbit_floor);
        let [z_bot_right, z_top_right] = self.side_front_z(&poses, right, offset, height, margin, orbit_floor);
        let front_min = z_bot_left.min(z_top_left).min(z_bot_right).min(z_top_right);
        let mut anterior_min = front_min;
        for pose_tris in &poses {
            let unoccluded =
                |xy: DVec2, z: f64| super::frame::skin_hit(pose_tris, xy).is_none_or(|(top, _, _)| top <= z + 1e-4);
            for &tri in pose_tris {
                for p in clip_tri_box(tri, [left, right], [-height, height], [orbit_floor, f64::INFINITY]) {
                    if unoccluded(p.truncate(), p.z) {
                        anterior_min = anterior_min.min(p.z);
                    }
                }
            }
        }
        let front_limit = low.z.min(anterior_min);
        far = far.min(anterior_min - margin);
        let far_ceiling = front_limit - margin;
        if far < front_limit - 1e-4
            && let Some(rear_z) = self.rear_obstacle_z(
                face,
                &poses,
                [left, right],
                height,
                [far - margin, front_limit - 1e-4],
                orbit_floor,
            )
        {
            let target = if rear_z + margin <= far_ceiling {
                rear_z + margin
            } else {
                f64::midpoint(rear_z, front_limit)
            };
            far = far.max(target);
        }
        let front = [[z_bot_left, z_bot_right], [z_top_left, z_top_right]];
        let mut xyz = Vec::with_capacity(8);
        let mut uv = Vec::with_capacity(8);
        for (row, y) in [-height, height].into_iter().enumerate() {
            for (i, (x, z)) in [(left, front[row][0]), (left, far), (right, far), (right, front[row][1])]
                .into_iter()
                .enumerate()
            {
                xyz.push(DVec3::new(x, y, z));
                uv.push(DVec2::new(i as f64 / 3., 0.5 - y / (2. * height)));
            }
        }
        Patch {
            xyz,
            triangles: strip(2, 4, false),
            uv,
            follow: Follow::Vertex(vec![None; 8]),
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
