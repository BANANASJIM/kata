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

    fn backing_skin(&self, face: &Mesh, [left, right]: [f64; 2], height: f64, far: f64) -> Vec<[DVec3; 3]> {
        let blink = face
            .morphs
            .iter()
            .find(|(n, _)| *n == super::lids::sided(super::lids::BLINK, self.o.side))
            .map(|(_, m)| m);
        let mut tris = Vec::new();
        let mut push = |shift: &dyn Fn(usize) -> DVec3| {
            for tri in face.indices.iter() {
                let pts = tri.map(|v| self.xyz[v as usize] + shift(v as usize));
                let [a, b, c] = pts;
                if a.x.max(b.x).max(c.x) < left
                    || a.x.min(b.x).min(c.x) > right
                    || a.y.max(b.y).max(c.y) < -height
                    || a.y.min(b.y).min(c.y) > height
                    || a.z.max(b.z).max(c.z) < far - 1.
                {
                    continue;
                }
                let det = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
                if det * self.o.sign > 0. {
                    tris.push(pts);
                }
            }
        };
        push(&|_| DVec3::ZERO);
        if let Some(m) = blink {
            push(&|v| DVec3::from(m.positions[v].map(f64::from)) / self.scale);
        }
        tris
    }

    fn side_front_z(&self, skin_tris: &[[DVec3; 3]], x: f64, offset: f64, height: f64, margin: f64) -> [f64; 2] {
        let plane_z = |y: f64| offset + self.slope.dot(DVec2::new(x, y)) - self.clearance.setback - self.d.sclera_depth;
        let (mut z_bot, mut z_top) = (plane_z(-height), plane_z(height));
        let mut limits = Vec::new();
        for &tri in skin_tris {
            if let Some(ends) = plane_slice(tri, 0, x, [-height, height]) {
                for (y, z) in ends {
                    let t = ((y + height) / (2. * height)).clamp(0., 1.);
                    let lim = z - margin;
                    if t <= 1e-6 {
                        z_bot = z_bot.min(lim);
                    }
                    if t >= 1. - 1e-6 {
                        z_top = z_top.min(lim);
                    }
                    limits.push((t, lim));
                }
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
        let skin_tris = self.backing_skin(face, [left, right], height, far);
        let (offset, _) = super::frame::surface_plane(&rim);
        let [z_bot_left, z_top_left] = self.side_front_z(&skin_tris, left, offset, height, margin);
        let [z_bot_right, z_top_right] = self.side_front_z(&skin_tris, right, offset, height, margin);
        far = far.min(z_bot_left.min(z_top_left).min(z_bot_right).min(z_top_right) - margin);
        for &tri in &skin_tris {
            for p in tri {
                if (left..=right).contains(&p.x) && (-height..=height).contains(&p.y) {
                    far = far.min(p.z - margin);
                }
            }
            for y in [-height, height] {
                if let Some(ends) = plane_slice(tri, 1, y, [left, right]) {
                    for (_, z) in ends {
                        far = far.min(z - margin);
                    }
                }
            }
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
