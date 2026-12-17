use glam::{DVec2, DVec3};

use super::{
    data::Glint,
    frame::Eye,
    patch::{Follow, Patch, disk, strip},
};

impl Eye<'_> {
    const fn at(&self) -> DVec2 {
        DVec2::new(self.d.iris_out, self.d.iris_up)
    }

    pub fn pole(&self) -> DVec3 {
        self.center + self.scale * self.iris(DVec2::ZERO)
    }

    pub fn world_pivot(&self) -> DVec3 {
        self.center + self.scale * self.pivot()
    }

    pub fn pivot(&self) -> DVec3 {
        if let Some(p) = self.d.anatomy.as_ref().and_then(|a| a.pivot) {
            return DVec3::from(p) + DVec3::Z * self.surface(DVec2::ZERO);
        }
        if let Some(cap) = self.cap {
            return cap.center;
        }
        let at = self.at();
        let z = self.surface(at) - self.d.ball_depth * self.o.spacing / self.o.width;
        let pole = self.iris(DVec2::ZERO);
        DVec3::new(at.x - (pole.z - z) * self.d.toe_out.to_radians().tan(), at.y, z)
    }

    pub fn valid_pivot(&self) -> bool {
        let z = self.pivot().z;
        self.iris(DVec2::ZERO).z > z && (self.d.anatomy.is_some() || self.rim().iter().all(|p| p.z > z))
    }

    fn axes(&self) -> DVec2 {
        DVec2::new(self.d.iris_width, self.d.iris_height) / 2.
    }

    pub fn sag(&self, offset: DVec2) -> f64 {
        let mut depth = self.d.ball_depth * self.o.spacing / self.o.width;
        if self.d.anatomy.is_none() {
            depth -= self.d.iris_depth;
        }
        depth
            * (1.
                - (1. - offset.length_squared() * (self.d.ball_flatten / depth).powi(2))
                    .max(0.)
                    .sqrt())
    }

    fn globe(&self, offset: DVec2) -> DVec3 {
        let d = self.d;
        let tilt = d.anatomy.as_ref().map_or_else(
            || offset.dot(self.slope) * d.iris_wrap,
            |a| offset.dot(a.iris_slope.into()),
        );
        let xy = self.at() + offset;
        let z = self.cap.map_or_else(
            || self.surface(self.at()) - d.iris_depth + tilt - self.sag(offset),
            |cap| cap.front(xy, d.iris_depth) + tilt,
        );
        xy.extend(z)
    }

    fn iris(&self, p: DVec2) -> DVec3 {
        let offset = p * self.axes() * DVec2::new(self.o.sign, 1.);
        let mut point = self.globe(offset);
        let sag = if self.cap.is_some() {
            0.
        } else {
            self.sag(DVec2::Y * self.axes().max_element())
        };
        let bowl = 1. - p.length_squared();
        point.z -= (sag + self.d.iris_recess + self.d.concavity * bowl) * bowl;
        point
    }

    fn cornea(&self, p: DVec2) -> DVec3 {
        self.globe(p * self.axes() * DVec2::new(self.o.sign, 1.))
            + DVec3::Z * self.t.disk.lift["cornea"] * (1. - p.length_squared())
    }

    pub fn optics(&self, role: &str, glint: Option<&Glint>) -> Patch {
        let (d, s) = (self.d, &self.t.disk);
        let [n, rings] = if matches!(role, "iris" | "cornea") {
            s.iris
        } else {
            s.other
        };
        let (points, triangles) = disk(n, rings);
        let xyz = points
            .iter()
            .map(|&p| match (role, glint) {
                (_, Some(g)) => {
                    self.cornea(p * DVec2::new(g.rx, g.ry) + DVec2::new(g.x, g.y)) + DVec3::Z * d.glint_lift
                }
                ("cornea", _) => self.cornea(p),
                ("pupil", _) => {
                    // Meet the curved iris at the outline, including in grazing views.
                    let lift = if self.cap.is_some() {
                        1. - p.length_squared()
                    } else {
                        1.
                    };
                    self.iris(
                        DVec2::new(p.x * (1. + d.pupil_taper * p.y.min(0.)), p.y)
                            * DVec2::new(d.pupil_width / d.iris_width, d.pupil_height / d.iris_height),
                    ) + DVec3::Z * (s.lift[role] * lift)
                }
                _ => self.iris(p),
            })
            .collect();
        let scale = DVec2::from(if role == "iris" { s.iris_uv } else { s.other_uv });
        let uv = points.iter().map(|&p| p * scale + DVec2::splat(0.5)).collect();
        Patch {
            xyz,
            triangles,
            uv,
            follow: Follow::Vertex(vec![None; points.len()]),
        }
    }

    pub fn sclera(&self) -> Patch {
        if let Some(cap) = self.cap {
            return self.white(cap);
        }
        if self.d.anatomy.is_some() {
            return self.cup();
        }
        let s = &self.t.socket;
        let n = self.t.disk.iris[0];
        let mut xyz = Vec::new();
        for row in 0..=s.rows {
            let t = row as f64 / s.rows as f64;
            let axes = self.axes().lerp(DVec2::from(s.floor) * self.d.sclera_flare, t);
            for i in 0..n {
                let p = DVec2::from_angle(i as f64 * (std::f64::consts::TAU / n as f64)) * DVec2::new(self.o.sign, 1.);
                let mut q = self.globe(p * axes - self.at() * t);
                q.z += t * (self.d.sclera_bulge * (1. - t) - self.d.sclera_depth * t);
                xyz.push(q);
            }
        }
        let uv = xyz
            .iter()
            .map(|p| p.truncate() * DVec2::from(s.uv) + DVec2::splat(0.5))
            .collect();
        let follow = Follow::Vertex(vec![None; xyz.len()]);
        let mut patch = Patch {
            xyz,
            triangles: strip(s.rows + 1, n, true),
            uv,
            follow,
        };
        patch.flip();
        patch
    }
}
