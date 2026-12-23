use glam::{DVec2, DVec3};

use super::{
    data::Glint,
    frame::Eye,
    patch::{Follow, Patch, disk, strip},
};

impl Eye<'_> {
    pub(super) fn pole(&self) -> DVec3 {
        let front = self.support.ahead().unwrap_or_else(|| self.iris(DVec2::ZERO));
        self.center + self.scale * front
    }

    pub(super) fn world_pivot(&self) -> DVec3 {
        self.center + self.scale * self.support.pivot
    }

    fn axes(&self) -> DVec2 {
        DVec2::new(self.d.iris_width, self.d.iris_height) / 2.
    }

    pub(super) fn iris(&self, p: DVec2) -> DVec3 {
        let mut point = self
            .support
            .artwork(p * DVec2::new(self.o.sign, 1.), self.axes(), self.d);
        let bowl = 1. - p.length_squared();
        point.z -= (self.support.bowl + self.d.iris_recess + self.d.concavity * bowl) * bowl;
        point
    }

    pub(super) fn cornea(&self, p: DVec2) -> DVec3 {
        self.support
            .artwork(p * DVec2::new(self.o.sign, 1.), self.axes(), self.d)
            + DVec3::Z * self.t.disk.lift["cornea"] * (1. - p.length_squared())
    }

    pub(super) fn optics(&self, role: &str, glint: Option<&Glint>) -> Patch {
        let (d, s) = (self.d, &self.t.disk);
        let [n, rings] = if matches!(role, "iris" | "cornea") {
            self.t.mesh.iris
        } else {
            self.t.mesh.other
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
                    let lift = self.support.pupil_lift(p);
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

    pub(super) fn moving_white(&self) -> Patch {
        let s = &self.t.socket;
        let rows = self.t.mesh.socket_rows;
        let n = self.t.mesh.iris[0];
        let mut xyz = Vec::new();
        for row in 0..=rows {
            let t = row as f64 / rows as f64;
            let axes = self.axes().lerp(DVec2::from(s.floor) * self.d.sclera_flare, t);
            for i in 0..n {
                let p = DVec2::from_angle(i as f64 * (std::f64::consts::TAU / n as f64)) * DVec2::new(self.o.sign, 1.);
                let mut q = self.support.surface(p * axes - self.support.at * t);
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
            triangles: strip(rows + 1, n, true),
            uv,
            follow,
        };
        patch.flip();
        patch
    }
}
