use glam::{DVec2, DVec3};

use super::data::{Data, Design, Glint};
use super::math::lstsq;
use super::opening::Opening;
use super::patch::{Follow, Patch, disk, strip};

/// One eye in an outward, up, forward frame, in opening widths about the opening's box center.
pub(super) struct Eye<'a> {
    pub o: &'a Opening,
    pub d: &'a Design,
    pub t: &'a Data,
    pub center: DVec3,
    pub scale: DVec3,
    pub xyz: Vec<DVec3>,
    skin: Vec<[DVec3; 3]>,
    offset: f64,
    pub slope: DVec2,
}

impl<'a> Eye<'a> {
    pub fn new(positions: &[DVec3], triangles: &[[u32; 3]], o: &'a Opening, d: &'a Design, t: &'a Data) -> Self {
        let ring: Vec<DVec3> = o.ring().iter().map(|&v| positions[v]).collect();
        let low = ring.iter().fold(DVec3::INFINITY, |a, &p| a.min(p));
        let high = ring.iter().fold(DVec3::NEG_INFINITY, |a, &p| a.max(p));
        let center = (low + high) / 2.;
        let scale = DVec3::new(o.sign, 1., 1.) * o.width;
        let xyz: Vec<DVec3> = positions.iter().map(|&p| (p - center) / scale).collect();
        let local: Vec<bool> = xyz.iter().map(|p| p.abs().max_element() < 1.).collect();
        let skin = triangles
            .iter()
            .filter(|tri| tri.iter().any(|&v| local[v as usize]))
            .map(|tri| tri.map(|v| xyz[v as usize]))
            .collect();
        let rows: Vec<Vec<f64>> = o.ring().iter().map(|&v| vec![1., xyz[v].x, xyz[v].y]).collect();
        let z: Vec<f64> = o.ring().iter().map(|&v| xyz[v].z).collect();
        let plane = lstsq(&rows, &z);
        Self {
            o,
            d,
            t,
            center,
            scale,
            xyz,
            skin,
            offset: plane[0],
            slope: DVec2::new(plane[1], plane[2]),
        }
    }

    pub fn surface(&self, xy: DVec2) -> f64 {
        self.offset + xy.dot(self.slope)
    }

    pub fn rim(&self) -> Vec<DVec3> {
        self.o.ring().iter().map(|&v| self.xyz[v]).collect()
    }

    pub fn optics(&self, role: &str, glint: Option<&Glint>) -> Patch {
        let (d, disk_data) = (self.d, &self.t.disk);
        let [steps, rings] = if role == "iris" {
            disk_data.iris
        } else {
            disk_data.other
        };
        let (points, triangles) = disk(steps, rings);
        let lift = match role {
            "highlight" => d.glint_lift,
            role => disk_data.lift[role],
        };
        let place = |coords: DVec2| {
            let at = DVec2::new(d.iris_out, d.iris_up);
            let xy = coords * DVec2::new(self.o.sign * d.iris_width / 2., d.iris_height / 2.) + at;
            let z = self.surface(xy) - d.iris_depth
                + d.concavity * coords.length_squared()
                + lift
                + (d.iris_wrap - 1.) * (xy - at).dot(self.slope);
            xy.extend(z)
        };
        let xyz: Vec<DVec3> = points
            .iter()
            .map(|&p| match (glint, role) {
                (Some(g), _) => place(p * DVec2::new(g.rx, g.ry) + DVec2::new(g.x, g.y)),
                (None, "pupil") => place(
                    DVec2::new(p.x * (1. + d.pupil_taper * p.y.min(0.)), p.y)
                        * DVec2::new(d.pupil_width / d.iris_width, d.pupil_height / d.iris_height),
                ),
                (None, _) => place(p),
            })
            .collect();
        let uv = points
            .iter()
            .map(|&p| p * DVec2::from(disk_data.uv) + DVec2::splat(0.5))
            .collect();
        let follow = Follow::Vertex(vec![None; xyz.len()]);
        Patch {
            xyz,
            triangles,
            uv,
            follow,
        }
    }

    /// The sclera cap behind the lids, or with `wall` the lid wall between the rim and its inset lip.
    pub fn socket(&self, wall: bool) -> Patch {
        let (d, s) = (self.d, &self.t.socket);
        let rim = self.rim();
        let n = rim.len();
        let lip: Vec<DVec3> = rim
            .iter()
            .map(|p| (p.truncate() * (1. - d.lid_inset)).extend(p.z - d.lid_depth))
            .collect();
        let ring = self.o.ring();
        let (xyz, triangles, follow) = if wall {
            let triangles = strip(2, n, true);
            let follow = ring.iter().chain(&ring).map(|&v| Some(v)).collect();
            ([rim, lip].concat(), triangles, follow)
        } else {
            // The anatomical aperture clips a larger globe, whatever the lids' aspect ratio.
            let reach = rim.iter().fold(DVec2::ZERO, |a, p| a.max(p.truncate().abs()));
            let axes = (reach * s.axes).max(DVec2::from(s.floor));
            let mut rows = vec![lip];
            for k in 0..s.rows {
                let radius = d.sclera_flare + (s.core - d.sclera_flare) * k as f64 / (s.rows - 1) as f64;
                rows.push(
                    rim.iter()
                        .map(|p| {
                            let xy = p.truncate() * radius;
                            let sag = (1. - (xy / axes).length_squared()).max(0.).sqrt();
                            xy.extend(self.surface(xy) - d.sclera_depth + d.sclera_bulge * sag)
                        })
                        .collect(),
                );
            }
            let height = rows.len();
            let mut xyz = rows.concat();
            xyz.push(DVec3::new(0., 0., self.offset - d.sclera_depth + d.sclera_bulge));
            let last = xyz.len() - 1;
            let mut triangles = strip(height, n, true);
            let first = last - n;
            let cap = (0..n).map(|k| [first + k, first + (k + 1) % n, last]);
            triangles.extend(cap.map(|t| t.map(|v| u32::try_from(v).expect("small patch"))));
            let mut follow = vec![None; xyz.len()];
            for (slot, &v) in follow.iter_mut().zip(&ring) {
                *slot = Some(v);
            }
            (xyz, triangles, follow)
        };
        let uv = xyz
            .iter()
            .map(|p| p.truncate() * DVec2::from(s.uv) + DVec2::splat(0.5))
            .collect();
        let mut patch = Patch {
            xyz,
            triangles,
            uv,
            follow: Follow::Vertex(follow),
        };
        patch.flip();
        patch
    }

    /// Lift points out of the skin around the opening so a strip does not sink into a steep brow.
    pub fn drape(&self, points: &mut [DVec3], clearance: f64) {
        for p in points {
            let mut top = f64::NEG_INFINITY;
            for [a, b, c] in &self.skin {
                let (e, f) = (b - a, c - a);
                let det = e.x * f.y - e.y * f.x;
                let (dx, dy) = (p.x - a.x, p.y - a.y);
                let (u, v) = ((dx * f.y - dy * f.x) / det, (dy * e.x - dx * e.y) / det);
                if u >= 0. && v >= 0. && u + v <= 1. {
                    top = top.max(a.z + u * e.z + v * f.z);
                }
            }
            p.z = p.z.max(top + clearance);
        }
    }
}
