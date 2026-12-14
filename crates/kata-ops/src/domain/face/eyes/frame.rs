use glam::{DVec2, DVec3};

use super::data::{Data, Design};
use super::math::lstsq;
use super::opening::Opening;
use super::patch::{Follow, Patch, strip};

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

pub(super) fn surface_plane(rim: &[DVec3]) -> (f64, DVec2) {
    let origin = rim[0];
    let rows: Vec<_> = rim.iter().map(|p| vec![1., p.x - origin.x, p.y - origin.y]).collect();
    let z: Vec<_> = rim.iter().map(|p| p.z - origin.z).collect();
    let plane = lstsq(&rows, &z);
    let slope = DVec2::new(plane[1], plane[2]);
    (origin.z + plane[0] - origin.truncate().dot(slope), slope)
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
        let local_rim: Vec<_> = ring.iter().map(|&p| (p - center) / scale).collect();
        let (offset, slope) = surface_plane(&local_rim);
        Self {
            o,
            d,
            t,
            center,
            scale,
            xyz,
            skin,
            offset,
            slope,
        }
    }

    pub fn surface(&self, xy: DVec2) -> f64 {
        self.offset + xy.dot(self.slope)
    }

    pub fn rim(&self) -> Vec<DVec3> {
        self.o.ring().iter().map(|&v| self.xyz[v]).collect()
    }

    pub fn wall(&self) -> Patch {
        let rim = self.rim();
        let n = rim.len();
        let lip: Vec<_> = rim
            .iter()
            .map(|p| (p.truncate() * (1. - self.d.lid_inset)).extend(p.z - self.d.lid_depth))
            .collect();
        let back: Vec<_> = lip
            .iter()
            .map(|p| (p.truncate() * self.d.sclera_flare).extend(p.z - self.d.sclera_depth))
            .collect();
        let xyz = [rim, lip, back].concat();
        let ring = self.o.ring();
        let follow = ring.iter().cycle().take(xyz.len()).map(|&v| Some(v)).collect();
        let triangles = strip(3, n, true);
        let uv = xyz
            .iter()
            .enumerate()
            .map(|(i, p)| {
                DVec2::new(
                    0.5 + p.x * self.t.socket.uv[0],
                    (i / n) as f64 / (xyz.len() / n - 1) as f64,
                )
            })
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
