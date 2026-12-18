use glam::{DVec2, DVec3};

use super::data::{Data, Design};
use super::math::lstsq;
use super::opening::{Opening, SIDES};
use super::patch::{Follow, Patch, strip};
use super::support::{Clearance, Own, Support};
use super::surfaces::Surfaces;
use crate::Error;

/// One eye in an outward, up, forward frame, in opening widths about the opening's box center.
pub(super) struct Eye<'a> {
    pub o: &'a Opening,
    pub d: &'a Design,
    pub t: &'a Data,
    pub center: DVec3,
    pub scale: DVec3,
    pub xyz: Vec<DVec3>,
    skin: Vec<[DVec3; 3]>,
    /// The caller's own vertices near this eye, and whether this eye's joint turns each.
    pub own: Vec<(DVec3, bool)>,
    pub slope: DVec2,
    pub support: Support,
    pub clearance: Clearance,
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
    pub fn new(
        positions: &[DVec3],
        face: Option<(&kata_model::Mesh, &Design)>,
        o: &'a Opening,
        d: &'a Design,
        t: &'a Data,
        surfaces: Option<&Surfaces>,
    ) -> Result<Self, Error> {
        let ring: Vec<DVec3> = o.ring().iter().map(|&v| positions[v]).collect();
        let low = ring.iter().fold(DVec3::INFINITY, |a, &p| a.min(p));
        let high = ring.iter().fold(DVec3::NEG_INFINITY, |a, &p| a.max(p));
        let center = (low + high) / 2.;
        let scale = DVec3::new(o.sign, 1., 1.) * o.width;
        let xyz: Vec<DVec3> = positions.iter().map(|&p| (p - center) / scale).collect();
        let local_rim: Vec<_> = ring.iter().map(|&p| (p - center) / scale).collect();
        let (offset, slope) = surface_plane(&local_rim);
        let near = |p: DVec3| p.truncate().abs().max_element() < t.envelope.reach;
        let index = SIDES.iter().position(|(side, _)| *side == o.side).expect("a side");
        let own = surfaces.map(|s| Own {
            triangles: s
                .triangles
                .iter()
                .map(|tri| tri.map(|p| (p - center) / scale))
                .filter(|tri| tri.iter().any(|&p| near(p)))
                .collect(),
            joint: s.joints[index].map(|p| (p - center) / scale),
        });
        let mut support = Support::fit(&local_rim, o, d, t, (offset, slope), own.as_ref())?;
        let own = surfaces.map_or_else(Vec::new, |s| {
            s.points
                .iter()
                .map(|&(p, turns)| ((p - center) / scale, turns == Some(index)))
                .filter(|&(p, _)| near(p))
                .collect()
        });
        let mut skin = Vec::new();
        let mut clearance = Clearance::default();
        if let Some((mesh, rig)) = face {
            let local: Vec<bool> = xyz.iter().map(|p| p.abs().max_element() < 1.).collect();
            let triangles = mesh.indices.iter().filter(|tri| tri.iter().any(|&v| local[v as usize]));
            skin = triangles.clone().map(|tri| tri.map(|v| xyz[v as usize])).collect();
            if !support.moving_white()
                && let Some((_, blink)) = mesh.morphs.iter().find(|(name, _)| name == "eye.blink")
            {
                let closed: Vec<_> = triangles
                    .map(|tri| {
                        tri.map(|v| {
                            let i = v as usize;
                            xyz[i] + DVec3::from(blink.positions[i].map(f64::from)) / scale
                        })
                    })
                    .collect();
                let height = (high.y - low.y) / o.width;
                clearance = support.cover(t, rig, d, height, |p| [skin_front(&skin, p), skin_front(&closed, p)]);
            }
        }
        Ok(Self {
            o,
            d,
            t,
            center,
            scale,
            xyz,
            skin,
            own,
            slope,
            support,
            clearance,
        })
    }

    pub fn rim(&self) -> Vec<DVec3> {
        self.o.ring().iter().map(|&v| self.xyz[v]).collect()
    }

    fn margin(&self, p: DVec3) -> DVec3 {
        (p.truncate() * (1. - self.d.lid_inset)).extend(p.z - self.d.lid_depth)
    }

    pub fn wall(&self) -> Patch {
        let rim = self.rim();
        let n = rim.len();
        let margin: Vec<_> = rim.iter().map(|&p| self.margin(p)).collect();
        let back = self.back(&rim, &margin);
        let xyz = [rim, margin, back].concat();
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
            p.z = p.z.max(skin_front(&self.skin, p.truncate()) + clearance);
        }
    }
}

fn skin_front(skin: &[[DVec3; 3]], p: DVec2) -> f64 {
    skin_hit(skin, p).map_or(f64::NEG_INFINITY, |(z, _, _)| z)
}

/// How far a point stands out of the skin along the view axis: in front of all of it, or in front of the
/// nearest skin behind it where that faces forward, so a fold of skin further forward does not hide it.
pub(super) fn standing_out(skin: &[[DVec3; 3]], q: DVec3) -> Option<f64> {
    let mut nearest: Option<(f64, bool)> = None;
    let mut covered = false;
    for [a, b, c] in skin {
        let (e, f) = (*b - *a, *c - *a);
        let det = e.x * f.y - e.y * f.x;
        let (dx, dy) = (q.x - a.x, q.y - a.y);
        let (u, v) = ((dx * f.y - dy * f.x) / det, (dy * e.x - dx * e.y) / det);
        if u >= 0. && v >= 0. && u + v <= 1. {
            let z = a.z + u * e.z + v * f.z;
            covered |= z >= q.z;
            if z < q.z && nearest.is_none_or(|(depth, _)| z > depth) {
                nearest = Some((z, det > 0.));
            }
        }
    }
    nearest
        .filter(|&(_, forward)| forward || !covered)
        .map(|(z, _)| q.z - z)
}

/// Frontmost depth, triangle and barycentric coordinates in the eye projection.
pub(super) fn skin_hit(skin: &[[DVec3; 3]], p: DVec2) -> Option<(f64, usize, DVec3)> {
    let mut top = None;
    for (i, [a, b, c]) in skin.iter().enumerate() {
        if (p.y < a.y && p.y < b.y && p.y < c.y) || (p.y > a.y && p.y > b.y && p.y > c.y) {
            continue;
        }
        let (e, f) = (b - a, c - a);
        let det = e.x * f.y - e.y * f.x;
        let (dx, dy) = (p.x - a.x, p.y - a.y);
        let (u, v) = ((dx * f.y - dy * f.x) / det, (dy * e.x - dx * e.y) / det);
        if u >= 0. && v >= 0. && u + v <= 1. {
            let z = a.z + u * e.z + v * f.z;
            if top.is_none_or(|(depth, _, _)| z > depth) {
                top = Some((z, i, DVec3::new(1. - u - v, u, v)));
            }
        }
    }
    top
}
