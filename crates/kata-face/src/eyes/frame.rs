use glam::{DVec2, DVec3};
use std::borrow::Cow;

use super::data::{Data, Design};
use super::lids::{BLINK, sided};
use super::math::lstsq;
use super::opening::{Opening, SIDES};
use super::patch::{Follow, Patch, strip};
use super::support::{Clearance, Own, Support};
use super::surfaces::Surfaces;
use crate::Error;

/// One eye in an outward, up, forward frame, in opening widths about the opening's box center.
pub struct Eye<'a> {
    pub o: &'a Opening,
    pub d: &'a Design,
    pub t: &'a Data,
    pub center: DVec3,
    pub scale: DVec3,
    pub xyz: Vec<DVec3>,
    /// The caller's own vertices near this eye, and whether this eye's joint turns each.
    pub own: Vec<(DVec3, bool)>,
    pub slope: DVec2,
    pub support: Support,
    pub clearance: Clearance,
    pub(super) wall_scale: f64,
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
        let skins = face
            .filter(|_| !support.moving_white())
            .and_then(|(mesh, rig)| Some((rig, Skins::new(mesh, &xyz, scale, o)?)));
        let clearance = skins.map_or_else(Clearance::default, |(rig, skins)| {
            let height = (high.y - low.y) / o.width;
            support.cover(t, rig, d, height, &skins)
        });
        Ok(Self {
            o,
            d,
            t,
            center,
            scale,
            xyz,
            own,
            slope,
            support,
            clearance,
            wall_scale: 1.,
        })
    }

    #[must_use]
    pub fn rim(&self) -> Vec<DVec3> {
        self.o.ring().iter().map(|&v| self.xyz[v]).collect()
    }

    pub(super) fn wall_rows(&self, rim: &[DVec3]) -> Vec<DVec3> {
        let d = self.d;
        let moving = self.support.moving_white();
        let depth = d.lid_depth * self.wall_scale;
        let inset = 1. - d.lid_inset * self.wall_scale;
        let margin: Vec<_> = rim
            .iter()
            .map(|p| (p.truncate() * inset).extend(p.z - if moving { depth } else { depth / 2. }))
            .collect();
        let outer = self.o.upper.len() - 1;
        let n = rim.len();
        let back: Vec<_> = margin
            .iter()
            .enumerate()
            .map(|(i, p)| {
                if moving {
                    return (p.truncate() * d.sclera_flare).extend(p.z - d.sclera_depth);
                }
                let (sign, t) = if i <= outer {
                    (1., i as f64 / outer as f64)
                } else {
                    (-1., (n - i) as f64 / (n - outer) as f64)
                };
                let slope = sign * d.lid_flare() * (4. * t * (1. - t)).sqrt();
                *p + DVec3::new(0., slope, -1.) * (depth / 2.)
            })
            .collect();
        [rim, &margin, &back].concat()
    }

    pub(super) fn wall(&self) -> Patch {
        let rim = self.rim();
        let n = rim.len();
        let xyz = self.wall_rows(&rim);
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
}

/// The skin around one eye.
pub struct Skins {
    width: f64,
    open: Vec<[DVec3; 3]>,
    shut: Vec<[DVec3; 3]>,
    /// With the lids following a full look down and up.
    looks: Option<[Vec<[DVec3; 3]>; 2]>,
    rim_open: Vec<DVec3>,
    rim_looks: Option<[Vec<DVec3>; 2]>,
}

/// The skin near an eye in its frame, each point moved by what `shift` says of it in space.
pub fn near_skin(
    mesh: &kata_model::Mesh,
    xyz: &[DVec3],
    scale: DVec3,
    shift: impl Fn(usize) -> DVec3,
) -> Vec<[DVec3; 3]> {
    let near: Vec<bool> = xyz.iter().map(|p| p.abs().max_element() < 1.).collect();
    mesh.indices
        .iter()
        .filter(|tri| tri.iter().any(|&v| near[v as usize]))
        .map(|tri| tri.map(|v| xyz[v as usize] + shift(v as usize) / scale))
        .collect()
}

impl Skins {
    #[must_use]
    pub fn new(mesh: &kata_model::Mesh, xyz: &[DVec3], scale: DVec3, o: &Opening) -> Option<Self> {
        let ring = o.ring();
        let moved = |name: &str| {
            let name = sided(name, o.side);
            let (_, morph) = mesh.morphs.iter().find(|(n, _)| *n == name)?;
            let shift = |v: usize| DVec3::from(morph.positions[v].map(f64::from));
            Some((
                near_skin(mesh, xyz, scale, shift),
                ring.iter().map(|&v| xyz[v] + shift(v) / scale).collect::<Vec<_>>(),
            ))
        };
        let (shut, _) = moved(BLINK)?;
        let (looks, rim_looks) = match moved("eye.look_down").zip(moved("eye.look_up")) {
            Some(((d_skin, d_rim), (u_skin, u_rim))) => (Some([d_skin, u_skin]), Some([d_rim, u_rim])),
            None => (None, None),
        };
        Some(Self {
            width: o.width,
            open: near_skin(mesh, xyz, scale, |_| DVec3::ZERO),
            shut,
            looks,
            rim_open: ring.iter().map(|&v| xyz[v]).collect(),
            rim_looks,
        })
    }

    #[must_use]
    pub const fn width(&self) -> f64 {
        self.width
    }

    /// The lids following other looks, down and up.
    pub fn follow(&mut self, looks: [Vec<[DVec3; 3]>; 2], rim_looks: [Vec<DVec3>; 2]) {
        self.looks = Some(looks);
        self.rim_looks = Some(rim_looks);
    }

    /// Opening rim vertices at the given vertical gaze follow fraction in `[-1, 1]`.
    #[must_use]
    pub fn rim(&self, follow: f64) -> Cow<'_, [DVec3]> {
        match &self.rim_looks {
            Some(looks) if follow != 0. => {
                let end = &looks[usize::from(follow > 0.)];
                if follow.abs() == 1. {
                    Cow::Borrowed(end.as_slice())
                } else {
                    Cow::Owned(
                        self.rim_open
                            .iter()
                            .zip(end)
                            .map(|(&a, &b)| a.lerp(b, follow.abs()))
                            .collect(),
                    )
                }
            }
            _ => Cow::Borrowed(self.rim_open.as_slice()),
        }
    }

    /// Interpolate the moving triangles before projecting them. A partial look can cover a different point.
    pub fn front(&self, follow: f64) -> impl Fn(DVec2) -> [f64; 2] {
        let open = match &self.looks {
            Some(looks) if follow != 0. => {
                let end = &looks[usize::from(follow > 0.)];
                if follow.abs() == 1. {
                    Cow::Borrowed(end.as_slice())
                } else {
                    Cow::Owned(
                        self.open
                            .iter()
                            .zip(end)
                            .map(|(a, b)| std::array::from_fn(|i| a[i].lerp(b[i], follow.abs())))
                            .collect(),
                    )
                }
            }
            _ => Cow::Borrowed(self.open.as_slice()),
        };
        move |p| [skin_front(&open, p), skin_front(&self.shut, p)]
    }
}

fn skin_front(skin: &[[DVec3; 3]], p: DVec2) -> f64 {
    skin_hit(skin, p).map_or(f64::NEG_INFINITY, |(z, _, _)| z)
}

/// Measure against the nearest forward-facing skin behind the point, ignoring folds in front.
pub(super) fn standing_out(skin: &[[DVec3; 3]], q: DVec3) -> Option<f64> {
    let mut nearest: Option<(f64, bool)> = None;
    let mut covered = false;
    for [a, b, c] in skin {
        if (q.y < a.y && q.y < b.y && q.y < c.y) || (q.y > a.y && q.y > b.y && q.y > c.y) {
            continue;
        }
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
