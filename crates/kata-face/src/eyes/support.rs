//! A common support for the lid, the exposed white and the turning artwork.
use crate::{Error, input};
use glam::{DVec2, DVec3};

use super::{
    data::{Anatomy, Data, Design, GazeMode, Pivot},
    frame::{Eye, Skins, skin_hit},
    gaze,
    math::lstsq,
    opening::Opening,
    patch::{Follow, Patch, disk, disk_points},
    travel::Overlap,
};

#[derive(Clone, Copy)]
struct Cap {
    center: DVec3,
    radius: f64,
    flatten: f64,
    wrap: [f64; 2],
    taper: f64,
}

impl Cap {
    fn through(a: DVec3, b: DVec3, anatomy: &Anatomy, taper: f64) -> Self {
        let radius = anatomy.lid_radius;
        let half = (b - a) / 2.;
        let forward = half.cross(DVec3::Y).normalize();
        let distance = (radius * radius - half.length_squared()).sqrt();
        Self {
            center: a + half - forward * distance,
            radius,
            flatten: anatomy.iris_flatten.unwrap_or_default(),
            wrap: anatomy.iris_side_wrap.unwrap_or_default(),
            taper,
        }
    }

    fn wrap_weight(self, p: DVec2) -> f64 {
        let [nasal, temple] = self.wrap;
        let width = if p.x < 0. { nasal } else { temple };
        if width == 0. {
            return 0.;
        }
        let band = kata_lib::curve::smoothstep(1. - width, 1., p.x.abs());
        band * (1. - self.taper * p.y.powi(2)).max(0.)
    }

    fn front(self, xy: DVec2, depth: f64) -> f64 {
        let z2 = (self.radius - depth).powi(2) - xy.distance_squared(self.center.truncate());
        self.center.z + z2.max(0.).sqrt()
    }
}

/// A smooth surface over the eye's own parts, seen from the front.
#[derive(Clone, Copy)]
enum Field {
    /// z = c0 + c1 x + c2 y + c3 x² + c4 xy + c5 y².
    Quadric([f64; 6]),
    /// The front of a sphere, level at its equator beyond the silhouette.
    Sphere { center: DVec3, radius: f64 },
}

fn terms(xy: DVec2) -> [f64; 6] {
    [1., xy.x, xy.y, xy.x * xy.x, xy.x * xy.y, xy.y * xy.y]
}

/// The sphere that best fits these points: its center and radius.
fn ball(samples: &[DVec3]) -> (DVec3, f64) {
    let rows: Vec<_> = samples.iter().map(|p| vec![2. * p.x, 2. * p.y, 2. * p.z, 1.]).collect();
    let y: Vec<_> = samples.iter().map(|p| p.length_squared()).collect();
    let s = lstsq(&rows, &y);
    let center = DVec3::new(s[0], s[1], s[2]);
    (center, (s[3] + center.length_squared()).sqrt())
}

impl Field {
    fn front(self, xy: DVec2) -> f64 {
        match self {
            Self::Quadric(c) => terms(xy).iter().zip(c).map(|(t, c)| t * c).sum(),
            Self::Sphere { center, radius } => {
                center.z
                    + (radius * radius - xy.distance_squared(center.truncate()))
                        .max(0.)
                        .sqrt()
            }
        }
    }

    fn forward(self, dz: f64) -> Self {
        match self {
            Self::Quadric(mut c) => {
                c[0] += dz;
                Self::Quadric(c)
            }
            Self::Sphere { center, radius } => Self::Sphere {
                center: center + DVec3::Z * dz,
                radius,
            },
        }
    }

    fn largest(self, samples: &[DVec3], residual: impl Fn(f64) -> f64) -> f64 {
        samples
            .iter()
            .map(|p| residual(p.z - self.front(p.truncate())))
            .fold(f64::NEG_INFINITY, f64::max)
    }

    /// Whichever of a quadric and a sphere fits the points closer, moved forward until no point is
    /// in front of it, and how far it then stands ahead of the points at most.
    fn fit(samples: &[DVec3]) -> (Self, f64) {
        let rows: Vec<_> = samples.iter().map(|p| terms(p.truncate()).to_vec()).collect();
        let z: Vec<_> = samples.iter().map(|p| p.z).collect();
        let c = lstsq(&rows, &z);
        let quadric = Self::Quadric(std::array::from_fn(|i| c[i]));
        let (center, radius) = ball(samples);
        let field = [quadric, Self::Sphere { center, radius }]
            .into_iter()
            .filter(|f| f.largest(samples, f64::abs).is_finite())
            .min_by(|a, b| a.largest(samples, f64::abs).total_cmp(&b.largest(samples, f64::abs)))
            .expect("the quadric fits");
        let field = field.forward(field.largest(samples, |r| r));
        (field, field.largest(samples, |r| -r))
    }
}

/// The caller's own parts near one eye, in its frame.
pub struct Own {
    pub triangles: Vec<[DVec3; 3]>,
    pub joint: Option<DVec3>,
}

fn white_axes(t: &Data, d: &Design) -> DVec2 {
    DVec2::from(t.socket.floor) * d.sclera_flare
}

impl Eye<'_> {
    /// How far the middle of the iris rises when the eye turns up by `turn_deg`.
    pub(super) fn gaze_rise(&self) -> f64 {
        if let Shape::Cap(cap) = self.support.shape
            && self.d.gaze_mode == GazeMode::Morph
        {
            return (cap.radius - self.d.iris_depth) * self.d.turn_deg.to_radians().sin();
        }
        let front = self.support.ahead().unwrap_or_else(|| self.iris(DVec2::ZERO));
        front.distance(self.support.pivot) * self.d.turn_deg.to_radians().sin()
    }

    pub(super) fn slide(&self, p: DVec3, yaw: f64, pitch: f64) -> DVec3 {
        let local = (p - self.center) / self.scale;
        self.center + self.scale * self.support.slide(local, self.d, self.o.sign * yaw, pitch)
    }

    pub(super) fn turn_gap(&self) -> Overlap {
        let Shape::Cap(cap) = self.support.shape else {
            return Overlap::default();
        };
        let white = white_axes(self.t, self.d);
        let behind = |q: DVec3| {
            if (q.truncate() / white).length_squared() <= 1. {
                cap.front(q.truncate(), self.d.sclera_depth) - q.z
            } else {
                0.
            }
        };
        if self.d.gaze_mode == GazeMode::Bone {
            return self.overlaps(cap.center.z, behind);
        }
        let [steps, rings] = self.t.probe.iris;
        let mut gaps = Overlap::default();
        for p in disk_points(steps, rings) {
            let iris = self.support.iris(p, self.d);
            for yaw in gaze::TRAVEL {
                for pitch in gaze::TRAVEL {
                    let q = self
                        .support
                        .slide(iris, self.d, yaw * self.d.turn_deg, pitch * self.d.turn_deg);
                    let gap = behind(q);
                    gaps.turn = gaps.turn.max(gap);
                    if q.z > cap.center.z {
                        gaps.adjustment = gaps.adjustment.max(gap);
                    }
                }
            }
        }
        gaps
    }

    /// Effective horizontal counter-tilt gain at a world-space optics vertex.
    pub(super) fn vertex_yaw_gain(&self, world_pos: DVec3) -> f64 {
        let local_xy = ((world_pos - self.center) / self.scale).truncate();
        let p = (local_xy - self.support.at) / self.d.iris_axes();
        self.support.local_yaw_gain(p, self.d)
    }

    pub(super) fn sclera(&self) -> Patch {
        let Shape::Cap(cap) = self.support.shape else {
            return self.moving_white();
        };
        let s = &self.t.socket;
        let axes = white_axes(self.t, self.d);
        let (points, triangles) = disk(self.t.mesh.iris[0], self.t.mesh.socket_rows);
        let xy = points.iter().map(|&p| p * axes);
        let xyz = xy
            .clone()
            .map(|p| p.extend(cap.front(p, self.d.sclera_depth)))
            .collect();
        let uv = xy.map(|p| p * DVec2::from(s.uv) + DVec2::splat(0.5)).collect();
        Patch {
            xyz,
            triangles,
            uv,
            follow: Follow::Vertex(vec![None; points.len()]),
        }
    }
}

const SETBACK_ROUNDS: usize = 12;
const SETBACK_STEP: f64 = 1e-4;

#[derive(Clone, Copy)]
enum Shape {
    Cap(Cap),
    Field(Field),
    Globe { radius: f64, flatten: f64 },
}

impl Shape {
    /// The surface the lids slide over, when it is not the turning globe.
    fn front(self, xy: DVec2) -> Option<f64> {
        match self {
            Self::Cap(cap) => Some(cap.front(xy, 0.)),
            Self::Field(field) => Some(field.front(xy)),
            Self::Globe { .. } => None,
        }
    }

    /// How far the surface rises above the chord from a to b at t.
    fn rise(self, a: DVec3, b: DVec3, t: f64) -> Option<f64> {
        let z = |p: DVec3| self.front(p.truncate());
        Some(z(a.lerp(b, t))? - ((1. - t) * z(a)? + t * z(b)?))
    }
}

#[derive(Default)]
pub struct Clearance {
    pub setback: f64,
    pub for_iris: bool,
    /// The iris swings too far under the skin to be moved back behind it.
    pub astray: bool,
    pub shortfall: f64,
}

#[derive(Clone, Copy)]
pub struct Support {
    shape: Shape,
    /// How far the smooth field stands ahead of the caller's parts at most, in opening widths.
    pub deviation: f64,
    pub pivot: DVec3,
    pub at: DVec2,
    pub bowl: f64,
    tilt: DVec2,
    iris_z: f64,
}

fn sag(radius: f64, flatten: f64, offset: DVec2) -> f64 {
    radius
        * (1.
            - (1. - offset.length_squared() * (flatten / radius).powi(2))
                .max(0.)
                .sqrt())
}

impl Support {
    pub fn fit(
        rim: &[DVec3],
        o: &Opening,
        d: &Design,
        t: &Data,
        (offset, slope): (f64, DVec2),
        own: Option<&Own>,
    ) -> Result<Self, Error> {
        let at = DVec2::new(d.iris_out, d.iris_up);
        if let Some(own) = own {
            return Self::own(rim, o, d, t, offset, own);
        }
        if let Some(a) = &d.anatomy {
            let mut cap = Cap::through(rim[0], rim[o.upper.len() - 1], a, t.disk.wrap_taper);
            cap.center.z -= rim.iter().map(|p| cap.front(p.truncate(), 0.) - p.z).fold(0., f64::max);
            return Ok(Self {
                shape: Shape::Cap(cap),
                deviation: 0.,
                pivot: a.pivot.map_or(cap.center, |p| DVec3::from(p) + DVec3::Z * offset),
                at,
                bowl: 0.,
                tilt: a.iris_slope.into(),
                iris_z: -d.iris_depth,
            });
        }
        let distance = d.ball_depth * o.spacing / o.width;
        let radius = distance - d.iris_depth;
        let flatten = d.ball_flatten;
        let bowl = sag(radius, flatten, DVec2::Y * (d.iris_width.max(d.iris_height) / 2.));
        let plane = offset + at.dot(slope);
        let z = plane - distance;
        let pole = plane - d.iris_depth - (bowl + d.iris_recess + d.concavity);
        Ok(Self {
            shape: Shape::Globe { radius, flatten },
            deviation: 0.,
            pivot: DVec3::new(at.x - (pole - z) * d.toe_out.to_radians().tan(), at.y, z),
            at,
            bowl,
            tilt: slope * d.iris_wrap,
            iris_z: plane - d.iris_depth,
        })
    }

    // Sample the frontmost of the caller's parts over the opening and fit a
    // smooth field, so the lids glide over that shape and extend past its edge.
    fn own(rim: &[DVec3], o: &Opening, d: &Design, t: &Data, offset: f64, own: &Own) -> Result<Self, Error> {
        let e = &t.envelope;
        let low = rim.iter().fold(DVec2::INFINITY, |a, p| a.min(p.truncate())) - DVec2::splat(e.margin);
        let high = rim.iter().fold(DVec2::NEG_INFINITY, |a, p| a.max(p.truncate())) + DVec2::splat(e.margin);
        let steps = (e.grid - 1) as f64;
        let samples: Vec<DVec3> = (0..e.grid * e.grid)
            .filter_map(|k| {
                let f = DVec2::new((k % e.grid) as f64, (k / e.grid) as f64) / steps;
                let xy = low + (high - low) * f;
                skin_hit(&own.triangles, xy).map(|(z, _, _)| xy.extend(z))
            })
            .collect();
        if samples.len() < e.min_samples {
            return Err(input(format!(
                "support parts cover {} of {} sample points over eye.{}. Name parts that lie behind the opening",
                samples.len(),
                e.grid * e.grid,
                o.side
            )));
        }
        let (field, deviation) = Field::fit(&samples);
        let pivot = match d.support.as_ref().and_then(|s| s.pivot) {
            Some(Pivot::At(p)) => DVec3::from(p) + DVec3::Z * offset,
            Some(Pivot::Keep(_)) => own.joint.expect("validated eye joints"),
            None => {
                let (center, radius) = ball(&samples);
                if !(radius <= e.max_radius && center.z < field.front(center.truncate())) {
                    return Err(input(format!(
                        "the support of eye.{} is too flat to place a pivot. Give support.pivot [out, up, forward] \
                         in opening widths or \"joint\" to keep mapped eye joints",
                        o.side
                    )));
                }
                center
            }
        };
        Ok(Self {
            shape: Shape::Field(field),
            deviation,
            pivot,
            at: DVec2::new(d.iris_out, d.iris_up),
            bowl: 0.,
            tilt: DVec2::ZERO,
            iris_z: 0.,
        })
    }

    /// The point of the caller's surface straight ahead of the pivot.
    pub fn ahead(&self) -> Option<DVec3> {
        let Shape::Field(field) = self.shape else { return None };
        Some(self.pivot.truncate().extend(field.front(self.pivot.truncate())))
    }

    // Independent cardinal morphs add exactly on a quadratic socket. Each
    // chord follows its tangent and recedes by the sag at full travel.
    pub(super) fn slide(&self, p: DVec3, d: &Design, yaw: f64, pitch: f64) -> DVec3 {
        let Shape::Cap(cap) = self.shape else {
            unreachable!("a fixed socket")
        };
        let radius = cap.radius - d.iris_depth;
        let travel = radius * d.turn_deg.to_radians().sin();
        let delta = DVec2::new(yaw, pitch) * (travel / d.turn_deg);
        let sag = travel * delta.abs().element_sum() / 2.;
        let dz = -(delta.dot(p.truncate() - cap.center.truncate()) + sag) / radius;
        p + delta.extend(dz)
    }

    // The default pivot translates with the support. With a fixed pivot the
    // setback changes where the turning iris and cornea meet the skin.
    pub fn optic_setback(&self, t: &Data, rig: &Design, turn_deg: f64, skins: &Skins, from: f64) -> f64 {
        let a = rig.anatomy.as_ref().expect("cap support");
        let shared = Self {
            at: DVec2::new(rig.iris_out, rig.iris_up),
            iris_z: -rig.iris_depth,
            tilt: a.iris_slope.into(),
            ..*self
        };
        let pole = shared.iris(DVec2::ZERO, rig);
        let [samples, rings] = t.probe.iris;
        let (unit_disk, disk_tris) = disk(samples, rings);
        let iris_base: Vec<_> = unit_disk
            .iter()
            .map(|&p| (shared.iris(p, rig), shared.local_yaw_gain(p, rig)))
            .collect();
        let cornea_base: Vec<_> = unit_disk
            .iter()
            .map(|&p| (shared.cornea(p, rig, t), shared.local_yaw_gain(p, rig)))
            .collect();
        let rim_clearance = rig.lid_depth + rig.seal_gap_m / skins.width();
        let travel: &[f64] = if turn_deg == 0. { &[0.] } else { &gaze::TRAVEL };
        let mut swept_iris = vec![DVec3::ZERO; iris_base.len()];
        let mut swept_cornea = vec![DVec3::ZERO; cornea_base.len()];
        let mut front_faces = Vec::with_capacity(2 * disk_tris.len());
        let mut setback = from;
        for _ in 0..SETBACK_ROUNDS {
            let back = DVec3::Z * setback;
            let (pivot, own) = if a.pivot.is_some() {
                (self.pivot, true)
            } else {
                (self.pivot - back, false)
            };
            let forward = (pole - back - pivot).normalize();
            let mut out: f64 = 0.;
            for &follow in travel {
                let skin = skins.front(follow);
                let rim = skins.rim(follow);
                for &fraction in travel {
                    let yaw = fraction * turn_deg;
                    let turn = gaze::turn(forward, yaw, follow * turn_deg);
                    let tilt = gaze::counter_tilt(pole, yaw);
                    let along = if own && rig.gaze_mode == GazeMode::Bone {
                        (turn * DVec3::Z).z
                    } else {
                        1.
                    };
                    let move_point = |(p, gain): (DVec3, f64)| match rig.gaze_mode {
                        GazeMode::Bone => pivot + turn * (tilt(p, gain) - back - pivot),
                        GazeMode::Morph => shared.slide(p, rig, yaw, follow * turn_deg) - back,
                    };
                    let mut min_xy = DVec2::INFINITY;
                    let mut max_xy = DVec2::NEG_INFINITY;
                    for (dst, &src) in swept_iris.iter_mut().zip(&iris_base) {
                        let q = move_point(src);
                        *dst = q;
                        min_xy = min_xy.min(q.truncate());
                        max_xy = max_xy.max(q.truncate());
                        for z in skin(q.truncate()).into_iter().filter(|z| z.is_finite()) {
                            out = out.max((q.z + rig.lid_depth - z) / along);
                        }
                    }
                    for (dst, &src) in swept_cornea.iter_mut().zip(&cornea_base) {
                        let q = move_point(src);
                        *dst = q;
                        min_xy = min_xy.min(q.truncate());
                        max_xy = max_xy.max(q.truncate());
                        for z in skin(q.truncate()).into_iter().filter(|z| z.is_finite()) {
                            out = out.max((q.z + rig.lid_depth - z) / along);
                        }
                    }
                    front_faces.clear();
                    front_faces.extend(disk_tris.iter().map(|tri| tri.map(|i| swept_iris[i as usize])));
                    front_faces.extend(disk_tris.iter().map(|tri| tri.map(|i| swept_cornea[i as usize])));
                    // Evaluate swept optics chords against moving rim vertices so recessed rims clear the lid return.
                    for &r in rim.iter() {
                        let xy = r.truncate();
                        if xy.x >= min_xy.x
                            && xy.x <= max_xy.x
                            && xy.y >= min_xy.y
                            && xy.y <= max_xy.y
                            && let Some((z, _, _)) = skin_hit(&front_faces, xy)
                        {
                            out = out.max((z + rim_clearance - r.z) / along);
                        }
                    }
                }
            }
            setback += out;
            if out < SETBACK_STEP || setback - from > 2. * t.motion.sink {
                break;
            }
        }
        setback
    }

    pub fn iris_gap(&self, d: &Design, samples: usize) -> Option<(f64, f64)> {
        let Shape::Cap(cap) = self.shape else { return None };
        let z = self.surface(DVec2::ZERO).z - d.iris_recess - d.concavity;
        let rim = disk_points(samples, 1)
            .skip(1)
            .map(|p| {
                let edge = self.artwork(p, d);
                edge.z - cap.front(edge.truncate(), d.sclera_depth)
            })
            .fold(f64::INFINITY, f64::min);
        Some((z - cap.front(self.at, d.sclera_depth), rim))
    }

    // Keep a lip's depth of skin over the white beyond the opening, both
    // open and shut. Translate the nested surfaces together, preserving radii.
    pub fn cover(&mut self, t: &Data, rig: &Design, local: &Design, height: f64, skins: &Skins) -> Clearance {
        let Shape::Cap(mut cap) = self.shape else {
            return Clearance::default();
        };
        let skin = skins.front(0.);
        let required = |d: &Design| {
            let axes = white_axes(t, d);
            disk_points(t.probe.iris[0], t.probe.socket_rows)
                .map(|p| {
                    let xy = p * axes;
                    let z = cap.front(xy, d.sclera_depth) + d.lid_depth;
                    skin(xy)
                        .into_iter()
                        .filter(|s| s.is_finite())
                        .map(|s| z - s)
                        .fold(0., f64::max)
                })
                .fold(0., f64::max)
        };
        // Across a tall opening a flattened iris uses up the radial gap before
        // the lids even start moving. Reserve the lost curvature over that span.
        let rise = sag(cap.radius, 1., DVec2::Y * height / 2.);
        let flat = cap.flatten * (rise + rig.lid_depth - rig.iris_depth);
        let skin_depth = required(rig);
        let sunk = |turn_deg: f64, from: f64| {
            if rig.gaze_mode == GazeMode::Bone && cap.flatten == 0. && rig.yaw_gain() == 0. {
                from
            } else {
                self.optic_setback(t, rig, turn_deg, skins, from)
            }
        };
        let still = sunk(0., skin_depth.max(flat));
        let turning = sunk(rig.turn_deg, still);
        // An iris that swings far under the skin about a pivot of its own would have to sink out of sight.
        let own = rig.anatomy.as_ref().is_some_and(|a| a.pivot.is_some());
        let astray = own && turning - still > t.motion.sink;
        let setback = if astray { still } else { turning };
        // A socket override cannot move the other groups or their pivot.
        let profile = |d: &Design| (d.sclera_flare, d.sclera_depth, d.lid_depth);
        let shortfall = if profile(local) == profile(rig) {
            0.
        } else {
            (required(local) - setback).max(0.)
        };
        cap.center.z -= setback;
        self.shape = Shape::Cap(cap);
        if rig.anatomy.as_ref().is_some_and(|a| a.pivot.is_none()) {
            self.pivot.z -= setback;
        }
        Clearance {
            setback,
            shortfall,
            for_iris: setback > skin_depth,
            astray,
        }
    }

    pub fn check(&self, rim: &[DVec3], d: &Design) -> Result<(), Error> {
        let message = match self.shape {
            Shape::Cap(cap) => {
                if !cap.center.is_finite() || rim.iter().any(|p| cap.front(p.truncate(), 0.) <= cap.center.z) {
                    return Err(input("anatomy.lid_radius must cover both corners and the lid contour"));
                }
                if cap.flatten > 0. && cap.front(self.at, -self.iris_z) <= cap.center.z {
                    return Err(input(
                        "anatomy.iris_flatten requires the iris centre inside the support",
                    ));
                }
                "anatomy.pivot must be behind the iris"
            }
            Shape::Globe { .. } => "ball_depth must place the pivot behind the iris and lids",
            Shape::Field(field) => {
                let ahead = self.pivot.is_finite() && field.front(self.pivot.truncate()) > self.pivot.z;
                return if ahead {
                    Ok(())
                } else {
                    Err(input("support.pivot must be behind the support surface"))
                };
            }
        };
        let pole = self.surface(DVec2::ZERO).z - (self.bowl + d.iris_recess + d.concavity);
        if !pole.is_finite() || pole <= self.pivot.z || (self.moving_white() && rim.iter().any(|p| p.z <= self.pivot.z))
        {
            return Err(input(message));
        }
        Ok(())
    }

    pub(super) fn cornea(&self, p: DVec2, d: &Design, t: &Data) -> DVec3 {
        self.artwork(p, d) + DVec3::Z * t.disk.lift["cornea"] * (1. - p.length_squared())
    }

    pub(super) fn iris(&self, p: DVec2, d: &Design) -> DVec3 {
        let mut point = self.artwork(p, d);
        let bowl = 1. - p.length_squared();
        point.z -= (self.bowl + d.iris_recess + d.concavity * bowl) * bowl;
        point
    }

    pub(super) fn iris_probes(&self, points: impl IntoIterator<Item = DVec2>, d: &Design) -> Vec<(DVec3, f64)> {
        points
            .into_iter()
            .map(|p| (self.iris(p, d), self.local_yaw_gain(p, d)))
            .collect()
    }

    // Keep the drawing around the pupil intact. Return the two sides
    // toward the curved support with a C1 smoothstep, tapering at the poles.
    pub fn artwork(&self, p: DVec2, d: &Design) -> DVec3 {
        let offset = p * d.iris_axes();
        let mut q = self.surface(offset);
        if let Shape::Cap(cap) = self.shape {
            let weight = cap.wrap_weight(p);
            if weight > 0. {
                let radius = p.length().min(1.);
                // Continue the recessed centre's curvature at the rim.
                let curved = cap.front(q.truncate(), d.iris_depth) + offset.dot(self.tilt);
                let recess = cap.flatten * d.iris_recess * radius.powi(2);
                q.z += (curved - recess - q.z) * weight;
            }
        }
        q
    }

    pub fn surface(&self, offset: DVec2) -> DVec3 {
        let xy = self.at + offset;
        let tilt = offset.dot(self.tilt);
        let z = match self.shape {
            Shape::Cap(cap) => {
                let curved = cap.front(xy, -self.iris_z);
                if cap.flatten == 0. {
                    curved + tilt
                } else {
                    // The tangent preserves the centre and inclination as the artwork flattens.
                    let pole = cap.front(self.at, -self.iris_z);
                    let tangent = pole - offset.dot(self.at - cap.center.truncate()) / (pole - cap.center.z);
                    curved + (tangent - curved) * cap.flatten + tilt
                }
            }
            Shape::Globe { radius, flatten } => self.iris_z + tilt - sag(radius, flatten, offset),
            Shape::Field(field) => field.front(xy),
        };
        xy.extend(z)
    }

    pub const fn moving_white(&self) -> bool {
        matches!(self.shape, Shape::Globe { .. })
    }

    pub fn pupil_lift(&self, p: DVec2) -> f64 {
        if self.moving_white() {
            1.
        } else {
            1. - p.length_squared()
        }
    }

    // The wrapped rim already follows the ball. Counter-tilting it would drive it through the white.
    fn local_yaw_gain(&self, p: DVec2, d: &Design) -> f64 {
        let wrap = match self.shape {
            Shape::Cap(cap) => cap.wrap_weight(p),
            _ => 0.,
        };
        d.yaw_gain() * (1. - wrap)
    }

    fn sweep(&self, p: DVec3, y: f64, flatten: f64) -> f64 {
        let pivot = self.pivot;
        ((p.y - pivot.y).powi(2) - (y - pivot.y).powi(2)) * flatten / (2. * (p.z - pivot.z))
    }

    /// The surface the lids slide over, when it does not turn with the eye.
    pub fn front(&self, xy: DVec2) -> Option<f64> {
        self.shape.front(xy)
    }

    /// The depth of a lid edge that slides from `from` to `xy`, keeping `off` in front of the surface.
    pub fn depth(&self, from: DVec3, xy: DVec2, off: f64) -> f64 {
        match self.shape {
            Shape::Globe { flatten, .. } => from.z + self.sweep(from, xy.y, flatten),
            shape => shape.front(xy).expect("a lid surface") + off,
        }
    }

    /// How far the surface stands ahead of a straight way from a to b at its middle.
    pub fn rise(&self, a: DVec3, b: DVec3) -> f64 {
        self.shape.rise(a, b, 0.5).unwrap_or_default()
    }

    pub fn lift(&self, p: DVec3, dy: f64) -> DVec3 {
        let mut delta = DVec3::Y * dy;
        if let (Some(to), Some(from)) = (self.shape.front((p + delta).truncate()), self.shape.front(p.truncate())) {
            delta.z = to - from;
        }
        delta
    }

    /// What a straight way from p to close lacks at its middle to stay on the surface.
    pub fn arc(&self, p: DVec3, close: DVec3) -> DVec3 {
        DVec3::Z * self.rise(p, close)
    }

    /// The center the lids turn about.
    pub const fn hinge(&self) -> DVec3 {
        match self.shape {
            Shape::Cap(cap) => cap.center,
            Shape::Field(_) | Shape::Globe { .. } => self.pivot,
        }
    }

    /// A lid edge going a share of the way the iris goes, which rises by `rise` when the eye turns by `degrees`.
    pub fn look(&self, p: DVec3, share: f64, rise: f64, degrees: f64) -> DVec3 {
        match self.shape {
            Shape::Globe { flatten, .. } => {
                let angle = share * degrees.to_radians();
                let dy = (p.z - self.pivot.z) * angle.sin() + (p.y - self.pivot.y) * (angle.cos() - 1.);
                DVec3::new(0., dy, self.sweep(p, p.y + dy, flatten))
            }
            Shape::Cap(_) | Shape::Field(_) => self.lift(p, share * rise),
        }
    }

    pub fn pitch(&self, p: DVec3) -> f64 {
        match self.shape {
            Shape::Globe { flatten, .. } => ((p.y - self.pivot.y) * flatten.powi(2)).atan2(p.z - self.pivot.z),
            Shape::Cap(_) | Shape::Field(_) => {
                let center = self.hinge();
                (p.y - center.y).atan2(p.z - center.z)
            }
        }
    }
}
