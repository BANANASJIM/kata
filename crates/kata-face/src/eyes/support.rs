//! A common support for the lid, the exposed white and the turning artwork.
use crate::{Error, input};
use glam::{DVec2, DVec3};

use super::{
    data::{Anatomy, Data, Design, Pivot},
    frame::{Eye, skin_hit},
    math::lstsq,
    opening::Opening,
    patch::{Follow, Patch, disk, disk_points},
};

#[derive(Clone, Copy)]
struct Cap {
    center: DVec3,
    radius: f64,
    flatten: f64,
}

impl Cap {
    /// Positive pitch raises the pivot about the corner chord, tipping the upper lid forward.
    fn through(a: DVec3, b: DVec3, anatomy: &Anatomy, traced: bool) -> Self {
        let radius = anatomy.lid_radius;
        let half = (b - a) / 2.;
        let mut forward = half.cross(DVec3::Y).normalize();
        // A measured rim already carries the tilt of the lids.
        if !traced
            && let Some(pitch) = anatomy.lid_pitch
            && let Some(axis) = half.try_normalize()
        {
            forward = glam::DQuat::from_axis_angle(axis, pitch.to_radians()) * forward;
        }
        let distance = (radius * radius - half.length_squared()).sqrt();
        Self {
            center: a + half - forward * distance,
            radius,
            flatten: anatomy.iris_flatten.unwrap_or_default(),
        }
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
    pub fn back(&self, rim: &[DVec3], margin: &[DVec3]) -> Vec<DVec3> {
        let d = self.d;
        match self.support.shape {
            Shape::Cap(cap) => {
                let depth = rim
                    .iter()
                    .zip(margin)
                    .map(|(p, q)| p.z - cap.front(q.truncate(), d.sclera_depth))
                    .fold(0., f64::max);
                let mut back: Vec<_> = margin.iter().map(|p| *p - DVec3::Z * depth).collect();
                let slope = d.lid_flare();
                if slope > 0. {
                    let outer = self.o.upper.len() - 1;
                    let n = back.len();
                    // Tuck the return under each lid. Taper to a common straight
                    // extrusion at the corners and stop inside the white's footprint.
                    for (i, p) in back.iter_mut().enumerate() {
                        let (sign, t) = if i <= outer {
                            (1., i as f64 / outer as f64)
                        } else {
                            (-1., (n - i) as f64 / (n - outer) as f64)
                        };
                        let flare = slope * depth * (4. * t * (1. - t)).sqrt();
                        *p = self.tuck(*p, sign * flare);
                    }
                }
                back
            }
            Shape::Globe { .. } => margin
                .iter()
                .map(|p| (p.truncate() * d.sclera_flare).extend(p.z - d.sclera_depth))
                .collect(),
            Shape::Field(_) => unreachable!("own surfaces get no generated socket"),
        }
    }

    /// Keep the end of a return inside the white as the margin follows the lid.
    pub(super) fn tuck(&self, mut p: DVec3, flare: f64) -> DVec3 {
        let Shape::Cap(cap) = self.support.shape else {
            return p;
        };
        let axes = white_axes(self.t, self.d);
        let span = axes.y * (1. - (p.x / axes.x).powi(2)).max(0.).sqrt();
        let room = (span - self.d.lid_depth - flare.signum() * p.y).max(0.);
        p.y += flare.clamp(-room, room);
        p.z = p.z.min(cap.front(p.truncate(), self.d.sclera_depth) - self.d.lid_depth);
        p
    }

    // A recessed interior can cross the white even when the rim stays clear.
    pub(super) fn turn_gap(&self) -> Option<f64> {
        self.d.anatomy.as_ref()?.pivot?;
        let Shape::Cap(cap) = self.support.shape else {
            return None;
        };
        let pivot = self.support.pivot;
        let forward = (self.iris(DVec2::ZERO) - pivot).normalize();
        let white = white_axes(self.t, self.d);
        let angle = self.t.motion.pitch;
        let [samples, rings] = self.t.probe.iris;
        let disk: Vec<_> = disk_points(samples, rings).map(|p| self.iris(p) - pivot).collect();
        let mut gap: f64 = 0.;
        for (yaw, pitch) in [(angle, 0.), (-angle, 0.), (0., angle), (0., -angle)] {
            let turn = super::gaze::turn(forward, yaw, pitch);
            for &v in &disk {
                let q = pivot + turn * v;
                if (q.truncate() / white).length_squared() <= 1. {
                    gap = gap.min(q.z - cap.front(q.truncate(), self.d.sclera_depth));
                }
            }
        }
        (gap < 0.).then_some(-gap)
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
            let mut cap = Cap::through(rim[0], rim[o.upper.len() - 1], a, d.traced_depth());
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

    // The artwork can swing beyond the white. Sample its unwrapped outer
    // edge at rest and at the axial and diagonal limits of lid follow. Only
    // the default pivot translates with the support during a refit.
    fn optic_setback(&self, cap: Cap, t: &Data, rig: &Design, skin: &impl Fn(DVec2) -> [f64; 2]) -> f64 {
        let a = rig.anatomy.as_ref().expect("cap support");
        if cap.flatten == 0. || a.pivot.is_some() {
            return 0.;
        }
        let shared = Self {
            at: DVec2::new(rig.iris_out, rig.iris_up),
            iris_z: -rig.iris_depth,
            tilt: a.iris_slope.into(),
            ..*self
        };
        let pole = shared.surface(DVec2::ZERO) - DVec3::Z * (rig.iris_recess + rig.concavity);
        let forward = (pole - self.pivot).normalize();
        let axes = DVec2::new(rig.iris_width, rig.iris_height) / 2.;
        let edge: Vec<_> = disk_points(t.probe.iris[0], 1)
            .skip(1)
            .map(|p| shared.surface(p * axes) - self.pivot)
            .collect();
        let angles = [-t.motion.pitch, 0., t.motion.pitch];
        let mut setback: f64 = 0.;
        for yaw in angles {
            for pitch in angles {
                let turn = super::gaze::turn(forward, yaw, pitch);
                for &v in &edge {
                    let q = self.pivot + turn * v;
                    for z in skin(q.truncate()).into_iter().filter(|z| z.is_finite()) {
                        setback = setback.max(q.z + rig.lid_depth - z);
                    }
                }
            }
        }
        setback
    }

    pub fn iris_gap(&self, d: &Design, samples: usize) -> Option<(f64, f64)> {
        let Shape::Cap(cap) = self.shape else { return None };
        let z = self.surface(DVec2::ZERO).z - d.iris_recess - d.concavity;
        let axes = DVec2::new(d.iris_width, d.iris_height) / 2.;
        let rim = disk_points(samples, 1)
            .skip(1)
            .map(|p| {
                let edge = self.artwork(p, axes, d);
                edge.z - cap.front(edge.truncate(), d.sclera_depth)
            })
            .fold(f64::INFINITY, f64::min);
        Some((z - cap.front(self.at, d.sclera_depth), rim))
    }

    // Keep a lip's depth of skin over the white beyond the opening, both
    // open and shut. Translate the nested surfaces together, preserving radii.
    pub fn cover(
        &mut self,
        t: &Data,
        rig: &Design,
        local: &Design,
        height: f64,
        skin: impl Fn(DVec2) -> [f64; 2],
    ) -> Clearance {
        let Shape::Cap(mut cap) = self.shape else {
            return Clearance::default();
        };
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
        let optics = if rig.traced_depth() {
            self.optic_setback(cap, t, rig, &skin)
        } else if rig.lid_poses.is_none() {
            0.
        } else {
            let rise = sag(cap.radius, 1., DVec2::Y * height / 2.);
            cap.flatten * (rise + rig.lid_depth - rig.iris_depth)
        };
        let skin_depth = required(rig);
        let setback = skin_depth.max(optics);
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
            for_iris: optics > skin_depth,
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

    // Keep the drawing around the pupil intact. Return the two sides
    // toward the curved support, tapering out at the top and bottom.
    pub fn artwork(&self, p: DVec2, axes: DVec2, d: &Design) -> DVec3 {
        let offset = p * axes;
        let mut q = self.surface(offset);
        if let Shape::Cap(cap) = self.shape
            && let Some([inner, outer]) = d.anatomy.as_ref().and_then(|a| a.iris_side_wrap)
        {
            let width = if p.x < 0. { inner } else { outer };
            if width > 0. {
                let radius = p.length().min(1.);
                let band = ((radius - (1. - width)) / width).max(0.);
                // Continue the recessed centre's curvature at the rim.
                let curved = cap.front(q.truncate(), d.iris_depth) + offset.dot(self.tilt);
                let recess = cap.flatten * d.iris_recess * radius.powi(2);
                q.z += (curved - recess - q.z) * (p.x.clamp(-1., 1.) * band).powi(2);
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

    pub fn fit_rim(&self, points: &mut [DVec3], d: &Design, o: &Opening, upper: bool, t: &[f64]) -> Result<(), Error> {
        let a = points[0] - DVec3::Z * d.socket_depth;
        let depth = d.corner_recess * o.spacing / o.width;
        let b = points[points.len() - 1].truncate().extend(a.z - depth);
        match self.shape {
            Shape::Cap(_) => {
                let anatomy = d.anatomy.as_ref().expect("cap support");
                let cap = Cap::through(a, b, anatomy, false);
                if !cap.center.is_finite() || cap.center.z >= a.z.min(b.z) {
                    return Err(input("anatomy.lid_radius must cover both corners"));
                }
                let forward = anatomy.corner_forward.unwrap_or_default();
                for p in points.iter_mut() {
                    let x = (p.x - a.x) / (b.x - a.x);
                    p.z = cap.front(p.truncate(), 0.) + forward * (2. * x - 1.).powi(2);
                }
            }
            // The caller's face keeps its own rest depth.
            Shape::Field(_) => return Ok(()),
            Shape::Globe { radius, flatten } => {
                let height = |p: DVec3| sag(radius, flatten, p.truncate() - self.at);
                let slope = height(b) - height(a) - depth;
                let chord = (b - a).truncate();
                for p in points.iter_mut() {
                    let along = (p.truncate() - a.truncate()).dot(chord) / chord.length_squared();
                    p.z = a.z + height(a) + slope * along - height(*p);
                }
            }
        }
        if upper {
            for (p, &s) in points.iter_mut().zip(t) {
                p.z += d.lid_overhang * (s * std::f64::consts::PI).sin();
            }
        }
        Ok(())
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

    pub const fn flatten(&self) -> Option<f64> {
        match self.shape {
            Shape::Cap(_) | Shape::Field(_) => None,
            Shape::Globe { flatten, .. } => Some(flatten),
        }
    }

    fn sweep(&self, p: DVec3, y: f64, flatten: f64) -> f64 {
        let pivot = self.pivot;
        ((p.y - pivot.y).powi(2) - (y - pivot.y).powi(2)) * flatten / (2. * (p.z - pivot.z))
    }

    pub fn close(&self, top: DVec3, bottom: DVec3, t: f64) -> DVec3 {
        let mut close = top.lerp(bottom, t);
        match self.shape {
            Shape::Globe { flatten, .. } => close.z = top.z + self.sweep(top, close.y, flatten),
            shape => close.z += shape.rise(top, bottom, t).expect("lid surface"),
        }
        close
    }

    pub fn raised(&self, bottom: DVec3, seam: DVec3, dy: f64) -> DVec3 {
        let mut raised = seam + self.lift(seam, dy);
        // A linear morph cuts inside the curved support. Keep the rising
        // lower lid on its arc halfway through, with one common endpoint.
        if let Some(rise) = self.shape.rise(bottom, raised, 0.5) {
            raised.z += 2. * rise;
        }
        raised
    }

    pub fn lift(&self, p: DVec3, dy: f64) -> DVec3 {
        let mut delta = DVec3::Y * dy;
        if let (Some(to), Some(from)) = (self.shape.front((p + delta).truncate()), self.shape.front(p.truncate())) {
            delta.z = to - from;
        }
        delta
    }

    pub fn arc(&self, p: DVec3, close: DVec3, dy: f64) -> DVec3 {
        let mut delta = self.lift(p.lerp(close, 0.5), dy);
        if let Some(rise) = self.shape.rise(p, close, 0.5) {
            delta.z += rise;
        }
        delta
    }

    /// The center the lids turn about when following the gaze.
    const fn hinge(&self) -> DVec3 {
        match self.shape {
            Shape::Cap(cap) => cap.center,
            Shape::Field(_) | Shape::Globe { .. } => self.pivot,
        }
    }

    pub fn look(&self, p: DVec3, angle: f64) -> DVec3 {
        let center = self.hinge();
        let dy = (p.z - center.z) * angle.sin() + (p.y - center.y) * (angle.cos() - 1.);
        match self.shape {
            Shape::Globe { flatten, .. } => DVec3::new(0., dy, self.sweep(p, p.y + dy, flatten)),
            Shape::Cap(_) | Shape::Field(_) => self.lift(p, dy),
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
