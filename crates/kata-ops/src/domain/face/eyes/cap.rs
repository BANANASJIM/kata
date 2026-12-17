//! A common support for the lid, the exposed white and the turning artwork.
use crate::{Error, input};
use glam::{DVec2, DVec3};

use super::{
    frame::Eye,
    patch::{Follow, Patch, disk},
};

#[derive(Clone, Copy)]
pub(super) struct Cap {
    pub center: DVec3,
    pub radius: f64,
}

impl Cap {
    /// Put the centre behind the corner chord at the mean height of the corners.
    pub fn through(a: DVec3, b: DVec3, radius: f64) -> Self {
        let half = (b - a) / 2.;
        let forward = half.cross(DVec3::Y).normalize();
        let distance = (radius * radius - half.length_squared()).sqrt();
        Self {
            center: a + half - forward * distance,
            radius,
        }
    }

    pub fn rise(self, a: DVec3, b: DVec3, t: f64) -> f64 {
        let z = |p: DVec3| self.front(p.truncate(), 0.);
        z(a.lerp(b, t)) - ((1. - t) * z(a) + t * z(b))
    }

    pub fn front(self, xy: DVec2, depth: f64) -> f64 {
        let z2 = (self.radius - depth).powi(2) - xy.distance_squared(self.center.truncate());
        self.center.z + z2.max(0.).sqrt()
    }
}

impl Eye<'_> {
    pub fn check_cap(&self) -> Result<(), Error> {
        let Some(cap) = self.cap else { return Ok(()) };
        let outside = |p: &DVec3| p.z <= cap.center.z || cap.front(p.truncate(), 0.) <= cap.center.z;
        if !cap.center.is_finite() || self.rim().iter().any(outside) {
            return Err(input("anatomy.lid_radius must cover both corners and the lid contour"));
        }
        Ok(())
    }

    pub fn white(&self, cap: Cap) -> Patch {
        let s = &self.t.socket;
        let axes = DVec2::from(s.floor) * self.d.sclera_flare;
        let (points, triangles) = disk(self.t.disk.iris[0], s.rows);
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
