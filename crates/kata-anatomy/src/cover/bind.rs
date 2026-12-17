use glam::Vec3;
use kata_kernel::surface::{frame, place};
use kata_lib::project::Projector;
use kata_model::{Anchor, Mesh, bounds, element_id};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;

pub(super) struct Surface<'a> {
    mesh: &'a Mesh,
    ids: Cow<'a, [u64]>,
    low: Vec3,
    high: Vec3,
    projector: std::cell::OnceCell<Projector>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Site {
    pub point_id: u64,
    pub support: usize,
    pub anchor: Anchor,
    corners: u64,
    local: [f32; 3],
    rest: [f32; 3],
}

impl<'a> Surface<'a> {
    pub fn new(mesh: &'a Mesh) -> Self {
        let [low, high] = bounds(mesh.positions.iter().copied()).map(Vec3::from);
        Self {
            mesh,
            ids: mesh.point_keys(),
            low,
            high,
            projector: std::cell::OnceCell::new(),
        }
    }

    pub fn project(&self) -> Result<&Projector, String> {
        if let Some(projector) = self.projector.get() {
            return Ok(projector);
        }
        let built = Projector::new(self.mesh, None)?;
        Ok(self.projector.get_or_init(|| built))
    }

    pub fn gap(&self, position: Vec3) -> Result<f32, String> {
        let hit = self.project()?.closest(position.to_array());
        Ok(hit
            .signed_distance
            .unwrap_or(if hit.behind { -hit.distance } else { hit.distance }))
    }
}

pub(super) fn bind(surfaces: &[Surface<'_>], point_id: u64, p: Vec3, outward: Vec3, mut limit: f32) -> Option<Site> {
    let mut best = None;
    for (support, surface) in surfaces.iter().enumerate() {
        if p.distance_squared(p.clamp(surface.low, surface.high)) > limit * limit {
            continue;
        }
        let hit = surface
            .projector
            .get()
            .expect("binding projector")
            .closest(p.to_array());
        if hit.distance > limit || hit.signed_distance.is_some_and(|d| d < 0.) || hit.behind {
            continue;
        }
        let anchor = hit.anchor;
        let Ok((contact, axes)) = frame(surface.mesh, anchor) else {
            continue;
        };
        if outward.dot(axes.0[2]) <= 0. || (p - contact).dot(outward) < 0. {
            continue;
        }
        let local = axes.local(p - contact);
        limit = hit.distance;
        best = Some(Site {
            point_id,
            support,
            anchor,
            corners: element_id(&surface.mesh.indices[anchor.face as usize].map(|i| surface.ids[i as usize])),
            local: local.into(),
            rest: place(surface.mesh, anchor, local).ok()?.into(),
        });
    }
    best
}

impl Site {
    #[must_use]
    pub fn corners(&self, mesh: &Mesh, keys: &[u64]) -> Option<[u64; 3]> {
        let ids = mesh.indices.get(self.anchor.face as usize)?.map(|i| keys[i as usize]);
        (element_id(&ids) == self.corners).then_some(ids)
    }

    // Carry tangent offsets at edges through twist, without inheriting support stretch.
    pub(super) fn motion(&self, surface: &Surface<'_>, change: f32) -> Option<Vec3> {
        self.corners(surface.mesh, &surface.ids)?;
        let local = Vec3::from(self.local);
        let offset = local + local.try_normalize().unwrap_or(Vec3::Z) * change;
        Some(place(surface.mesh, self.anchor, offset).ok()? - Vec3::from(self.rest))
    }
}
