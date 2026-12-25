use glam::Vec3;
use kata_connections::{Found, Places};
use kata_kernel::surface::{frame, frame_of, place};
use kata_lib::project::Projector;
use kata_model::{Mesh, bounds};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;

pub(super) struct Surface<'a> {
    mesh: &'a Mesh,
    ids: Cow<'a, [u64]>,
    places: std::cell::OnceCell<Places>,
    low: Vec3,
    high: Vec3,
    projector: std::cell::OnceCell<Projector>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Site {
    pub point_id: u64,
    pub support: usize,
    /// Stable IDs of the corners of the support's triangle, which place the site however its faces change.
    corners: [u64; 3],
    barycentric: [f32; 3],
    local: [f32; 3],
    rest: [f32; 3],
}

impl<'a> Surface<'a> {
    pub fn new(mesh: &'a Mesh) -> Self {
        let [low, high] = bounds(mesh.positions.iter().copied()).map(Vec3::from);
        Self {
            mesh,
            ids: mesh.point_keys(),
            places: std::cell::OnceCell::new(),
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

    fn places(&self) -> &Places {
        self.places.get_or_init(|| Places::new(self.mesh))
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
            corners: surface.mesh.indices[anchor.face as usize].map(|i| surface.ids[i as usize]),
            barycentric: anchor.barycentric,
            local: local.into(),
            rest: place(surface.mesh, anchor, local).ok()?.into(),
        });
    }
    best
}

impl Site {
    fn rows(&self, surface: &Surface<'_>) -> Option<[u32; 3]> {
        let [a, b, c] = self.corners.map(|id| surface.places().row(id));
        Some([a?, b?, c?])
    }

    /// Whether the support's triangle is still a face, and if its points are there, whether it looks the way it did.
    pub(super) fn stands(&self, surface: &Surface<'_>) -> Option<(bool, f32)> {
        let rows = self.rows(surface)?;
        Some(match surface.places().find(self.corners) {
            Found::Face(..) => (true, 1.),
            Found::Turned => (true, -1.),
            Found::Cut => (false, surface.places().agrees(surface.mesh, self.corners, rows)),
        })
    }

    // Carry tangent offsets at edges through twist, without inheriting support stretch.
    pub(super) fn motion(&self, surface: &Surface<'_>, change: f32) -> Option<Vec3> {
        let corners = self
            .rows(surface)?
            .map(|row| Vec3::from(surface.mesh.positions[row as usize]));
        let (foot, axes) = frame_of(corners, self.barycentric).ok()?;
        let local = Vec3::from(self.local);
        let offset = local + local.try_normalize().unwrap_or(Vec3::Z) * change;
        Some(foot + axes.world(offset) - Vec3::from(self.rest))
    }
}
