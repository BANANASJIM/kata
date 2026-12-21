use glam::{DVec3, Vec3};
use kata_lib::project::{Projection, Projector};
use kata_lib::signed_surface::{RegionSurface, SignedSurface};
use kata_model::Mesh;

pub(super) struct SupportSurface<'a> {
    pub(super) mesh: &'a Mesh,
    surface: SignedSurface,
    pub(super) selected_tris: Vec<[u32; 3]>,
    pub(super) selected_face_map: Option<Vec<u32>>,
}

impl<'a> SupportSurface<'a> {
    pub(super) fn new(support: &'a Mesh, support_region: Option<&str>) -> Result<Self, String> {
        let RegionSurface {
            surface,
            selected_tris,
            selected_face_map,
        } = SignedSurface::from_region(support, support_region)?;
        Ok(Self {
            mesh: support,
            surface,
            selected_tris,
            selected_face_map,
        })
    }

    pub(super) const fn projector(&self) -> &Projector {
        self.surface.projector()
    }

    pub(super) fn smooth_normal_at(&self, hit: &Projection, face_normal: Option<Vec3>) -> DVec3 {
        self.surface.smooth_normal_at(hit, face_normal)
    }

    pub(super) fn project_target(&self, pos: [f32; 3], offset_m: f64) -> (DVec3, DVec3) {
        self.surface.project_target(pos, offset_m)
    }

    pub(super) fn signed_clearance(&self, point: DVec3) -> Option<(f64, DVec3, DVec3)> {
        self.surface.signed_clearance(point)
    }
}
