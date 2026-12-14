pub(crate) mod gpu;
use kata_model::{Anchor, Column, Mesh};
use parry3d::math::Vector;
use parry3d::query::PointQueryWithLocation;
use parry3d::shape::{TriMesh, TriMeshFlags};
use serde::Serialize;

#[derive(Debug, Serialize)]
pub struct Projection {
    pub point: [f32; 3],
    #[serde(flatten)]
    pub anchor: Anchor,
    pub distance: f32,
    pub signed_distance: Option<f32>,
    /// The point is on the back side of the closest face, by its winding; the side test an open surface has.
    #[serde(skip)]
    pub behind: bool,
}

pub struct Projector {
    surface: TriMesh,
    faces: Option<Column<u32>>,
    closed: bool,
}

impl Projector {
    #[must_use]
    pub const fn is_closed(&self) -> bool {
        self.closed
    }

    pub fn new(mesh: &Mesh, region: Option<&str>) -> Result<Self, String> {
        let faces = region
            .map(|name| {
                mesh.regions
                    .get(name)
                    .cloned()
                    .ok_or_else(|| format!("no region {name}; regions: {:?}", mesh.regions.keys()))
            })
            .transpose()?;
        let indices = match &faces {
            None => mesh.indices.to_vec(),
            Some(ids) => ids
                .iter()
                .map(|&id| {
                    mesh.indices
                        .get(id as usize)
                        .copied()
                        .ok_or_else(|| format!("no face {id}; valid faces are 0..{}", mesh.indices.len()))
                })
                .collect::<Result<_, _>>()?,
        };
        if let Some(index) = indices.iter().flatten().find(|&&i| i as usize >= mesh.positions.len()) {
            return Err(format!(
                "no vertex {index}; valid vertices are 0..{}",
                mesh.positions.len()
            ));
        }
        let mut surface = crate::intersect::triangles(&mesh.positions, indices)?;
        let closed = surface
            .set_flags(TriMeshFlags::MERGE_DUPLICATE_VERTICES | TriMeshFlags::HALF_EDGE_TOPOLOGY)
            .is_ok()
            && surface
                .topology()
                .is_some_and(|t| t.half_edges.iter().all(|edge| edge.twin != u32::MAX));
        if closed {
            surface.set_flags(TriMeshFlags::ORIENTED).map_err(|e| e.to_string())?;
        }
        Ok(Self { surface, faces, closed })
    }

    #[must_use]
    pub fn closest(&self, point: [f32; 3]) -> Projection {
        self.project(point).0
    }

    fn project(&self, point: [f32; 3]) -> (Projection, u32) {
        let p = Vector::from(point);
        let (hit, (id, location)) = self.surface.project_local_point_and_get_location(p, false);
        let distance = p.distance(hit.point);
        let behind = self
            .surface
            .triangle(id)
            .normal()
            .is_some_and(|normal| (p - hit.point).dot(normal) < 0.0);
        (
            Projection {
                point: hit.point.into(),
                anchor: Anchor {
                    face: self.faces.as_ref().map_or(id, |faces| faces[id as usize]),
                    barycentric: location.barycentric_coordinates().expect("non-solid query"),
                },
                distance,
                signed_distance: self.closed.then_some(if hit.is_inside { -distance } else { distance }),
                behind,
            },
            id,
        )
    }

    /// Winding normal of the selected geometric face, independent of shading normals.
    #[must_use]
    pub fn oriented(&self, point: [f32; 3]) -> (Projection, Option<glam::Vec3>) {
        let (hit, id) = self.project(point);
        let tri = self.surface.triangle(id);
        let [a, b, c] = [tri.a, tri.b, tri.c].map(|p| glam::Vec3::from_array(p.to_array()));
        (hit, (b - a).cross(c - a).try_normalize())
    }
}

/// Closest point on a single face, including its boundary.
#[must_use]
pub fn triangle_weights(face: [glam::Vec3; 3], point: glam::Vec3) -> [f32; 3] {
    let [a, b, c] = face.map(|p| Vector::from(p.to_array()));
    parry3d::shape::Triangle::new(a, b, c)
        .project_local_point_and_get_location(Vector::from(point.to_array()), false)
        .1
        .barycentric_coordinates()
        .expect("non-solid triangle query")
}
