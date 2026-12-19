pub(crate) mod gpu;
pub const TRIANGLE_WGSL: &str = include_str!("project/triangle.wgsl");
use kata_model::{Anchor, Column, Mesh, element_id};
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
        let (indices, faces) = selection(mesh, region)?;
        Self::from_triangles(&mesh.positions, indices, faces)
    }
    pub fn from_triangles(
        positions: &[[f32; 3]],
        indices: Vec<[u32; 3]>,
        faces: Option<Column<u32>>,
    ) -> Result<Self, String> {
        let mut surface = crate::intersect::triangles(positions, indices)?;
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

/// Triangles, and the original face of each when a region picks them.
pub type Selection = (Vec<[u32; 3]>, Option<Column<u32>>);

/// The triangles of a region (all faces without one), and the original face of each when a region picks them.
pub fn selection(mesh: &Mesh, region: Option<&str>) -> Result<Selection, String> {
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
    Ok((indices, faces))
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

#[derive(Clone, Copy)]
pub struct Sample {
    pub face: usize,
    pub point: [f32; 3],
    pub barycentric: [f32; 3],
}

/// Stratify by triangle area, then draw deterministic points inside each stratum.
#[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
pub fn area_samples(target: &Mesh, ids: &[usize], samples: u32) -> Result<Vec<Sample>, String> {
    let corners = |face: usize| target.indices[face].map(|i| glam::Vec3::from(target.positions[i as usize]).as_dvec3());
    let mut total = 0.;
    let mut ends = Vec::new();
    for &i in ids {
        let [a, b, c] = corners(i);
        total += (b - a).cross(c - a).length();
        ends.push(total);
    }
    if total <= 0. {
        return Err("coverage requires target triangles of positive area".into());
    }
    let uniform = |i: u32, k: u64| {
        let hash = element_id(&[u64::from(i), k]);
        ((hash >> 12) as f64 + 0.5) / 4_503_599_627_370_496.
    };
    Ok((0..samples)
        .map(|i| {
            let area = (f64::from(i) + 0.5) / f64::from(samples) * total;
            let face = ids[ends.partition_point(|&v| v <= area).min(ids.len() - 1)];
            let [a, b, c] = corners(face);
            let along = uniform(i, 0);
            let r = uniform(i, 1).sqrt();
            Sample {
                face,
                point: a.lerp(b.lerp(c, along), r).as_vec3().to_array(),
                barycentric: [1. - r, r * (1. - along), r * along].map(|v| v as f32),
            }
        })
        .collect())
}

/// Per-vertex outward push needed so active vertices sit at least `wanted[i]` from `target`.
pub fn clearance_shifts(
    positions: &[[f32; 3]],
    target: &Mesh,
    wanted: &[f32],
    region: Option<&str>,
    mask: Option<&[bool]>,
) -> Result<Vec<glam::Vec3>, String> {
    if wanted.len() != positions.len() {
        return Err(format!(
            "clearance has {} values for {} vertices",
            wanted.len(),
            positions.len()
        ));
    }
    if let Some(active) = mask
        && active.len() != positions.len()
    {
        return Err(format!(
            "clearance mask has {} entries for {} vertices",
            active.len(),
            positions.len()
        ));
    }
    let projector = Projector::new(target, region)?;
    positions
        .iter()
        .zip(wanted)
        .enumerate()
        .map(|(i, (&p, &w))| {
            if mask.is_some_and(|active| !active[i]) {
                return Ok(glam::Vec3::ZERO);
            }
            if !w.is_finite() {
                return Err(format!("clearance at vertex {i} must be finite"));
            }
            let (hit, normal) = projector.oriented(p);
            let point = glam::Vec3::from(p);
            let foot = glam::Vec3::from(hit.point);
            let (signed, outward) = if let Some(signed) = hit.signed_distance.filter(|s| *s != 0.0) {
                (signed, (point - foot) / signed)
            } else {
                let normal = normal.ok_or_else(|| format!("degenerate face {}", hit.anchor.face))?;
                ((point - foot).dot(normal), normal)
            };
            let push = (w - signed).max(0.0);
            Ok(if push > 0.0 { outward * push } else { glam::Vec3::ZERO })
        })
        .collect()
}
