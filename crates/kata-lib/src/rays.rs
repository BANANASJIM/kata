use glam::DVec3;
use kata_model::{Column, Mesh};
use parry3d::bounding_volume::Aabb;
use parry3d::math::Vector;
use parry3d::partitioning::{Bvh, BvhBuildStrategy, BvhNode};
use rayon::prelude::*;
use robust::Coord3D;

use crate::intersect::{Sides, sides};

/// Where a ray meets one triangle.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    pub ray: u32,
    pub face: u32,
    pub barycentric: [f32; 3],
    pub point: [f32; 3],
    pub distance: f32,
    /// Unit normal of the face by its winding.
    pub normal: [f32; 3],
}

/// Triangles of a mesh (or of one region) ready for ray queries.
///
/// parry3d finds candidate faces; each candidate is then tested with exact orientation predicates, so a ray through a
/// shared edge or vertex meets every face there.
pub struct Rays<'a> {
    positions: &'a [[f32; 3]],
    triangles: Vec<[u32; 3]>,
    faces: Option<Column<u32>>,
    bvh: Bvh,
}

impl<'a> Rays<'a> {
    pub fn new(mesh: &'a Mesh, region: Option<&str>) -> Result<Self, String> {
        let (triangles, faces) = crate::project::selection(mesh, region)?;
        Self::from_triangles(&mesh.positions, triangles, faces)
    }

    pub fn from_triangles(
        positions: &'a [[f32; 3]],
        triangles: Vec<[u32; 3]>,
        faces: Option<Column<u32>>,
    ) -> Result<Self, String> {
        if let Some(index) = triangles.iter().flatten().find(|&&i| i as usize >= positions.len()) {
            return Err(format!("no vertex {index}; valid vertices are 0..{}", positions.len()));
        }
        let bounds = triangles.iter().map(|triangle| {
            let [a, b, c] = triangle.map(|i| Vector::from(positions[i as usize]));
            Aabb::new(a.min(b).min(c), a.max(b).max(c))
        });
        let bvh = Bvh::from_iter(BvhBuildStrategy::default(), bounds.enumerate());
        Ok(Self {
            positions,
            triangles,
            faces,
            bvh,
        })
    }

    /// Hits at nonnegative distances along each ray, rays in input order and each ray's hits nearest first; equal
    /// distances keep face order. Faces count from both sides; faces in the ray's line and faces without area are
    /// never hit. With `all` false only the nearest hit of each ray is kept.
    pub fn cast(&self, origins: &[[f32; 3]], directions: &[[f32; 3]], all: bool) -> Result<Vec<Hit>, String> {
        if origins.len() != directions.len() {
            return Err(format!(
                "give one direction per origin; got {} origins and {} directions",
                origins.len(),
                directions.len()
            ));
        }
        if let Some(i) = origins.iter().position(|o| !o.iter().all(|v| v.is_finite())) {
            return Err(format!("origin {i} is not finite"));
        }
        let directions = directions
            .iter()
            .enumerate()
            .map(|(i, &d)| {
                DVec3::from(d.map(f64::from))
                    .try_normalize()
                    .ok_or_else(|| format!("direction {i} needs a finite nonzero length"))
            })
            .collect::<Result<Vec<_>, _>>()?;
        let rays = u32::try_from(origins.len()).map_err(|_| "too many rays".to_owned())?;
        Ok((0..rays)
            .into_par_iter()
            .flat_map_iter(|ray| {
                let i = ray as usize;
                let mut hits = self.along(ray, DVec3::from(origins[i].map(f64::from)), directions[i]);
                hits.sort_by(|a, b| a.hit.distance.total_cmp(&b.hit.distance).then(a.order.cmp(&b.order)));
                hits.truncate(if all { hits.len() } else { 1 });
                hits.into_iter().map(|hit| hit.hit)
            })
            .collect())
    }

    fn along(&self, ray: u32, origin: DVec3, direction: DVec3) -> Vec<Ordered> {
        // Both the box test and the face test use the line through these two points, so they agree.
        let target = origin + direction;
        let step = target - origin;
        self.bvh
            .leaves(|node| meets_box(node, origin, step))
            .filter_map(|order| self.meet(order, origin, target, step.length()))
            .map(|(order, mut hit)| {
                hit.ray = ray;
                Ordered { order, hit }
            })
            .collect()
    }

    #[allow(clippy::cast_possible_truncation)]
    fn meet(&self, order: u32, origin: DVec3, target: DVec3, length: f64) -> Option<(u32, Hit)> {
        let corners = self.triangles[order as usize].map(|i| self.positions[i as usize]);
        let [a, b, c] = corners.map(|p| Coord3D {
            x: f64::from(p[0]),
            y: f64::from(p[1]),
            z: f64::from(p[2]),
        });
        // The signs are exact, so neighbouring faces agree on a shared edge.
        let Sides {
            edges: weights,
            ends: [start, end],
        } = sides(coord(origin), coord(target), [a, b, c]);
        let inside = weights.iter().all(|&w| w >= 0.) || weights.iter().all(|&w| w <= 0.);
        let sum: f64 = weights.iter().sum();
        if !inside || sum == 0. {
            return None;
        }
        let along = if start == 0. { 0. } else { start / (start - end) };
        if along < 0. || !along.is_finite() {
            return None;
        }
        let weights = weights.map(|w| w / sum);
        let [pa, pb, pc] = corners.map(|p| DVec3::from(p.map(f64::from)));
        let point = pa * weights[0] + pb * weights[1] + pc * weights[2];
        let normal = (pb - pa).cross(pc - pa).normalize();
        Some((
            order,
            Hit {
                ray: 0,
                face: self.faces.as_ref().map_or(order, |faces| faces[order as usize]),
                barycentric: weights.map(|w| w as f32),
                point: point.as_vec3().to_array(),
                distance: (along * length) as f32,
                normal: normal.as_vec3().to_array(),
            },
        ))
    }
}

struct Ordered {
    order: u32,
    hit: Hit,
}

const fn coord(p: DVec3) -> Coord3D<f64> {
    Coord3D { x: p.x, y: p.y, z: p.z }
}

/// Whether the half line from `origin` along `step` meets the node's box. Boxes are widened slightly so rounding in
/// this test never drops a face the exact face test would hit.
fn meets_box(node: &BvhNode, origin: DVec3, step: DVec3) -> bool {
    let (mins, maxs) = (node.mins(), node.maxs());
    let (mins, maxs) = (
        DVec3::new(mins.x.into(), mins.y.into(), mins.z.into()),
        DVec3::new(maxs.x.into(), maxs.y.into(), maxs.z.into()),
    );
    let pad = 1e-9 * (1. + mins.abs().max(maxs.abs()).max_element());
    let (mins, maxs) = (mins - pad, maxs + pad);
    let (mut near, mut far) = (0_f64, f64::INFINITY);
    for axis in 0..3 {
        let (o, s) = (origin[axis], step[axis]);
        if s == 0. {
            if o < mins[axis] || o > maxs[axis] {
                return false;
            }
            continue;
        }
        let (u, v) = ((mins[axis] - o) / s, (maxs[axis] - o) / s);
        near = near.max(u.min(v));
        far = far.min(u.max(v));
    }
    near <= far
}
