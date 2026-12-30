pub(crate) mod gpu;
pub const TRIANGLE_WGSL: &str = include_str!("project/triangle.wgsl");
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ops::Range;

use glam::DVec3;
use kata_model::{Anchor, Column, Mesh, element_id};
use parry3d::math::Vector;
use parry3d::query::{PointQueryWithLocation, Ray, RayCast};
use parry3d::shape::{TriMesh, TriMeshFlags, Triangle, TrianglePointLocation};
use rayon::prelude::*;
use serde::Serialize;

use crate::mesh::position_remap;

const OPEN_RIM_BARY_EPS: f32 = 1e-5;
const OPEN_RIM_TANGENT_TOL: f32 = 1e-4;

#[derive(Debug, Serialize)]
pub struct Projection {
    pub point: [f32; 3],
    #[serde(flatten)]
    pub anchor: Anchor,
    pub distance: f32,
    /// Negative inside. None on an open surface, unless its projector has sides and the closest place is off its rim.
    pub signed_distance: Option<f32>,
    /// The point is on the back side of the closest face, by its winding; the side test an open surface has.
    #[serde(skip)]
    pub behind: bool,
}

/// A double-precision foot and its triangle weights for local surface measurements.
pub(crate) struct PreciseProjector {
    mesh: parry3d_f64::shape::TriMesh,
    max_distance: f64,
}

impl PreciseProjector {
    pub(crate) fn new(points: &[DVec3], triangles: Vec<[u32; 3]>) -> Result<Self, String> {
        // Once squared distances round away an entire sample edge, the closest triangle is ambiguous.
        let edge = triangles
            .iter()
            .flat_map(|t| {
                let [a, b, c] = t.map(|i| points[i as usize]);
                [a.distance(b), b.distance(c), c.distance(a)]
            })
            .filter(|&length| length > 0.)
            .reduce(f64::min)
            .ok_or("cannot project onto a collapsed surface")?;
        let mesh = parry3d_f64::shape::TriMesh::new(points.to_vec(), triangles).map_err(|e| e.to_string())?;
        Ok(Self {
            mesh,
            max_distance: edge / f64::EPSILON.sqrt(),
        })
    }

    pub(crate) fn closest(&self, q: DVec3) -> Result<(DVec3, u32, [f64; 3]), String> {
        use parry3d_f64::query::PointQueryWithLocation as _;
        let (hit, (triangle, location)) = self
            .mesh
            .project_local_point_and_get_location_with_max_dist(q, false, self.max_distance)
            .ok_or("query position is too far from the surface for a reliable projection")?;
        // A large common normal distance can round distinct triangle distances to a tie.
        // Compare squared distances relative to the first foot without forming the common squared offset.
        let relative = |p: DVec3| {
            let delta = p - hit.point;
            delta.dot(delta - 2. * (q - hit.point))
        };
        let closer = self.mesh.bvh().find_best(
            0.,
            |node, _| relative(q.clamp(node.mins(), node.maxs())),
            |id, _| {
                let (foot, place) = self.mesh.triangle(id).project_local_point_and_get_location(q, false);
                Some((relative(foot.point), (foot.point, place)))
            },
        );
        let (point, triangle, location) = closer
            .map_or((hit.point, triangle, location), |(id, (_, (point, place)))| {
                (point, id, place)
            });
        Ok((
            point,
            triangle,
            location.barycentric_coordinates().expect("non-solid query"),
        ))
    }
}

pub struct Projector {
    surface: TriMesh,
    faces: Option<Column<u32>>,
    closed: bool,
    rim: Option<Rim>,
}

/// What an open surface leaves undecided: its rim, and faces that lie on one another and face both ways.
struct Rim {
    /// Edges of one face, and their ends. Faces that lie on one another count once.
    edges: BTreeSet<[u32; 2]>,
    points: BTreeSet<u32>,
    /// Per triangle, whether its face has another on it that faces the other way.
    doubled: Vec<bool>,
}

/// The edges round one polygon, sorted and each from its lower end, and whether the first is run through that way.
fn outline(triangles: &[[u32; 3]]) -> (Vec<[u32; 2]>, bool) {
    let sides: Vec<_> = triangles
        .iter()
        .flat_map(|&[a, b, c]| [[a, b], [b, c], [c, a]])
        .collect();
    let mut round: Vec<_> = sides
        .iter()
        .filter(|&&[a, b]| !sides.contains(&[b, a]))
        .map(|&edge| (sorted(edge), edge[0] < edge[1]))
        .collect();
    round.sort_unstable();
    let forward = round.first().is_some_and(|&(_, forward)| forward);
    (round.into_iter().map(|(edge, _)| edge).collect(), forward)
}

impl Rim {
    /// `polygons` names the polygon of each triangle; those of one follow each other.
    fn of(triangles: &[[u32; 3]], polygons: &[u32]) -> Self {
        let mut faces = HashMap::<Vec<[u32; 2]>, [Vec<Range<usize>>; 2]>::new();
        let mut start = 0;
        for run in polygons.chunk_by(|a, b| a == b) {
            let range = start..start + run.len();
            start = range.end;
            let (edges, forward) = outline(&triangles[range.clone()]);
            faces.entry(edges).or_default()[usize::from(forward)].push(range);
        }
        let mut uses = HashMap::<[u32; 2], usize>::new();
        let mut doubled = vec![false; triangles.len()];
        for (edges, sides) in &faces {
            for &edge in edges {
                *uses.entry(edge).or_default() += 1;
            }
            if sides.iter().all(|side| !side.is_empty()) {
                for range in sides.iter().flatten() {
                    doubled[range.clone()].fill(true);
                }
            }
        }
        let edges: BTreeSet<_> = uses
            .into_iter()
            .filter(|&(_, n)| n == 1)
            .map(|(edge, _)| edge)
            .collect();
        let points = edges.iter().flatten().copied().collect();
        Self { edges, points, doubled }
    }

    /// Whether nothing tells the sides apart where the closest place is.
    fn hides(&self, id: usize, triangle: [u32; 3], location: TrianglePointLocation) -> bool {
        if self.doubled[id] {
            return true;
        }
        match location {
            TrianglePointLocation::OnVertex(i) => self.points.contains(&triangle[i as usize]),
            TrianglePointLocation::OnEdge(i, _) => {
                let [i, next] = [i as usize, (i as usize + 1) % 3];
                self.edges.contains(&sorted([triangle[i], triangle[next]]))
            }
            TrianglePointLocation::OnFace(..) | TrianglePointLocation::OnSolid => false,
        }
    }
}

fn sorted([a, b]: [u32; 2]) -> [u32; 2] {
    [a.min(b), a.max(b)]
}

// A projected foot rebuilt from f32 barycentrics can miss a coplanar input by a few ulps.
// Test the represented coordinates directly, without admitting a nearby layer.
pub(crate) fn on_triangle(triangle: &Triangle, point: Vector) -> bool {
    let coord = |v: Vector| robust::Coord3D { x: v.x, y: v.y, z: v.z };
    let Some(normal) = triangle.normal() else { return false };
    let sides = crate::intersect::sides(
        coord(point),
        coord(point + normal),
        [triangle.a, triangle.b, triangle.c].map(coord),
    );
    sides.ends[0] == 0.0
        && sides.ends[1] != 0.0
        && (sides.edges.iter().all(|&s| s >= 0.0) || sides.edges.iter().all(|&s| s <= 0.0))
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
        Ok(Self {
            surface,
            faces,
            closed,
            rim: None,
        })
    }

    /// Tell the two sides of an open surface apart, by the way its triangles are wound. `polygons` names the polygon
    /// of each triangle of the mesh.
    #[must_use]
    pub fn with_sides(mut self, polygons: &[u32]) -> Self {
        if !self.closed {
            self.surface
                .set_flags(TriMeshFlags::ORIENTED)
                .expect("no topology to fail");
            let own = self
                .faces
                .as_ref()
                .map(|faces| faces.iter().map(|&face| polygons[face as usize]).collect::<Vec<_>>());
            self.rim = Some(Rim::of(self.surface.indices(), own.as_deref().unwrap_or(polygons)));
        }
        self
    }

    #[must_use]
    pub fn closest(&self, point: [f32; 3]) -> Projection {
        self.project(point).0
    }

    #[must_use]
    pub fn closest_to_all(&self, points: &[[f32; 3]]) -> Vec<Projection> {
        points.par_iter().map(|&point| self.closest(point)).collect()
    }

    fn project(&self, point: [f32; 3]) -> (Projection, u32) {
        let p = Vector::from(point);
        let (mut hit, (mut id, mut location)) = self.surface.project_local_point_and_get_location(p, false);
        // A different triangle's rounded foot can appear nearer than an exact contact.
        if hit.point != p
            && let Some(contact) = self
                .surface
                .bvh()
                .leaves(|node| p.cmpge(node.mins()).all() && p.cmple(node.maxs()).all())
                .find(|&i| on_triangle(&self.surface.triangle(i), p))
        {
            if contact != id {
                id = contact;
                location = self
                    .surface
                    .triangle(id)
                    .project_local_point_and_get_location(p, false)
                    .1;
            }
            hit.point = p;
        }
        let distance = p.distance(hit.point);
        let sided = self.closed
            || self
                .rim
                .as_ref()
                .is_some_and(|rim| !rim.hides(id as usize, self.surface.indices()[id as usize], location));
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
                signed_distance: sided.then_some(if hit.is_inside { -distance } else { distance }),
                behind,
            },
            id,
        )
    }

    /// Winding normal of the selected geometric face, independent of shading normals.
    #[must_use]
    pub fn oriented(&self, point: [f32; 3]) -> (Projection, Option<glam::Vec3>) {
        let (hit, id) = self.project(point);
        (hit, self.surface.triangle(id).normal())
    }

    /// Casts a non-solid ray from `origin` along `direction` to find the exit hit on the surface.
    #[must_use]
    pub fn cast_exit_ray(
        &self,
        origin: [f32; 3],
        direction: glam::Vec3,
    ) -> Option<(Projection, Option<glam::Vec3>, f32)> {
        if origin.iter().any(|c| !c.is_finite()) {
            return None;
        }
        let unit = direction.try_normalize()?;
        let ray = Ray::new(Vector::from(origin), Vector::from(unit.to_array()));
        let hit = self.surface.cast_local_ray_and_get_normal(&ray, f32::MAX, false)?;
        if !hit.time_of_impact.is_finite() || hit.time_of_impact < 0.0 {
            return None;
        }
        let exit = glam::Vec3::from(origin) + unit * hit.time_of_impact;
        let (proj, face_n) = self.oriented(exit.to_array());
        Some((proj, face_n, hit.time_of_impact))
    }

    /// Closest surface hit within `max_distance` whose geometric face normal satisfies
    /// `face_normal.dot(normal) >= min_normal_dot`.
    ///
    /// Uses the unconstrained BVH query first and falls back to a normal-filtered best-first BVH
    /// traversal only when the nearest face fails the normal-alignment cone guard.
    #[must_use]
    pub fn closest_aligned(
        &self,
        point: [f32; 3],
        normal: glam::Vec3,
        min_normal_dot: impl Into<f64>,
        max_distance: f32,
    ) -> Option<(Projection, Option<glam::Vec3>)> {
        let min_normal_dot = min_normal_dot.into();
        if point.iter().any(|c| !c.is_finite())
            || max_distance.is_nan()
            || max_distance < 0.0
            || min_normal_dot.is_nan()
        {
            return None;
        }
        let p = Vector::from(point);
        let (fast_hit, fast_id) = self.project(point);
        let triangle = self.surface.triangle(fast_id);
        if fast_hit.distance > max_distance || (max_distance == 0.0 && !on_triangle(&triangle, p)) {
            return None;
        }
        if min_normal_dot <= -1.0 {
            return Some((fast_hit, triangle.normal()));
        }
        let reference = normal.as_dvec3();
        if !reference.is_finite() || reference == glam::DVec3::ZERO {
            return None;
        }
        // Keep the cross product unnormalized. The dot of two parallel f32 unit vectors can
        // round below one, and a narrow cone's f32 cosine can round up to one.
        let angle = min_normal_dot.acos();
        let aligned = |tri: &Triangle| {
            let raw = tri.scaled_normal();
            let axis = raw.as_dvec3();
            (axis.cross(reference).length().atan2(axis.dot(reference)) <= angle)
                .then(|| raw.try_normalize())
                .flatten()
        };
        if let Some(n) = aligned(&triangle) {
            return Some((fast_hit, Some(n)));
        }

        let max_cost = if max_distance.is_finite() {
            max_distance.mul_add(1.0 + 1e-6, 1e-6)
        } else {
            f32::MAX
        };
        let (id, (distance, (hit_point, barycentric, face_normal))) = self.surface.bvh().find_best(
            max_cost,
            |node, _| p.clamp(node.mins(), node.maxs()).distance(p),
            |tri_id, best_cost| {
                let tri = self.surface.triangle(tri_id);
                let fnorm = aligned(&tri)?;
                let (proj, loc) = tri.project_local_point_and_get_location(p, false);
                let foot = if fast_hit.distance == 0.0 && on_triangle(&tri, p) {
                    p
                } else if max_distance == 0.0 {
                    return None;
                } else {
                    proj.point
                };
                let dist = p.distance(foot);
                if dist >= best_cost {
                    return None;
                }
                let bary = loc.barycentric_coordinates()?;
                Some((dist, (foot, bary, fnorm)))
            },
        )?;
        if distance > max_distance {
            return None;
        }
        let behind = (p - hit_point).dot(Vector::from(face_normal.to_array())) < 0.0;
        let signed_distance = fast_hit
            .signed_distance
            .map(|sd| if sd.is_sign_negative() { -distance } else { distance });
        let projection = Projection {
            point: hit_point.into(),
            anchor: Anchor {
                face: self.faces.as_ref().map_or(id, |faces| faces[id as usize]),
                barycentric,
            },
            distance,
            signed_distance,
            behind,
        };
        Some((projection, Some(face_normal)))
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

/// The point of a single face closest to `point`, and its barycentric weights. The weight of a corner is zero where that
/// point lies on the edge or corner across from it.
#[must_use]
pub fn closest_on_face([a, b, c]: [DVec3; 3], point: DVec3) -> (DVec3, [f64; 3]) {
    use parry3d_f64::query::PointQueryWithLocation as _;
    let (foot, place) = parry3d_f64::shape::Triangle::new(a, b, c).project_local_point_and_get_location(point, false);
    let weights = place.barycentric_coordinates().expect("non-solid triangle query");
    (foot.point, weights)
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
    let (selected_tris, face_map) = selection(target, region)?;
    let projector = Projector::from_triangles(&target.positions, selected_tris.clone(), face_map)?;
    let open_rim = (!projector.is_closed()).then(|| {
        let remap = position_remap(&target.positions);
        let mut edge_counts: BTreeMap<[u32; 2], u32> = BTreeMap::new();
        for face in &selected_tris {
            let [v0, v1, v2] = face.map(|idx| remap[idx as usize]);
            for [e0, e1] in [[v0, v1], [v1, v2], [v2, v0]] {
                if e0 != e1 {
                    *edge_counts.entry([e0.min(e1), e0.max(e1)]).or_insert(0) += 1;
                }
            }
        }
        let edges: BTreeSet<[u32; 2]> = edge_counts
            .into_iter()
            .filter_map(|(key, count)| (count == 1).then_some(key))
            .collect();
        let verts: BTreeSet<u32> = edges.iter().flat_map(|&[e0, e1]| [e0, e1]).collect();
        (remap, edges, verts)
    });
    let hit_on_open_rim = |hit: &Projection| -> bool {
        let Some((remap, boundary_edges, boundary_verts)) = &open_rim else {
            return false;
        };
        let tri = target.indices[hit.anchor.face as usize];
        let canon = tri.map(|idx| remap[idx as usize]);
        let active = hit.anchor.barycentric.map(|b| b > OPEN_RIM_BARY_EPS);
        match active {
            [true, true, true] => false,
            [true, true, false] => boundary_edges.contains(&[canon[0].min(canon[1]), canon[0].max(canon[1])]),
            [false, true, true] => boundary_edges.contains(&[canon[1].min(canon[2]), canon[1].max(canon[2])]),
            [true, false, true] => boundary_edges.contains(&[canon[2].min(canon[0]), canon[2].max(canon[0])]),
            [true, false, false] => boundary_verts.contains(&canon[0]),
            [false, true, false] => boundary_verts.contains(&canon[1]),
            [false, false, true] => boundary_verts.contains(&canon[2]),
            [false, false, false] => canon.iter().any(|v| boundary_verts.contains(v)),
        }
    };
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
                let diff = point - foot;
                let normal_comp = diff.dot(normal);
                let tang = (diff - normal * normal_comp).length();
                if hit_on_open_rim(&hit) && tang > OPEN_RIM_TANGENT_TOL && hit.distance > 0.0 {
                    (hit.distance, diff / hit.distance)
                } else {
                    (normal_comp, normal)
                }
            };
            let push = (w - signed).max(0.0);
            Ok(if push > 0.0 { outward * push } else { glam::Vec3::ZERO })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_tilted_normals_pass_both_search_paths_at_zero_angle() {
        let positions = [
            [0., 0., 0.],
            [1., 0., 0.],
            [0., 1., -1.],
            [0., 0., 1.],
            [1., 0., 1.],
            [0., 1., 0.],
        ];
        let projector = Projector::from_triangles(&positions, vec![[0, 1, 2], [5, 4, 3]], None).expect("tilted walls");
        let parallel = glam::Vec3::new(0., 1., 1.);
        let outside = glam::Vec3::new(0.00025, 1., 1.);
        for point in [[0.25, 0.25, -0.25], [0.25, 0.25, 0.75]] {
            for limit in [1.0, 0.01_f64.to_radians().cos()] {
                let (hit, _) = projector.closest_aligned(point, parallel, limit, 1.).expect("parallel");
                assert_eq!(hit.anchor.face, 0);
                assert!(projector.closest_aligned(point, outside, limit, 1.).is_none());
            }
        }
    }

    #[test]
    fn zero_reach_tests_contact_despite_projection_roundoff() {
        let projector =
            Projector::from_triangles(&[[-2., -2., 0.], [2., -2., 0.], [0., 2., 0.]], vec![[0, 1, 2]], None)
                .expect("triangle");
        let query = |p| projector.closest_aligned(p, glam::Vec3::Z, 1., 0.);
        let point = [0.1, 0.1, 0.];
        assert_eq!(query(point).expect("on plane").0.point, point);
        assert!(query([0.1, 0.1, 1e-8]).is_none());
        assert!(query([0., 0., 1e-25]).is_none());
        assert!(query([2., 2., 0.]).is_none());
    }

    #[test]
    fn exact_contact_beats_a_vertex_ten_nanometres_away() {
        let positions = [
            [-2., -2., 0.],
            [2., -2., 0.],
            [0., 2., 0.],
            [0.1, 0.1, 1e-8],
            [0.1, 0.15, 1e-8],
            [0.15, 0.1, 1e-8],
        ];
        let projector = Projector::from_triangles(&positions, vec![[0, 1, 2], [3, 4, 5]], None).expect("two planes");
        let point = [0.1, 0.1, 0.];
        assert_eq!(projector.closest(point).anchor.face, 0);
        for reach in [0., 1e-8, 2e-7] {
            let (hit, _) = projector
                .closest_aligned(point, glam::Vec3::Z, 0., reach)
                .expect("contact");
            assert_eq!(hit.anchor.face, 0);
            assert_eq!(hit.point, point);
            assert_eq!(hit.distance, 0.);
        }
        let (back, _) = projector
            .closest_aligned(point, -glam::Vec3::Z, 0., 1e-8)
            .expect("opposite face");
        assert_eq!(back.anchor.face, 1);
        assert!(projector.closest_aligned(point, -glam::Vec3::Z, 0., 0.).is_none());
    }

    #[test]
    fn closest_aligned_keeps_original_fan_rows_and_polygon_ids() {
        let mesh = Mesh {
            positions: vec![
                [-1., -1., 0.],
                [1., -1., 0.],
                [1., 1., 0.],
                [0., 2., 0.],
                [-1., 1., 0.],
                [-1., -1., -0.002],
                [1., -1., -0.002],
                [1., 1., -0.002],
                [-1., 1., -0.002],
            ]
            .into(),
            indices: vec![[0, 1, 2], [0, 2, 3], [0, 3, 4], [5, 7, 6], [5, 8, 7]].into(),
            polygon_sizes: Some(vec![5, 4].into()),
            face_ids: Some(vec![u64::MAX - 1, 7].into()),
            ..Mesh::default()
        };
        let polygons = mesh.triangle_polygons();
        let selected = vec![mesh.indices[4], mesh.indices[2]];
        let projector = Projector::from_triangles(&mesh.positions, selected, Some(vec![4, 2].into()))
            .expect("selected walls")
            .with_sides(&polygons);
        let p = [-0.75, 0.75, -0.002];
        assert_eq!(projector.closest(p).anchor.face, 4);
        let (hit, _) = projector
            .closest_aligned(p, glam::Vec3::Z, 0.5, 0.002)
            .expect("front wall");
        assert_eq!(hit.anchor.face, 2);
        assert_eq!(
            mesh.face_keys()[polygons[hit.anchor.face as usize] as usize],
            u64::MAX - 1
        );
        assert!(projector.closest_aligned(p, glam::Vec3::Z, 0.5, 0.001).is_none());
        assert!(
            projector
                .closest_aligned(p, glam::Vec3::X, 0.5, f32::INFINITY)
                .is_none()
        );
    }

    #[test]
    fn closest_aligned_rejects_opposite_face_on_thin_double_sided_slab() {
        // Two parallel quads: top at z=+0.002 (+Z normal), bottom at z=-0.002 (-Z normal).
        let positions = vec![
            [-1.0, -1.0, 0.002],
            [1.0, -1.0, 0.002],
            [1.0, 1.0, 0.002],
            [-1.0, 1.0, 0.002],
            [-1.0, -1.0, -0.002],
            [1.0, -1.0, -0.002],
            [1.0, 1.0, -0.002],
            [-1.0, 1.0, -0.002],
        ];
        let indices = vec![
            [0, 1, 2],
            [0, 2, 3], // +Z
            [4, 6, 5],
            [4, 7, 6], // -Z
        ];
        let projector = Projector::from_triangles(&positions, indices, None).expect("projector");

        // Query sits at z=-0.0005 (closer to bottom sheet than top sheet), with +Z normal.
        let (unconstrained, un_n) = projector.oriented([0.0, 0.0, -0.0005]);
        assert!((unconstrained.point[2] + 0.002).abs() < 1e-5);
        assert!(un_n.expect("normal").z < -0.9);

        let (aligned, al_n) = projector
            .closest_aligned([0.0, 0.0, -0.0005], glam::Vec3::Z, 0.2, 0.05)
            .expect("aligned hit");
        assert!((aligned.point[2] - 0.002).abs() < 1e-5, "got {:?}", aligned.point);
        assert!(al_n.expect("normal").z > 0.9);

        // Tight max_distance below the top-sheet distance (0.0025) returns None rather than snapping to -Z.
        assert!(
            projector
                .closest_aligned([0.0, 0.0, -0.0005], glam::Vec3::Z, 0.2, 0.002)
                .is_none()
        );
    }

    #[test]
    fn closest_aligned_rejects_invalid_inputs_and_preserves_closed_signed_distance() {
        // Closed thin box: [-1, 1] x [-1, 1] x [-0.002, 0.002] with outward winding.
        let positions = vec![
            [-1.0, -1.0, -0.002],
            [1.0, -1.0, -0.002],
            [1.0, 1.0, -0.002],
            [-1.0, 1.0, -0.002],
            [-1.0, -1.0, 0.002],
            [1.0, -1.0, 0.002],
            [1.0, 1.0, 0.002],
            [-1.0, 1.0, 0.002],
        ];
        let indices = vec![
            [0, 3, 2],
            [0, 2, 1], // -Z
            [4, 5, 6],
            [4, 6, 7], // +Z
            [0, 1, 5],
            [0, 5, 4], // -Y
            [2, 3, 7],
            [2, 7, 6], // +Y
            [0, 4, 7],
            [0, 7, 3], // -X
            [1, 2, 6],
            [1, 6, 5], // +X
        ];
        let projector = Projector::from_triangles(&positions, indices, None).expect("closed box");
        assert!(projector.is_closed());

        // Invalid max_distance, min_normal_dot, or unnormalizable normal with active cone guard return None.
        assert!(
            projector
                .closest_aligned([0.0, 0.0, 0.0], glam::Vec3::Z, 0.2, f32::NAN)
                .is_none()
        );
        assert!(
            projector
                .closest_aligned([0.0, 0.0, 0.0], glam::Vec3::Z, 0.2, -0.01)
                .is_none()
        );
        assert!(
            projector
                .closest_aligned([0.0, 0.0, 0.0], glam::Vec3::Z, 0.2, f32::NEG_INFINITY)
                .is_none()
        );
        assert!(
            projector
                .closest_aligned([0.0, 0.0, 0.0], glam::Vec3::Z, f32::NAN, 0.05)
                .is_none()
        );
        assert!(
            projector
                .closest_aligned([0.0, 0.0, 0.0], glam::Vec3::ZERO, 0.2, 0.05)
                .is_none()
        );
        assert!(
            projector
                .closest_aligned([0.0, 0.0, 0.0], glam::Vec3::ZERO, 0.0, 0.05)
                .is_none()
        );
        assert!(
            projector
                .closest_aligned([0.0, 0.0, 0.0], glam::Vec3::NAN, 0.2, 0.05)
                .is_none()
        );
        assert!(
            projector
                .closest_aligned([f32::NAN, 0.0, 0.0], glam::Vec3::Z, 0.2, 0.05)
                .is_none()
        );

        // min_normal_dot <= -1.0 explicitly bypasses normal filtering even for a zero normal.
        assert!(
            projector
                .closest_aligned([0.0, 0.0, -0.0005], glam::Vec3::ZERO, -1.0, 0.05)
                .is_some()
        );

        // BVH fallback on a closed mesh reports signed_distance consistently with inside/outside status.
        let (inside_hit, _) = projector
            .closest_aligned([0.0, 0.0, -0.0005], glam::Vec3::Z, 0.2, 0.05)
            .expect("inside fallback hit");
        assert!((inside_hit.point[2] - 0.002).abs() < 1e-5);
        assert!(
            inside_hit.signed_distance.is_some_and(|sd| (sd + 0.0025).abs() < 1e-5),
            "got {:?}",
            inside_hit.signed_distance
        );

        let (outside_hit, _) = projector
            .closest_aligned([0.0, 0.0, -0.005], glam::Vec3::Z, 0.2, 0.05)
            .expect("outside fallback hit");
        assert!((outside_hit.point[2] - 0.002).abs() < 1e-5);
        assert!(
            outside_hit.signed_distance.is_some_and(|sd| (sd - 0.007).abs() < 1e-5),
            "got {:?}",
            outside_hit.signed_distance
        );
    }

    #[test]
    fn clearance_shifts_does_not_move_points_laterally_far_from_open_triangle() {
        let open_tri = Mesh {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]].into(),
            indices: vec![[0, 1, 2]].into(),
            ..Mesh::default()
        };
        let queries = [
            [2.0, 0.0, 0.0],   // 1 m laterally away from open triangle
            [0.2, 0.2, 0.0],   // directly on triangle interior -> pushed +10 mm along +Z
            [1.004, 0.0, 0.0], // 4 mm laterally outside rim -> pushed +6 mm along +X
        ];
        let wanted = [0.01_f32; 3];
        let shifts = clearance_shifts(&queries, &open_tri, &wanted, None, None).expect("shifts");
        assert_eq!(shifts[0], glam::Vec3::ZERO, "far lateral point moved: {:?}", shifts[0]);
        assert!((shifts[1] - glam::Vec3::new(0.0, 0.0, 0.01)).length() < 1e-5);
        assert!((shifts[2] - glam::Vec3::new(0.006, 0.0, 0.0)).length() < 1e-5);
    }
}
