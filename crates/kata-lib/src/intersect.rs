use glam::{DVec2, DVec3};
use parry3d::bounding_volume::BoundingVolume;
use parry3d::math::Vector;
use parry3d::partitioning::BvhNode;
use parry3d::shape::TriMesh;
use rayon::prelude::*;
use robust::{Coord3D, orient3d};
use serde::Serialize;

pub struct Surface(TriMesh);

type Point = Coord3D<f32>;

#[derive(Debug, Default, PartialEq, Eq, Serialize)]
pub struct Hits {
    pub crossing: Vec<[u32; 2]>,
    pub touching: Vec<[u32; 2]>,
}

#[derive(Debug, Default, PartialEq, Serialize)]
pub struct DetailedHits {
    pub crossing: Vec<[u32; 2]>,
    pub touching: Vec<[u32; 2]>,
    pub crossing_depths_m: Vec<f64>,
    pub touching_depths_m: Vec<f64>,
    pub max_penetration_m: f64,
}

#[must_use]
pub fn surface(positions: &[[f32; 3]], faces: &[[u32; 3]]) -> Option<Surface> {
    triangles(positions, faces.to_vec()).ok().map(Surface)
}

pub(crate) fn triangles(positions: &[[f32; 3]], faces: Vec<[u32; 3]>) -> Result<TriMesh, String> {
    TriMesh::new(positions.iter().copied().map(Vector::from).collect(), faces)
        .map_err(|e| format!("need a surface with triangles: {e}"))
}

#[must_use]
pub fn intersecting_faces(a: &Surface, b: &Surface, touch: f32) -> Hits {
    classify(a.penetrations(Some(b)), touch)
}

#[must_use]
pub fn self_intersecting_faces(a: &Surface, touch: f32) -> Hits {
    classify(a.penetrations(None), touch)
}

#[must_use]
pub fn intersecting_faces_detailed(a: &Surface, b: &Surface, touch: f32) -> DetailedHits {
    classify_detailed(a.penetrations(Some(b)), touch)
}

#[must_use]
pub fn self_intersecting_faces_detailed(a: &Surface, touch: f32) -> DetailedHits {
    classify_detailed(a.penetrations(None), touch)
}

pub type MeshSlices<'a> = (&'a [[f32; 3]], &'a [[u32; 3]]);

fn build_pair_surfaces(meshes: &[MeshSlices<'_>], pairs: &[(usize, usize)]) -> Vec<Option<Surface>> {
    let mut needed = vec![false; meshes.len()];
    for &(i, j) in pairs {
        if i < meshes.len() {
            needed[i] = true;
        }
        if j < meshes.len() {
            needed[j] = true;
        }
    }
    meshes
        .par_iter()
        .enumerate()
        .map(|(idx, &(positions, faces))| needed[idx].then(|| surface(positions, faces)).flatten())
        .collect()
}

/// Evaluate intersecting triangle pairs across a batch of meshes.
///
/// Builds each referenced `Parry3D` BVH once, pre-culls disjoint pairs by AABB, and evaluates overlapping
/// pairs in parallel. Returns `(i, j, hits)` in the order of `pairs`, omitting pairs with no hits.
#[must_use]
pub fn intersecting_pairs(
    meshes: &[MeshSlices<'_>],
    pairs: &[(usize, usize)],
    touch: f32,
) -> Vec<(usize, usize, Hits)> {
    let surfaces = build_pair_surfaces(meshes, pairs);
    pairs
        .par_iter()
        .filter_map(|&(i, j)| {
            let a = surfaces.get(i)?.as_ref()?;
            let hits = if i == j {
                self_intersecting_faces(a, touch)
            } else {
                let b = surfaces.get(j)?.as_ref()?;
                if !a.0.local_aabb().intersects(&b.0.local_aabb()) {
                    return None;
                }
                intersecting_faces(a, b, touch)
            };
            if hits.crossing.is_empty() && hits.touching.is_empty() {
                None
            } else {
                Some((i, j, hits))
            }
        })
        .collect()
}

/// Evaluate intersecting triangle pairs with per-hit penetration depths across a batch of meshes.
#[must_use]
pub fn intersecting_pairs_detailed(
    meshes: &[MeshSlices<'_>],
    pairs: &[(usize, usize)],
    touch: f32,
) -> Vec<(usize, usize, DetailedHits)> {
    let surfaces = build_pair_surfaces(meshes, pairs);
    pairs
        .par_iter()
        .filter_map(|&(i, j)| {
            let a = surfaces.get(i)?.as_ref()?;
            let hits = if i == j {
                self_intersecting_faces_detailed(a, touch)
            } else {
                let b = surfaces.get(j)?.as_ref()?;
                if !a.0.local_aabb().intersects(&b.0.local_aabb()) {
                    return None;
                }
                intersecting_faces_detailed(a, b, touch)
            };
            if hits.crossing.is_empty() && hits.touching.is_empty() {
                None
            } else {
                Some((i, j, hits))
            }
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum SegmentKind {
    Cross,
    Edge,
}

#[derive(Debug, PartialEq, Serialize)]
pub struct IntersectionSegment {
    pub triangles: [u32; 2],
    pub p0: [f64; 3],
    pub p1: [f64; 3],
    pub kind: SegmentKind,
    pub coplanar: bool,
}

#[derive(Debug, Default, PartialEq, Serialize)]
pub struct SegmentHits {
    pub segments: Vec<IntersectionSegment>,
    pub cross_length: f64,
    pub coplanar: Vec<[u32; 2]>,
    pub points: Vec<[u32; 2]>,
}

/// Triangles and their polygon parent indices, in matching order.
pub type PolygonSlices<'a> = (&'a [[f32; 3]], &'a [[u32; 3]], &'a [u32]);

/// Intersect distinct meshes and retain triangle provenance. The crossing length is the
/// union of crossing intervals for each mesh pair, including coincident intervals from different polygons.
#[must_use]
pub fn intersection_segments(
    meshes: &[PolygonSlices<'_>],
    pairs: &[(usize, usize)],
) -> Vec<(usize, usize, SegmentHits)> {
    let pairs: Vec<_> = pairs
        .iter()
        .filter(|(i, j)| i != j)
        .map(|&(i, j)| (i.min(j), i.max(j)))
        .collect::<std::collections::BTreeSet<_>>()
        .into_iter()
        .collect();
    let slices: Vec<_> = meshes
        .iter()
        .map(|&(points, triangles, _)| (points, triangles))
        .collect();
    let surfaces = build_pair_surfaces(&slices, &pairs);
    let neighbors: Vec<_> = meshes
        .par_iter()
        .zip(&surfaces)
        .map(|(&(_, triangles, parents), surface)| surface.as_ref().map(|_| fan_neighbors(triangles, parents)))
        .collect();
    pairs
        .par_iter()
        .filter_map(|&(i, j)| {
            let (a, b) = (surfaces.get(i)?.as_ref()?, surfaces.get(j)?.as_ref()?);
            let hits = segment_hits(a, b, neighbors[i].as_ref()?, neighbors[j].as_ref()?);
            (!hits.segments.is_empty() || !hits.coplanar.is_empty() || !hits.points.is_empty()).then_some((i, j, hits))
        })
        .collect()
}

type FanNeighbors = Vec<[Option<u32>; 3]>;

fn fan_neighbors(triangles: &[[u32; 3]], parents: &[u32]) -> FanNeighbors {
    let mut edges = std::collections::HashMap::new();
    let mut adjacent = vec![[None; 3]; triangles.len()];
    for ((i, triangle), &parent) in triangles.iter().enumerate().zip(parents) {
        for corner in 0..3 {
            let (a, b) = (triangle[(corner + 1) % 3], triangle[(corner + 2) % 3]);
            if let Some((j, other)) = edges.insert((parent, a.min(b), a.max(b)), (i, corner)) {
                adjacent[i][corner] = Some(u32::try_from(j).expect("triangle index fits in u32"));
                adjacent[j][other] = Some(u32::try_from(i).expect("triangle index fits in u32"));
            }
        }
    }
    adjacent
}

fn segment_hits(a: &Surface, b: &Surface, a_fan: &FanNeighbors, b_fan: &FanNeighbors) -> SegmentHits {
    let mut hits = SegmentHits::default();
    for (i, j) in a.0.bvh().leaf_pairs(b.0.bvh(), BvhNode::intersects) {
        let (s, t) = (corners(&a.0, i), corners(&b.0, j));
        let (sides_s, sides_t) = (plane_sides(s, t), plane_sides(t, s));
        let (normal_s, normal_t) = (triangle_normal(s), triangle_normal(t));
        if normal_s == DVec3::ZERO || normal_t == DVec3::ZERO {
            continue;
        }
        let coplanar = sides_s.iter().chain(&sides_t).all(|&side| side == 0.0);
        let contact = if coplanar {
            coplanar_contact(s, t, dominant_axis(normal_s))
        } else {
            let interior =
                fan_interior(a, a_fan[i as usize], sides_s, t) && fan_interior(b, b_fan[j as usize], sides_t, s);
            let kind = if interior {
                SegmentKind::Cross
            } else {
                SegmentKind::Edge
            };
            section_contact(s, sides_s, t, sides_t, kind)
        };
        match contact {
            Some(Contact::Area) => hits.coplanar.push([i, j]),
            Some(Contact::Point) => hits.points.push([i, j]),
            Some(Contact::Segment(mut ends, kind)) => {
                ends.sort_by(point_order);
                hits.segments.push(IntersectionSegment {
                    triangles: [i, j],
                    p0: ends[0].to_array(),
                    p1: ends[1].to_array(),
                    kind,
                    coplanar,
                });
            }
            None => {}
        }
    }
    hits.segments.sort_unstable_by_key(|segment| segment.triangles);
    hits.coplanar.sort_unstable();
    hits.points.sort_unstable();
    hits.cross_length = crossing_union(&hits.segments);
    hits
}

enum Contact {
    Area,
    Point,
    Segment([DVec3; 2], SegmentKind),
}

fn vector(p: Point) -> DVec3 {
    DVec3::new(f64::from(p.x), f64::from(p.y), f64::from(p.z))
}

fn triangle_normal([a, b, c]: [Point; 3]) -> DVec3 {
    let [a, b, c] = [a, b, c].map(vector);
    (b - a).cross(c - a)
}

fn dominant_axis(v: DVec3) -> usize {
    v.abs().max_position()
}

fn plane_sides(points: [Point; 3], [a, b, c]: [Point; 3]) -> [f64; 3] {
    points.map(|p| {
        if [a, b, c].contains(&p) {
            0.0
        } else {
            orient3d(a, b, c, p)
        }
    })
}

fn fan_interior(surface: &Surface, fan: [Option<u32>; 3], sides: [f64; 3], other: [Point; 3]) -> bool {
    if sides.iter().any(|&s| s < 0.0) && sides.iter().any(|&s| s > 0.0) {
        return true;
    }
    let mut off_plane = sides.into_iter().enumerate().filter(|&(_, side)| side != 0.0);
    let (Some((corner, side)), None) = (off_plane.next(), off_plane.next()) else {
        return false;
    };
    fan[corner].is_some_and(|neighbor| {
        plane_sides(corners(&surface.0, neighbor), other)
            .iter()
            .any(|&s| s * side < 0.0)
    })
}

#[derive(Clone, Copy)]
enum IntervalEnd {
    Vertex(Point),
    Edge([Point; 2], [f64; 2]),
}

impl IntervalEnd {
    fn position(self) -> DVec3 {
        match self {
            Self::Vertex(p) => vector(p),
            Self::Edge([a, b], [sa, sb]) => (vector(a) * sb.abs() + vector(b) * sa.abs()) / (sa.abs() + sb.abs()),
        }
    }

    fn coincides(self, other: Self) -> bool {
        match (self, other) {
            (Self::Vertex(a), Self::Vertex(b)) => vector(a) == vector(b),
            (Self::Vertex(p), Self::Edge([a, b], _)) | (Self::Edge([a, b], _), Self::Vertex(p)) => {
                (0..3).all(|axis| orientation(project(a, axis), project(b, axis), project(p, axis)) == 0.0)
            }
            (Self::Edge([a, b], _), Self::Edge([c, d], _)) => orient3d(a, b, c, d) == 0.0,
        }
    }
}

fn project(point: Point, dropped_axis: usize) -> DVec2 {
    let p = vector(point);
    DVec2::new(p[(dropped_axis + 1) % 3], p[(dropped_axis + 2) % 3])
}

fn orientation(a: DVec2, b: DVec2, c: DVec2) -> f64 {
    let coord = |p: DVec2| robust::Coord { x: p.x, y: p.y };
    robust::orient2d(coord(a), coord(b), coord(c))
}

fn same_side(signs: [f64; 3]) -> bool {
    signs.iter().all(|&s| s >= 0.0) || signs.iter().all(|&s| s <= 0.0)
}

// The endpoints of the common interval are the section endpoints inside the other triangle.
// Keep their supporting vertices or edges so incidental endpoint rounding cannot create or erase contact.
fn interval_ends(triangle: [Point; 3], heights: [f64; 3], other: [Point; 3], axis: usize) -> [Option<IntervalEnd>; 2] {
    let [a, b, c] = other.map(|p| project(p, axis));
    let vertices = triangle
        .into_iter()
        .zip(heights)
        .filter(|&(_, h)| h == 0.0)
        .filter_map(|(point, _)| {
            let p = project(point, axis);
            same_side([orientation(a, b, p), orientation(b, c, p), orientation(c, a, p)])
                .then_some(IntervalEnd::Vertex(point))
        });
    let crossings = (0..3).filter_map(|i| {
        let j = (i + 1) % 3;
        let (a, b, ha, hb) = (triangle[i], triangle[j], heights[i], heights[j]);
        (ha * hb < 0.0 && same_side(edge_sides(a, b, other))).then_some(IntervalEnd::Edge([a, b], [ha, hb]))
    });
    let mut ends = vertices.chain(crossings);
    [ends.next(), ends.next()]
}

fn section_contact(s: [Point; 3], hs: [f64; 3], t: [Point; 3], ht: [f64; 3], kind: SegmentKind) -> Option<Contact> {
    let a = interval_ends(s, hs, t, dominant_axis(triangle_normal(t)));
    let b = interval_ends(t, ht, s, dominant_axis(triangle_normal(s)));
    match (a, b) {
        ([Some(lo), Some(hi)], _) | (_, [Some(lo), Some(hi)]) => {
            Some(Contact::Segment([lo.position(), hi.position()], kind))
        }
        ([Some(a), None], [Some(b), None]) if !a.coincides(b) => {
            Some(Contact::Segment([a.position(), b.position()], kind))
        }
        ([None, None], [None, None]) => None,
        _ => Some(Contact::Point),
    }
}

fn coplanar_boundary(edge: [DVec3; 2], points: impl Iterator<Item = DVec3>) -> Option<Contact> {
    let axis = dominant_axis(edge[1] - edge[0]);
    let mut points = points;
    let first = points.next()?;
    let order = |a: &DVec3, b: &DVec3| a[axis].total_cmp(&b[axis]);
    let (min, max) = points.fold((first, first), |(min, max), p| {
        (
            if order(&p, &min).is_lt() { p } else { min },
            if order(&p, &max).is_gt() { p } else { max },
        )
    });
    let mut edge = edge;
    edge.sort_by(order);
    let lo = if order(&edge[0], &min).is_gt() { edge[0] } else { min };
    let hi = if order(&edge[1], &max).is_lt() { edge[1] } else { max };
    match lo[axis].partial_cmp(&hi[axis])? {
        std::cmp::Ordering::Greater => None,
        std::cmp::Ordering::Equal => Some(Contact::Point),
        std::cmp::Ordering::Less => Some(Contact::Segment([lo, hi], SegmentKind::Edge)),
    }
}

fn coplanar_contact(first: [Point; 3], second: [Point; 3], dropped_axis: usize) -> Option<Contact> {
    use parry3d_f64::transformation::{
        PolygonIntersectionTolerances, convex_polygons_intersection_points_with_tolerances,
    };
    let project = |p| project(p, dropped_axis);
    let (a, b) = (first.map(project), second.map(project));
    for (triangle, other, projected, opposite) in [(first, second, a, b), (second, first, b, a)] {
        for start in 0..3 {
            let end = (start + 1) % 3;
            let (from, to) = (projected[start], projected[end]);
            let sign = orientation(from, to, projected[(start + 2) % 3]).signum();
            let sides = opposite.map(|vertex| sign * orientation(from, to, vertex));
            if sides.iter().all(|&side| side <= 0.0) {
                let edge = [vector(triangle[start]), vector(triangle[end])];
                let on_edge = other
                    .into_iter()
                    .zip(sides)
                    .filter(|&(_, side)| side == 0.0)
                    .map(|(p, _)| vector(p));
                return coplanar_boundary(edge, on_edge);
            }
        }
    }
    let mut overlap = Vec::new();
    let tolerances = PolygonIntersectionTolerances {
        collinearity_epsilon: 0.0,
    };
    convex_polygons_intersection_points_with_tolerances(&a, &b, tolerances, &mut overlap);
    (overlap.len() >= 3).then_some(Contact::Area)
}

fn point_order(a: &DVec3, b: &DVec3) -> std::cmp::Ordering {
    a.x.total_cmp(&b.x).then(a.y.total_cmp(&b.y)).then(a.z.total_cmp(&b.z))
}

fn crossing_union(segments: &[IntersectionSegment]) -> f64 {
    let mut intervals: Vec<_> = segments
        .iter()
        .filter(|segment| segment.kind == SegmentKind::Cross)
        .map(|segment| [DVec3::from_array(segment.p0), DVec3::from_array(segment.p1)])
        .filter(|[a, b]| a != b)
        .collect();
    if intervals.is_empty() {
        return 0.0;
    }
    let (min, max) = intervals.iter().flatten().fold(
        (DVec3::splat(f64::INFINITY), DVec3::splat(f64::NEG_INFINITY)),
        |(min, max), &p| (min.min(p), max.max(p)),
    );
    let axis = dominant_axis(max - min);
    let start = |[a, b]: [DVec3; 2]| a[axis].min(b[axis]);
    intervals.sort_by(|&a, &b| start(a).total_cmp(&start(b)));
    let mut active: Vec<[DVec3; 2]> = Vec::new();
    let mut length = 0.0;
    for mut interval in intervals {
        let start = start(interval);
        active.retain(|&[a, b]| {
            if a[axis].max(b[axis]) + endpoint_roundoff(a, b, interval[0]) < start {
                length += a.distance(b);
                false
            } else if let Some(joined) = join_collinear([a, b], interval) {
                interval = joined;
                false
            } else {
                true
            }
        });
        active.push(interval);
    }
    length + active.iter().map(|&[a, b]| a.distance(b)).sum::<f64>()
}

fn endpoint_roundoff(a: DVec3, b: DVec3, p: DVec3) -> f64 {
    // Only absorb roundoff from the interpolated endpoints, independent of the proximity query.
    8.0 * f64::EPSILON * a.abs().max(b.abs()).max(p.abs()).max_element()
}

fn join_collinear(mut one: [DVec3; 2], mut other: [DVec3; 2]) -> Option<[DVec3; 2]> {
    let (anchor, probe) = if one[0].distance_squared(one[1]) >= other[0].distance_squared(other[1]) {
        (one, other)
    } else {
        (other, one)
    };
    let [a, b] = anchor;
    let direction = (b - a).normalize();
    let axis = dominant_axis(direction);
    let order = |a: &DVec3, b: &DVec3| a[axis].total_cmp(&b[axis]);
    one.sort_by(order);
    other.sort_by(order);
    if one[1][axis] < other[0][axis] || other[1][axis] < one[0][axis] {
        return None;
    }
    if probe
        .into_iter()
        .any(|p| direction.cross(p - a).length() > endpoint_roundoff(a, b, p))
    {
        return None;
    }
    let lo = if order(&one[0], &other[0]).is_le() {
        one[0]
    } else {
        other[0]
    };
    let hi = if order(&one[1], &other[1]).is_ge() {
        one[1]
    } else {
        other[1]
    };
    Some([lo, hi])
}

fn classify(pairs: impl Iterator<Item = ([u32; 2], f64)>, touch: f32) -> Hits {
    let mut hits = Hits::default();
    for (pair, penetration) in pairs {
        if penetration <= f64::from(touch) {
            hits.touching.push(pair);
        } else {
            hits.crossing.push(pair);
        }
    }
    hits
}

fn classify_detailed(pairs: impl Iterator<Item = ([u32; 2], f64)>, touch: f32) -> DetailedHits {
    let mut hits = DetailedHits::default();
    for (pair, penetration) in pairs {
        let finite_depth = if penetration.is_finite() { penetration } else { 0.0 };
        hits.max_penetration_m = hits.max_penetration_m.max(finite_depth);
        if penetration <= f64::from(touch) {
            hits.touching.push(pair);
            hits.touching_depths_m.push(finite_depth);
        } else {
            hits.crossing.push(pair);
            hits.crossing_depths_m.push(finite_depth);
        }
    }
    hits
}

fn depth(signed: [f64; 3], [a, b, c]: [Point; 3]) -> f64 {
    let along = |from: Point, to: Point| [to.x - from.x, to.y - from.y, to.z - from.z].map(f64::from);
    let (side, other) = (along(a, b), along(a, c));
    let area = [
        side[1].mul_add(other[2], -side[2] * other[1]),
        side[2].mul_add(other[0], -side[0] * other[2]),
        side[0].mul_add(other[1], -side[1] * other[0]),
    ]
    .iter()
    .map(|x| x * x)
    .sum::<f64>()
    .sqrt();
    if area <= f64::MIN_POSITIVE {
        return f64::INFINITY;
    }
    let heights = signed.map(|h| h / area);
    let above = heights.iter().copied().fold(0.0, f64::max);
    let below = heights.iter().copied().fold(0.0, f64::min);
    above.min(-below)
}

fn corners(mesh: &TriMesh, face: u32) -> [Point; 3] {
    let triangle = mesh.triangle(face);
    [triangle.a, triangle.b, triangle.c].map(|p| Coord3D { x: p.x, y: p.y, z: p.z })
}

// Only an edge strictly straddling the plane can pierce it. Test each vertex once, including
// on coplanar patches where all three exact signs are zero.
fn pierces(points: [Point; 3], h: [f64; 3], triangle: [Point; 3]) -> bool {
    (0..3).any(|i| {
        let j = (i + 1) % 3;
        h[i] * h[j] < 0.0 && {
            let edges = edge_sides(points[i], points[j], triangle);
            edges.iter().all(|&s| s > 0.0) || edges.iter().all(|&s| s < 0.0)
        }
    })
}

/// Exact orientations of the line through `from` and `to` against a triangle.
pub(crate) struct Sides {
    /// Signed volumes against the edges opposite each corner: all of one sign when the line passes inside the
    /// triangle, and in proportion to the corners' barycentric weights.
    pub edges: [f64; 3],
    /// Signed volumes of `from` and `to` against the triangle's plane.
    pub ends: [f64; 2],
}

pub(crate) fn sides<T: Into<f64> + Copy>(from: Coord3D<T>, to: Coord3D<T>, [a, b, c]: [Coord3D<T>; 3]) -> Sides {
    Sides {
        edges: edge_sides(from, to, [a, b, c]),
        ends: [orient3d(a, b, c, from), orient3d(a, b, c, to)],
    }
}

fn edge_sides<T: Into<f64> + Copy>(from: Coord3D<T>, to: Coord3D<T>, [a, b, c]: [Coord3D<T>; 3]) -> [f64; 3] {
    [
        orient3d(from, to, b, c),
        orient3d(from, to, c, a),
        orient3d(from, to, a, b),
    ]
}

impl Surface {
    /// Endpoints for a pair already classified as a strict crossing.
    pub(crate) fn crossing_segment(&self, [i, j]: [u32; 2]) -> Option<[DVec3; 2]> {
        let [s, t] = [i, j].map(|face| corners(&self.0, face));
        match section_contact(s, plane_sides(s, t), t, plane_sides(t, s), SegmentKind::Cross) {
            Some(Contact::Segment(ends, _)) => Some(ends),
            _ => None,
        }
    }

    fn penetrations<'a>(&'a self, other: Option<&'a Self>) -> impl Iterator<Item = ([u32; 2], f64)> + 'a {
        let (a, b) = (&self.0, &other.unwrap_or(self).0);
        // A strict piercing needs overlap along every axis. Boxes that only meet at a boundary
        // still matter for contact segments, which use the inclusive traversal.
        a.bvh()
            .leaf_pairs(b.bvh(), |a, b| {
                let (a, b) = (a.aabb(), b.aabb());
                (a.mins.cmplt(b.maxs) & b.mins.cmplt(a.maxs)).all()
            })
            .filter(move |&(i, j)| other.is_some() || i < j)
            .filter_map(move |(i, j)| {
                let (s, t) = (corners(a, i), corners(b, j));
                let (hs, ht) = (plane_sides(s, t), plane_sides(t, s));
                (pierces(s, hs, t) || pierces(t, ht, s)).then(|| ([i, j], depth(hs, t).min(depth(ht, s))))
            })
    }

    /// Candidate face pairs within a common motion envelope. Omit the other
    /// surface for self-contact (return each unordered pair just once).
    pub fn nearby<'a>(&'a self, other: Option<&'a Self>, radius: f32) -> impl Iterator<Item = (u32, u32)> + 'a {
        let bvh = self.0.bvh();
        bvh.leaf_pairs(other.map_or(bvh, |s| s.0.bvh()), move |a, b| {
            let (a, b) = (a.aabb(), b.aabb());
            (a.mins - b.maxs).max(b.mins - a.maxs).max_element() <= radius
        })
        .filter(move |&(i, j)| other.is_some() || i < j)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_shared_corner_can_still_leave_an_edge_piercing_a_flat_triangle() {
        let z = 1_f32;
        let check = |bottom, touch| {
            let points = [
                [0., 0., z],
                [1., 0., z],
                [0., 1., z],
                [0.25, 0.25, bottom],
                [0.25, 0.25, z.next_up()],
            ];
            let mesh = surface(&points, &[[0, 1, 2], [0, 3, 4]]).expect("two triangles");
            self_intersecting_faces_detailed(&mesh, touch)
        };
        assert_eq!(check(z, 0.), DetailedHits::default());
        let depth = z - z.next_down();
        let cut = check(z.next_down(), 0.);
        assert_eq!(cut.crossing, [[0, 1]]);
        assert_eq!(cut.crossing_depths_m, [f64::from(depth)]);
        let shallow = check(z.next_down(), depth);
        assert_eq!(shallow.touching, cut.crossing);
        assert_eq!(shallow.touching_depths_m, cut.crossing_depths_m);
        assert_eq!(shallow.max_penetration_m.to_bits(), f64::from(depth).to_bits());
    }

    #[test]
    fn intersecting_pairs_matches_single_pair_queries() {
        let a_pos = [[0.0, 0.0, 0.0], [2.0, 0.0, -1.0], [2.0, 0.0, 1.0]];
        let a_tri = [[0, 1, 2]];
        let b_pos = [[0.0, 0.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0]];
        let b_tri = [[0, 1, 2]];
        let far_pos = [[10.0, 10.0, 10.0], [11.0, 10.0, 10.0], [10.0, 11.0, 10.0]];
        let far_tri = [[0, 1, 2]];
        let self_pos = [
            [-1.0, 0.0, -1.0],
            [1.0, 0.0, -1.0],
            [0.0, 0.0, 1.0],
            [-0.5, -0.001, -0.2],
            [0.5, 0.001, -0.2],
            [0.0, 0.001, 0.3],
        ];
        let self_tri = [[0, 1, 2], [3, 4, 5]];
        let empty_pos: [[f32; 3]; 0] = [];
        let empty_tri: [[u32; 3]; 0] = [];

        let meshes: Vec<MeshSlices<'_>> = vec![
            (&a_pos, &a_tri),
            (&b_pos, &b_tri),
            (&far_pos, &far_tri),
            (&self_pos, &self_tri),
            (&empty_pos, &empty_tri),
        ];
        let pairs = [(0, 1), (0, 2), (1, 2), (3, 3), (0, 4), (4, 4)];
        let touch = 0.002;
        let batch = intersecting_pairs(&meshes, &pairs, touch);

        let sa = surface(&a_pos, &a_tri).expect("a");
        let sb = surface(&b_pos, &b_tri).expect("b");
        let ss = surface(&self_pos, &self_tri).expect("self");

        assert_eq!(
            batch,
            vec![
                (0, 1, intersecting_faces(&sa, &sb, touch)),
                (3, 3, self_intersecting_faces(&ss, touch)),
            ]
        );
        assert_eq!(batch[0].2.crossing, vec![[0, 0]]);
        assert_eq!(batch[0].2.touching, Vec::<[u32; 2]>::new());
        assert_eq!(batch[1].2.crossing, Vec::<[u32; 2]>::new());
        assert_eq!(batch[1].2.touching, vec![[0, 1]]);

        let detailed = intersecting_pairs_detailed(&meshes, &pairs, touch);
        assert_eq!(detailed.len(), 2);
        assert_eq!(detailed[0].0, 0);
        assert_eq!(detailed[0].1, 1);
        assert_eq!(detailed[0].2.crossing, vec![[0, 0]]);
        assert_eq!(detailed[0].2.crossing_depths_m.len(), 1);
        assert!(detailed[0].2.crossing_depths_m[0] > f64::from(touch));
        assert!((detailed[0].2.max_penetration_m - detailed[0].2.crossing_depths_m[0]).abs() < 1e-12);
        assert_eq!(detailed[1].0, 3);
        assert_eq!(detailed[1].1, 3);
        assert_eq!(detailed[1].2.touching, vec![[0, 1]]);
        assert_eq!(detailed[1].2.touching_depths_m.len(), 1);
        assert!(detailed[1].2.touching_depths_m[0] > 0.0);
        assert!(detailed[1].2.touching_depths_m[0] <= f64::from(touch));
        assert!((detailed[1].2.max_penetration_m - detailed[1].2.touching_depths_m[0]).abs() < 1e-12);
    }
}
