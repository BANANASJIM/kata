//! Distances between triangle surfaces in f64. Kata's parry3d is f32, which only narrows the search here: it is too
//! coarse for micrometre gaps on parts tens of centimetres across.
use crate::intersect::{Sides, Surface, sides, surface};
use glam::DVec3;
use parry3d_f64::{
    bounding_volume::Aabb,
    partitioning::{Bvh, BvhBuildStrategy},
    query::PointQuery,
    shape::Triangle,
};
use robust::Coord3D;

/// Widens the f32 search past its rounding: absolute (metres) and relative.
const MARGIN: f64 = 1e-6;
/// Fourfold widenings from a micrometre: enough for any distance between parts of one character.
const SEARCHES: usize = 32;

pub struct Mesh<'a> {
    points: &'a [DVec3],
    faces: &'a [[u32; 3]],
    pub search: Surface,
}

impl<'a> Mesh<'a> {
    #[must_use]
    pub fn new(points: &'a [DVec3], faces: &'a [[u32; 3]]) -> Option<Self> {
        let rounded: Vec<[f32; 3]> = points.iter().map(|p| p.as_vec3().to_array()).collect();
        Some(Self {
            points,
            faces,
            search: surface(&rounded, faces)?,
        })
    }

    fn triangle(&self, face: u32) -> Triangle {
        let [a, b, c] = self.faces[face as usize].map(|i| self.points[i as usize]);
        Triangle::new(a, b, c)
    }

    fn candidates<'b>(&'b self, other: Option<&'b Self>, radius: f64) -> impl Iterator<Item = ([u32; 2], f64)> + 'b {
        let b = other.unwrap_or(self);
        self.search
            .nearby(other.map(|m| &m.search), widen(radius))
            .filter(move |&(i, j)| {
                other.is_some()
                    || !self.faces[i as usize]
                        .iter()
                        .any(|v| self.faces[j as usize].contains(v))
            })
            .map(move |(i, j)| ([i, j], apart(&self.triangle(i), &b.triangle(j))))
    }

    /// Closest face pair and its gap. Omit the other mesh to compare faces that share no corner.
    #[must_use]
    pub fn nearest(&self, other: Option<&Self>) -> Option<([u32; 2], f64)> {
        let mut radius = MARGIN;
        for _ in 0..SEARCHES {
            if let Some(first) = self.candidates(other, radius).min_by(closest) {
                // A box overlap can give an upper bound larger than the search radius.
                if first.1 <= radius {
                    return Some(first);
                }
                return self.candidates(other, first.1).chain([first]).min_by(closest);
            }
            radius *= 4.;
        }
        None
    }

    /// Each face pair within the limit, once. Self pairs exclude faces sharing a corner.
    pub fn within<'b>(&'b self, other: Option<&'b Self>, limit: f64) -> impl Iterator<Item = ([u32; 2], f64)> + 'b {
        self.candidates(other, limit).filter(move |&(_, d)| d <= limit)
    }
}

/// Exact crossing test for piercing interiors; remaining contacts are measured in shifted f64 so world-coordinate
/// cancellation cannot collapse micrometre gaps to zero inside GJK.
fn apart(a: &Triangle, b: &Triangle) -> f64 {
    let ta = [a.a, a.b, a.c];
    let tb = [b.a, b.b, b.c];
    if edges(ta).iter().any(|&[from, to]| crosses(from, to, tb))
        || edges(tb).iter().any(|&[from, to]| crosses(from, to, ta))
    {
        return 0.;
    }
    let origin = a.a;
    let ta = ta.map(|p| p - origin);
    let tb = tb.map(|p| p - origin);
    let (local_a, local_b) = (Triangle::new(ta[0], ta[1], ta[2]), Triangle::new(tb[0], tb[1], tb[2]));
    let mut best = f64::INFINITY;
    if local_a.area() > 0. {
        for p in tb {
            best = best.min(local_a.distance_to_local_point(p, true));
        }
    }
    if local_b.area() > 0. {
        for p in ta {
            best = best.min(local_b.distance_to_local_point(p, true));
        }
    }
    let mut edge_sq = f64::INFINITY;
    for [p1, q1] in edges(ta) {
        for [p2, q2] in edges(tb) {
            edge_sq = edge_sq.min(closest_segments(p1, q1, p2, q2).2);
        }
    }
    best.min(edge_sq.sqrt())
}

const fn edges([a, b, c]: [DVec3; 3]) -> [[DVec3; 2]; 3] {
    [[a, b], [b, c], [c, a]]
}

const fn coord(p: DVec3) -> Coord3D<f64> {
    Coord3D { x: p.x, y: p.y, z: p.z }
}

fn crosses(from: DVec3, to: DVec3, [a, b, c]: [DVec3; 3]) -> bool {
    let Sides { edges, ends } = sides(coord(from), coord(to), [coord(a), coord(b), coord(c)]);
    let straddles = (ends[0] < 0. && ends[1] > 0.) || (ends[0] > 0. && ends[1] < 0.);
    straddles && (edges.iter().all(|&s| s >= 0.) || edges.iter().all(|&s| s <= 0.))
}

fn projection(p: DVec3, a: DVec3, b: DVec3) -> f64 {
    let ab = b - a;
    let len_sq = ab.length_squared();
    if len_sq > 0. {
        ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0)
    } else {
        0.
    }
}

/// Closest parameters on the two segments and the squared distance there.
pub(crate) fn closest_segments(p1: DVec3, q1: DVec3, p2: DVec3, q2: DVec3) -> (f64, f64, f64) {
    let measure = |s, t| (s, t, p1.lerp(q1, s).distance_squared(p2.lerp(q2, t)));
    if p1 == q1 {
        return measure(0., projection(p1, p2, q2));
    }
    if p2 == q2 {
        return measure(projection(p2, p1, q1), 0.);
    }
    let d1 = q1 - p1;
    let d2 = q2 - p2;
    let normal = d1.cross(d2);
    let denom = normal.length_squared();
    let mut best = (0., 0., f64::INFINITY);
    if denom > 0. {
        let diff = p2 - p1;
        let s = diff.cross(d2).dot(normal) / denom;
        let t = diff.cross(d1).dot(normal) / denom;
        if (0.0..=1.0).contains(&s) && (0.0..=1.0).contains(&t) {
            best = measure(s, t);
            // The determinant scales with both squared lengths. Near parallelism still
            // permits an interior crossing, but the line solution alone is unreliable.
            if denom > f64::EPSILON * d1.length_squared() * d2.length_squared() {
                return best;
            }
        }
    }
    for (s, t) in [
        (0., projection(p1, p2, q2)),
        (1., projection(q1, p2, q2)),
        (projection(p2, p1, q1), 0.),
        (projection(q2, p1, q1), 1.),
    ] {
        let candidate = measure(s, t);
        if candidate.2 < best.2 {
            best = candidate;
        }
    }
    best
}

fn widen(radius: f64) -> f32 {
    #[expect(clippy::cast_possible_truncation, reason = "a search radius only needs f32")]
    let wide = radius.mul_add(1. + MARGIN, MARGIN) as f32;
    wide
}

/// The area of a triangle; zero exactly when its corners are collinear or coincide.
#[must_use]
pub fn triangle_area(a: DVec3, b: DVec3, c: DVec3) -> f64 {
    Triangle::new(a, b, c).area()
}

fn closest(a: &([u32; 2], f64), b: &([u32; 2], f64)) -> std::cmp::Ordering {
    a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0))
}

/// The smallest distance between two surfaces, over every pair of triangles, so edge-to-edge closest points
/// count. `None` when either surface has no triangles or they are too far apart to search.
#[must_use]
pub fn gap(a_points: &[DVec3], a_faces: &[[u32; 3]], b_points: &[DVec3], b_faces: &[[u32; 3]]) -> Option<f64> {
    let (a, b) = (Mesh::new(a_points, a_faces)?, Mesh::new(b_points, b_faces)?);
    a.nearest(Some(&b)).map(|(_, d)| d)
}

/// A pair of faces of one surface that share no corner yet lie within `limit` of each other, with their distance.
#[must_use]
pub fn self_touching(points: &[DVec3], faces: &[[u32; 3]], limit: f64) -> Option<([u32; 2], f64)> {
    let mesh = Mesh::new(points, faces)?;
    mesh.within(None, limit).next()
}

/// How many pairs of distinct points lie within `tolerance` of each other, and the smallest such pair (lower
/// index first), without storing the pairs.
#[must_use]
pub fn close_pairs(points: &[DVec3], tolerance: f64) -> (usize, Option<[usize; 2]>) {
    if points.len() < 2 || tolerance.is_nan() || tolerance < 0.0 {
        return (0, None);
    }
    let leaves: Vec<Aabb> = points.iter().map(|&p| Aabb::new(p, p)).collect();
    let bvh = Bvh::from_leaves(BvhBuildStrategy::Binned, &leaves);
    let tol_sq = tolerance * tolerance;
    let mut count = 0_usize;
    let mut first: Option<[usize; 2]> = None;
    for (i, j) in bvh.leaf_pairs(&bvh, |a, b| {
        let (a, b) = (a.aabb(), b.aabb());
        (a.mins - b.maxs).max(b.mins - a.maxs).max_element() <= tolerance
    }) {
        if i < j {
            let (a, b) = (i as usize, j as usize);
            if points[a].distance_squared(points[b]) <= tol_sq {
                count += 1;
                let pair = [a, b];
                if first.is_none_or(|best| pair < best) {
                    first = Some(pair);
                }
            }
        }
    }
    (count, first)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn almost_parallel_segments_compare_both_ends_in_either_direction() {
        for scale in [1e-4, 1.0, 1e4] {
            let a = [DVec3::ZERO, DVec3::X * scale];
            let b = [DVec3::Y * scale, DVec3::new(1.0, 1.0 - 1e-10, 0.0) * scale];
            for [first, second] in [[a, b], [b, a]] {
                for i in [0, 1] {
                    for j in [0, 1] {
                        let (s, t, _) = closest_segments(first[i], first[1 - i], second[j], second[1 - j]);
                        let distance = first[i]
                            .lerp(first[1 - i], s)
                            .distance(second[j].lerp(second[1 - j], t));
                        assert!((distance / scale - (1.0 - 1e-10)).abs() < 1e-14);
                    }
                }
            }
        }
    }

    #[test]
    fn grazing_segments_can_still_intersect_between_the_endpoints() {
        for scale in [1e-5, 1.0, 1e5] {
            let a = DVec3::X * scale;
            let b = DVec3::new(1.0, 1e-10, 0.0) * scale;
            let (s, t, _) = closest_segments(-a, a, -b, b);
            assert!((s - 0.5).abs() < 1e-12 && (t - 0.5).abs() < 1e-12);
        }
    }

    #[test]
    fn edges_and_micrometres_count() {
        let a = [
            DVec3::new(-0.1, 0., 0.003),
            DVec3::new(0.1, 0., 0.003),
            DVec3::new(0.1, 0.01, 0.003),
        ];
        let b = [
            DVec3::new(0., -0.1, 0.),
            DVec3::new(0., 0.1, 0.),
            DVec3::new(-0.01, 0.1, 0.),
        ];
        let d = gap(&a, &[[0, 1, 2]], &b, &[[0, 1, 2]]).expect("triangles");
        assert!((d - 0.003).abs() < 1e-12);
        let low = [
            DVec3::new(-0.125, -0.125, 1.),
            DVec3::new(0.125, -0.125, 1.),
            DVec3::new(0., 0.125, 1.),
        ];
        let high = low.map(|p| p + DVec3::new(0., 0., 1.003_674e-6));
        let d = gap(&high, &[[0, 1, 2]], &low, &[[0, 1, 2]]).expect("triangles");
        assert!((d - 1.003_674e-6).abs() < 1e-12);
    }

    #[test]
    fn witness_self_gap_and_within_counts() {
        let pts = [
            DVec3::new(0., 0., 0.),
            DVec3::new(0.1, 0., 0.),
            DVec3::new(0., 0.1, 0.),
            DVec3::new(0., 0., 0.004),
            DVec3::new(0.1, 0., 0.004),
            DVec3::new(0., 0.1, 0.004),
        ];
        let faces = [[0, 1, 2], [3, 4, 5]];
        let mesh = Mesh::new(&pts, &faces).expect("triangles");
        let (pair, d) = mesh.nearest(None).expect("disjoint triangles");
        assert_eq!(pair, [0, 1]);
        assert!((d - 0.004).abs() < 1e-12);
        assert_eq!(mesh.within(None, 0.003).count(), 0);
        assert_eq!(mesh.within(None, 0.005).count(), 1);

        let high = Mesh::new(&pts[3..], &[[0, 1, 2]]).expect("triangle");
        let (pair, d) = mesh.nearest(Some(&high)).expect("pair");
        assert_eq!(pair, [1, 0]);
        assert!(d.abs() < 1e-12);
        assert_eq!(mesh.within(Some(&high), 0.003).count(), 1);
        assert_eq!(mesh.within(Some(&high), 0.005).count(), 2);
    }

    #[test]
    fn disjoint_small_triangles_far_from_origin_keep_gap() {
        let p = [
            DVec3::new(
                0.256_503_909_826_278_7,
                1.166_182_756_423_950_2,
                -0.051_564_831_286_668_78,
            ),
            DVec3::new(
                0.256_250_381_469_726_56,
                1.166_365_027_427_673_3,
                -0.051_483_225_077_390_67,
            ),
            DVec3::new(
                0.256_426_811_218_261_7,
                1.166_270_256_042_480_5,
                -0.051_444_023_847_579_956,
            ),
            DVec3::new(
                0.256_507_992_744_445_8,
                1.166_266_560_554_504_4,
                -0.051_494_002_342_224_12,
            ),
            DVec3::new(
                0.256_364_405_155_181_9,
                1.166_244_387_626_648,
                -0.051_384_247_839_450_836,
            ),
            DVec3::new(
                0.256_509_006_023_407,
                1.165_966_868_400_573_7,
                -0.051_154_233_515_262_604,
            ),
        ];
        assert!(self_touching(&p, &[[0, 1, 2], [3, 4, 5]], 2e-7).is_none());
        let d = gap(&p[..3], &[[0, 1, 2]], &p[3..], &[[0, 1, 2]]).expect("triangles");
        assert!(d > 15.203e-6 && d < 15.205e-6, "unexpected gap {d}");
    }

    #[test]
    fn touching_and_piercing_triangles_return_zero() {
        let base = [DVec3::new(0., 0., 0.), DVec3::new(1., 0., 0.), DVec3::new(0., 1., 0.)];
        let shared_edge = [DVec3::new(0., 0., 0.), DVec3::new(1., 0., 0.), DVec3::new(0., -1., 0.)];
        let shared_vertex = [DVec3::new(0., 0., 0.), DVec3::new(-1., 0., 0.), DVec3::new(0., -1., 0.)];
        let piercing = [
            DVec3::new(0.25, 0.25, -0.5),
            DVec3::new(0.25, 0.25, 0.5),
            DVec3::new(2., 2., 0.),
        ];
        for other in [shared_edge, shared_vertex, piercing] {
            let d = gap(&base, &[[0, 1, 2]], &other, &[[0, 1, 2]]).expect("triangles");
            assert!(d.total_cmp(&0.).is_eq(), "expected zero gap, got {d}");
        }
    }

    #[test]
    fn skew_and_parallel_edges_return_edge_distance() {
        let a = [
            DVec3::new(0., 0., 0.),
            DVec3::new(1., 0., 0.),
            DVec3::new(0.5, -0.5, -1.),
        ];
        let skew = [
            DVec3::new(0.5, -0.5, 0.01),
            DVec3::new(0.5, 0.5, 0.01),
            DVec3::new(0.5, 0., 1.),
        ];
        let d = gap(&a, &[[0, 1, 2]], &skew, &[[0, 1, 2]]).expect("triangles");
        assert!((d - 0.01).abs() < 1e-12, "unexpected skew gap {d}");

        let flat = [DVec3::new(0., 0., 0.), DVec3::new(1., 0., 0.), DVec3::new(0., -1., 0.)];
        let parallel = [
            DVec3::new(-0.5, 0.03, 0.04),
            DVec3::new(1.5, 0.03, 0.04),
            DVec3::new(0.5, 1.03, 0.04),
        ];
        let d = gap(&flat, &[[0, 1, 2]], &parallel, &[[0, 1, 2]]).expect("triangles");
        assert!((d - 0.05).abs() < 1e-12, "unexpected parallel gap {d}");
    }

    #[test]
    fn degenerate_triangles_stay_finite() {
        let collinear = [DVec3::new(0., 0., 0.), DVec3::new(1., 0., 0.), DVec3::new(2., 0., 0.)];
        let tri = [
            DVec3::new(0., 0., 0.5),
            DVec3::new(1., 0., 0.5),
            DVec3::new(0., 1., 0.5),
        ];
        let d = apart(
            &Triangle::new(collinear[0], collinear[1], collinear[2]),
            &Triangle::new(tri[0], tri[1], tri[2]),
        );
        assert!(d.is_finite() && (d - 0.5).abs() < 1e-12, "unexpected gap {d}");

        let point = [DVec3::new(0.2, 0.2, 0.3); 3];
        let d = apart(
            &Triangle::new(point[0], point[1], point[2]),
            &Triangle::new(tri[0], tri[1], tri[2]),
        );
        assert!(d.is_finite() && (d - 0.2).abs() < 1e-12, "unexpected point gap {d}");

        let other_line = [
            DVec3::new(0., 0.2, 0.),
            DVec3::new(1., 0.2, 0.),
            DVec3::new(2., 0.2, 0.),
        ];
        let d = apart(
            &Triangle::new(collinear[0], collinear[1], collinear[2]),
            &Triangle::new(other_line[0], other_line[1], other_line[2]),
        );
        assert!(d.is_finite() && (d - 0.2).abs() < 1e-12, "unexpected line gap {d}");
    }

    fn brute_force_close_pairs(points: &[DVec3], tolerance: f64) -> (usize, Option<[usize; 2]>) {
        if points.len() < 2 || tolerance.is_nan() || tolerance < 0.0 {
            return (0, None);
        }
        let tol_sq = tolerance * tolerance;
        let mut count = 0;
        let mut first = None;
        for a in 0..points.len() {
            for b in (a + 1)..points.len() {
                if points[a].distance_squared(points[b]) <= tol_sq {
                    count += 1;
                    if first.is_none() {
                        first = Some([a, b]);
                    }
                }
            }
        }
        (count, first)
    }

    #[test]
    fn close_pairs_handles_empty_coincident_and_boundary_cases() {
        assert_eq!(close_pairs(&[], 1e-3), (0, None));
        assert_eq!(close_pairs(&[DVec3::ZERO], 1e-3), (0, None));
        assert_eq!(close_pairs(&[DVec3::ZERO, DVec3::ZERO], -1e-6), (0, None));
        assert_eq!(close_pairs(&[DVec3::ZERO, DVec3::ZERO], f64::NAN), (0, None));

        // Coincident points including -0.0 vs +0.0 at zero tolerance.
        let coincident = [
            DVec3::new(1.0, 2.0, 3.0),
            DVec3::new(0.0, -0.0, 0.0),
            DVec3::new(-0.0, 0.0, -0.0),
            DVec3::new(1.0, 2.0, 3.0),
        ];
        assert_eq!(close_pairs(&coincident, 0.0), (2, Some([0, 3])));

        // Exact boundary radius: distance 0.5 is included at 0.5, excluded just below.
        let boundary = [
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(0.3, 0.4, 0.0),
            DVec3::new(0.0, 0.0, 0.5),
        ];
        assert_eq!(close_pairs(&boundary, 0.5), (2, Some([0, 1])));
        assert_eq!(close_pairs(&boundary, 0.5 - 1e-12), (0, None));
    }

    #[test]
    fn close_pairs_matches_brute_force_and_is_deterministic() {
        let mut state: u64 = 0x5EED_CAFE_1234_5678;
        let mut next = || {
            state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
            #[expect(clippy::cast_precision_loss, reason = "deterministic test coordinates")]
            let unit = (state >> 11) as f64 / ((1_u64 << 53) as f64);
            unit
        };
        let mut pts: Vec<DVec3> = (0..180)
            .map(|_| DVec3::new(next() * 0.25, next() * 0.25, next() * 0.25))
            .collect();
        // Add tight clusters and exact duplicates at non-zero offsets.
        pts.push(pts[42]);
        pts.push(pts[42] + DVec3::new(1e-6, 0.0, 0.0));
        pts.push(pts[7] + DVec3::new(0.0, 5e-6, 0.0));
        pts.push(DVec3::new(1000.0, -500.0, 250.0));
        pts.push(DVec3::new(1000.0 + 4e-6, -500.0, 250.0));

        for tolerance in [0.0, 1e-6, 5e-6, 0.02, 0.06] {
            let expected = brute_force_close_pairs(&pts, tolerance);
            let got = close_pairs(&pts, tolerance);
            assert_eq!(got, expected, "mismatch at tolerance {tolerance}");
            assert_eq!(close_pairs(&pts, tolerance), got, "non-deterministic at {tolerance}");
        }
    }
}
