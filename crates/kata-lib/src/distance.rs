//! Distances between triangle surfaces in f64, from parry's f64 build. Kata's parry3d is f32, which only
//! narrows the search here: it is too coarse for micrometre gaps on parts tens of centimetres across.
use crate::intersect::{Surface, surface};
use glam::DVec3;
use parry3d_f64::{math::Pose, query, shape::Triangle};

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

fn apart(a: &Triangle, b: &Triangle) -> f64 {
    query::distance(&Pose::IDENTITY, a, &Pose::IDENTITY, b).map_or(0., |d| d.distance)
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

#[cfg(test)]
mod tests {
    use super::*;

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
}
