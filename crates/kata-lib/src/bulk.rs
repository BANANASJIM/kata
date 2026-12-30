//! Which way leads away from a figure: against the pull of its bulk.

use std::collections::HashMap;

use glam::{DVec3, Vec3};
use kata_model::Sets;
use rayon::prelude::*;

use crate::mesh::position_remap;

/// Faces nearer than this, in metres, pull as if they were that far, for a place may lie on one.
const NEAR_M: f64 = 5e-3;

/// The skin of a figure, outward and closed up.
///
/// Every part is a solid whose openings, such as a neck, have flat lids. The more of a part is lid, the less it counts: a
/// hood or a cloak round the figure hardly does, and a flat sheet not at all.
pub struct Bulk {
    places: Vec<DVec3>,
    /// Outward normals as long as the area of each face.
    areas: Vec<DVec3>,
}

impl Bulk {
    #[must_use]
    pub fn new(positions: &[[f32; 3]], triangles: &[[u32; 3]]) -> Self {
        let first = position_remap(positions);
        let place = |v: u32| Vec3::from(positions[v as usize]).as_dvec3();
        let mut parts = Sets::new(positions.len());
        let mut rims: HashMap<[u32; 2], Option<[u32; 2]>> = HashMap::with_capacity(triangles.len() * 2);
        let mut faces = Vec::with_capacity(triangles.len());
        for face in triangles {
            let [a, b, c] = face.map(|v| first[v as usize]);
            if a == b || b == c || c == a {
                continue;
            }
            for [u, v] in [[a, b], [b, c], [c, a]] {
                rims.entry([u.min(v), u.max(v)])
                    .and_modify(|edge| *edge = None)
                    .or_insert(Some([u, v]));
            }
            parts.join(a as usize, b as usize);
            parts.join(b as usize, c as usize);
            faces.push((a, [a, b, c].map(place)));
        }

        let mut rims: Vec<[u32; 2]> = rims.into_values().flatten().collect();
        rims.sort_unstable();
        let mut openings = Sets::new(positions.len());
        for &[u, v] in &rims {
            openings.join(u as usize, v as usize);
        }
        let mut lids: HashMap<usize, (DVec3, f64)> = HashMap::new();
        for &rim in &rims {
            let [u, v] = rim.map(place);
            let (sum, length) = lids.entry(openings.root(rim[0] as usize)).or_default();
            *sum += (u + v) * 0.5 * u.distance(v);
            *length += u.distance(v);
        }
        let skin = faces.len();
        for &[u, v] in &rims {
            let (sum, length) = lids[&openings.root(u as usize)];
            faces.push((u, [place(v), place(u), sum / length]));
        }

        let mut bulk = Self {
            places: Vec::with_capacity(faces.len()),
            areas: Vec::with_capacity(faces.len()),
        };
        // Of each part its volume, its area and that of its lids.
        let mut size: HashMap<usize, [f64; 3]> = HashMap::new();
        let parts: Vec<_> = faces.iter().map(|&(v, _)| parts.root(v as usize)).collect();
        let origins: HashMap<usize, DVec3> = parts
            .iter()
            .zip(&faces)
            .rev()
            .map(|(&part, (_, corners))| (part, corners[0]))
            .collect();
        for (k, (part, (_, [a, b, c]))) in parts.iter().zip(&faces).enumerate() {
            let (middle, area) = ((a + b + c) / 3.0, (b - a).cross(c - a) * 0.5);
            let size = size.entry(*part).or_default();
            size[0] += (middle - origins[part]).dot(area);
            size[1 + usize::from(k >= skin)] += area.length();
            bulk.places.push(middle);
            bulk.areas.push(area);
        }
        for (area, part) in bulk.areas.iter_mut().zip(&parts) {
            let [volume, skin, lids] = size[part];
            *area *= volume.signum() * (1.0 - lids / skin).max(0.0).powi(2);
        }
        bulk
    }

    /// The way that leads away from the figure at each point, longer the nearer it is.
    ///
    /// Inside the skin it still leads out, so a point a little below it makes no difference.
    #[must_use]
    pub fn away(&self, points: &[DVec3]) -> Vec<DVec3> {
        points
            .par_iter()
            .map(|&point| {
                self.places
                    .iter()
                    .zip(&self.areas)
                    .map(|(&place, &area)| area / place.distance_squared(point).max(NEAR_M * NEAR_M))
                    .sum()
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A box with outward faces, and without its lower one if `open`.
    fn cube(half: f32, open: bool) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
        let positions = (0..8_u8)
            .map(|k| [k & 1, k >> 1 & 1, k >> 2 & 1].map(|bit| if bit == 1 { half } else { -half }))
            .collect();
        let quads: [[u32; 4]; 6] = [
            [2, 6, 7, 3],
            [4, 5, 7, 6],
            [1, 0, 2, 3],
            [1, 3, 7, 5],
            [0, 4, 6, 2],
            [0, 1, 5, 4],
        ];
        let faces = quads[..if open { 5 } else { 6 }]
            .iter()
            .flat_map(|&[a, b, c, d]| [[a, b, c], [a, c, d]])
            .collect();
        (positions, faces)
    }

    #[test]
    fn it_leads_out_on_either_side_of_the_skin_whatever_the_winding() {
        for open in [false, true] {
            let (positions, faces) = cube(0.1, open);
            let turned: Vec<_> = faces.iter().map(|&[a, b, c]| [a, c, b]).collect();
            for faces in [faces, turned] {
                let bulk = Bulk::new(&positions, &faces);
                for x in [0.05, 0.095, 0.1, 0.105, 0.3] {
                    let [right, left] = [x, -x].map(|x| DVec3::new(x, 0.02, 0.01));
                    let away = bulk.away(&[right, left]);
                    assert!(away[0].normalize().x > 0.8, "{open} {x} {:?}", away[0]);
                    assert!(away[1].normalize().x < -0.8, "{open} {x} {:?}", away[1]);
                }
            }
        }
    }
}
