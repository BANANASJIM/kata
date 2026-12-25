use glam::DVec3;
use kata_lib::mesh::boundary_loops;
use kata_model::Mesh;

use crate::{Error, input};

pub const SIDES: [(&str, f64); 2] = [("L", 1.), ("R", -1.)];
pub const MIN_CHAIN: usize = 3;

/// One eye's annotated boundary on the face, both chains running inner to outer.
pub struct Opening {
    pub side: &'static str,
    pub sign: f64,
    pub upper: Vec<usize>,
    pub lower: Vec<usize>,
    pub width: f64,
    pub spacing: f64,
}

impl Opening {
    /// The middle of the box around the opening.
    #[must_use]
    pub fn middle(&self, face: &Mesh) -> DVec3 {
        let [low, high] = kata_model::bounds(self.ring().iter().map(|&v| face.positions[v]));
        DVec3::from(low.map(f64::from)).midpoint(DVec3::from(high.map(f64::from)))
    }

    #[must_use]
    pub fn ring(&self) -> Vec<usize> {
        let inner = &self.lower[1..self.lower.len() - 1];
        self.upper.iter().chain(inner.iter().rev()).copied().collect()
    }
}

/// The rim vertex a landmark names. One placed on the surface by position lies between vertices, so the heaviest rim
/// corner of its triangle is taken.
fn vertex(face: &Mesh, loops: &[Vec<u32>], key: &str) -> Result<usize, Error> {
    let anchor = face.landmarks.get(key).ok_or_else(|| {
        let known: Vec<&str> = face.landmarks.keys().map(String::as_str).collect();
        input(format!(
            "missing head.face landmark {key}; set it with mesh.set_landmarks (landmarks: {})",
            known.join(", ")
        ))
    })?;
    face.indices[anchor.face as usize]
        .iter()
        .zip(anchor.barycentric)
        .filter(|&(v, weight)| weight > 0. && loops.iter().any(|ring| ring.contains(v)))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(&v, _)| v as usize)
        .ok_or_else(|| input(format!("landmark {key} is not on an open edge of head.face")))
}

/// Both openings of the face, found on its open boundary from the corner and chain landmarks.
pub fn openings(face: &Mesh) -> Result<Vec<Opening>, Error> {
    let loops = boundary_loops(&face.positions, &face.indices);
    let mut openings: Vec<_> = SIDES
        .iter()
        .map(|&(side, sign)| {
            let stem = format!("eye.{side}.");
            let (inner, outer) = (
                vertex(face, &loops, &format!("{stem}inner"))?,
                vertex(face, &loops, &format!("{stem}outer"))?,
            );
            let mut rings = loops
                .iter()
                .filter(|l| l.iter().any(|&v| v as usize == inner) && l.iter().any(|&v| v as usize == outer));
            let (Some(found), None) = (rings.next(), rings.next()) else {
                return Err(input(format!(
                    "expected the two {stem} corners on a single open head.face boundary"
                )));
            };
            if inner == outer {
                return Err(input(format!("{stem} corners are one vertex")));
            }
            let start = found.iter().position(|&v| v as usize == inner).expect("inner on loop");
            let ring: Vec<usize> = found
                .iter()
                .cycle()
                .skip(start)
                .take(found.len())
                .map(|&v| v as usize)
                .collect();
            let split = ring.iter().position(|&v| v == outer).expect("outer on loop");
            let mut upper = ring[..=split].to_vec();
            let mut lower: Vec<usize> = std::iter::once(inner)
                .chain(ring[split..].iter().rev().copied())
                .collect();
            let xs = ring.iter().map(|&v| f64::from(face.positions[v][0]));
            let width = xs.clone().fold(f64::NEG_INFINITY, f64::max) - xs.fold(f64::INFINITY, f64::min);
            if upper.len().min(lower.len()) < MIN_CHAIN || width <= 0. {
                return Err(input(format!(
                    "expected two nonempty lid arcs at {stem} with positive width"
                )));
            }
            let height = |chain: &[usize]| {
                chain.iter().map(|&v| f64::from(face.positions[v][1])).sum::<f64>() / chain.len() as f64
            };
            if height(&upper) < height(&lower) {
                std::mem::swap(&mut upper, &mut lower);
            }
            for (edge, ids) in [("upper", &upper), ("lower", &lower)] {
                let prefix = format!("{stem}{edge}.");
                for key in face.landmarks.keys().filter(|key| key.starts_with(&prefix)) {
                    if !ids.contains(&vertex(face, &loops, key)?) {
                        return Err(input(format!("check {stem}{edge} landmarks against the open boundary")));
                    }
                }
            }
            Ok(Opening {
                side,
                sign,
                upper,
                lower,
                width,
                spacing: 0.,
            })
        })
        .collect::<Result<_, Error>>()?;
    let spacing = openings[0].middle(face).x - openings[1].middle(face).x;
    if spacing <= 0. {
        return Err(input("expected eye.L on the positive-X side of eye.R"));
    }
    for o in &mut openings {
        o.spacing = spacing;
    }
    Ok(openings)
}
