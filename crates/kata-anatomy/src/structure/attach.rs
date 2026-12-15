//! Muscle attachment: find a muscle's origin and insertion on its bones, move them along or around their
//! bone, and carry the muscle through the aligned segments so its belly stretches along its path.

use glam::{DMat3, DQuat, DVec3};
use kata_lib::project::Projector;
use serde::{Deserialize, Serialize};

use super::align::Transform;
use crate::Error;

/// A move of one attachment: slide along its segment's axis and turn around it.
#[derive(Clone, Copy, Debug, Default, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields, default)]
pub struct Move {
    pub slide_m: f64,
    pub turn_deg: f64,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Muscle {
    /// Segments the muscle spans; their bones attach it and their transforms carry it.
    pub segments: Vec<String>,
    #[serde(default)]
    pub origin: Move,
    #[serde(default)]
    pub insertion: Move,
}

pub struct Bone<'a> {
    pub name: &'a str,
    pub segment: usize,
    pub surface: &'a Projector,
    /// The segment axis in the source frame, start then end.
    pub axis: (DVec3, DVec3),
}

/// Origin and insertion bones (indices into the bones given), the bone each vertex touches, and each
/// vertex's position along the path from origin (0) to insertion (1).
pub struct Ends {
    pub origin: usize,
    pub insertion: usize,
    pub touching: Vec<Option<usize>>,
    pub along: Vec<f64>,
}

#[allow(clippy::cast_possible_truncation)]
fn query(surface: &Projector, p: DVec3) -> (DVec3, f64) {
    let hit = surface.closest(p.as_vec3().to_array());
    (glam::Vec3::from(hit.point).as_dvec3(), f64::from(hit.distance))
}

fn principal(points: &[DVec3]) -> (DVec3, DVec3) {
    #[allow(clippy::cast_precision_loss)]
    let mean = points.iter().sum::<DVec3>() / points.len() as f64;
    let cov = points.iter().fold(DMat3::ZERO, |m, p| {
        let d = *p - mean;
        m + DMat3::from_cols(d * d.x, d * d.y, d * d.z)
    });
    let mut axis = DVec3::ONE.normalize();
    for _ in 0..64 {
        axis = (cov * axis).try_normalize().unwrap_or(DVec3::X);
    }
    (mean, axis)
}

/// Vertices within `touch` of a bone attach to the nearest. The two touched bones farthest apart along the
/// muscle's principal axis are its ends; the one listed first in `bones` is the origin.
pub fn find_ends(points: &[DVec3], bones: &[Bone<'_>], touch: f64) -> Result<Ends, Error> {
    let touching: Vec<Option<usize>> = points
        .iter()
        .map(|&p| {
            bones
                .iter()
                .enumerate()
                .map(|(i, b)| (i, query(b.surface, p).1))
                .min_by(|a, b| a.1.total_cmp(&b.1))
                .filter(|&(_, d)| d < touch)
                .map(|(i, _)| i)
        })
        .collect();
    let (mean, axis) = principal(points);
    let t: Vec<f64> = points.iter().map(|p| (*p - mean).dot(axis)).collect();
    let centre = |bone: usize| {
        let ts: Vec<f64> = touching
            .iter()
            .zip(&t)
            .filter(|(b, _)| **b == Some(bone))
            .map(|(_, &x)| x)
            .collect();
        #[allow(clippy::cast_precision_loss)]
        (!ts.is_empty()).then(|| ts.iter().sum::<f64>() / ts.len() as f64)
    };
    let centres: Vec<(usize, f64)> = (0..bones.len()).filter_map(|b| centre(b).map(|c| (b, c))).collect();
    let low = centres.iter().min_by(|a, b| a.1.total_cmp(&b.1));
    let high = centres.iter().max_by(|a, b| a.1.total_cmp(&b.1));
    let (Some(&low), Some(&high)) = (low, high) else {
        return Err(Error(format!("the muscle touches none of its bones within {touch} m")));
    };
    let ((origin, a), (insertion, b)) = if low.0 <= high.0 { (low, high) } else { (high, low) };
    let along = t
        .iter()
        .map(|&x| {
            if (b - a).abs() > 0.0 {
                ((x - a) / (b - a)).clamp(0.0, 1.0)
            } else {
                0.0
            }
        })
        .collect();
    Ok(Ends {
        origin,
        insertion,
        touching,
        along,
    })
}

/// Move the origin and insertion along and around their segment axis.
///
/// Touching vertices are re-seated on the bone at their former offset; each end's mean shift spreads over
/// the belly by position along the path, so the muscle re-routes and re-stretches. Slides clamp to `limit`.
#[must_use]
pub fn move_ends(points: &[DVec3], ends: &Ends, bones: &[Bone<'_>], moves: [Move; 2], limit: f64) -> Vec<DVec3> {
    let mut out = points.to_vec();
    let mut shifts = [DVec3::ZERO; 2];
    let mut seated = Vec::new();
    for (k, (bone, step)) in [ends.origin, ends.insertion].into_iter().zip(moves).enumerate() {
        if step == Move::default() {
            continue;
        }
        let b = &bones[bone];
        let axis = (b.axis.1 - b.axis.0).normalize();
        let turn = DQuat::from_axis_angle(axis, step.turn_deg.to_radians());
        let slide = step.slide_m.clamp(-limit, limit) * axis;
        let mut total = DVec3::ZERO;
        let mut count = 0.0;
        for (i, p) in points.iter().enumerate() {
            if ends.touching[i] != Some(bone) {
                continue;
            }
            let goal = b.axis.0 + turn * (*p - b.axis.0) + slide;
            let offset = *p - query(b.surface, *p).0;
            let placed = query(b.surface, goal).0 + offset;
            total += placed - *p;
            count += 1.0;
            seated.push((i, placed));
        }
        shifts[k] = total / count;
    }
    for (p, &t) in out.iter_mut().zip(&ends.along) {
        *p += (1.0 - t) * shifts[0] + t * shifts[1];
    }
    for (i, placed) in seated {
        out[i] = placed;
    }
    out
}

/// Per-vertex weights over `segments` (count), falling by e over `falloff` metres beyond the nearest bone.
#[must_use]
pub fn weights(points: &[DVec3], bones: &[Bone<'_>], segments: usize, falloff: f64) -> Vec<Vec<f64>> {
    points
        .iter()
        .map(|&p| {
            let mut nearest = vec![f64::INFINITY; segments];
            for b in bones {
                nearest[b.segment] = nearest[b.segment].min(query(b.surface, p).1);
            }
            let low = nearest.iter().copied().fold(f64::INFINITY, f64::min);
            let w: Vec<f64> = nearest.iter().map(|d| (-(d - low) / falloff).exp()).collect();
            let sum: f64 = w.iter().sum();
            w.into_iter().map(|x| x / sum).collect()
        })
        .collect()
}

/// Blend the segments' transforms of each point by its weights.
#[must_use]
pub fn carry(points: &[DVec3], weights: &[Vec<f64>], transforms: &[&Transform]) -> Vec<DVec3> {
    points
        .iter()
        .zip(weights)
        .map(|(&p, w)| transforms.iter().zip(w).map(|(t, &x)| x * t.apply(p)).sum())
        .collect()
}
