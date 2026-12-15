//! Muscle attachment: find the two bones a muscle attaches to, move its attachments along or around their
//! bone, and carry the muscle through the aligned segments so its belly stretches along its path.

use std::collections::BTreeMap;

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

impl Move {
    /// This move with its slide clamped to `limit`.
    #[must_use]
    pub const fn limited(self, limit: f64) -> Self {
        Self {
            slide_m: self.slide_m.clamp(-limit, limit),
            ..self
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Muscle {
    /// Segments the muscle spans; their bones attach it and their transforms carry it.
    pub segments: Vec<String>,
    /// The two bone parts it attaches to; their contacts then follow only their own segment.
    #[serde(default)]
    pub attachment_bones: Option<[String; 2]>,
    /// Radial factor of the belly at mid-path, tapering to one at both attachments.
    #[serde(default)]
    pub belly_scale: Option<f64>,
    /// Attachment moves, keyed by the attachment's bone part.
    #[serde(default)]
    pub moves: BTreeMap<String, Move>,
}

pub struct Bone<'a> {
    pub name: &'a str,
    pub segment: usize,
    pub surface: &'a Projector,
    /// The segment axis in the source frame, start then end.
    pub axis: (DVec3, DVec3),
}

/// The two attachment bones (indices into the bones given, lower first; equal when only one is touched), the
/// bone each vertex touches, and each vertex's position along the path between them (0 to 1).
pub struct Ends {
    pub bones: [usize; 2],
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

/// The two touched bones farthest apart along the muscle's principal axis.
fn extremes(points: &[DVec3], touching: &[Option<usize>], count: usize, touch: f64) -> Result<[usize; 2], Error> {
    let (mean, axis) = principal(points);
    let centres: Vec<(usize, f64)> = (0..count)
        .filter_map(|bone| {
            let ts: Vec<f64> = points
                .iter()
                .zip(touching)
                .filter(|(_, b)| **b == Some(bone))
                .map(|(p, _)| (*p - mean).dot(axis))
                .collect();
            #[allow(clippy::cast_precision_loss)]
            (!ts.is_empty()).then(|| (bone, ts.iter().sum::<f64>() / ts.len() as f64))
        })
        .collect();
    let low = centres.iter().min_by(|a, b| a.1.total_cmp(&b.1));
    let high = centres.iter().max_by(|a, b| a.1.total_cmp(&b.1));
    match (low, high) {
        (Some(low), Some(high)) => Ok([low.0, high.0]),
        _ => Err(Error(format!("the muscle touches none of its bones within {touch} m"))),
    }
}

fn named(names: &[String; 2], bones: &[Bone<'_>], touching: &[Option<usize>], touch: f64) -> Result<[usize; 2], Error> {
    if names[0] == names[1] {
        return Err(Error(format!("attachment_bones names {} twice", names[0])));
    }
    let all: Vec<&str> = bones.iter().map(|b| b.name).collect();
    let locate = |name: &String| {
        let bone = bones
            .iter()
            .position(|b| b.name == name)
            .ok_or_else(|| Error(format!("attachment bone {name} is not a bone of its segments: {all:?}")))?;
        if touching.contains(&Some(bone)) {
            Ok(bone)
        } else {
            Err(Error(format!(
                "attachment bone {name} does not touch the muscle within {touch} m"
            )))
        }
    };
    Ok([locate(&names[0])?, locate(&names[1])?])
}

/// Start, direction and length of the line between the centres of two bones' contacts.
fn centre_line(points: &[DVec3], touching: &[Option<usize>], [a, b]: [usize; 2]) -> Result<(DVec3, DVec3, f64), Error> {
    let centre = |bone| {
        let near: Vec<DVec3> = points
            .iter()
            .zip(touching)
            .filter(|(_, t)| **t == Some(bone))
            .map(|(p, _)| *p)
            .collect();
        #[allow(clippy::cast_precision_loss)]
        let mean = near.iter().sum::<DVec3>() / near.len() as f64;
        mean
    };
    let start = centre(a);
    let delta = centre(b) - start;
    let direction = delta
        .try_normalize()
        .ok_or_else(|| Error("the contacts of the two attachment bones share a centre".into()))?;
    Ok((start, direction, delta.length()))
}

/// Vertices within `touch` of a bone attach to the nearest. The ends are the `names` bones if given, else the
/// two touched bones farthest apart along the muscle.
pub fn find_ends(points: &[DVec3], bones: &[Bone<'_>], touch: f64, names: Option<&[String; 2]>) -> Result<Ends, Error> {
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
    let mut ends = match names {
        Some(names) => named(names, bones, &touching, touch)?,
        None => extremes(points, &touching, bones.len(), touch)?,
    };
    ends.sort_unstable();
    let along = if ends[0] == ends[1] {
        vec![0.0; points.len()]
    } else {
        let (start, direction, length) = centre_line(points, &touching, ends)?;
        points
            .iter()
            .zip(&touching)
            .map(|(&p, &t)| match t {
                Some(b) if b == ends[0] => 0.0,
                Some(b) if b == ends[1] => 1.0,
                _ => ((p - start).dot(direction) / length).clamp(0.0, 1.0),
            })
            .collect()
    };
    Ok(Ends {
        bones: ends,
        touching,
        along,
    })
}

impl Ends {
    /// Make the attachment contacts follow only their own bone's segment.
    pub fn pin(&self, bones: &[Bone<'_>], weights: &mut [Vec<f64>]) {
        for (w, &t) in weights.iter_mut().zip(&self.touching) {
            if let Some(b) = t
                && self.bones.contains(&b)
            {
                w.fill(0.0);
                w[bones[b].segment] = 1.0;
            }
        }
    }
}

/// Move each end (`moves` in the order of `ends.bones`) along and around its segment axis.
///
/// Touching vertices are re-seated on the bone at their former offset; each end's mean shift spreads over
/// the belly by position along the path, so the muscle re-routes and re-stretches.
#[must_use]
pub fn move_ends(points: &[DVec3], ends: &Ends, bones: &[Bone<'_>], moves: [Move; 2]) -> Vec<DVec3> {
    let mut out = points.to_vec();
    let mut shifts = [DVec3::ZERO; 2];
    let mut seated = Vec::new();
    for (k, (bone, step)) in ends.bones.into_iter().zip(moves).enumerate() {
        if step == Move::default() {
            continue;
        }
        let b = &bones[bone];
        let axis = (b.axis.1 - b.axis.0).normalize();
        let turn = DQuat::from_axis_angle(axis, step.turn_deg.to_radians());
        let slide = step.slide_m * axis;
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

/// Scale the belly's distance from the line between the attachments by `scale` at mid-path, tapering to one at
/// both ends. Vertices touching a bone stay put.
pub fn shape_belly(points: &mut [DVec3], ends: &Ends, scale: f64) -> Result<(), Error> {
    if scale <= 0.0 {
        return Err(Error(format!("belly_scale {scale} is not positive")));
    }
    if ends.bones[0] == ends.bones[1] {
        return Err(Error(
            "belly_scale needs two attachment bones; the muscle touches one".into(),
        ));
    }
    let (start, direction, length) = centre_line(points, &ends.touching, ends.bones)?;
    for (p, contact) in points.iter_mut().zip(&ends.touching) {
        if contact.is_none() {
            let t = ((*p - start).dot(direction) / length).clamp(0.0, 1.0);
            let radial = (*p - start).reject_from_normalized(direction);
            *p += radial * (scale - 1.0) * (4.0 * t * (1.0 - t));
        }
    }
    Ok(())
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
