//! Joint alignment: map an atlas skeleton's landmarks onto a target's joints, segment by segment.

use std::collections::BTreeMap;

use glam::{DMat3, DQuat, DVec3};
use serde::{Deserialize, Serialize};

use crate::Error;

pub type Landmarks = BTreeMap<String, [f64; 3]>;

#[derive(Clone, Copy, Debug, Deserialize, Serialize, PartialEq, Eq)]
#[serde(rename_all = "snake_case")]
pub enum Kind {
    Rigid,
    Long,
}

/// The second axis: a fixed direction or the difference of two landmarks.
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(untagged)]
pub enum Side {
    Direction([f64; 3]),
    Pair([String; 2]),
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Segment {
    pub name: String,
    pub axis: [String; 2],
    pub side: Side,
    pub kind: Kind,
    /// Rigid only: scale across the axis by the body size instead of the axis ratio.
    #[serde(default)]
    pub body_cross: bool,
    #[serde(default)]
    pub twist: Option<[String; 2]>,
    #[serde(default)]
    pub pin: Option<String>,
    /// Bone parts this segment carries rigidly.
    pub parts: Vec<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields, rename_all = "snake_case")]
pub enum Rule {
    Joint(String),
    Carry(String),
    Similar([String; 2]),
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Body {
    pub from: Vec<String>,
    pub passes: usize,
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Transform {
    source: [[f64; 3]; 3],
    start: [f64; 3],
    target: [[f64; 3]; 3],
    end: [f64; 3],
    pub length: f64,
    pub reach: f64,
    pub size: f64,
    pub cross: f64,
    pub ends: Option<f64>,
    pub twist: f64,
    /// How far `pin` moved the segment off its axis landmarks.
    pub pin_offset: f64,
}

impl Transform {
    #[must_use]
    pub fn apply(&self, point: DVec3) -> DVec3 {
        let source = DMat3::from_cols_array_2d(&self.source);
        let mut local = source.transpose() * (point - DVec3::from(self.start));
        let axial = local.x;
        local *= DVec3::new(self.size, self.cross, self.cross);
        if let Some(fraction) = self.ends {
            let cap = fraction * self.length;
            local.x = if axial < cap {
                axial * self.size
            } else if axial > self.length - cap {
                (self.length - axial).mul_add(-self.size, self.reach)
            } else {
                (axial - cap).mul_add(self.shaft(), cap * self.size)
            };
        }
        if self.twist != 0.0 {
            let t = (local.x / self.reach).clamp(0.0, 1.0);
            local = DQuat::from_axis_angle(DVec3::X, self.twist * t) * local;
        }
        DVec3::from(self.end) + DMat3::from_cols_array_2d(&self.target) * local
    }

    /// Length factor of the stretched part: a long bone's shaft, else the axial scale.
    #[must_use]
    pub fn shaft(&self) -> f64 {
        self.ends.map_or(self.size, |fraction| {
            let cap = fraction * self.length;
            2.0f64.mul_add(-cap * self.size, self.reach) / 2.0f64.mul_add(-cap, self.length)
        })
    }

    /// Volume factor of the stretched part.
    #[must_use]
    pub fn volume(&self) -> f64 {
        self.shaft() * self.cross * self.cross
    }
}

pub struct Alignment {
    pub transforms: BTreeMap<String, Transform>,
    pub target: Landmarks,
    pub body: f64,
}

fn point(landmarks: &Landmarks, name: &str) -> Result<DVec3, Error> {
    if let Some(names) = name.strip_prefix("mid:") {
        let points = names
            .split(',')
            .map(|n| point(landmarks, n))
            .collect::<Result<Vec<_>, _>>()?;
        #[allow(clippy::cast_precision_loss)]
        return Ok(points.iter().sum::<DVec3>() / points.len() as f64);
    }
    landmarks
        .get(name)
        .map(|&p| DVec3::from(p))
        .ok_or_else(|| Error(format!("no landmark {name}; landmarks: {:?}", landmarks.keys())))
}

/// A landmark, or the midpoint of `mid:a,b`.
pub fn landmark(landmarks: &Landmarks, name: &str) -> Result<DVec3, Error> {
    point(landmarks, name)
}

fn frame(landmarks: &Landmarks, segment: &Segment) -> Result<(DVec3, DMat3, f64), Error> {
    let start = point(landmarks, &segment.axis[0])?;
    let along = point(landmarks, &segment.axis[1])? - start;
    let e1 = along.normalize();
    let side = match &segment.side {
        Side::Direction(d) => DVec3::from(*d),
        Side::Pair([a, b]) => point(landmarks, a)? - point(landmarks, b)?,
    };
    let e2 = side
        .reject_from_normalized(e1)
        .try_normalize()
        .ok_or_else(|| Error(format!("segment {}: its side is parallel to its axis", segment.name)))?;
    Ok((start, DMat3::from_cols(e1, e2, e1.cross(e2)), along.length()))
}

/// Map one segment's source landmarks onto the target's. `body` is the body size; `ends` is the fraction
/// of a long bone kept unstretched at each end.
pub fn segment_transform(
    source: &Landmarks,
    target: &Landmarks,
    segment: &Segment,
    body: Option<f64>,
    ends: f64,
) -> Result<Transform, Error> {
    let (p0, rs, ls) = frame(source, segment)?;
    let (q0, rt, lt) = frame(target, segment)?;
    let ratio = lt / ls;
    let long = segment.kind == Kind::Long;
    let size = if long { body.unwrap_or(ratio) } else { ratio };
    let cross = match body {
        Some(b) if long || segment.body_cross => b,
        _ => size,
    };
    let twist = if let Some([a, b]) = &segment.twist {
        let mapped = rt * rs.transpose() * (point(source, a)? - point(source, b)?);
        let wanted = point(target, a)? - point(target, b)?;
        let e1 = rt.x_axis;
        let (u, v) = (mapped.reject_from_normalized(e1), wanted.reject_from_normalized(e1));
        u.cross(v).dot(e1).atan2(u.dot(v))
    } else {
        0.0
    };
    let mut transform = Transform {
        source: rs.to_cols_array_2d(),
        start: p0.to_array(),
        target: rt.to_cols_array_2d(),
        end: q0.to_array(),
        length: ls,
        reach: if long { lt } else { ls * size },
        size,
        cross,
        ends: long.then_some(ends),
        twist,
        pin_offset: 0.0,
    };
    if let Some(pin) = &segment.pin {
        let offset = point(target, pin)? - transform.apply(point(source, pin)?);
        transform.end = (q0 + offset).to_array();
        transform.pin_offset = offset.length();
    }
    Ok(transform)
}

fn similar(source: &Landmarks, target: &Landmarks, key: &str, [a, b]: &[String; 2]) -> Result<DVec3, Error> {
    let (sa, ta) = (point(source, a)?, point(target, a)?);
    let (u, w) = (point(source, b)? - sa, point(target, b)? - ta);
    let rotation = DQuat::from_rotation_arc(u.normalize(), w.normalize());
    Ok(ta + w.length() / u.length() * (rotation * (point(source, key)? - sa)))
}

/// Place segments in order, resolving landmark rules as soon as they can.
///
/// The body size is the mean axis ratio of the `body.from` segments; it scales long-bone ends and
/// `body_cross` segments, so placing repeats `body.passes` times. `ends` is the fraction of a long bone
/// kept unstretched at each end.
pub fn align(
    source: &Landmarks,
    joints: &Landmarks,
    segments: &[Segment],
    rules: &BTreeMap<String, Rule>,
    body: &Body,
    ends: f64,
) -> Result<Alignment, Error> {
    let mut size = None;
    let mut out = None;
    for _ in 0..body.passes.max(1) {
        let mut target = Landmarks::new();
        for (key, rule) in rules {
            if let Rule::Joint(joint) = rule {
                let p = joints
                    .get(joint)
                    .ok_or_else(|| Error(format!("no joint {joint} for {key}; joints: {:?}", joints.keys())))?;
                target.insert(key.clone(), *p);
            }
        }
        let mut transforms = BTreeMap::new();
        for segment in segments {
            resolve(source, rules, &mut target, &transforms)?;
            transforms.insert(
                segment.name.clone(),
                segment_transform(source, &target, segment, size, ends)?,
            );
        }
        resolve(source, rules, &mut target, &transforms)?;
        let ratios = body
            .from
            .iter()
            .map(|s| {
                transforms
                    .get(s)
                    .map(|t: &Transform| t.reach / t.length)
                    .ok_or_else(|| Error(format!("body.from names no segment {s}")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        #[allow(clippy::cast_precision_loss)]
        let b = ratios.iter().sum::<f64>() / ratios.len() as f64;
        size = Some(b);
        out = Some(Alignment {
            transforms,
            target,
            body: b,
        });
    }
    out.ok_or_else(|| Error("no pass ran".into()))
}

fn resolve(
    source: &Landmarks,
    rules: &BTreeMap<String, Rule>,
    target: &mut Landmarks,
    transforms: &BTreeMap<String, Transform>,
) -> Result<(), Error> {
    // A landmark can unlock another, so repeat until nothing new resolves.
    let mut grew = true;
    while grew {
        grew = false;
        for (key, rule) in rules {
            if target.contains_key(key) {
                continue;
            }
            let placed = match rule {
                Rule::Carry(segment) => match transforms.get(segment) {
                    Some(t) => Some(t.apply(point(source, key)?)),
                    None => None,
                },
                Rule::Similar(pair) if pair.iter().all(|n| target.contains_key(n)) => {
                    Some(similar(source, target, key, pair)?)
                }
                _ => None,
            };
            if let Some(p) = placed {
                target.insert(key.clone(), p.to_array());
                grew = true;
            }
        }
    }
    Ok(())
}

/// Largest distance, over unpinned segments whose axis uses a landmark, between where the segment puts it
/// and its target, in metres.
pub fn joint_errors(
    alignment: &Alignment,
    source: &Landmarks,
    segments: &[Segment],
) -> Result<BTreeMap<String, f64>, Error> {
    let mut out = BTreeMap::new();
    for segment in segments.iter().filter(|s| s.pin.is_none()) {
        for key in &segment.axis {
            if let Some(&target) = alignment.target.get(key) {
                let placed = alignment.transforms[&segment.name].apply(point(source, key)?);
                let d = placed.distance(DVec3::from(target));
                let entry = out.entry(key.clone()).or_insert(0.0f64);
                *entry = entry.max(d);
            }
        }
    }
    Ok(out)
}
