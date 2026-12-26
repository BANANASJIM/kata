//! Placement: map atlas landmarks onto target joints segment by segment; settle fitted segments under the skin.

use std::collections::{BTreeMap, BTreeSet};

use glam::{DMat3, DQuat, DVec3};
use serde::{Deserialize, Serialize};

use super::Layout;
use super::settle::{self, Samples, Skin};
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

#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct Transform {
    source: [[f64; 3]; 3],
    start: [f64; 3],
    target: [[f64; 3]; 3],
    end: [f64; 3],
    pub length: f64,
    pub reach: f64,
    pub size: f64,
    pub ends: Option<f64>,
    pub twist: f64,
    /// How far `pin` moved the segment off its axis landmarks.
    pub pin_offset: f64,
}

impl Transform {
    #[must_use]
    pub fn apply(&self, point: DVec3) -> DVec3 {
        self.apply_section(point, |_| [1.; 2])
    }

    pub(crate) fn rigid(&self, point: DVec3) -> DVec3 {
        let local = DMat3::from_cols_array_2d(&self.source).transpose() * (point - DVec3::from(self.start));
        DVec3::from(self.end) + DMat3::from_cols_array_2d(&self.target) * local
    }

    pub(crate) fn roll(&mut self, radians: f64) {
        let target = DMat3::from_cols_array_2d(&self.target);
        self.target = (target * DMat3::from_rotation_x(radians)).to_cols_array_2d();
    }

    pub(crate) fn apply_section(&self, point: DVec3, section: impl FnOnce(f64) -> [f64; 2]) -> DVec3 {
        let source = DMat3::from_cols_array_2d(&self.source);
        let mut local = source.transpose() * (point - DVec3::from(self.start));
        let axial = local.x;
        let [width, depth] = section(axial / self.length);
        // Pure profile edits leave all untouched stations bit-identical.
        #[allow(clippy::float_cmp)]
        if self.source == self.target
            && self.start == self.end
            && [self.length, self.size, self.twist] == [self.reach, 1., 0.]
        {
            return point + source * DVec3::new(0., local.y * (depth - 1.), local.z * (width - 1.));
        }
        local.y *= depth;
        local.z *= width;
        local *= self.size;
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
        self.shaft() * self.size * self.size
    }

    /// This transform followed by a turn and uniform scale about `centre` and a shift.
    #[must_use]
    pub fn similar(&self, centre: DVec3, scale: f64, turn: DQuat, shift: DVec3) -> Self {
        let target = DMat3::from_quat(turn) * DMat3::from_cols_array_2d(&self.target);
        let end = centre + scale * (turn * (DVec3::from(self.end) - centre)) + shift;
        Self {
            target: target.to_cols_array_2d(),
            end: end.to_array(),
            reach: self.reach * scale,
            size: self.size * scale,
            ..*self
        }
    }
}

pub struct Alignment {
    pub transforms: BTreeMap<String, Transform>,
    pub target: Landmarks,
    pub body: f64,
    /// How far each joint-ruled landmark settled from its joint.
    pub offsets: BTreeMap<String, f64>,
}

/// The skin the bones settle under and each segment's bone vertices in the source frame.
pub struct Under<'a> {
    pub skin: Skin<'a>,
    pub bones: BTreeMap<String, Vec<DVec3>>,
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

fn transverse(axis: DVec3, direction: DVec3) -> Option<DVec3> {
    // A vanishing squared sine loses the frame to rounding. Cross twice to re-orthogonalize.
    let normal = axis.cross(direction.try_normalize()?);
    (normal.length_squared() > f64::EPSILON).then(|| normal.normalize().cross(axis))
}

fn frame(landmarks: &Landmarks, segment: &Segment) -> Result<(DVec3, DMat3, f64), Error> {
    let start = point(landmarks, &segment.axis[0])?;
    let along = point(landmarks, &segment.axis[1])? - start;
    let e1 = along
        .try_normalize()
        .ok_or_else(|| Error(format!("segment {}: give distinct axis landmarks", segment.name)))?;
    let side = match &segment.side {
        Side::Direction(d) => DVec3::from(*d),
        Side::Pair([a, b]) => point(landmarks, a)? - point(landmarks, b)?,
    };
    let e2 = transverse(e1, side)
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
    let twist = if let Some([a, b]) = &segment.twist {
        let direction = |axis, marks| {
            transverse(axis, point(marks, a)? - point(marks, b)?).ok_or_else(|| {
                Error(format!(
                    "segment {}: twist landmarks must span a transverse direction in both source and target",
                    segment.name
                ))
            })
        };
        let u = rt * rs.transpose() * direction(rs.x_axis, source)?;
        let v = direction(rt.x_axis, target)?;
        u.cross(v).dot(rt.x_axis).atan2(u.dot(v))
    } else {
        0.0
    };
    if long {
        let cap = ends * ls;
        let (source_shaft, target_shaft) = (cap.mul_add(-2.0, ls), cap.mul_add(-2.0 * size, lt));
        if source_shaft <= 0.0 || target_shaft <= 0.0 {
            return Err(Error(format!(
                "long bone {}: its ends ({ends} of {ls:.4} m at body size {size:.4}) leave no shaft between joints \
                 {lt:.4} m apart (source shaft {source_shaft:.4} m, target shaft {target_shaft:.4} m)",
                segment.name
            )));
        }
    }
    let mut transform = Transform {
        source: rs.to_cols_array_2d(),
        start: p0.to_array(),
        target: rt.to_cols_array_2d(),
        end: q0.to_array(),
        length: ls,
        reach: if long { lt } else { ls * size },
        size,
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

/// Place segments in order, resolving landmark rules as soon as they can, and settle the fitted ones under
/// the skin.
///
/// The body size is the mean axis ratio of the `body.from` segments after any refit; it scales long-bone
/// ends, so placing repeats `body.passes` times. A refit rigid segment carries its axis landmarks; a solved
/// chain moves its joints.
pub fn align(layout: &Layout, joints: &Landmarks, under: &Under<'_>) -> Result<Alignment, Error> {
    let fit = &layout.fit;
    if fit.stride == 0 || fit.rounds == 0 {
        return Err(Error("fit.stride and fit.rounds must be positive".into()));
    }
    for name in fit.rigid.iter().chain(fit.chains.iter().flatten()) {
        if !layout.segments.iter().any(|s| &s.name == name) {
            return Err(Error(format!("fit names no segment {name}")));
        }
    }
    let mut size = None;
    let mut out = None;
    for _ in 0..layout.body.passes.max(1) {
        let mut target = Landmarks::new();
        for (key, rule) in &layout.rules {
            if let Rule::Joint(joint) = rule {
                let p = joints
                    .get(joint)
                    .ok_or_else(|| Error(format!("no joint {joint} for {key}; joints: {:?}", joints.keys())))?;
                target.insert(key.clone(), *p);
            }
        }
        let mut transforms = BTreeMap::new();
        // Landmarks a refit or chain has placed; a later refit takes them as targets and leaves them.
        let mut settled = BTreeSet::new();
        for segment in &layout.segments {
            if transforms.contains_key(&segment.name) {
                continue;
            }
            resolve(&layout.landmarks, &layout.rules, &mut target, &transforms)?;
            let placing = Placing { layout, under, size };
            if let Some(chain) = fit.chains.iter().find(|c| c.contains(&segment.name)) {
                settled.extend(placing.chain(chain, &mut target, &mut transforms)?);
                continue;
            }
            let mut t = segment_transform(&layout.landmarks, &target, segment, size, layout.ends)?;
            if fit.rigid.contains(&segment.name) {
                t = placing.rigid(segment, &t, &target)?;
                for name in &segment.axis {
                    if settled.insert(name.clone()) {
                        target.insert(name.clone(), t.apply(point(&layout.landmarks, name)?).to_array());
                    }
                }
            }
            transforms.insert(segment.name.clone(), t);
        }
        resolve(&layout.landmarks, &layout.rules, &mut target, &transforms)?;
        let ratios = layout
            .body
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
        out = Some((transforms, target, b));
    }
    let (transforms, target, body) = out.ok_or_else(|| Error("no pass ran".into()))?;
    let mut offsets = BTreeMap::new();
    for (key, rule) in &layout.rules {
        if let Rule::Joint(joint) = rule {
            offsets.insert(key.clone(), point(&target, key)?.distance(point(joints, joint)?));
        }
    }
    Ok(Alignment {
        transforms,
        target,
        body,
        offsets,
    })
}

struct Placing<'a> {
    layout: &'a Layout,
    under: &'a Under<'a>,
    size: Option<f64>,
}

impl Placing<'_> {
    fn segment(&self, name: &str) -> &Segment {
        self.layout
            .segments
            .iter()
            .find(|s| s.name == name)
            .expect("fit names were checked")
    }

    fn samples(&self, segments: &[&Segment]) -> Result<Samples, Error> {
        let mut samples = Samples::default();
        for (k, segment) in segments.iter().enumerate() {
            let clearance = self
                .layout
                .fit
                .clearance_m
                .get(&segment.name)
                .ok_or_else(|| Error(format!("fit.clearance_m has no {}", segment.name)))?;
            let points = self
                .under
                .bones
                .get(&segment.name)
                .ok_or_else(|| Error(format!("no bone vertices for {}", segment.name)))?;
            samples.add(points, k, *clearance);
        }
        Ok(samples)
    }

    fn rigid(&self, segment: &Segment, placed: &Transform, target: &Landmarks) -> Result<Transform, Error> {
        if segment.kind != Kind::Rigid {
            return Err(Error(format!("fit.rigid names {}, which is not rigid", segment.name)));
        }
        let source = &self.layout.landmarks;
        let targets = segment
            .axis
            .iter()
            .map(|n| Ok((point(source, n)?, point(target, n)?)))
            .collect::<Result<Vec<_>, Error>>()?;
        settle::rigid(
            placed,
            &targets,
            &self.samples(&[segment])?,
            &self.under.skin,
            &self.layout.fit,
        )
    }

    fn chain(
        &self,
        names: &[String],
        target: &mut Landmarks,
        transforms: &mut BTreeMap<String, Transform>,
    ) -> Result<Vec<String>, Error> {
        let segments: Vec<&Segment> = names.iter().map(|n| self.segment(n)).collect();
        for pair in segments.windows(2) {
            if pair[0].axis[1] != pair[1].axis[0] {
                return Err(Error(format!(
                    "chain {names:?}: {} does not start where {} ends",
                    pair[1].name, pair[0].name
                )));
            }
        }
        if let Some(s) = segments.iter().find(|s| s.kind != Kind::Long) {
            return Err(Error(format!("chain {names:?}: {} is not a long bone", s.name)));
        }
        let source = &self.layout.landmarks;
        let moving: Vec<&String> = segments.iter().map(|s| &s.axis[1]).collect();
        let initial = moving.iter().map(|n| point(target, n)).collect::<Result<Vec<_>, _>>()?;
        let place = |joints: &[DVec3], landmarks: &mut Landmarks| {
            for (name, joint) in moving.iter().zip(joints) {
                landmarks.insert((*name).clone(), joint.to_array());
            }
            segments
                .iter()
                .map(|s| segment_transform(source, landmarks, s, self.size, self.layout.ends))
                .collect::<Result<Vec<_>, _>>()
        };
        let solved = settle::chain(
            &initial,
            |joints| place(joints, &mut target.clone()),
            &self.samples(&segments)?,
            &self.under.skin,
            &self.layout.fit,
        )?;
        for (segment, t) in segments.iter().zip(place(&solved, target)?) {
            transforms.insert(segment.name.clone(), t);
        }
        Ok(moving.into_iter().cloned().collect())
    }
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
