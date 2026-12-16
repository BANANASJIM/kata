#![allow(clippy::cast_precision_loss)]
use std::collections::BTreeMap;

use glam::{Quat, Vec3};
use kata_check::{POSES_SCHEMA, PoseSet};
use kata_kernel::{Pose, Turn};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::pick;
use crate::Error;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Turntable {
    pub frames: u32,
    pub degrees: f32,
    pub start: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PoseDefaults {
    pub between: u32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SweepDefaults {
    pub frames: u32,
    pub from: f32,
    pub to: f32,
}

pub struct Bundled<'a> {
    pub hold: f32,
    pub fps: u32,
    pub turntable: &'a Turntable,
    pub poses: &'a PoseDefaults,
    pub sweep: &'a SweepDefaults,
}

#[derive(Debug, Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
pub enum Sequence {
    Head(super::Orbit),
    Turntable(TurntableIn),
    Poses(PosesIn),
    Sweep(SweepIn),
    Frames(Vec<FrameIn>),
    Still(StillIn),
}

#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TurntableIn {
    pub frames: Option<u32>,
    pub degrees: Option<f32>,
    pub start: Option<f32>,
    pub pose: Option<Pose>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PosesIn {
    pub set: PoseSet,
    #[serde(default)]
    pub between: Option<u32>,
    #[serde(default)]
    pub hold: Option<f32>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MorphRef {
    pub part: String,
    pub morph: String,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct SweepIn {
    pub expression: Option<String>,
    pub morph: Option<MorphRef>,
    pub from: Option<f32>,
    pub to: Option<f32>,
    pub frames: Option<u32>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct FrameIn {
    pub hold: Option<f32>,
    pub label: Option<String>,
    pub pose: Option<Pose>,
    pub direction: Option<Vec<f32>>,
    pub up: Option<[f32; 3]>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct StillIn {
    pub pose: Option<Pose>,
    pub hold: Option<f32>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Frame {
    pub index: usize,
    pub hold: u32,
    #[serde(skip)]
    pub seconds: Option<f32>,
    #[serde(skip)]
    pub pose: Option<Pose>,
    #[serde(skip)]
    pub angle: f32,
    #[serde(skip)]
    pub padding: f32,
    #[serde(skip)]
    pub direction: Option<[f32; 3]>,
    #[serde(skip)]
    pub up: Option<[f32; 3]>,
    pub label: String,
    pub values: Map<String, Value>,
}

pub struct Resolved {
    pub frames: Vec<Frame>,
    pub orbits: bool,
    pub sequence: Value,
}

fn ratio(index: u32, count: u32) -> f32 {
    if count < 2 {
        0.0
    } else {
        index as f32 / (count - 1) as f32
    }
}

impl Sequence {
    pub fn resolve(&self, bundled: &Bundled, defaults: &mut Vec<String>) -> Result<Resolved, Error> {
        let (mut frames, orbits, sequence) = match self {
            Self::Head(orbit) => orbit.frames()?,
            Self::Turntable(input) => turntable(input, bundled.turntable, defaults),
            Self::Poses(input) => poses(input, bundled, defaults)?,
            Self::Sweep(input) => sweep(input, bundled.sweep, defaults)?,
            Self::Frames(input) => frames(input, bundled.hold, defaults)?,
            Self::Still(input) => (
                vec![Frame {
                    pose: input.pose.clone(),
                    seconds: Some(pick(input.hold, bundled.hold, "still.hold", defaults)),
                    label: input
                        .pose
                        .as_ref()
                        .map_or_else(|| "still".into(), |pose| pose.name.clone()),
                    ..Frame::default()
                }],
                false,
                json!({"still": {"pose": input.pose}}),
            ),
        };
        if frames.is_empty() {
            return Err(Error::Input(
                "the sequence has no frames; give a turntable, a pose set with poses, a sweep with frames > 0, or a non-empty frames list".into(),
            ));
        }
        let mut index = 0;
        for frame in &mut frames {
            frame.hold = frame.seconds.map_or(1, |seconds| held(seconds, bundled.fps));
            frame.index = index;
            index += frame.hold as usize;
        }
        Ok(Resolved {
            frames,
            orbits,
            sequence,
        })
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn held(seconds: f32, fps: u32) -> u32 {
    (seconds * fps as f32).round().max(1.0) as u32
}

fn turntable(input: &TurntableIn, bundled: &Turntable, defaults: &mut Vec<String>) -> (Vec<Frame>, bool, Value) {
    let count = pick(input.frames, bundled.frames, "turntable.frames", defaults);
    let degrees = pick(input.degrees, bundled.degrees, "turntable.degrees", defaults);
    let start = pick(input.start, bundled.start, "turntable.start", defaults);
    let frames = (0..count)
        .map(|index| {
            let angle = degrees.mul_add(index as f32 / count as f32, start);
            Frame {
                pose: input.pose.clone(),
                angle,
                label: format!("{angle:.0} deg"),
                values: Map::from_iter([("angle".to_owned(), json!(angle))]),
                ..Frame::default()
            }
        })
        .collect();
    let value = json!({"turntable": {"frames": count, "degrees": degrees, "start": start, "pose": input.pose}});
    (frames, true, value)
}

fn poses(input: &PosesIn, bundled: &Bundled, defaults: &mut Vec<String>) -> Result<(Vec<Frame>, bool, Value), Error> {
    if input.set.schema != POSES_SCHEMA {
        return Err(Error::Input(format!(
            "pose set schema is {}; this Kata reads schema {POSES_SCHEMA}",
            input.set.schema
        )));
    }
    let between = pick(input.between, bundled.poses.between, "poses.between", defaults);
    let hold = pick(input.hold, bundled.hold, "poses.hold", defaults);
    let keys = &input.set.poses;
    let mut frames = Vec::new();
    for (index, pose) in keys.iter().enumerate() {
        frames.push(Frame {
            pose: Some(pose.clone()),
            seconds: Some(hold),
            label: pose.name.clone(),
            values: Map::from_iter([("pose".to_owned(), json!(pose.name))]),
            ..Frame::default()
        });
        let Some(next) = keys.get(index + 1).filter(|_| between > 0) else {
            continue;
        };
        for step in 1..=between {
            let amount = step as f32 / (between + 1) as f32;
            let mixed = lerp(pose, next, amount);
            frames.push(Frame {
                label: format!("{} {amount:.2}", mixed.name),
                values: Map::from_iter([
                    ("from".to_owned(), json!(pose.name)),
                    ("to".to_owned(), json!(next.name)),
                    ("t".to_owned(), json!(amount)),
                ]),
                pose: Some(mixed),
                ..Frame::default()
            });
        }
    }
    let value = json!({"poses": {"names": keys.iter().map(|pose| &pose.name).collect::<Vec<_>>(), "between": between, "hold": hold}});
    Ok((frames, false, value))
}

fn sweep(
    input: &SweepIn,
    bundled: &SweepDefaults,
    defaults: &mut Vec<String>,
) -> Result<(Vec<Frame>, bool, Value), Error> {
    let (key, name) = match (&input.expression, &input.morph) {
        (Some(name), None) => ("expression", name.clone()),
        (None, Some(morph)) => ("morph", format!("{}:{}", morph.part, morph.morph)),
        _ => {
            return Err(Error::Input(
                "a sweep takes exactly one of expression: NAME or morph: {part, morph}".into(),
            ));
        }
    };
    let count = pick(input.frames, bundled.frames, "sweep.frames", defaults);
    let from = pick(input.from, bundled.from, "sweep.from", defaults);
    let to = pick(input.to, bundled.to, "sweep.to", defaults);
    let frames = (0..count)
        .map(|index| {
            let weight = (to - from).mul_add(ratio(index, count), from);
            let pose = input.morph.as_ref().map_or_else(
                || json!({"name": name, "expressions": {&name: weight}}),
                |morph| json!({"name": name, "morphs": [{"part": morph.part, "morph": morph.morph, "weight": weight}]}),
            );
            Ok(Frame {
                pose: Some(serde_json::from_value(pose).map_err(|error| Error::Input(format!("sweep: {error}")))?),
                label: format!("{name} {weight:.2}"),
                values: Map::from_iter([("weight".to_owned(), json!(weight))]),
                ..Frame::default()
            })
        })
        .collect::<Result<_, Error>>()?;
    let value = json!({"sweep": {key: name, "from": from, "to": to, "frames": count}});
    Ok((frames, false, value))
}

fn frames(input: &[FrameIn], hold: f32, defaults: &mut Vec<String>) -> Result<(Vec<Frame>, bool, Value), Error> {
    let frames = input
        .iter()
        .enumerate()
        .map(|(index, frame)| {
            let seen = frame.direction.as_deref().map(crate::core::view::sight).transpose()?;
            Ok(Frame {
                seconds: Some(pick(frame.hold, hold, &format!("frames[{index}].hold"), defaults)),
                pose: frame.pose.clone(),
                direction: seen.map(|(direction, _)| direction),
                up: frame.up.or_else(|| seen.and_then(|(_, up)| up)),
                label: frame.label.clone().unwrap_or_else(|| index.to_string()),
                values: Map::new(),
                ..Frame::default()
            })
        })
        .collect::<Result<_, Error>>()?;
    Ok((frames, false, json!({"frames": input.len()})))
}

fn lerp(from: &Pose, to: &Pose, amount: f32) -> Pose {
    let turns = |from: &BTreeMap<String, Turn>, to: &BTreeMap<String, Turn>| {
        from.keys()
            .chain(to.keys())
            .map(|name| (name.clone(), mix(from.get(name), to.get(name), amount)))
            .collect()
    };
    let expressions = from
        .expressions
        .keys()
        .chain(to.expressions.keys())
        .map(|name| {
            let weight = |pose: &Pose| pose.expressions.get(name).copied().unwrap_or(0.0);
            (name.clone(), (weight(to) - weight(from)).mul_add(amount, weight(from)))
        })
        .collect();
    let mut morphs = from.morphs.clone();
    for bind in &to.morphs {
        if !morphs
            .iter()
            .any(|known| known.part == bind.part && known.morph == bind.morph)
        {
            morphs.push(kata_model::MorphBind {
                weight: 0.0,
                ..bind.clone()
            });
        }
    }
    for bind in &mut morphs {
        let target = to
            .morphs
            .iter()
            .find(|other| other.part == bind.part && other.morph == bind.morph)
            .map_or(0.0, |other| other.weight);
        bind.weight = (target - bind.weight).mul_add(amount, bind.weight);
    }
    Pose {
        name: format!("{}>{}", from.name, to.name),
        bones: turns(&from.bones, &to.bones),
        joints: turns(&from.joints, &to.joints),
        expressions,
        morphs,
    }
}

fn mix(from: Option<&Turn>, to: Option<&Turn>, amount: f32) -> Turn {
    let identity = |other: &Turn| Turn {
        axis: other.axis,
        degrees: 0.0,
    };
    let (a, b) = match (from, to) {
        (Some(a), Some(b)) => (*a, *b),
        (Some(a), None) => (*a, identity(a)),
        (None, Some(b)) => (identity(b), *b),
        (None, None) => unreachable!("a turn is named by one side"),
    };
    let quaternion =
        |turn: Turn| Quat::from_axis_angle(Vec3::from(turn.axis).normalize_or_zero(), turn.degrees.to_radians());
    let mixed = quaternion(a).slerp(quaternion(b), amount);
    let (axis, radians) = if mixed.w < 0.0 { -mixed } else { mixed }.to_axis_angle();
    Turn {
        axis: axis.to_array(),
        degrees: radians.to_degrees(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const X: [f32; 3] = [1.0, 0.0, 0.0];
    const Y: [f32; 3] = [0.0, 1.0, 0.0];

    fn turn(axis: [f32; 3], degrees: f32) -> Turn {
        Turn { axis, degrees }
    }

    fn quat(turn: &Turn) -> Quat {
        Quat::from_axis_angle(Vec3::from(turn.axis), turn.degrees.to_radians())
    }

    fn close(a: &Turn, b: Quat) {
        assert!(quat(a).dot(b).abs() > 1.0 - 1e-5, "{a:?} is not {b:?}");
    }

    #[test]
    fn a_shared_axis_mixes_by_degrees_and_takes_the_short_way() {
        let half = mix(Some(&turn(X, 0.0)), Some(&turn(X, 90.0)), 0.5);
        assert!((half.degrees - 45.0).abs() < 1e-3 && half.axis == X, "{half:?}");
        let across = mix(Some(&turn(X, 350.0)), Some(&turn(X, 10.0)), 0.25);
        close(&across, Quat::from_axis_angle(Vec3::from(X), (-5.0_f32).to_radians()));
    }

    #[test]
    fn different_axes_follow_the_reference_slerp() {
        let (a, b) = (turn(X, 60.0), turn(Y, 90.0));
        for amount in [0.25, 0.5, 0.9] {
            close(&mix(Some(&a), Some(&b), amount), quat(&a).slerp(quat(&b), amount));
        }
    }

    #[test]
    fn a_turn_on_one_side_only_comes_from_or_goes_to_rest() {
        let key = turn(Y, 80.0);
        assert!((mix(None, Some(&key), 0.25).degrees - 20.0).abs() < 1e-3);
        assert!((mix(Some(&key), None, 0.25).degrees - 60.0).abs() < 1e-3);
    }
}
