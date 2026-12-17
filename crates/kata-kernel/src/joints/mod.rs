//! Bind-space motion for articulated objects. Keep the affine map intact through
//! the tree: a rotated child under a nonuniform scale can have shear.
mod rotation;
mod target;
use glam::{DAffine3, DMat3, DQuat, DVec3};
use rotation::Rotation;
pub use rotation::Turn;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
pub use target::Target;

pub type Joints = BTreeMap<String, Joint>;
pub type Transforms = BTreeMap<String, Transform>;
type Triplet = [f64; 3];

#[derive(Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Joint {
    pub pivot: Triplet,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub parent: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub x: Option<Triplet>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub y: Option<Triplet>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub inherit_scale: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub follow: Option<Follow>,
}

#[derive(Clone, Serialize, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Follow {
    source: String,
    weight: f64,
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Scale {
    Uniform(f64),
    Axes(Triplet),
}

#[derive(Deserialize, Default)]
#[serde(default, deny_unknown_fields)]
pub struct Transform {
    #[serde(rename = "move")]
    shift: Triplet,
    local: bool,
    rotation: Option<Rotation>,
    near: Option<Turn>,
    scale: Option<Scale>,
}

fn unit(v: DVec3) -> Result<DVec3, String> {
    v.try_normalize()
        .ok_or_else(|| "need a nonzero direction and independent axes".to_owned())
}

fn basis(x: DVec3, y: DVec3) -> Result<DQuat, String> {
    let y = unit(y)?;
    let z = unit(x.cross(y))?;
    Ok(DQuat::from_mat3(&DMat3::from_cols(y.cross(z), y, z)).normalize())
}

impl Joint {
    pub fn axes(&self) -> Result<DQuat, String> {
        basis(
            self.x.map_or(DVec3::X, DVec3::from),
            self.y.map_or(DVec3::Y, DVec3::from),
        )
    }

    pub fn rotate(&mut self, rotation: DQuat) {
        self.x = Some((rotation * self.x.map_or(DVec3::X, DVec3::from)).to_array());
        self.y = Some((rotation * self.y.map_or(DVec3::Y, DVec3::from)).to_array());
    }
}

#[derive(Clone, Copy)]
struct Delta {
    shift: DVec3,
    turn: DQuat,
    arc: Turn,
    scale: DVec3,
}

impl Transform {
    fn delta(&self, frame: DQuat, prior: Option<Turn>) -> Result<(Delta, Option<Turn>), String> {
        let space = if self.local { frame } else { DQuat::IDENTITY };
        let scale = match self.scale {
            Some(Scale::Uniform(k)) => DVec3::splat(k),
            Some(Scale::Axes(s)) => DVec3::from(s),
            None => DVec3::ONE,
        };
        let turn = self.rotation.as_ref().map_or(Ok(DQuat::IDENTITY), Rotation::quat)?;
        let turn = (space * turn * space.inverse()).normalize();
        let hint = match (&self.rotation, self.near) {
            (_, Some(t)) => Some(t.in_frame(DQuat::IDENTITY)?),
            (Some(Rotation::Turn(t)), None) => Some(t.in_frame(space)?),
            (Some(Rotation::Euler([0., 0., 0.])), None) => None,
            _ => prior,
        };
        let arc = Turn::resolve(turn, self.rotation.as_ref().and(hint));
        Ok((
            Delta {
                shift: space * DVec3::from(self.shift),
                turn,
                arc,
                scale,
            },
            hint,
        ))
    }
}

#[derive(Clone, Copy, Default)]
struct State {
    motion: DAffine3,
    rotation: DQuat,
    inherited: DMat3,
    delta: Option<Delta>,
}

impl State {
    fn place(self, joint: &Joint, frame: DQuat, delta: Delta) -> Result<Self, String> {
        let pivot = DVec3::from(joint.pivot);
        let inherited = if joint.inherit_scale == Some(false) {
            DMat3::from_quat(self.rotation)
        } else {
            self.motion.matrix3
        };
        let stretch = if delta.scale == DVec3::ONE {
            DMat3::IDENTITY
        } else {
            DMat3::from_quat(frame) * DMat3::from_diagonal(delta.scale) * DMat3::from_quat(frame.inverse())
        };
        let linear = inherited * DMat3::from_quat(delta.turn) * stretch;
        let center = self.motion.transform_point3(pivot) + inherited * delta.shift;
        let motion = DAffine3::from_mat3_translation(linear, center - linear * pivot);
        if !motion.is_finite() || !motion.inverse().is_finite() || delta.scale.min_element() <= 0. {
            return Err("need a finite transform with positive scale on all axes".into());
        }
        Ok(Self {
            motion,
            rotation: (self.rotation * delta.turn).normalize(),
            inherited,
            delta: Some(delta),
        })
    }
}

struct Rig<'a> {
    joints: &'a Joints,
    order: Vec<&'a str>,
    frames: BTreeMap<&'a str, DQuat>,
    controls: BTreeMap<&'a str, Delta>,
    hints: BTreeMap<&'a str, Turn>,
    states: BTreeMap<&'a str, State>,
}

impl<'a> Rig<'a> {
    fn new(joints: &'a Joints, transforms: &Transforms, prior: &Turns) -> Result<Self, String> {
        let mut rig = Self {
            joints,
            order: vec![],
            frames: BTreeMap::new(),
            controls: BTreeMap::new(),
            hints: BTreeMap::new(),
            states: BTreeMap::new(),
        };
        for name in transforms.keys() {
            if !joints.contains_key(name) {
                return Err(format!("unknown transform joint {name}"));
            }
        }
        let identity = Transform::default();
        for (name, j) in joints {
            for key in j.parent.iter().chain(j.follow.iter().map(|f| &f.source)) {
                if !joints.contains_key(key) {
                    return Err(format!("{name}: unknown joint {key}"));
                }
            }
            let frame = j.axes().map_err(|e| format!("{name}: {e}"))?;
            rig.frames.insert(name, frame);
            if j.follow.is_some() && transforms.contains_key(name) {
                return Err(format!(
                    "{name}: edit the source or remove follow before transforming this joint"
                ));
            }
            let (delta, hint) = transforms
                .get(name)
                .unwrap_or(&identity)
                .delta(frame, prior.get(name).copied())
                .map_err(|e| format!("{name}: {e}"))?;
            if let Some(t) = hint {
                rig.hints.insert(name, t);
            }
            rig.controls.insert(name, delta);
        }
        let mut pending: std::collections::BTreeSet<_> = joints.keys().map(String::as_str).collect();
        while !pending.is_empty() {
            let ready: Vec<_> = pending
                .iter()
                .copied()
                .filter(|&name| {
                    let joint = &joints[name];
                    joint
                        .parent
                        .iter()
                        .chain(joint.follow.iter().map(|f| &f.source))
                        .all(|dep| !pending.contains(dep.as_str()))
                })
                .collect();
            if ready.is_empty() {
                return Err(format!("cycle in parents or follow sources: {pending:?}"));
            }
            for name in ready {
                pending.remove(name);
                rig.order.push(name);
            }
        }
        rig.update()?;
        Ok(rig)
    }

    fn set_turn(&mut self, name: &str, turn: DQuat) {
        let d = self.controls.get_mut(name).expect("known joint");
        d.turn = turn.normalize();
        d.arc = Turn::resolve(d.turn, self.hints.get(name).copied());
    }

    fn update(&mut self) -> Result<(), String> {
        for &name in &self.order {
            let joint = &self.joints[name];
            let parent = joint
                .parent
                .as_ref()
                .map_or_else(State::default, |p| self.states[p.as_str()]);
            let delta = if let Some(f) = &joint.follow {
                let source = self.states[f.source.as_str()].delta.expect("resolved source");
                let arc = source.arc.fraction(f.weight);
                Delta {
                    shift: source.shift * f.weight,
                    turn: arc.quat()?,
                    arc,
                    scale: DVec3::ONE.lerp(source.scale, f.weight),
                }
            } else {
                self.controls[name]
            };
            let state = parent
                .place(joint, self.frames[name], delta)
                .map_err(|e| format!("{name}: {e}"))?;
            self.states.insert(name, state);
        }
        Ok(())
    }

    fn point(&self, name: &str) -> DVec3 {
        self.states[name]
            .motion
            .transform_point3(self.joints[name].pivot.into())
    }
}

pub type Turns = BTreeMap<String, Turn>;

#[derive(Serialize)]
pub struct Solution {
    pub turns: Turns,
    pub rotations: BTreeMap<String, [f64; 4]>,
    pub positions_m: BTreeMap<String, Triplet>,
    pub matrices: BTreeMap<String, [[f32; 4]; 4]>,
    pub errors_m: BTreeMap<String, f64>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

pub fn solve(joints: &Joints, transforms: &Transforms, targets: &[Target], prior: &Turns) -> Result<Solution, String> {
    let mut rig = Rig::new(joints, transforms, prior)?;
    let mut warnings = Vec::new();
    let mut errors = BTreeMap::new();
    for target in targets {
        if errors.insert(target.end.clone(), 0.).is_some() {
            return Err(format!("repeated target for {}", target.end));
        }
        rig.reach(target, &mut warnings)
            .map_err(|e| format!("target {}: {e}", target.end))?;
    }
    for target in targets {
        errors.insert(target.end.clone(), rig.point(&target.end).distance(target.at.into()));
    }
    let mut positions = BTreeMap::new();
    let mut matrices = BTreeMap::new();
    for (name, state) in &rig.states {
        let m = glam::DMat4::from(state.motion).as_mat4();
        if !m.is_finite() || !m.inverse().is_finite() {
            return Err(format!("{name}: transform exceeds float32 range"));
        }
        positions.insert((*name).to_owned(), rig.point(name).to_array());
        matrices.insert((*name).to_owned(), crate::rows(m));
    }
    Ok(Solution {
        turns: rig
            .states
            .iter()
            .filter_map(|(&name, state)| {
                let arc = state.delta?.arc;
                (arc.degrees != 0.).then(|| (name.to_owned(), arc))
            })
            .collect(),
        rotations: rig
            .states
            .iter()
            .map(|(&name, state)| (name.to_owned(), state.rotation.to_array()))
            .collect(),
        positions_m: positions,
        matrices,
        errors_m: errors,
        warnings,
    })
}
