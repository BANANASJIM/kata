//! Bind-space motion for articulated objects. Keep the affine map intact through
//! the tree: a rotated child under a nonuniform scale can have shear.
mod target;
use glam::{DAffine3, DMat3, DQuat, DVec3, EulerRot};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
pub use target::Target;

pub type Joints = BTreeMap<String, Joint>;
pub type Transforms = BTreeMap<String, Transform>;
type Triplet = [f64; 3];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Joint {
    pivot: Triplet,
    parent: Option<String>,
    x: Option<Triplet>,
    y: Option<Triplet>,
    inherit_scale: Option<bool>,
    follow: Option<Follow>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Follow {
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
    scale: Option<Scale>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, untagged)]
enum Rotation {
    Euler(Triplet),
    Quat([f64; 4]),
    Turn { axis: Triplet, degrees: f64 },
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

impl Rotation {
    fn quat(&self) -> Result<DQuat, String> {
        Ok(match *self {
            Self::Euler([x, y, z]) => {
                DQuat::from_euler(EulerRot::XYZEx, x.to_radians(), y.to_radians(), z.to_radians())
            }
            Self::Quat(q) => {
                let q = DQuat::from_array(q).normalize();
                if !q.is_normalized() {
                    return Err("give a nonzero XYZW quaternion".into());
                }
                q
            }
            Self::Turn { axis, degrees } => DQuat::from_axis_angle(unit(axis.into())?, degrees.to_radians()),
        })
    }
}

#[derive(Clone, Copy)]
struct Delta {
    shift: DVec3,
    turn: DQuat,
    scale: DVec3,
}

impl Transform {
    fn delta(&self, frame: DQuat) -> Result<Delta, String> {
        let space = if self.local { frame } else { DQuat::IDENTITY };
        let scale = match self.scale {
            Some(Scale::Uniform(k)) => DVec3::splat(k),
            Some(Scale::Axes(s)) => DVec3::from(s),
            None => DVec3::ONE,
        };
        let turn = self.rotation.as_ref().map_or(Ok(DQuat::IDENTITY), Rotation::quat)?;
        Ok(Delta {
            shift: space * DVec3::from(self.shift),
            turn: (space * turn * space.inverse()).normalize(),
            scale,
        })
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
    states: BTreeMap<&'a str, State>,
}

impl<'a> Rig<'a> {
    fn new(joints: &'a Joints, transforms: &Transforms) -> Result<Self, String> {
        let mut rig = Self {
            joints,
            order: vec![],
            frames: BTreeMap::new(),
            controls: BTreeMap::new(),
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
            let x = j.x.map_or(DVec3::X, DVec3::from);
            let y = j.y.map_or(DVec3::Y, DVec3::from);
            let frame = basis(x, y).map_err(|e| format!("{name}: {e}"))?;
            rig.frames.insert(name, frame);
            if j.follow.is_some() && transforms.contains_key(name) {
                return Err(format!(
                    "{name}: edit the source or remove follow before transforming this joint"
                ));
            }
            let delta = transforms
                .get(name)
                .unwrap_or(&identity)
                .delta(frame)
                .map_err(|e| format!("{name}: {e}"))?;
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

    fn update(&mut self) -> Result<(), String> {
        for &name in &self.order {
            let joint = &self.joints[name];
            let parent = joint
                .parent
                .as_ref()
                .map_or_else(State::default, |p| self.states[p.as_str()]);
            let delta = joint.follow.as_ref().map_or(self.controls[name], |f| {
                let source = self.states[f.source.as_str()].delta.expect("resolved source");
                Delta {
                    shift: source.shift * f.weight,
                    turn: DQuat::IDENTITY.slerp(source.turn, f.weight).normalize(),
                    scale: DVec3::ONE.lerp(source.scale, f.weight),
                }
            });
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

#[derive(Serialize)]
pub struct Solution {
    pub positions_m: BTreeMap<String, Triplet>,
    pub matrices: BTreeMap<String, [[f32; 4]; 4]>,
    pub errors_m: BTreeMap<String, f64>,
}

pub fn solve(joints: &Joints, transforms: &Transforms, targets: &[Target]) -> Result<Solution, String> {
    let mut rig = Rig::new(joints, transforms)?;
    let mut errors = BTreeMap::new();
    for target in targets {
        if errors.insert(target.end.clone(), 0.).is_some() {
            return Err(format!("repeated target for {}", target.end));
        }
        rig.reach(target).map_err(|e| format!("target {}: {e}", target.end))?;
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
        positions_m: positions,
        matrices,
        errors_m: errors,
    })
}
