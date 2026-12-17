//! A quaternion specifies the endpoint. A fractional follower also needs
//! the path to that endpoint, including complete revolutions.
use super::{Triplet, unit};
use glam::{DQuat, DVec3, EulerRot};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Turn {
    pub axis: Triplet,
    pub degrees: f64,
}

impl Turn {
    pub(super) fn resolve(q: DQuat, near: Option<Self>) -> Self {
        let q = if q.w < 0. { -q } else { q };
        let (mut axis, angle) = q.to_axis_angle();
        let mut degrees = angle.to_degrees();
        if let Some(reference) = near {
            let prior = DVec3::from(reference.axis);
            if degrees == 0. {
                axis = prior;
            } else if axis.dot(prior) < 0. {
                axis = -axis;
                degrees = -degrees;
            }
            // Choose the equivalent rotation vector nearest the saved one.
            let projection = axis.dot(prior) * reference.degrees;
            degrees = 360.0_f64.mul_add(((projection - degrees) / 360.).round(), degrees);
        }
        Self {
            axis: axis.to_array(),
            degrees,
        }
    }

    pub(super) fn fraction(self, weight: f64) -> Self {
        Self {
            degrees: self.degrees * weight,
            ..self
        }
    }

    pub(super) fn quat(self) -> Result<DQuat, String> {
        Ok(DQuat::from_axis_angle(
            unit(self.axis.into())?,
            self.degrees.to_radians(),
        ))
    }

    pub(super) fn in_frame(self, frame: DQuat) -> Result<Self, String> {
        Ok(Self {
            axis: (frame * unit(self.axis.into())?).to_array(),
            ..self
        })
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, untagged)]
pub(super) enum Rotation {
    Euler(Triplet),
    Quat([f64; 4]),
    Turn(Turn),
}

impl Rotation {
    pub(super) fn quat(&self) -> Result<DQuat, String> {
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
            Self::Turn(t) => t.quat()?,
        })
    }
}
