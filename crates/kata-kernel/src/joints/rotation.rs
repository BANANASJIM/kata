//! A quaternion specifies the endpoint. A fractional follower also needs
//! the path to that endpoint, including complete revolutions.
use super::{Triplet, unit};
use glam::{DQuat, DVec3, EulerRot};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Turn {
    #[serde(deserialize_with = "axis")]
    pub axis: Triplet,
    pub degrees: f64,
}

fn axis<'de, D: serde::Deserializer<'de>>(deserializer: D) -> Result<Triplet, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Axis {
        Vector(Triplet),
        Name(char),
    }

    match Axis::deserialize(deserializer)? {
        Axis::Vector(v) => Ok(v),
        Axis::Name('x' | 'X') => Ok(DVec3::X.to_array()),
        Axis::Name('y' | 'Y') => Ok(DVec3::Y.to_array()),
        Axis::Name('z' | 'Z') => Ok(DVec3::Z.to_array()),
        Axis::Name(_) => Err(serde::de::Error::custom("expected axis x, y or z")),
    }
}

// Keep complete revolutions for fractional followers. Only the endpoint is periodic.
fn radians(degrees: f64) -> f64 {
    (degrees % 360.).to_radians()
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
        Ok(DQuat::from_axis_angle(unit(self.axis.into())?, radians(self.degrees)))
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
pub enum Rotation {
    Euler(Triplet),
    Quat([f64; 4]),
    Turn(Turn),
}

impl Rotation {
    pub fn quat(&self) -> Result<DQuat, String> {
        Ok(match *self {
            Self::Euler([x, y, z]) => DQuat::from_euler(EulerRot::XYZEx, radians(x), radians(y), radians(z)),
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

#[test]
fn large_degrees_preserve_periodicity_for_axis_and_euler_turns() {
    for sign in [1., -1.] {
        let degrees = sign * 1e20;
        let expected = DQuat::from_rotation_x((sign * 280_f64).to_radians()) * DVec3::Y;
        for rotation in [
            Rotation::Turn(Turn {
                axis: DVec3::X.to_array(),
                degrees,
            }),
            Rotation::Euler([degrees, 0., 0.]),
        ] {
            let tip = rotation.quat().expect("valid turn") * DVec3::Y;
            assert!(tip.distance(expected) < 1e-12, "{tip:?}");
        }
    }
}
