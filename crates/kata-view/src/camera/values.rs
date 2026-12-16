//! A camera as plain values, read from its matrices.
use glam::{DMat4, DVec2};
use serde::{Deserialize, Serialize, Serializer};
use serde_json::Value;

use super::{Camera, RIGID};

pub(super) type Rows = [[f64; 4]; 4];

/// All that a camera is, in the fields that set it.
#[derive(Clone, Debug, Serialize)]
pub struct Values {
    pub view: Rows,
    pub projection: Rows,
    pub aspect: f64,
    pub look_at: Option<[f64; 3]>,
    /// Written for a reader, and not read back.
    pub derived: Derived,
}

/// What a camera's matrices mean.
#[derive(Clone, Debug, Serialize)]
pub struct Derived {
    pub position: [f64; 3],
    /// Yaw and pitch of the side it looks from, in degrees.
    pub direction: [f64; 2],
    pub up: [f64; 3],
    pub fov: Option<f64>,
    pub height: Option<f64>,
    pub offset: [f64; 2],
    pub near: Option<f64>,
    pub far: Option<f64>,
    pub near_plane: [f64; 4],
    pub notes: Vec<String>,
}

fn rows(matrix: DMat4) -> Rows {
    matrix.transpose().to_cols_array_2d()
}

impl Camera {
    /// Where the point straight ahead lies, from the middle of the picture in half widths and heights.
    pub(super) fn offset(&self) -> [f64; 2] {
        let column = if self.is_perspective() {
            -self.projection.z_axis
        } else {
            self.projection.w_axis
        };
        [column.x, column.y]
    }

    #[must_use]
    pub fn values(&self) -> Values {
        let perspective = self.is_perspective();
        let [right, up, forward] = self.axes();
        let toward = -forward;
        let flat = if toward.x.hypot(toward.z) > RIGID {
            toward
        } else {
            -up * toward.y.signum()
        };
        let plane = self.plane();
        let mut notes = Vec::new();
        let mut scale = Some(plane.row(1).length());
        if plane.x_axis.y != 0. {
            notes.push("the projection turns the picture, so no fov or height describes it; see projection".to_owned());
            scale = None;
        } else if plane.y_axis.x != 0. {
            notes.push("the projection is skewed: projection[0][1] is not 0".to_owned());
        }
        if !perspective && (self.projection.z_axis.x != 0. || self.projection.z_axis.y != 0.) {
            notes.push("the rays run oblique to direction: projection[0][2] or [1][2] is not 0".to_owned());
        }
        if self.mirrored() {
            notes.push("the picture is mirrored".to_owned());
        }
        let stretch = plane.determinant().abs() / plane.row(1).length_squared() * self.aspect;
        if (stretch - 1.).abs() > 1e-6 {
            notes.push(format!(
                "aspect stretches the picture: pixels show {:.4} times as much across as up",
                stretch.recip()
            ));
        }
        let depth = self.projection.row(2);
        let (mut near, mut far) = if perspective {
            let far = depth.w / (depth.z + 1.);
            (Some(depth.w / depth.z), (far.is_finite() && far > 0.).then_some(far))
        } else {
            (Some(depth.w / depth.z), Some((depth.w - 1.) / depth.z))
        };
        if depth.x != 0. || depth.y != 0. {
            notes.push("the near plane is tilted, so near and far are not distances; see near_plane".to_owned());
            (near, far) = (None, None);
        } else if perspective && depth.z >= 0. {
            near = None;
            notes.push("the near plane lies behind the camera".to_owned());
        }
        if self.projection.row(3).truncate().truncate() != DVec2::ZERO {
            notes.push(
                "the picture narrows toward one side though the rays are parallel, so height, near and far hold in its \
                 middle"
                    .to_owned(),
            );
        }
        match self.look_at {
            None => notes.push(
                "no look_at is known, so orbit needs one and direction turns on the spot; give look_at, the point to \
                 turn about"
                    .to_owned(),
            ),
            Some(point) if !self.ahead(point) => notes.push(
                "look_at is not straight ahead: orbit and direction turn about it, and a new position keeps direction; \
                 replace(look_at=...) turns to it"
                    .to_owned(),
            ),
            Some(_) => {}
        }
        let front = self.matrix().row(2);
        // Adding zero turns -0 into 0.
        let plain = |value: f64| value + 0.;
        let derived = Derived {
            position: self.eye().to_array().map(plain),
            direction: [
                flat.x.atan2(flat.z).to_degrees(),
                toward.y.clamp(-1., 1.).asin().to_degrees(),
            ]
            .map(plain),
            up: right.cross(forward).to_array().map(plain),
            fov: scale
                .filter(|_| perspective)
                .map(|scale| 2. * scale.recip().atan().to_degrees()),
            height: scale.filter(|_| !perspective).map(|scale| 2. / scale),
            offset: self.offset().map(plain),
            near,
            far,
            near_plane: (front / front.truncate().length()).to_array(),
            notes,
        };
        Values {
            view: rows(self.view),
            projection: rows(self.projection),
            aspect: self.aspect,
            look_at: self.look_at.map(|point| point.to_array()),
            derived,
        }
    }
}

impl Serialize for Camera {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.values().serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for Camera {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Self::read(&Value::deserialize(deserializer)?).map_err(serde::de::Error::custom)
    }
}
