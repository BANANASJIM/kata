//! Setting a camera from named fields, and changing some of them.
use glam::dcamera::rh::view::look_to_mat4;
use glam::{DMat3, DMat4, DQuat, DVec2, DVec3, DVec4};
use serde::Deserialize;
use serde_json::{Map, Value};

use super::matrices::Matrices;
use super::place::{FOV, Lens, NEAR, REACH, direction, level};
use super::{Camera, RIGID, bad, positive};
use crate::Error;

/// Every field a camera is set by; the matrices come first.
pub const FIELDS: [&str; 16] = [
    "view",
    "projection",
    "matrix",
    "clip",
    "aspect",
    "look_at",
    "position",
    "direction",
    "up",
    "fov",
    "height",
    "offset",
    "near",
    "far",
    "orbit",
    "crop",
];

#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Fields {
    position: Option<[f64; 3]>,
    #[serde(skip)]
    look_at: Option<[f64; 3]>,
    direction: Option<Vec<f64>>,
    up: Option<[f64; 3]>,
    fov: Option<f64>,
    height: Option<f64>,
    offset: Option<[f64; 2]>,
    near: Option<f64>,
    far: Option<f64>,
    #[serde(skip)]
    aspect: Option<f64>,
    orbit: Option<[f64; 2]>,
    crop: Option<[f64; 4]>,
}

fn typed<T: serde::de::DeserializeOwned>(fields: Map<String, Value>) -> Result<T, Error> {
    serde_path_to_error::deserialize(Value::Object(fields)).map_err(|error| {
        let path = error.path().to_string();
        let message = error.into_inner();
        Error::Camera(if path == "." {
            message.to_string()
        } else {
            format!("{path}: {message}")
        })
    })
}

impl Camera {
    /// A camera from JSON: matrices first, then every other field over them. What a printed camera has under `derived`
    /// is for a reader; its matrices decide.
    pub fn read(given: &Value) -> Result<Self, Error> {
        let mut given = given.clone();
        if let Value::Object(fields) = &mut given {
            fields.shift_remove("derived");
        }
        Self::over(None, &given)
    }

    /// This camera with some fields changed and the rest kept.
    pub fn replace(&self, changes: &Value) -> Result<Self, Error> {
        Self::over(Some(self), changes)
    }

    fn over(base: Option<&Self>, given: &Value) -> Result<Self, Error> {
        let Value::Object(given) = given else {
            return bad(
                "give a camera's fields, like {\"position\": [0, 1.4, 3], \"look_at\": [0, 1.4, 0], \"fov\": 30}",
            );
        };
        let mut fields = given.clone();
        fields.retain(|_, value| !value.is_null());
        let matrices = FIELDS[..6]
            .iter()
            .filter_map(|&key| Some((key.to_owned(), fields.shift_remove(key)?)));
        let given: Matrices = typed(matrices.collect())?;
        let placed = given.view.is_some() || given.matrix.is_some();
        let shaped = given.projection.is_some() || given.matrix.is_some();
        if base.is_none() && !placed && !fields.contains_key("position") {
            return bad("give position, view or matrix; kata.frame places a camera round a character for you");
        }
        if given.clip.is_some() && !shaped {
            return bad("clip tells the depth range of a projection or matrix given with it");
        }
        let mut camera = match base {
            Some(base) if !placed && !shaped => *base,
            base => Self::from_matrices(&given, base)?,
        };
        let aspect = positive("aspect", given.aspect)?;
        if shaped {
            camera.aspect = aspect.unwrap_or(camera.aspect);
        }
        if let Some(unknown) = fields.keys().find(|key| !FIELDS.contains(&key.as_str())) {
            return bad(format!(
                "a camera has no field {unknown} to set; it has {}",
                FIELDS.join(", ")
            ));
        }
        let mut rest: Fields = typed(fields)?;
        rest.aspect = aspect.filter(|_| !shaped);
        if let Some(point) = given.look_at {
            if placed {
                camera.look_at = Some(point.into());
            } else {
                rest.look_at = given.look_at;
                // What it looks at belongs in the middle.
                rest.offset = rest.offset.or_else(|| (!shaped).then_some([0.; 2]));
            }
        }
        camera.apply(&rest)
    }

    fn apply(mut self, given: &Fields) -> Result<Self, Error> {
        let up = given.up.map(DVec3::from);
        let seen = given.direction.as_deref().map(direction).transpose()?;
        if given.position.is_some() && given.look_at.is_some() && seen.is_some() {
            return bad("give two of position, look_at and direction; they fix the third");
        }
        if given.position.is_some() || given.look_at.is_some() || seen.is_some() || up.is_some() {
            self.turn(given, seen, up)?;
        }
        self.shape(given)?;
        if let Some([yaw, pitch]) = given.orbit {
            self.orbit(yaw, pitch)?;
        }
        given.crop.map_or(Ok(self), |window| self.crop(window))
    }

    fn turn(
        &mut self,
        given: &Fields,
        seen: Option<(DVec3, Option<DVec3>)>,
        given_up: Option<DVec3>,
    ) -> Result<(), Error> {
        let eye = self.eye();
        let axes = self.axes();
        let [_, up, forward] = axes;
        let point = given.look_at.map(DVec3::from).or(self.look_at);
        // It keeps looking at what it looked at, not at a point that only lies somewhere round it.
        let aim = point.filter(|&point| given.look_at.is_some() || self.ahead(point));
        let moved = given.position.map_or(eye, DVec3::from);
        let ahead = match (seen, aim) {
            (Some((toward, _)), _) => -toward,
            (None, Some(point)) => point - moved,
            (None, None) => forward,
        };
        let up = given_up
            .or_else(|| seen.and_then(|(_, up)| up))
            .unwrap_or_else(|| if self.upright() { level(ahead, up) } else { up });
        let turned = Self::looking(moved, moved + ahead, up, Lens::Fov(FOV), 1.)?;
        let Some((point, (toward, _))) = point.zip(seen) else {
            self.view = turned.view;
            self.look_at = point;
            return Ok(());
        };
        let reach = point.distance(eye);
        let (place, point) = if given.position.is_some() {
            (moved, moved - toward * reach)
        } else if aim.is_some() {
            (point + toward * reach, point)
        } else {
            let [before, after] = [axes, turned.axes()].map(|[a, b, c]| DMat3::from_cols(a, b, c));
            let turn = after * before.transpose();
            (point + turn * (eye - point), point)
        };
        let [_, up, ahead] = turned.axes();
        self.view = look_to_mat4(place, ahead, up);
        self.look_at = Some(point);
        Ok(())
    }

    pub(super) fn ahead(&self, point: DVec3) -> bool {
        let offset = point - self.eye();
        let [_, _, forward] = self.axes();
        offset.dot(forward) > 0. && offset.cross(forward).length() <= RIGID * offset.length()
    }

    fn upright(&self) -> bool {
        self.axes()[0].y.abs() < RIGID
    }

    fn shape(&mut self, given: &Fields) -> Result<(), Error> {
        if let Some(aspect) = given.aspect {
            self.projection.x_axis.x *= self.aspect / aspect;
            self.projection.y_axis.x *= self.aspect / aspect;
            self.aspect = aspect;
        }
        let lens = match (given.fov, given.height) {
            (Some(_), Some(_)) => return bad("give fov for a perspective camera or height for an orthographic one"),
            (Some(fov), None) => Some(Lens::Fov(fov)),
            (None, Some(height)) => Some(Lens::Height(height)),
            (None, None) => None,
        };
        if let Some(lens) = lens {
            let fresh = lens.camera(self.view, self.aspect)?;
            if fresh.is_perspective() == self.is_perspective() {
                let scale = fresh.plane().row(1).length() / self.plane().row(1).length();
                self.projection.x_axis *= DVec4::new(scale, scale, 1., 1.);
                self.projection.y_axis *= DVec4::new(scale, scale, 1., 1.);
            } else {
                let offset = self.offset();
                self.projection = fresh.projection;
                self.set_offset(offset);
            }
        }
        if let Some(offset) = given.offset {
            self.set_offset(offset);
        }
        if given.near.is_some() || given.far.is_some() {
            let now = self.values().derived;
            self.range(given.near.or(now.near), given.far.or(now.far))?;
        }
        Ok(())
    }

    fn range(&mut self, near: Option<f64>, far: Option<f64>) -> Result<(), Error> {
        let perspective = self.is_perspective();
        let near = near.unwrap_or(if perspective { NEAR } else { -REACH });
        if perspective && near <= 0. {
            return bad(format!(
                "near is {near}; a perspective camera sees from a distance above 0"
            ));
        }
        if let Some(far) = far.filter(|&far| far <= near) {
            return bad(format!("far is {far} and near is {near}; give far above near"));
        }
        let [slope, start] = match (perspective, far) {
            (true, None) => [-1., -near],
            (true, Some(far)) => [far / (near - far), near * far / (near - far)],
            (false, far) => {
                let far = far.unwrap_or_else(|| REACH.mul_add(2., near));
                [(near - far).recip(), near / (near - far)]
            }
        };
        for (column, value) in [(0, 0.), (1, 0.), (2, slope), (3, start)] {
            self.projection.col_mut(column).z = value;
        }
        Ok(())
    }

    fn set_offset(&mut self, [x, y]: [f64; 2]) {
        let (column, sign) = if self.is_perspective() {
            (&mut self.projection.z_axis, -1.)
        } else {
            (&mut self.projection.w_axis, 1.)
        };
        column.x = sign * x;
        column.y = sign * y;
    }

    fn orbit(&mut self, yaw: f64, pitch: f64) -> Result<(), Error> {
        let Some(point) = self.look_at else {
            return bad("orbit turns about look_at, which this camera has none of; give look_at too");
        };
        let [right, up, forward] = self.axes();
        let turn = DQuat::from_rotation_y(yaw.to_radians()) * DQuat::from_axis_angle(right, -pitch.to_radians());
        self.view = look_to_mat4(point + turn * (self.eye() - point), turn * forward, turn * up);
        Ok(())
    }

    /// The part of the picture in [x, y, width, height], fractions from its top left corner.
    fn crop(self, [x, y, width, height]: [f64; 4]) -> Result<Self, Error> {
        if !(width > 0. && height > 0. && [x, y, width, height].iter().all(|value| value.is_finite())) {
            return bad(
                "crop is [x, y, width, height] in fractions of the picture from its top left, like [0.25, 0.25, 0.5, 0.5]",
            );
        }
        let center = DVec2::new(x.mul_add(2., width - 1.), y.mul_add(-2., 1. - height));
        let scale = DVec2::new(width, height).recip();
        let window = DMat4::from_cols(
            DVec4::X * scale.x,
            DVec4::Y * scale.y,
            DVec4::Z,
            (-center * scale).extend(0.).extend(1.),
        );
        Ok(Self {
            projection: window * self.projection,
            aspect: self.aspect * width / height,
            ..self
        })
    }
}
