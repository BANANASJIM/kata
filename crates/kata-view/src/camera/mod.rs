//! A camera: a rigid view matrix, a projection and the shape of its picture. Every other value is read from these.
//!
//! Right-handed world axes in metres, looking along the view's -Z. Matrices multiply column vectors and clip space
//! runs -1 to 1 across and up, and 0 at the near plane to 1 at the far one.
mod change;
mod matrices;
mod place;
mod values;

use glam::{DMat2, DMat3, DMat4, DVec2, DVec3, Mat4};

use crate::Error;

pub use change::FIELDS;
pub use place::{Hold, Lens, aim, side};
pub use values::Values;

/// Rows this close to dependent, at unit length, leave no usable inverse.
const SINGULAR: f64 = 1e-12;
/// Rounding a view matrix made in single precision may carry.
const RIGID: f64 = 1e-5;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    view: DMat4,
    /// The last row is exactly [0, 0, -1, 0] for perspective and [0, 0, 0, 1] for orthographic.
    projection: DMat4,
    aspect: f64,
    /// The point it turns about, which lies straight ahead.
    look_at: Option<DVec3>,
}

fn bad<T>(message: impl Into<String>) -> Result<T, Error> {
    Err(Error::Camera(message.into()))
}

fn positive(name: &str, value: Option<f64>) -> Result<Option<f64>, Error> {
    match value {
        Some(value) if value <= 0. => bad(format!("{name} is {value}; give a number above 0")),
        value => Ok(value),
    }
}

impl Camera {
    #[must_use]
    pub fn is_perspective(&self) -> bool {
        self.projection.z_axis.w != 0.
    }

    #[must_use]
    pub fn matrix(&self) -> DMat4 {
        self.projection * self.view
    }

    #[must_use]
    pub fn eye(&self) -> DVec3 {
        -(DMat3::from_mat4(self.view).transpose() * self.view.w_axis.truncate())
    }

    /// Right, up and forward in the world.
    #[must_use]
    pub fn axes(&self) -> [DVec3; 3] {
        let axis = |row: usize| self.view.row(row).truncate().normalize();
        [axis(0), axis(1), -axis(2)]
    }

    /// Right, up and forward in single precision, for shading and drawing.
    #[must_use]
    pub fn basis(&self) -> [glam::Vec3; 3] {
        let [right, up, forward] = self.axes();
        [right.as_vec3(), up.as_vec3(), forward.as_vec3()]
    }

    /// How metres across and up at depth one, or anywhere when orthographic, spread over the picture.
    fn plane(&self) -> DMat2 {
        DMat2::from_cols(
            self.projection.x_axis.truncate().truncate(),
            self.projection.y_axis.truncate().truncate(),
        )
    }

    /// The same camera showing more on two sides, so a picture of this shape is not stretched.
    #[must_use]
    pub fn fill(&self, size: [u32; 2]) -> Self {
        let aspect = f64::from(size[0]) / f64::from(size[1]);
        let wider = aspect / self.aspect;
        if (wider - 1.).abs() < 1e-9 {
            return *self;
        }
        let scale = DVec3::new(wider.recip().min(1.), wider.min(1.), 1.);
        Self {
            projection: DMat4::from_scale(scale) * self.projection,
            aspect,
            ..*self
        }
    }

    /// Pixel columns and rows from the top left, with the depth in metres along the forward axis.
    #[must_use]
    #[allow(clippy::cast_possible_truncation)]
    pub fn project(&self, size: [u32; 2], points: &[[f32; 3]]) -> Vec<[f32; 3]> {
        let matrix = self.matrix();
        let eye = self.eye();
        let [.., forward] = self.axes();
        let [width, height] = size.map(f64::from);
        points
            .iter()
            .map(|&point| {
                let point = DVec3::from(point.map(f64::from));
                let clip = matrix * point.extend(1.);
                [
                    (clip.x / clip.w).mul_add(0.5, 0.5) * width,
                    (clip.y / clip.w).mul_add(-0.5, 0.5) * height,
                    (point - eye).dot(forward),
                ]
                .map(|value| value as f32)
            })
            .collect()
    }

    /// The world point a pixel position shows at a depth along the forward axis.
    #[must_use]
    pub fn unproject(&self, size: [u32; 2], [x, y]: [f64; 2], depth: f64) -> DVec3 {
        let [width, height] = size.map(f64::from);
        let seen = DVec2::new(
            (2. * x).mul_add(width.recip(), -1.),
            (-2. * y).mul_add(height.recip(), 1.),
        );
        let spread = if self.is_perspective() { depth } else { 1. };
        let shift = self.projection.w_axis - self.projection.z_axis * depth;
        let across = self.plane().inverse() * (seen * spread - shift.truncate().truncate());
        let [right, up, forward] = self.axes();
        self.eye() + right * across.x + up * across.y + forward * depth
    }

    /// A point on the ray through a pixel position and its direction, one metre forward long.
    #[must_use]
    pub fn ray(&self, size: [u32; 2], pixel: [f64; 2]) -> [DVec3; 2] {
        let start = self.unproject(size, pixel, 0.);
        [start, self.unproject(size, pixel, 1.) - start]
    }

    /// The side of a pixel at a depth, in metres: the root of the area it shows facing the camera.
    #[must_use]
    pub fn pixel(&self, size: [u32; 2], depth: f64) -> f64 {
        let [width, height] = size.map(f64::from);
        let spread = if self.is_perspective() { depth } else { 1. };
        2. * spread / (self.plane().determinant().abs() * width * height).sqrt()
    }

    /// The matrix to draw with. Its depth range closes in on the given points, so precision does not depend on near
    /// and far, and nothing between them is cut.
    #[must_use]
    pub fn drawing(&self, points: impl Iterator<Item = [f32; 3]>) -> Mat4 {
        let matrix = self.matrix();
        let (mut low, mut high) = (1f64, 0f64);
        for point in points {
            let clip = matrix * DVec3::from(point.map(f64::from)).extend(1.);
            let at = if clip.z <= 0. {
                0.
            } else if clip.z >= clip.w {
                1.
            } else {
                clip.z / clip.w
            };
            (low, high) = (low.min(at), high.max(at));
        }
        let pad = (high - low).abs().mul_add(1e-3, 1e-6);
        let (low, high) = ((low.min(high) - pad).max(0.), (low.max(high) + pad).min(1.));
        let depth = (matrix.row(2) - matrix.row(3) * low) / (high - low);
        DMat4::from_cols(matrix.row(0), matrix.row(1), depth, matrix.row(3))
            .transpose()
            .as_mat4()
    }

    /// Why none of these points are in the picture, and a camera that shows them.
    pub fn missing(&self, points: impl Iterator<Item = [f32; 3]>) -> String {
        let matrix = self.matrix();
        let (mut behind, mut outside) = (true, true);
        for point in points {
            let clip = matrix * DVec3::from(point.map(f64::from)).extend(1.);
            behind &= clip.w <= 0.;
            outside &= clip.w <= 0. || !(0.0..=clip.w).contains(&clip.z);
        }
        let place = match (behind, outside) {
            (true, _) => "behind the camera",
            (false, true) => "nearer than near or beyond far",
            (false, false) => "beside the picture",
        };
        let [yaw, pitch] = self.values().direction;
        format!(
            "camera: shows nothing, as the model lies {place}; kata.frame(character, [{yaw:.1}, {pitch:.1}]) is a \
             camera on this side that shows all of it"
        )
    }
}
