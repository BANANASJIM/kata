//! A camera: a rigid view matrix, a projection and the shape of its picture. Every other value is read from these.
//!
//! Right-handed world axes in metres, looking along the view's -Z. Matrices multiply column vectors and clip space
//! runs -1 to 1 across and up, and 0 at the near plane to 1 at the far one.
mod change;
mod matrices;
mod place;
mod values;

use glam::{DMat2, DMat3, DMat4, DVec2, DVec3, DVec4, Mat4, Vec4};

use crate::Error;

pub use place::{Hold, Lens, aim, side};
pub use values::{Derived, Values};

/// Rows this close to dependent, at unit length, leave no usable inverse.
const SINGULAR: f64 = 1e-12;
/// Rounding a view matrix made in single precision may carry.
const RIGID: f64 = 1e-5;
/// The least depth drawn in front of an eye, in metres.
const CLOSEST: f64 = 1e-4;

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Camera {
    view: DMat4,
    /// The last row is exactly [0, 0, -1, 0] for perspective and [0, 0, 0, 1] for orthographic, or [a, b, 0, 1] where
    /// parallel rays make a picture that narrows toward one side.
    projection: DMat4,
    aspect: f64,
    /// The point it turns about. Matrices decide the view, so it need not lie straight ahead.
    look_at: Option<DVec3>,
}

fn bad<T>(message: impl Into<String>) -> Result<T, Error> {
    Err(Error::Camera(message.into()))
}

fn positive(name: &str, value: Option<f64>) -> Result<Option<f64>, Error> {
    match value {
        Some(value) if !value.is_normal() || value < 0. => bad(format!("{name} is {value}; give a number above 0")),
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

    /// The point that orbit and direction turn about.
    #[must_use]
    pub const fn turns_about(&self) -> Option<DVec3> {
        self.look_at
    }

    /// The same camera turning about a point, unless it has one of its own.
    #[must_use]
    pub fn about(&self, point: DVec3) -> Self {
        Self {
            look_at: self.look_at.or(Some(point)),
            ..*self
        }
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
        // What lies on this pixel's two planes, as far across and up as its depth asks.
        let [x, y, along, at] = self
            .projection
            .to_cols_array_2d()
            .map(|[x, y, _, w]| DVec2::new(x, y) - seen * w);
        let across = DMat2::from_cols(x, y).inverse() * (along * depth - at);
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

    /// Whether it shows left as right.
    #[must_use]
    pub fn mirrored(&self) -> bool {
        self.plane().determinant() < 0.
    }

    /// The least depth its near plane leaves in the picture.
    fn closest(&self) -> f64 {
        let depth = self.matrix().row(2);
        let nearest = [[0., 0.], [1., 0.], [0., 1.], [1., 1.]].map(|corner| {
            let [start, ray] = self.ray([1, 1], corner);
            let (at, slope) = (depth.dot(start.extend(1.)), depth.dot(ray.extend(0.)));
            match (at < 0., slope > 0.) {
                (false, _) => 0.,
                (true, true) => -at / slope,
                (true, false) => f64::INFINITY,
            }
        });
        nearest.into_iter().fold(f64::INFINITY, f64::min).max(CLOSEST)
    }

    /// The matrix to draw these points with. Its depth follows the rays and closes in on the points, so precision does
    /// not depend on the near and far planes, which [`Self::planes`] cut at.
    #[must_use]
    pub fn drawing(&self, points: impl Iterator<Item = [f32; 3]>) -> Mat4 {
        let matrix = self.matrix();
        let spread = matrix.row(3);
        let [.., forward] = self.axes();
        let ahead = forward.extend(-forward.dot(self.eye()));
        let (mut low, mut high) = (f64::INFINITY, f64::NEG_INFINITY);
        for point in points {
            let point = DVec3::from(point.map(f64::from)).extend(1.);
            let depth = ahead.dot(point);
            let depth = if self.is_perspective() {
                depth
            } else {
                depth / spread.dot(point).max(CLOSEST)
            };
            (low, high) = (low.min(depth), high.max(depth));
        }
        if !low.is_finite() || !high.is_finite() {
            return matrix.as_mat4();
        }
        let pad = (high - low).mul_add(1e-3, CLOSEST);
        low -= pad;
        if self.is_perspective() {
            low = low.max(self.closest());
        }
        high = high.max(low) + pad;
        let depth = if self.is_perspective() {
            (ahead - DVec4::W * low) * high
        } else {
            ahead - spread * low
        };
        let across = if self.mirrored() { -matrix.row(0) } else { matrix.row(0) };
        DMat4::from_cols(across, matrix.row(1), depth / (high - low), spread)
            .transpose()
            .as_mat4()
    }

    /// The near and the far plane: a point is between them where both are above zero.
    #[must_use]
    pub fn planes(&self) -> [Vec4; 2] {
        let matrix = self.matrix();
        [matrix.row(2), matrix.row(3) - matrix.row(2)].map(DVec4::as_vec4)
    }

    /// How far a point lies behind the eye of a perspective camera, in metres.
    #[must_use]
    pub fn behind(&self, point: [f32; 3]) -> Option<f64> {
        let [.., forward] = self.axes();
        let depth = (DVec3::from(point.map(f64::from)) - self.eye()).dot(forward);
        (self.is_perspective() && depth < 0.).then_some(-depth)
    }

    /// How far a point lies outside what it shows, in metres past the side it is farthest beyond. Below zero it
    /// is inside.
    #[must_use]
    pub fn past(&self, point: [f32; 3]) -> f64 {
        if let Some(depth) = self.behind(point) {
            return depth;
        }
        let matrix = self.matrix();
        let at = DVec3::from(point.map(f64::from)).extend(1.);
        let [row_x, row_y, row_z, row_w] = [0, 1, 2, 3].map(|row| matrix.row(row));
        let sides = [
            row_w - row_x,
            row_w + row_x,
            row_w - row_y,
            row_w + row_y,
            row_z,
            row_w - row_z,
        ];
        let reach = sides.map(|side| -side.dot(at) / side.truncate().length());
        reach.into_iter().fold(f64::NEG_INFINITY, f64::max)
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
        let [yaw, pitch] = self.values().derived.direction;
        format!("model lies {place}. Pass [{yaw:.1}, {pitch:.1}] to frame the whole model from this side")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drawing_empty_scene_produces_finite_matrix() {
        let ortho = Camera::looking(DVec3::Z * 2., DVec3::ZERO, DVec3::Y, Lens::Height(1.0), 1.0).expect("ortho");
        let persp = Camera::looking(DVec3::Z * 2., DVec3::ZERO, DVec3::Y, Lens::Fov(35.0), 1.0).expect("persp");
        assert!(ortho.drawing(std::iter::empty()).is_finite());
        assert!(persp.drawing(std::iter::empty()).is_finite());
    }
}
