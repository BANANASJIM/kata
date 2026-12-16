//! A camera from matrices as given: checked, brought to one depth range, and split where they come mixed.
use glam::dcamera::rh::view::look_to_mat4;
use glam::{DMat2, DMat3, DMat4, DVec2, DVec3, DVec4};
use serde::Deserialize;

use super::place::FOV;
use super::values::Rows;
use super::{Camera, RIGID, SINGULAR, bad};
use crate::Error;

/// A matrix as given, where JSON has null for what is not a finite number.
type Given = [[Option<f64>; 4]; 4];

const BEYOND: &str = "the middle of this picture lies at infinity; give the matrix of a part of it that does not";

/// The depth range of a given projection.
#[derive(Clone, Copy, Debug, Default, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Clip {
    #[default]
    ZeroOne,
    Gl,
    Reversed,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub(super) struct Matrices {
    pub view: Option<Given>,
    pub projection: Option<Given>,
    pub matrix: Option<Given>,
    pub clip: Option<Clip>,
    /// With a projection, the shape of the picture it was made for.
    pub aspect: Option<f64>,
    pub look_at: Option<[f64; 3]>,
}

fn matrix(name: &str, given: &Given) -> Result<DMat4, Error> {
    let mut rows = Rows::default();
    for (row, values) in given.iter().enumerate() {
        for (column, value) in values.iter().enumerate() {
            let Some(value) = value else {
                return bad(format!("{name}[{row}][{column}] is not a finite number"));
            };
            rows[row][column] = *value;
        }
    }
    Ok(DMat4::from_cols_array_2d(&rows).transpose())
}

/// Refuse a matrix without an inverse, naming the rows that leave a pixel without one ray or a ray without an order.
fn invertible(name: &str, matrix: DMat4) -> Result<(), Error> {
    const ROWS: [&str; 4] = ["x", "y", "z", "w"];
    let unit: [DVec4; 4] = std::array::from_fn(|row| matrix.row(row).normalize_or_zero());
    if DMat4::from_cols(unit[0], unit[1], unit[2], unit[3]).determinant().abs() > SINGULAR {
        return Ok(());
    }
    let empty = (0..4).find(|&row| unit[row] == DVec4::ZERO);
    let pair = (0..4)
        .flat_map(|a| (0..a).map(move |b| (b, a)))
        .find(|&(a, b)| 1. - unit[a].dot(unit[b]).abs() < SINGULAR);
    let why = match (empty, pair) {
        (Some(row), _) => format!("its {} row {row} is empty", ROWS[row]),
        (_, Some((2, 3))) => "its z and w rows repeat each other, as when near equals far".to_owned(),
        (_, Some((a, b))) => format!("its {} and {} rows repeat each other", ROWS[a], ROWS[b]),
        _ => "its rows depend on each other, as with an angle or a size of zero".to_owned(),
    };
    bad(format!("{name} has no inverse, so a pixel has no single ray: {why}"))
}

fn rigid(view: DMat4) -> bool {
    let turn = DMat3::from_mat4(view);
    (turn * turn.transpose()).abs_diff_eq(DMat3::IDENTITY, RIGID) && turn.determinant() > 0.
}

impl Camera {
    pub(super) fn from_matrices(given: &Matrices, base: Option<&Self>) -> Result<Self, Error> {
        let range = |matrix: DMat4| match given.clip.unwrap_or_default() {
            Clip::ZeroOne => matrix,
            Clip::Gl => DMat4::from_cols(DVec4::X, DVec4::Y, DVec4::Z * 0.5, DVec4::new(0., 0., 0.5, 1.)) * matrix,
            Clip::Reversed => DMat4::from_cols(DVec4::X, DVec4::Y, -DVec4::Z, DVec4::new(0., 0., 1., 1.)) * matrix,
        };
        let look_at = base.and_then(|base| base.look_at);
        if let Some(whole) = &given.matrix {
            if given.view.is_some() || given.projection.is_some() {
                return bad("give matrix, the projection times the view, or view and projection apart");
            }
            let whole = range(matrix("matrix", whole)?);
            invertible("matrix", whole)?;
            return Ok(Self {
                look_at,
                ..Self::split(whole)?
            });
        }
        let kept = base.map_or(DMat4::IDENTITY, |base| base.view);
        let view = given.view.as_ref().map_or(Ok(kept), |view| matrix("view", view))?;
        if view.row(3) != DVec4::W {
            return bad(format!(
                "the last row of view is {:?}, not [0, 0, 0, 1]; give view.T if it is transposed, or matrix= if it \
                 already holds the projection",
                view.row(3).to_array()
            ));
        }
        invertible("view", view)?;
        let Some(projection) = &given.projection else {
            let lens = base.copied().unwrap_or_else(|| Self::perspective(view, FOV, 1.));
            return if rigid(view) {
                Ok(Self { view, ..lens })
            } else {
                bad("view scales or mirrors; give projection with it")
            };
        };
        let projection = range(matrix("projection", projection)?);
        invertible("projection", projection)?;
        let last = projection.row(3);
        let centred = projection.w_axis.truncate().truncate() == DVec2::ZERO;
        let straight = projection.z_axis.truncate().truncate() == DVec2::ZERO;
        // Parallel rays run along (x, y, -1), and what they meet first has the least depth.
        let ray = DMat2::from_cols(
            projection.x_axis.truncate().truncate(),
            projection.y_axis.truncate().truncate(),
        )
        .inverse()
            * projection.z_axis.truncate().truncate();
        let ordered = projection.row(2).truncate().dot(ray.extend(-1.)) > 0.;
        let scale = match last.to_array() {
            [0., 0., z, 0.] if z < 0. && centred => -z,
            [0., 0., 0., w] if w > 0. && ordered => w,
            [_, _, 0., w] if w > 0. && ordered && straight => w,
            _ => 0.,
        };
        let camera = if scale == 0. || !rigid(view) {
            Self::split(projection * view)?
        } else {
            Self::shaped(view, projection * scale.recip())?
        };
        Ok(Self { look_at, ..camera })
    }

    /// Read a rigid view and what is left of the projection out of their product.
    fn split(whole: DMat4) -> Result<Self, Error> {
        let axis = |row: usize| whole.row(row).truncate();
        let solve = |planes: [usize; 3]| {
            let [a, b, c] = planes.map(|row| whole.row(row));
            let turn = DMat3::from_cols(a.truncate(), b.truncate(), c.truncate()).transpose();
            turn.inverse() * -DVec3::new(a.w, b.w, c.w)
        };
        let unit = |row: usize| axis(row).normalize_or_zero();
        let middle = unit(0).cross(unit(1));
        if middle.length() < SINGULAR {
            return bad(BEYOND);
        }
        // Rays that meet this far away are parallel.
        let spreads = axis(3).length() > SINGULAR * whole.row(3).length();
        let perspective = spreads && middle.dot(unit(3)).abs() > RIGID;
        let (eye, forward, scale) = if perspective {
            (solve([0, 1, 3]), unit(3), axis(3).length())
        } else {
            let eye = solve([0, 1, 2]);
            let scale = whole.row(3).dot(eye.extend(1.));
            let along = middle.normalize();
            (eye, along * (axis(2).dot(along) * scale).signum(), scale)
        };
        if scale.abs() < SINGULAR * whole.row(3).length() {
            return bad(BEYOND);
        }
        let up = axis(1).reject_from_normalized(forward) * scale.signum();
        let view = look_to_mat4(eye, forward, up.normalize());
        let mut projection = whole * view.inverse() * scale.recip();
        // Rounding must not tilt the rows that make it one kind of camera.
        projection.x_axis.y = 0.;
        let last = if perspective {
            projection.w_axis = DVec4::Z * projection.w_axis.z;
            -DVec4::Z
        } else {
            projection.z_axis = DVec4::Z * projection.z_axis.z;
            let [a, b] = if spreads {
                [projection.x_axis.w, projection.y_axis.w]
            } else {
                [0.; 2]
            };
            DVec4::new(a, b, 0., 1.)
        };
        for column in 0..4 {
            projection.col_mut(column).w = last[column];
        }
        Self::shaped(view, projection)
    }

    /// A camera whose picture has the shape that leaves pixels square.
    fn shaped(view: DMat4, projection: DMat4) -> Result<Self, Error> {
        let mut camera = Self {
            view,
            projection,
            aspect: 1.,
            look_at: None,
        };
        if camera.is_perspective() && projection.w_axis.z >= 0. {
            return bad(
                "this projection puts what is far in front of what is near; give clip=\"reversed\" if its depth runs \
                 from 1 at the near plane to 0, or check the sign of its z row",
            );
        }
        let plane = camera.plane();
        camera.aspect = plane.row(1).length_squared() / plane.determinant().abs();
        Ok(camera)
    }
}
