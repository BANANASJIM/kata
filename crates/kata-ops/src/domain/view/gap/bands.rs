//! Shape of the surface from its normals: broad direction, short-range ripple and long-range turn.
use super::grid::{Grid, float};
use super::settings::Bands;

pub(super) type Vec3 = [f64; 3];

pub(super) fn unit(v: Vec3) -> Vec3 {
    let norm = norm(v).max(1e-15);
    v.map(|c| c / norm)
}

pub(super) fn norm(v: Vec3) -> f64 {
    v.iter().map(|c| c * c).sum::<f64>().sqrt()
}

pub(super) fn sub(a: Vec3, b: Vec3) -> Vec3 {
    std::array::from_fn(|i| a[i] - b[i])
}

/// Chord length is well conditioned around zero, including for identical meshes.
pub(super) fn angle(a: Vec3, b: Vec3) -> f64 {
    (2.0 * (norm(sub(a, b)) / 2.0).min(1.0).asin()).to_degrees()
}

#[derive(Clone, Copy)]
enum Axis {
    Rows,
    Columns,
}

/// Sum over the clipped window of `radius` either side along one axis.
fn window<const N: usize>(data: &[[f64; N]], grid: Grid, radius: usize, axis: Axis) -> Vec<[f64; N]> {
    let (lines, len, gap, step) = match axis {
        Axis::Rows => (grid.width, grid.height, 1, grid.width),
        Axis::Columns => (grid.height, grid.width, grid.width, 1),
    };
    let mut out = vec![[0.0; N]; data.len()];
    let mut total = vec![[0.0; N]; len + 1];
    for line in 0..lines {
        let base = line * gap;
        for i in 0..len {
            total[i + 1] = std::array::from_fn(|k| total[i][k] + data[base + i * step][k]);
        }
        for i in 0..len {
            let (high, low) = (total[len.min(i + radius + 1)], total[i.saturating_sub(radius)]);
            out[base + i * step] = std::array::from_fn(|k| high[k] - low[k]);
        }
    }
    out
}

/// A clipped box sum in both directions.
pub(super) fn boxed<const N: usize>(data: &[[f64; N]], grid: Grid, radius: usize) -> Vec<[f64; N]> {
    window(&window(data, grid, radius, Axis::Rows), grid, radius, Axis::Columns)
}

fn blur(normals: &[Vec3], grid: Grid, radius: usize) -> Vec<Vec3> {
    let mut out = normals.to_vec();
    for _ in 0..3 {
        out = boxed(&out, grid, radius);
    }
    out.into_iter().map(unit).collect()
}

/// Neighbour `offset` cells along the axis, wrapping like a roll.
fn shifted<T: Copy>(data: &[T], grid: Grid, axis: Axis, offset: isize) -> Vec<T> {
    let (width, height) = (grid.width.cast_signed(), grid.height.cast_signed());
    (0..data.len())
        .map(|i| {
            let (row, col) = ((i / grid.width).cast_signed(), (i % grid.width).cast_signed());
            let (row, col) = match axis {
                Axis::Rows => ((row + offset).rem_euclid(height), col),
                Axis::Columns => (row, (col + offset).rem_euclid(width)),
            };
            data[(row * width + col).cast_unsigned()]
        })
        .collect()
}

pub(super) struct Shape {
    pub broad: Vec<Vec3>,
    pub ripple: Vec<[f64; 2]>,
    pub turn: Vec<[f64; 2]>,
}

/// Two perpendicular sections per pixel. A section missing any sample under its stencil stays NaN.
pub(super) fn shape(normal: &[Vec3], valid: &[bool], grid: Grid, bands: &Bands) -> Shape {
    let (fine, broad) = (blur(normal, grid, bands.fine), blur(normal, grid, bands.broad));
    let flags: Vec<[f64; 1]> = valid.iter().map(|&v| [f64::from(u8::from(v))]).collect();
    let mut ripple = vec![[f64::NAN; 2]; normal.len()];
    let mut turn = ripple.clone();
    for (k, axis) in [Axis::Rows, Axis::Columns].into_iter().enumerate() {
        let (short, long) = (bands.ripple_step, bands.turn_step);
        let full = |step: usize| -> Vec<bool> {
            let count = 2.0 * float(step) + 1.0;
            window(&flags, grid, step, axis)
                .iter()
                .map(|c| (c[0] - count).abs() < 0.5)
                .collect()
        };
        let (short_ok, long_ok) = (full(short), full(long));
        let (a, b) = (
            shifted(&fine, grid, axis, short.cast_signed()),
            shifted(&fine, grid, axis, -short.cast_signed()),
        );
        let (c, d) = (
            shifted(&broad, grid, axis, long.cast_signed()),
            shifted(&broad, grid, axis, -long.cast_signed()),
        );
        for i in 0..normal.len() {
            if short_ok[i] {
                let middle = unit(std::array::from_fn(|n| a[i][n] + b[i][n]));
                ripple[i][k] = angle(fine[i], middle);
            }
            if long_ok[i] {
                turn[i][k] = angle(c[i], d[i]);
            }
        }
    }
    Shape { broad, ripple, turn }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SIZE: usize = 120;

    /// Ripple and turn across the centre column for normals fanned by `angle` radians per pixel column.
    fn across(angle: impl Fn(f64) -> f64) -> (f64, f64) {
        let grid = Grid {
            width: SIZE,
            height: SIZE,
            pixels_per_e: 1.0,
            top: 0.0,
        };
        let bands = Bands {
            fine: 2,
            broad: 7,
            ripple_step: 8,
            turn_step: 12,
        };
        let normals: Vec<Vec3> = (0..SIZE * SIZE)
            .map(|i| {
                let a = angle(float(i % SIZE) - 60.0);
                [a.sin(), 0.0, a.cos()]
            })
            .collect();
        let shape = shape(&normals, &vec![true; SIZE * SIZE], grid, &bands);
        let centre = 60 * SIZE + 60;
        (shape.ripple[centre][1], shape.turn[centre][1])
    }

    #[test]
    fn an_arc_turns_without_rippling_and_flat_skin_does_neither() {
        let (ripple, turn) = across(f64::to_radians);
        assert!(ripple.abs() < 1e-6, "{ripple}");
        assert!((turn - 24.0).abs() < 1e-6, "{turn}");
        let (ripple, turn) = across(|x| (x * 0.0).to_radians());
        assert!(ripple.abs() < 1e-6 && turn.abs() < 1e-6);
    }

    #[test]
    fn a_short_wobble_is_ripple_not_turn() {
        let (ripple, turn) = across(|x| x.to_radians() + 0.12 * (std::f64::consts::PI * x / 8.0).cos());
        assert!(ripple > 5.0, "{ripple}");
        assert!((turn - 24.0).abs() < 1.0, "{turn}");
    }
}
