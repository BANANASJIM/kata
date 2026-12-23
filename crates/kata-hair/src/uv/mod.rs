//! UV0 and UV1 layout of swept strands.

pub mod bands;
pub mod slots;

use kata_lib::curve::to_f32;

/// Maps a section coordinate `u_s` in `[0, 1]` into a horizontal UV interval.
pub fn map_u(range: [f64; 2], u_s: f64) -> f32 {
    to_f32((range[1] - range[0]).mul_add(u_s, range[0]))
}
