//! Vertical bands of one strand's UV slot: body and cleft walls.

use kata_lib::curve::to_f32;

use crate::blend::interval_share;

const CROTCH_V_FRAC: f64 = 0.05;
const CROTCH_V_GAP_FRAC: f64 = 0.025;
/// Share of a cleft slot left empty between two side walls.
const CLEFT_SLOT_GAP_FRAC: f64 = 0.04;

/// UV1 rectangle and smooth group of one side wall.
pub struct CleftSlot {
    u: [f64; 2],
    v: [f64; 2],
    /// Where the wall starts and ends along the strand.
    span: [f64; 2],
    pub group: u32,
}

impl CleftSlot {
    /// The left (0) or right (1) edge of the slot.
    pub const fn u_at(&self, edge: usize) -> f32 {
        to_f32(self.u[edge])
    }

    pub fn v_at(&self, at: f64) -> f32 {
        let share = interval_share(self.span[0], self.span[1], at);
        to_f32((self.v[1] - self.v[0]).mul_add(share, self.v[0]))
    }
}

/// The `CROTCH_V_FRAC` band below a strand's inner wall, cut into one slot per side wall.
pub struct CleftBand {
    u: [f64; 2],
    v: [f64; 2],
    slots: usize,
    taken: usize,
}

impl CleftBand {
    /// Takes the band from the end of `body_v`, which it shortens only when there are walls to place.
    pub fn reserve(inner_u: [f64; 2], body_v: &mut [f64; 2], slots: usize) -> Self {
        let height = (body_v[1] - body_v[0]).max(0.0);
        let v = [height.mul_add(-CROTCH_V_FRAC, body_v[1]), body_v[1]];
        if slots > 0 {
            body_v[1] = height.mul_add(-CROTCH_V_GAP_FRAC, v[0]);
        }
        Self {
            u: inner_u,
            v,
            slots,
            taken: 0,
        }
    }

    /// The next free slot, for a wall over `span`.
    #[allow(clippy::cast_precision_loss)]
    pub fn take(&mut self, span: [f64; 2], group: u32) -> CleftSlot {
        debug_assert!(self.taken < self.slots);
        let width = (self.u[1] - self.u[0]) / self.slots as f64;
        let start = width.mul_add(self.taken as f64, self.u[0]);
        self.taken += 1;
        CleftSlot {
            u: [start, width.mul_add(1.0 - CLEFT_SLOT_GAP_FRAC, start)],
            v: self.v,
            span,
            group,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_wall_without_length_maps_to_the_ends_of_its_slot() {
        let mut body_v = [0.0, 1.0];
        let slot = CleftBand::reserve([0.0, 1.0], &mut body_v, 1).take([0.5, 0.5], 0);
        let ends = slot.v.map(|v| to_f32(v).to_bits());
        assert_eq!([0.4, 0.5].map(|at| slot.v_at(at).to_bits()), ends);
    }
}
