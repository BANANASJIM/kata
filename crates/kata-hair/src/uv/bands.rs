//! Vertical bands of one strand's UV slot: crown, body, cleft walls and caps.

use kata_lib::curve::to_f32;

use super::slots::StrandUvSlot;
use crate::blend::interval_share;
use crate::builder::split_cap_v_ranges;

const CROTCH_V_FRAC: f64 = 0.05;
const CROTCH_V_GAP_FRAC: f64 = 0.025;
/// Share of a cleft slot left empty between two side walls.
const CLEFT_SLOT_GAP_FRAC: f64 = 0.04;
pub const CROWN_CAP_V_FRAC: f64 = 0.04;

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

pub struct StrandCanopyUv {
    pub u0_range: [f64; 2],
    pub v0_body_range: [f64; 2],
    pub v0_crown_top: f64,
    pub uv1_outer_u: [f64; 2],
    pub uv1_inner_u: [f64; 2],
    pub uv1_outer_body_v: [f64; 2],
    pub uv1_outer_crown_top: f64,
    pub uv1_inner_body_v: [f64; 2],
    pub uv1_root_cap_v: [f64; 2],
    pub uv1_tip_cap_v: [f64; 2],
}

/// Splits `slot` for a canopy strand whose tree has `cleft_walls` side walls.
#[allow(clippy::fn_params_excessive_bools)]
pub fn build_canopy_uv_bands(
    slot: &StrandUvSlot,
    cleft_walls: usize,
    has_root_cap: bool,
    has_tip_cap: bool,
    has_crown_dome_cap: bool,
) -> (StrandCanopyUv, CleftBand) {
    let dv0 = (slot.v0_range[1] - slot.v0_range[0]).max(0.0);
    let v0_body_lo = if has_crown_dome_cap {
        dv0.mul_add(CROWN_CAP_V_FRAC, slot.v0_range[0])
    } else {
        slot.v0_range[0]
    };
    let dv1 = (slot.uv1_v_range[1] - slot.uv1_v_range[0]).max(0.0);
    let outer_body_lo = if has_crown_dome_cap {
        dv1.mul_add(CROWN_CAP_V_FRAC, slot.uv1_v_range[0])
    } else {
        slot.uv1_v_range[0]
    };
    let (mut uv1_inner_body_v, uv1_root_cap_v, uv1_tip_cap_v) =
        split_cap_v_ranges(slot.uv1_v_range, has_root_cap, has_tip_cap);
    let clefts = CleftBand::reserve(slot.uv1_inner_u, &mut uv1_inner_body_v, cleft_walls);
    let uv = StrandCanopyUv {
        u0_range: slot.u0_range,
        v0_body_range: [v0_body_lo, slot.v0_range[1]],
        v0_crown_top: slot.v0_range[0],
        uv1_outer_u: slot.uv1_outer_u,
        uv1_inner_u: slot.uv1_inner_u,
        uv1_outer_body_v: [outer_body_lo, slot.uv1_v_range[1]],
        uv1_outer_crown_top: slot.uv1_v_range[0],
        uv1_inner_body_v,
        uv1_root_cap_v,
        uv1_tip_cap_v,
    };
    (uv, clefts)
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
