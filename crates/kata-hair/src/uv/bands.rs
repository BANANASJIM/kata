//! Vertical bands of one canopy strand's UV slot: crown, body, crotch and caps.

use super::slots::StrandUvSlot;
use crate::builder::split_cap_v_ranges;

const CROTCH_V_FRAC: f64 = 0.05;
const CROTCH_V_GAP_FRAC: f64 = 0.025;
pub const CROWN_CAP_V_FRAC: f64 = 0.04;

pub struct StrandCanopyUv {
    pub u0_range: [f64; 2],
    pub v0_body_range: [f64; 2],
    pub v0_crown_top: f64,
    pub uv1_outer_u: [f64; 2],
    pub uv1_inner_u: [f64; 2],
    pub uv1_outer_body_v: [f64; 2],
    pub uv1_outer_crown_top: f64,
    pub uv1_outer_crotch_v: [f64; 2],
    pub uv1_inner_body_v: [f64; 2],
    pub uv1_inner_crotch_v: [f64; 2],
    pub uv1_root_cap_v: [f64; 2],
    pub uv1_tip_cap_v: [f64; 2],
}

#[allow(clippy::fn_params_excessive_bools)]
pub fn build_canopy_uv_bands(
    slot: &StrandUvSlot,
    has_seam_crotch: bool,
    has_root_cap: bool,
    has_tip_cap: bool,
    has_crown_dome_cap: bool,
) -> StrandCanopyUv {
    let dv0 = (slot.v0_range[1] - slot.v0_range[0]).max(0.0);
    let v0_crown_top = slot.v0_range[0];
    let v0_body_lo = if has_crown_dome_cap {
        dv0.mul_add(CROWN_CAP_V_FRAC, slot.v0_range[0])
    } else {
        slot.v0_range[0]
    };

    let dv1 = (slot.uv1_v_range[1] - slot.uv1_v_range[0]).max(0.0);
    let outer_crotch_h = dv1 * CROTCH_V_FRAC;
    let outer_crotch_gap = dv1 * CROTCH_V_GAP_FRAC;
    let uv1_outer_crotch_v = [slot.uv1_v_range[1] - outer_crotch_h, slot.uv1_v_range[1]];
    let outer_body_hi = if has_seam_crotch {
        slot.uv1_v_range[1] - outer_crotch_h - outer_crotch_gap
    } else {
        slot.uv1_v_range[1]
    };
    let uv1_outer_crown_top = slot.uv1_v_range[0];
    let outer_body_lo = if has_crown_dome_cap {
        dv1.mul_add(CROWN_CAP_V_FRAC, slot.uv1_v_range[0])
    } else {
        slot.uv1_v_range[0]
    };

    let (inner_body_0, uv1_root_cap_v, uv1_tip_cap_v) = split_cap_v_ranges(slot.uv1_v_range, has_root_cap, has_tip_cap);
    let inner_dv = (inner_body_0[1] - inner_body_0[0]).max(0.0);
    let inner_crotch_h = inner_dv * CROTCH_V_FRAC;
    let inner_crotch_gap = inner_dv * CROTCH_V_GAP_FRAC;
    let uv1_inner_crotch_v = [inner_body_0[1] - inner_crotch_h, inner_body_0[1]];
    let inner_body_hi = if has_seam_crotch {
        inner_body_0[1] - inner_crotch_h - inner_crotch_gap
    } else {
        inner_body_0[1]
    };

    StrandCanopyUv {
        u0_range: slot.u0_range,
        v0_body_range: [v0_body_lo, slot.v0_range[1]],
        v0_crown_top,
        uv1_outer_u: slot.uv1_outer_u,
        uv1_inner_u: slot.uv1_inner_u,
        uv1_outer_body_v: [outer_body_lo, outer_body_hi],
        uv1_outer_crown_top,
        uv1_outer_crotch_v,
        uv1_inner_body_v: [inner_body_0[0], inner_body_hi],
        uv1_inner_crotch_v,
        uv1_root_cap_v,
        uv1_tip_cap_v,
    }
}
