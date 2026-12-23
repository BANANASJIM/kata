//! Side walls that close a lobe's volume where it has parted from its neighbor.

use glam::DVec3;

use super::row::WallSpan;
use crate::builder::{CardBuilder, PolyCorner};
use crate::uv::bands::CleftSlot;
use crate::uv::map_u;

/// Widest share of the lobe's UV0 width that one side wall covers.
const MAX_U0_SHARE: f64 = 0.5;

/// One end of a side wall.
pub struct RimRow {
    /// Outer and inner rim point; equal where the rim has closed.
    pub rim: [u64; 2],
    /// Width of the lobe here.
    pub width: f64,
    pub u0_range: [f64; 2],
    pub v0: f32,
    /// Place along the slot's span.
    pub at: f64,
    pub s: DVec3,
    pub t: DVec3,
}

impl RimRow {
    /// Both corners in the order that makes the wall face away from the lobe: outer to inner on the right side.
    fn corners(&self, builder: &CardBuilder, side: usize, slot: &CleftSlot) -> [PolyCorner; 2] {
        let [out, inn] = self.rim.map(|id| builder.point(id));
        let share = (out.distance(inn) / self.width.max(f64::MIN_POSITIVE)).min(MAX_U0_SHARE);
        let outward = self.t.cross(self.s);
        let (order, u0, across) = if side == 1 {
            ([0, 1], [1.0 - share, 1.0], (inn - out).normalize_or(-outward))
        } else {
            ([1, 0], [0.0, share], (out - inn).normalize_or(outward))
        };
        [0, 1].map(|k: usize| PolyCorner {
            point_id: self.rim[order[k]],
            smooth_group: slot.group,
            uv0: [map_u(self.u0_range, u0[k]), self.v0],
            uv1: [slot.u_at(k), slot.v_at(self.at)],
            tangent_u: across,
            tangent_v: -self.t,
            flow: [0.0, -1.0],
        })
    }
}

/// Emits the wall `[a.out, b.out, b.in, a.in]`, a triangle where `b` has closed its rim.
///
/// The strips beside the wall already measure its rims, so it belongs to no event.
pub fn side_wall(builder: &mut CardBuilder, span: &WallSpan<'_>, [a, b]: [&RimRow; 2], side: usize, slot: &CleftSlot) {
    let (top, bottom) = (a.corners(builder, side, slot), b.corners(builder, side, slot));
    builder.set_zone(span.zone, None);
    builder.set_column(if side == 0 { 0 } else { span.section.right_edge });
    if b.rim[0] == b.rim[1] {
        let mut tip = bottom[0];
        tip.uv0[0] = f32::midpoint(bottom[0].uv0[0], bottom[1].uv0[0]);
        tip.uv1[0] = f32::midpoint(bottom[0].uv1[0], bottom[1].uv1[0]);
        builder.push_tri([top[0], tip, top[1]], span.regions, false, span.strand);
    } else {
        builder.push_quad([top[0], bottom[0], bottom[1], top[1]], span.regions, false, span.strand);
    }
}
