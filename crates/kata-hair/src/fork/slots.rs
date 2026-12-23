//! How the children of a fork share the trunk's width and UV space.

use glam::DVec3;

use crate::sheet::ring::LobeUv;
use crate::sweep::{BranchState, SweepContext};

/// Space left free in UV1 between two siblings, as a share of the trunk's UV1 width.
const SIBLING_GAP: f64 = 0.025;
/// Most of a child's own UV1 width that the space on one side may take.
const MAX_SIBLING_GAP_SHARE: f64 = 0.20;

/// One child and its interval of the trunk's width.
pub struct ChildSlot {
    pub segment: usize,
    /// Left and right end in the trunk's strip coordinate.
    pub share: [f64; 2],
    /// Free UV1 width on both sides once the child has parted from its siblings.
    gaps: [f64; 2],
}

/// Orders the children from left to right across the trunk and gives each a slot as wide as its share of their widths.
pub fn child_slots(ctx: &SweepContext<'_>, children: &[usize], junction: DVec3, across: DVec3) -> Vec<ChildSlot> {
    let first_vertex = |segment: usize| ctx.segments[segment].vertices[1];
    let mut ordered: Vec<(usize, f64)> = children
        .iter()
        .map(|&segment| {
            let direction = ctx.graph.positions[first_vertex(segment)] - junction;
            (segment, direction.normalize_or_zero().dot(across))
        })
        .collect();
    ordered.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

    let widths: Vec<f64> = ordered
        .iter()
        .map(|&(segment, _)| (f64::from(ctx.graph.widths[first_vertex(segment)]) * ctx.spec.width_scale).max(1e-4))
        .collect();
    let total: f64 = widths.iter().sum();
    let mut start = 0.0;
    let mut slots: Vec<ChildSlot> = ordered
        .into_iter()
        .zip(&widths)
        .map(|((segment, _), width)| {
            let share = [start, start + width / total];
            start = share[1];
            ChildSlot {
                segment,
                share,
                gaps: [0.0; 2],
            }
        })
        .collect();
    if let Some(last) = slots.last_mut() {
        last.share[1] = 1.0;
    }
    for right in 1..slots.len() {
        let narrower = slots[right - 1].width().min(slots[right].width());
        let gap = SIBLING_GAP.min(MAX_SIBLING_GAP_SHARE * narrower);
        slots[right - 1].gaps[1] = gap;
        slots[right].gaps[0] = gap;
    }
    slots
}

/// The part `share` of a UV interval.
fn part(range: [f64; 2], share: [f64; 2]) -> [f64; 2] {
    share.map(|s| (range[1] - range[0]).mul_add(s, range[0]))
}

impl ChildSlot {
    pub fn width(&self) -> f64 {
        self.share[1] - self.share[0]
    }

    /// The child's part of the trunk's UV space where the fork is open by `opening`.
    pub fn uv(&self, trunk: &BranchState, opening: f64) -> LobeUv {
        let [a, b] = self.share;
        let [left, right] = self.gaps.map(|gap| gap * opening);
        LobeUv {
            u0: part(trunk.u0_range, self.share),
            v0: trunk.v0_range,
            // The inner wall runs from right to left.
            u1: [
                part(trunk.uv1_outer_u, [a + left, b - right]),
                part(trunk.uv1_inner_u, [1.0 - b + right, 1.0 - a - left]),
            ],
            v1: [trunk.uv1_v_range, trunk.uv1_inner_v_range],
        }
    }
}
