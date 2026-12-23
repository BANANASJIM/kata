//! Raw facts about the parted crown for the canopy report.

use super::crown::Crown;
use super::seam::PartingLayout;
use crate::builder::CardBuilder;
use crate::canopy::Shell;
use crate::report::{Extreme, PartingRecord};
use crate::sheet::ring::LobeRing;

/// Measures the ridge, its strand intervals and the valley below the first rings.
///
/// `clearances` holds each strand's sideways root distance to the seam, in shell order.
pub fn record_parting(
    shell: &Shell<'_>,
    builder: &CardBuilder,
    crown: &Crown,
    parting: &PartingLayout,
    rings_0: &[LobeRing],
    clearances: &[f64],
) -> PartingRecord {
    let at = |value: f64, i: usize, station: u32, column: usize| Extreme {
        value,
        strand: shell.strands[i].id,
        segment: 0,
        station,
        curve_u: 0.0,
        column: u32::try_from(column).unwrap_or(u32::MAX),
    };
    let taus: Vec<f64> = parting.right_taus.iter().chain(&parting.left_taus).copied().collect();
    let rooted = |beyond: fn(f64) -> bool| {
        let mut ids: Vec<i32> = shell
            .strands
            .iter()
            .zip(&taus)
            .filter(|&(_, &tau)| beyond(tau))
            .map(|(strand, _)| strand.id)
            .collect();
        ids.sort_unstable();
        ids
    };
    let mut record = PartingRecord {
        ridge_vertices: u32::try_from(crown.tau.len()).unwrap_or(u32::MAX),
        pole_strands: [rooted(|tau| tau <= 0.0), rooted(|tau| tau >= 1.0)],
        min_owned_seam_len_m: Extreme::none(0.0),
        max_ridge_step_m: Extreme::none(0.0),
        valley_depth_m: [Extreme::none(0.0); 2],
        min_root_clearance_m: Extreme::none(0.0),
        depth_clamped: 0,
    };

    let owned = crown.right_bounds.windows(2).chain(crown.left_bounds.windows(2));
    for (i, bounds) in owned.enumerate() {
        let span = (crown.tau[bounds[1]] - crown.tau[bounds[0]]).abs();
        record
            .min_owned_seam_len_m
            .lower(at(span * parting.polyline.total_len, i, 0, 0));
    }
    for pair in crown.ridge.windows(2) {
        let step = (pair[1].height - pair[0].height).abs();
        record.max_ridge_step_m.raise(at(step, pair[1].right_strand, 0, 0));
    }
    for point in &crown.ridge {
        record.depth_clamped += u32::from(point.depth_clamped);
    }
    for (i, (ring, &tau)) in rings_0.iter().zip(&taus).enumerate() {
        let ridge = crown.sample(tau);
        let mut crest = Extreme::none(0.0);
        for (column, &pid) in ring.outer.iter().enumerate() {
            let height = (builder.point(pid) - ridge.outer).dot(ridge.normal);
            crest.raise(at(height, i, shell.crown_rows, column));
        }
        record.valley_depth_m[0].lower(crest);
        record.valley_depth_m[1].raise(crest);
        record
            .min_root_clearance_m
            .lower(at(clearances[i], i, shell.crown_rows, 0));
    }
    record
}
