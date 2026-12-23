//! Raw facts about the parted crown for the canopy report.

use super::crown::CrownSurface;
use super::emit::ridge_tau;
use crate::canopy::Shell;
use crate::canopy::rings::Station;
use crate::report::{Extreme, PartingRecord};

/// Measures the ridge, its strand intervals and the valley below the first rings.
///
/// `clearances` holds each strand's sideways root distance to the seam, in shell order.
pub fn record_parting(
    shell: &Shell<'_>,
    surface: &CrownSurface<'_>,
    first: &Station,
    clearances: &[f64],
) -> PartingRecord {
    let parting = surface.parting;
    let at = |value: f64, i: usize, station: u32, column: usize| Extreme {
        value,
        strand: shell.strands[i].id,
        segment: 0,
        station,
        curve_u: 0.0,
        column: u32::try_from(column).unwrap_or(u32::MAX),
    };
    let poles = [0, 1].map(|end| parting.pole_strands(end));
    let spans = parting.curve.ridge_spans;
    let mut record = PartingRecord {
        ridge_vertices: u32::try_from(spans + 1).unwrap_or(u32::MAX),
        pole_strands: poles.each_ref().map(|strands| {
            let mut ids: Vec<i32> = strands.iter().map(|&i| shell.strands[i].id).collect();
            ids.sort_unstable();
            ids
        }),
        seam_inset_m: parting.inset_m,
        min_owned_seam_len_m: Extreme::none(0.0),
        max_ridge_step_m: Extreme::none(0.0),
        valley_depth_m: [Extreme::none(0.0); 2],
        min_root_clearance_m: Extreme::none(0.0),
        depth_clamped: 0,
    };

    for (i, bounds) in parting.bounds.iter().enumerate() {
        if poles.iter().all(|strands| !strands.contains(&i)) {
            let [from, to] = bounds.map(|chi| parting.tau_at(i, chi));
            record
                .min_owned_seam_len_m
                .lower(at((to - from).abs() * parting.curve.length, i, 0, 0));
        }
    }
    let ridge: Vec<_> = (0..=spans).map(|p| surface.ridge(ridge_tau(p, spans))).collect();
    record.depth_clamped = u32::try_from(ridge.iter().filter(|point| point.depth_clamped).count()).unwrap_or(u32::MAX);
    for (p, pair) in ridge.windows(2).enumerate() {
        let shaping = parting.weights(ridge_tau(p + 1, spans));
        let strand = shaping.iter().max_by(|a, b| a.1.total_cmp(&b.1)).map_or(0, |&(i, _)| i);
        let step = (pair[1].height - pair[0].height).abs();
        record.max_ridge_step_m.raise(at(step, strand, 0, 0));
    }
    for (i, &clearance) in clearances.iter().enumerate() {
        let ridge = surface.ridge(parting.tau(i));
        let mut crest = Extreme::none(0.0);
        for (column, &point) in shell.strand_points(&first.samples, i, first.u).outer.iter().enumerate() {
            crest.raise(at((point - ridge.outer).dot(ridge.normal), i, shell.crown_rows, column));
        }
        record.valley_depth_m[0].lower(crest);
        record.valley_depth_m[1].raise(crest);
        record.min_root_clearance_m.lower(at(clearance, i, shell.crown_rows, 0));
    }
    record
}
