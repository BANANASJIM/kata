//! Crown that welds two opposing guide banks along a recessed `root_seam`.

mod crown;
mod emit;
mod record;
pub mod seam;

use self::crown::Crown;
use self::record::record_parting;
use self::seam::{PartingLayout, root_clearance_warning, root_clearances};
use super::Shell;
use crate::builder::CardBuilder;
use crate::report::PartingRecord;
use crate::sheet::ring::LobeRing;
use crate::spec::CanopySpec;
use crate::station::SampledStation;

/// Welds two opposing guide banks along a shared recessed `root_seam` curve with smooth crown shoulders.
///
/// Returns the measured crown and a warning about roots that sit too close to the seam.
pub fn cap_parted_crown_seam(
    shell: &Shell<'_>,
    builder: &mut CardBuilder,
    spec: &CanopySpec,
    parting: &PartingLayout,
    rings_0: &[LobeRing],
    stations_0: &[SampledStation],
    root_flute_avg: f64,
) -> (PartingRecord, Option<String>) {
    let mut crown = Crown::ridge(shell, builder, parting, rings_0, stations_0, spec, root_flute_avg);
    let clearances = root_clearances(&parting.polyline, stations_0, |tau| crown.sample(tau).normal);
    let warning = spec.seam_depth_m.and_then(|depth_m| {
        let ids: Vec<i32> = shell.strands.iter().map(|strand| strand.id).collect();
        root_clearance_warning(&clearances, &ids, depth_m)
    });
    let record = record_parting(shell, builder, &crown, parting, rings_0, &clearances);
    crown.emit_boundary_shoulders(shell, builder, parting, rings_0, stations_0, spec.wrap);

    let open_end_caps = !spec.wrap && shell.ctx.section.closed && spec.cap_roots;
    for (i, (ring, st)) in rings_0.iter().zip(stations_0).enumerate() {
        emit::emit_strand_crown(shell, builder, &crown, parting, i, ring, st, spec.wrap, open_end_caps);
    }
    if open_end_caps {
        emit::emit_open_end_caps(shell, builder, &crown, parting, stations_0);
    }
    (record, warning)
}
