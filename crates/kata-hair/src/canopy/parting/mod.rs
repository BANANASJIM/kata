//! Crown that joins two opposing guide banks along a recessed `root_seam`.

mod crown;
pub mod curve;
mod emit;
mod record;
pub mod seam;

use self::crown::CrownSurface;
use self::emit::emit_crown;
use self::record::record_parting;
use self::seam::{PartingLayout, root_clearance_warning};
use super::Shell;
use super::rings::Station;
use crate::builder::CardBuilder;
use crate::report::PartingRecord;
use crate::spec::CanopySpec;

/// Joins both banks along the seam; `stations` are the first two of the shell.
///
/// Returns the measured crown and a warning about roots that sit too close to the seam.
pub fn cap_parted_crown_seam(
    shell: &Shell<'_>,
    builder: &mut CardBuilder,
    spec: &CanopySpec,
    parting: &PartingLayout,
    stations: [&Station; 2],
    root_flute: f64,
) -> (PartingRecord, Option<String>) {
    let surface = CrownSurface::new(shell, parting, stations, spec.seam_depth_m, root_flute);
    emit_crown(shell, builder, &surface, stations[0], spec.wrap);
    let clearances = parting.clearances();
    let warning = spec.seam_depth_m.and_then(|depth_m| {
        let ids: Vec<i32> = shell.strands.iter().map(|strand| strand.id).collect();
        root_clearance_warning(&clearances, &ids, depth_m)
    });
    (record_parting(shell, &surface, stations[0], &clearances), warning)
}
