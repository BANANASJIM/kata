//! Bind surface samples and follow their supports on a new mesh.
mod amount;
mod anchors;
mod attachment;
pub mod cage;
pub mod clearance;
pub mod conform;
pub mod extract;
mod feature_curves;
mod follow;
pub mod geodesic_chains;
mod harmonic;
pub mod harmonic_weights;
mod kinds;
pub mod layer;
mod meet;
mod outside;
pub mod placement;
mod quad_grid;
pub mod relax;
pub mod relief;
mod replay;
mod sheet;
mod shells;
mod slide;
mod strips;
pub mod surface;
pub mod surface_curves;
mod tmop;
pub mod uv_unwrap;

use amount::{Amount, Channel, Inherit};
use anchors::Sample;
pub use anchors::{Found, Places, cut_since, mirrored};
pub use attachment::{Attachment, Target};
pub use follow::selected_rows;
pub use kata_geodesic::{Flip, Flipped, flip_caps, flip_caps_with_ids};
use kinds::{End, Kind, Rigid, fit, fit_shell};
pub use shells::{components, count_split_faces, grouped_shells, labels};
use std::collections::{BTreeSet, HashMap};

pub type Rows = HashMap<u64, Vec<usize>>;

#[derive(Default)]
struct Connections {
    groups: Vec<Attachment>,
}

impl Connections {
    fn name_free(&self, id: &str) -> Result<(), String> {
        if self.groups.iter().any(|g| g.id == id) {
            return Err(format!("{id} already names a connection. Give it another id"));
        }
        Ok(())
    }

    fn active_ids(&self) -> BTreeSet<u64> {
        self.groups
            .iter()
            .flat_map(|g| g.points.iter().map(|(id, _)| *id))
            .collect()
    }
}

#[cfg(test)]
mod tests;
