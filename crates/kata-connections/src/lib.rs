//! Bind surface samples and follow their supports on a new mesh.
mod amount;
mod anchors;
mod attachment;
pub mod clearance;
pub mod conform;
mod field;
mod follow;
mod harmonic;
mod kinds;
pub mod layer;
mod meet;
pub mod placement;
mod replay;
mod shells;
mod slide;

use amount::{Amount, Channel, Inherit};
use anchors::Sample;
pub use attachment::Attachment;
pub use follow::selected_rows;
use kinds::{End, Kind, Rigid, fit};
pub use shells::{components, labels};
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
