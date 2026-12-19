//! Multi-patch attachment settings.
use kata_connections::Rows;
pub use kata_connections::{Link, Patch};
use kata_model::Mesh;
use serde::{Deserialize, Serialize};

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub patches: Vec<Patch>,
    #[serde(default)]
    pub fixed: Vec<u64>,
}

impl Settings {
    pub fn bind(&self, mesh: &Mesh, supports: &[&Mesh], lookup: &Rows) -> Result<Vec<Link>, String> {
        kata_connections::bind_patches(&self.patches, mesh, supports, lookup)
    }
}
