//! Compatibility with the original multi-patch settings.
use kata_connections::Rows;
pub use kata_connections::{Link, Patch};
use kata_model::Mesh;
use serde::{Deserialize, Serialize};
use serde_json::Value;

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

    pub fn edit(
        &self,
        mesh: &Mesh,
        supports: &[&Mesh],
        links: &[Link],
        lookup: &Rows,
    ) -> Result<(Mesh, Value), String> {
        super::check_rest(mesh, 1., 1.)?;
        if links.iter().map(|link| &link.patch).ne(&self.patches) {
            return Err(super::REBIND.into());
        }
        kata_connections::follow_patches(mesh, supports, links, lookup, &self.fixed)
    }
}
