//! Resolve captured sites against the visible meshes, in capture order.
use crate::{Error, parse, recipe::edit::rows_by_id, typed};
use kata_anatomy::cover::Site;
use kata_connections::{Connections, Location, Rows, selected_rows};
use kata_kernel::field::referenced;
use kata_model::{Mesh, PartTree, SemanticPath};
use serde_json::{Value, json};
use std::cell::OnceCell;

pub(super) struct Trace<'a> {
    tree: &'a PartTree,
    pub mesh: &'a Mesh,
    pub details: bool,
    rows: OnceCell<Rows>,
    used: OnceCell<Vec<bool>>,
}

#[derive(Clone, Copy)]
pub(super) enum Sites<'a> {
    Links(&'a Connections, &'a [u64]),
    Cover(&'a [&'a Value]),
}

impl Sites<'_> {
    fn locations(&self, surface: Option<(&Mesh, &[u64])>) -> Result<Vec<Location>, Error> {
        match self {
            Self::Links(saved, ids) => Ok(saved.locations(ids)),
            Self::Cover(sites) => sites
                .iter()
                .map(|value| {
                    let site: Site = typed("cover site", value)?;
                    Ok(Location {
                        id: site.point_id,
                        anchor: site.anchor,
                        corners: surface.and_then(|(mesh, keys)| site.corners(mesh, keys)),
                    })
                })
                .collect(),
        }
    }
}

impl<'a> Trace<'a> {
    pub fn new(tree: &'a PartTree, path: &SemanticPath, details: bool) -> Self {
        Self {
            tree,
            mesh: &tree.parts[path],
            details,
            rows: OnceCell::new(),
            used: OnceCell::new(),
        }
    }

    fn positions(&self, sites: Sites<'_>, locations: &[Location]) -> Result<Vec<Option<[f32; 3]>>, String> {
        let rows = self.rows.get_or_init(|| rows_by_id(self.mesh));
        Ok(match sites {
            Sites::Links(_, ids) => {
                let used = self.used.get_or_init(|| referenced(self.mesh));
                selected_rows(used, rows, ids)?
                    .into_iter()
                    .map(|i| Some(self.mesh.positions[i]))
                    .collect()
            }
            Sites::Cover(_) => locations
                .iter()
                .map(|s| rows.get(&s.id).map(|r| self.mesh.positions[r[0]]))
                .collect(),
        })
    }

    pub fn describe(&self, row: &mut Value, sites: Sites<'_>) -> Result<(), Error> {
        let paused = row["paused"] == true;
        if !self.details && !paused {
            return Ok(());
        }
        let name = parse(row["support"].as_str().expect("support path"))?;
        let support = self.tree.parts.get(&name);
        if paused {
            row["missing_support"] = json!(support.is_none());
        }
        if !self.details {
            return Ok(());
        }
        let keys = support.map(Mesh::point_keys);
        let surface = support.zip(keys.as_deref());
        let locations = sites.locations(surface)?;
        Location::describe(row, &locations);
        if let Err(problem) = self.resolve(row, sites, &locations, surface) {
            row["problem"] = json!(problem);
        }
        Ok(())
    }

    fn resolve(
        &self,
        row: &mut Value,
        sites: Sites<'_>,
        locations: &[Location],
        surface: Option<(&Mesh, &[u64])>,
    ) -> Result<(), String> {
        let cover = matches!(sites, Sites::Cover(_));
        let positions = self.positions(sites, locations)?;
        row["positions_m"] = json!(positions);
        if !cover && surface.is_none() {
            return Err(format!(
                "missing support {}",
                row["support"].as_str().expect("support path")
            ));
        }
        let mut targets = Vec::with_capacity(locations.len());
        let mut lost = Vec::new();
        for (site, position) in locations.iter().zip(positions) {
            let target = surface.map_or(Ok(None), |(m, keys)| site.target(m, keys));
            let point = if cover { target.unwrap_or_default() } else { target? };
            if position.is_none() || (point.is_none() && row["missing_support"] != true) {
                lost.push(site.id);
            }
            targets.push(point);
        }
        row["targets_m"] = json!(targets);
        if cover {
            row["lost"] = json!(lost);
        }
        Ok(())
    }
}
