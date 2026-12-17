//! Identify the captures held at or after their placement in the recipe.
use crate::{Error, recipe::edit};
use kata_model::{Freeze, Mesh};
use serde_json::{Value, json};
use std::collections::BTreeSet;

pub(super) struct Holds(Vec<(String, Option<BTreeSet<u64>>)>);

impl Holds {
    pub fn new(mesh: &Mesh, index: usize) -> Result<Self, Error> {
        // Live links are placed together at the first one. A whole freeze before
        // a live link starts a new input and cannot mask that later placement.
        let start = super::origin(&mesh.recipe, index);
        let mut holds = Vec::new();
        for (i, step) in mesh.recipe.iter().enumerate().skip(start) {
            if step.freeze.is_off() {
                continue;
            }
            let ids = match &step.freeze {
                Freeze::Whole(_) => None,
                _ => Some(edit::selection(step.output.as_deref().unwrap_or(mesh), step)?),
            };
            holds.push((step.name(i), ids));
        }
        Ok(Self(holds))
    }

    pub fn describe(&self, row: &mut Value, ids: impl Iterator<Item = u64>, details: bool) {
        let mut by = BTreeSet::new();
        let mut frozen = Vec::new();
        if !self.0.is_empty() {
            for id in ids {
                let mut held = false;
                for (name, selection) in &self.0 {
                    if selection.as_ref().is_none_or(|s| s.contains(&id)) {
                        by.insert(name);
                        held = true;
                    }
                }
                if held {
                    frozen.push(id);
                }
            }
        }
        row["frozen_count"] = json!(frozen.len());
        if !by.is_empty() {
            row["frozen_by"] = json!(by);
        }
        if details {
            row["frozen"] = json!(frozen);
        }
    }
}
