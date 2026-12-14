//! Solve once per material point and keep all seam copies in step.
use crate::{Error, input, recipe};
use kata_kernel::fit::{Fit, Training, strain::Strain};
use kata_model::Mesh;
use std::collections::BTreeSet;

pub struct Layout {
    pub leaders: Vec<usize>,
    selected: Vec<Vec<usize>>,
}

impl Layout {
    pub fn new(mesh: &Mesh, selection: Option<&BTreeSet<u64>>) -> Self {
        let n = mesh.positions.len();
        let mut rows = recipe::edit::rows_by_id(mesh);
        if let Some(region) = selection {
            rows.retain(|key, _| region.contains(key));
        }
        let mut selected: Vec<_> = rows.into_values().collect();
        selected.sort_unstable_by_key(|copies| copies[0]);
        let mut leaders: Vec<_> = (0..n).collect();
        for copies in &selected {
            for &i in copies {
                leaders[i] = copies[0];
            }
        }
        Self { leaders, selected }
    }

    pub fn weights(&self, mesh: &Mesh, data: &Training<'_>, strain: Option<&Strain>) -> Result<Fit, Error> {
        if mesh.joints.is_none() && self.selected.iter().map(Vec::len).sum::<usize>() < mesh.positions.len() {
            return Err(input("partial fitting needs weights for the other vertices"));
        }
        let keys = mesh.point_keys();
        let mut ids = Vec::new();
        for copies in &self.selected {
            let i = copies[0];
            for &copy in &copies[1..] {
                if data.samples.iter().any(|s| {
                    s.positions[i].map(f32::to_bits) != s.positions[copy].map(f32::to_bits)
                        || s.importance
                            .is_some_and(|v| v.len() == mesh.positions.len() && v[i].to_bits() != v[copy].to_bits())
                }) {
                    return Err(input(format!("sample seam copies disagree at point {}", keys[i])));
                }
            }
            ids.push(i);
        }
        data.fit(mesh, &self.leaders, &ids, strain).map_err(input)
    }
}
