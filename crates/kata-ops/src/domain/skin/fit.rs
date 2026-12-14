//! Solve once per material point and keep all seam copies in step.
use crate::{Error, input, recipe};
use kata_kernel::fit::{
    fit,
    strain::{Strain, Training},
};
use kata_kernel::weights::INFLUENCES;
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

    pub fn weights(
        &self,
        mesh: &Mesh,
        data: &Training<'_>,
        seed: Option<&[u16]>,
        strain: Option<&Strain>,
    ) -> Result<Mesh, Error> {
        let n = mesh.positions.len();
        let selected = &self.selected;
        let keys = mesh.point_keys();
        let start = seed.unwrap_or(data.candidates);
        if start.iter().any(|id| !data.candidates.contains(id)) {
            return Err(input("seed must be a subset of candidate joints"));
        }
        let (mut joints, mut weights) = match (&mesh.joints, &mesh.weights) {
            (Some(j), Some(w)) => (j.to_vec(), w.to_vec()),
            _ if selected.iter().map(Vec::len).sum::<usize>() < n => {
                return Err(input("partial fitting needs weights for the other vertices"));
            }
            _ => (vec![[0; INFLUENCES]; n], vec![[0.; INFLUENCES]; n]),
        };
        for copies in selected {
            let i = copies[0];
            for &copy in &copies[1..] {
                if data.samples.iter().any(|s| {
                    s.positions[i].map(f32::to_bits) != s.positions[copy].map(f32::to_bits)
                        || s.importance.is_some_and(|v| v[i].to_bits() != v[copy].to_bits())
                }) {
                    return Err(input(format!("sample seam copies disagree at point {}", keys[i])));
                }
            }
            let targets = data.samples.iter().map(|s| s.target(i));
            let reference = joints[i].into_iter().zip(weights[i]);
            let row = fit(
                start,
                mesh.positions[i].into(),
                targets,
                reference,
                data.prior_m,
                data.limit,
            )
            .map_err(input)?;
            for &copy in copies {
                joints[copy] = row.joints;
                weights[copy] = row.weights;
            }
        }
        let mut fitted = mesh.clone();
        fitted.joints = Some(joints.into());
        fitted.weights = Some(weights.into());
        if let Some(spec) = strain {
            data.refine(&mut fitted, mesh, selected, &self.leaders, spec)
                .map_err(input)?;
        }
        Ok(fitted)
    }
}
