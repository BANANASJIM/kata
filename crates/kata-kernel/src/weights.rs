mod compress;
mod seams;
pub use compress::{Compression, Packed, compress, discarded};
pub use seams::{Seams, Undecided};
use std::collections::BTreeMap;

use kata_model::{Anchor, Column, Mesh};
use serde::Serialize;

pub const INFLUENCES: usize = 4;

pub type Skin = (Column<[u16; 4]>, Column<[f32; 4]>);

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct WeightError(String);

/// The joint holding the most weight (the first on a tie) and that weight.
#[must_use]
pub fn dominant(joints: &[u16], weights: &[f32]) -> (usize, f32) {
    let best = (0..weights.len()).fold(0, |best, slot| if weights[slot] > weights[best] { slot } else { best });
    (usize::from(joints[best]), weights[best])
}

#[must_use]
pub fn merged_row(joints: &[u16], weights: &[f32]) -> Vec<(u16, f32)> {
    let mut output = Vec::<(u16, f32)>::new();
    for (&joint, &weight) in joints.iter().zip(weights).filter(|&(_, w)| *w != 0.) {
        if let Some(known) = output.iter_mut().find(|v| v.0 == joint) {
            known.1 += weight;
        } else {
            output.push((joint, weight));
        }
    }
    output
}

pub fn pack(dense: &[f32], joints: usize, limit: usize) -> Result<Skin, WeightError> {
    let joint = |column: usize| {
        u16::try_from(column).map_err(|_| WeightError(format!("{joints} joint columns; joints are numbered 0..65536")))
    };
    let rows = dense
        .chunks(joints)
        .map(|row| (0..row.len()).map(|column| Ok((joint(column)?, row[column]))).collect())
        .collect::<Result<Vec<Vec<_>>, WeightError>>()?;
    packed(rows.into_iter().map(Vec::into_iter), limit)
}

fn packed(rows: impl Iterator<Item = impl Iterator<Item = (u16, f32)>>, limit: usize) -> Result<Skin, WeightError> {
    check_limit(limit)?;
    let (mut joints, mut weights) = (Vec::new(), Vec::new());
    for row in rows {
        let result = ranked(row, limit);
        joints.push(result.joints);
        weights.push(result.weights);
    }
    Ok((joints.into(), weights.into()))
}

fn check_limit(limit: usize) -> Result<(), WeightError> {
    if !(1..=INFLUENCES).contains(&limit) {
        return Err(WeightError(format!(
            "limit is {limit}; this packing operation accepts 1 to {INFLUENCES} influences"
        )));
    }
    Ok(())
}

#[derive(Debug, Serialize)]
pub struct Weights {
    pub joints: [u16; 4],
    pub weights: [f32; 4],
    pub dropped: f32,
}

pub fn pack_row(influences: impl IntoIterator<Item = (u16, f32)>, limit: usize) -> Result<Weights, WeightError> {
    check_limit(limit)?;
    Ok(ranked(influences.into_iter(), limit))
}

fn ranked(row: impl Iterator<Item = (u16, f32)>, limit: usize) -> Weights {
    let ranked = rank(row);
    let (kept, rest) = ranked.split_at(limit.min(ranked.len()));
    let total: f32 = kept.iter().map(|i| i.1).sum();
    let mut result = Weights {
        joints: [0; INFLUENCES],
        weights: [0.0; INFLUENCES],
        dropped: if kept.is_empty() {
            1.0
        } else {
            rest.iter().map(|i| i.1).sum()
        },
    };
    for (slot, &(joint, weight)) in kept.iter().enumerate() {
        result.joints[slot] = joint;
        result.weights[slot] = if total == 0.0 { weight } else { weight / total };
    }
    result
}

pub fn rank(row: impl Iterator<Item = (u16, f32)>) -> Vec<(u16, f32)> {
    let mut sums: BTreeMap<u16, f32> = BTreeMap::new();
    for (joint, weight) in row.filter(|&(_, weight)| weight.is_finite() && weight > 0.0) {
        *sums.entry(joint).or_default() += weight;
    }
    let mut ranked: Vec<_> = sums.into_iter().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    ranked
}

pub fn normalized(row: impl Iterator<Item = (u16, f32)>) -> Vec<(u16, f32)> {
    let mut ranked = rank(row);
    let sum: f32 = ranked.iter().map(|x| x.1).sum();
    if sum != 0. {
        for (_, v) in &mut ranked {
            *v /= sum;
        }
    }
    ranked
}

pub fn bind(mesh: &mut Mesh, rows: Vec<Vec<(u16, f32)>>) {
    let missing: Vec<_> = rows
        .iter()
        .map(|row| if row.iter().all(|&(_, w)| w == 0.) { 1. } else { 0. })
        .collect();
    let (joints, weights) = kata_model::skin_columns(rows, INFLUENCES);
    mesh.joints = Some(joints);
    mesh.weights = Some(weights);
    mesh.attributes.insert(
        kata_model::DROPPED_WEIGHT.into(),
        kata_model::Attribute::floats(1, missing),
    );
}

pub fn transfer(mesh: &Mesh, anchor: Anchor) -> Result<Weights, String> {
    Ok(ranked(interpolate(mesh, anchor)?.into_iter(), INFLUENCES))
}

pub fn interpolate(mesh: &Mesh, anchor: Anchor) -> Result<Vec<(u16, f32)>, String> {
    let (Some(joints), Some(weights)) = (&mesh.joints, &mesh.weights) else {
        return Err("weight transfer needs source joints and weights".into());
    };
    let face = mesh
        .indices
        .get(anchor.face as usize)
        .ok_or_else(|| format!("no face {}", anchor.face))?;
    let mut influences = Vec::new();
    for (&id, factor) in face.iter().zip(anchor.barycentric) {
        let vertex = id as usize;
        let Some((ids, values)) = joints.get(vertex).zip(weights.get(vertex)) else {
            return Err(format!("missing joints or weights at vertex {id}"));
        };
        influences.extend(ids.iter().zip(values).map(|(&joint, &weight)| (joint, weight * factor)));
    }
    Ok(influences)
}

#[cfg(test)]
mod tests {
    use super::rank;

    #[test]
    fn rank_ignores_nonpositive_and_nonfinite_weights() {
        let ranked = rank(
            [
                (0, f32::NAN),
                (1, f32::INFINITY),
                (2, -0.5),
                (3, 0.0),
                (4, 0.25),
                (5, 0.75),
            ]
            .into_iter(),
        );
        assert_eq!(ranked.len(), 2);
        assert_eq!(ranked[0].0, 5);
        assert!((ranked[0].1 - 0.75).abs() < 1e-6);
        assert_eq!(ranked[1].0, 4);
        assert!((ranked[1].1 - 0.25).abs() < 1e-6);
    }
}
