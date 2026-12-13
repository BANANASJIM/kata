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
pub fn dominant(joints: [u16; 4], weights: [f32; 4]) -> (usize, f32) {
    let best = (0..INFLUENCES).fold(0, |best, slot| if weights[slot] > weights[best] { slot } else { best });
    (usize::from(joints[best]), weights[best])
}

#[must_use]
pub fn merged(joints: [u16; 4], weights: [f32; 4]) -> ([u16; 4], [f32; 4]) {
    let (mut slots, mut values, mut used) = ([0; 4], [0.0; 4], 0);
    for (joint, weight) in joints.into_iter().zip(weights).filter(|&(_, weight)| weight != 0.0) {
        if let Some(slot) = slots[..used].iter().position(|&known| known == joint) {
            values[slot] += weight;
        } else {
            (slots[used], values[used], used) = (joint, weight, used + 1);
        }
    }
    (slots, values)
}

pub fn limit(joints: &[[u16; 4]], weights: &[[f32; 4]], limit: usize) -> Result<Skin, WeightError> {
    packed(
        joints
            .iter()
            .zip(weights)
            .map(|(joints, weights)| joints.iter().copied().zip(weights.iter().copied())),
        limit,
    )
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
            "limit is {limit}; a vertex holds 1 to {INFLUENCES} influences"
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
    let mut sums: BTreeMap<u16, f32> = BTreeMap::new();
    for (joint, weight) in row.filter(|&(_, weight)| weight != 0.0) {
        *sums.entry(joint).or_default() += weight;
    }
    let mut ranked: Vec<_> = sums.into_iter().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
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
