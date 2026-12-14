//! Compose weighted axis rotations at registration sites and propagate their tangents.
use super::{Controls, Pair, Values};
use crate::{Error, input};
use glam::{DQuat, DVec3};
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Turn {
    name: String,
    pivot_m: [f64; 3],
    axis: [f64; 3],
    weights: Vec<(usize, f64)>,
}

pub(super) fn apply(turns: &[Turn], pairs: &mut [Pair], values: &mut Values) -> Result<Controls, Error> {
    let mut tangents = BTreeMap::<usize, BTreeMap<&str, DVec3>>::new();
    for turn in turns {
        if turn.name.is_empty() || turn.weights.is_empty() {
            return Err(input("supply a turn name and at least one weighted site"));
        }
        let pivot = DVec3::from(turn.pivot_m);
        let axis = DVec3::from(turn.axis)
            .try_normalize()
            .ok_or_else(|| input(format!("turn {} needs a nonzero axis", turn.name)))?;
        let angle = *values.entry(turn.name.clone()).or_default();
        for &(i, weight) in &turn.weights {
            let pair = pairs
                .get_mut(i)
                .ok_or_else(|| input(format!("turn {} references missing pair {i}", turn.name)))?;
            let rotation = DQuat::from_axis_angle(axis, angle * weight);
            let rotated = rotation * (DVec3::from(pair.target) - pivot);
            pair.target = (pivot + rotated).to_array();
            let row = tangents.entry(i).or_default();
            for v in row.values_mut() {
                *v = rotation * *v;
            }
            *row.entry(&turn.name).or_default() += axis.cross(rotated) * weight;
        }
    }
    let mut columns = Controls::new();
    for (i, row) in tangents {
        for (name, v) in row {
            columns.entry(name.to_owned()).or_default().push((i, v.to_array()));
        }
    }
    Ok(columns)
}
