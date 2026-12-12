use std::collections::BTreeMap;

use kata_model::Column;

pub const INFLUENCES: usize = 4;

pub type Skin = (Column<[u16; 4]>, Column<[f32; 4]>);

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct WeightError(String);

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
    if !(1..=INFLUENCES).contains(&limit) {
        return Err(WeightError(format!(
            "limit is {limit}; a vertex holds 1 to {INFLUENCES} influences"
        )));
    }
    let (mut joints, mut weights) = (Vec::new(), Vec::new());
    for row in rows {
        let mut sums: BTreeMap<u16, f32> = BTreeMap::new();
        for (joint, weight) in row.filter(|&(_, weight)| weight != 0.0) {
            *sums.entry(joint).or_default() += weight;
        }
        let mut ranked: Vec<(u16, f32)> = sums.into_iter().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        ranked.truncate(limit);
        let total: f32 = ranked.iter().map(|(_, weight)| weight).sum();
        let (mut slots, mut values) = ([0; 4], [0.0; 4]);
        for (slot, (joint, weight)) in ranked.into_iter().enumerate() {
            slots[slot] = joint;
            values[slot] = if total == 0.0 { weight } else { weight / total };
        }
        joints.push(slots);
        weights.push(values);
    }
    Ok((joints.into(), weights.into()))
}
