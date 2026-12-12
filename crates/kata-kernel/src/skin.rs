use std::collections::BTreeMap;

use kata_model::{Anchor, Mesh};
use serde::Serialize;

#[derive(Debug, Serialize)]
pub struct Weights {
    pub joints: [u16; 4],
    pub weights: [f32; 4],
    pub dropped: f32,
}

pub fn blend(influences: impl IntoIterator<Item = (u16, f32)>) -> Result<Weights, String> {
    let mut sums = BTreeMap::new();
    for (joint, weight) in influences {
        if !weight.is_finite() || weight < 0.0 {
            return Err(format!(
                "joint {joint} weight {weight}; expected a finite non-negative weight"
            ));
        }
        if weight > 0.0 {
            *sums.entry(joint).or_insert(0.0_f32) += weight;
        }
    }
    let mut ranked: Vec<_> = sums.into_iter().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut result = Weights {
        joints: [0; 4],
        weights: [0.0; 4],
        dropped: 0.0,
    };
    let (kept, rest) = ranked.split_at(ranked.len().min(result.weights.len()));
    let total: f32 = kept.iter().map(|i| i.1).sum();
    if total == 0.0 || !total.is_finite() {
        return Err("need a positive finite sum of weights".into());
    }
    result.dropped = rest.iter().map(|i| i.1).sum();
    for (slot, &(joint, weight)) in kept.iter().enumerate() {
        result.joints[slot] = joint;
        result.weights[slot] = weight / total;
    }
    Ok(result)
}

pub fn transfer(mesh: &Mesh, anchor: Anchor) -> Result<Weights, String> {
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
    blend(influences).map_err(|e| format!("face {}: {e}", anchor.face))
}
