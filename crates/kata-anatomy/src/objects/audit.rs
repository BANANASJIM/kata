//! What the solve produced, checked with Kata's own geometry rather than Stark's.
use super::Object;
use glam::DVec3;
use kata_lib::{
    distance,
    intersect::{Surface, intersecting_faces, self_intersecting_faces, surface as triangles},
};
use serde_json::{Value, json};
use std::collections::BTreeMap;

/// The contact faces at `x`; `None` for a part that has none (a fixed part outside contacts can lose them all).
pub(super) fn surface(object: &Object, x: &[DVec3]) -> Option<Surface> {
    triangles(&points(object, x), &object.faces)
}

/// Face index pairs from a contact surface, as the parts' own triangle indices.
pub(super) fn original_faces(a: &Object, b: &Object, hits: &[[u32; 2]]) -> Vec<[u32; 2]> {
    hits.iter()
        .map(|&[i, j]| [a.face_ids[i as usize], b.face_ids[j as usize]])
        .collect()
}

fn points(object: &Object, x: &[DVec3]) -> Vec<[f32; 3]> {
    x[..object.surface].iter().map(|v| v.as_vec3().to_array()).collect()
}

pub(super) fn geometry(
    names: &[&String],
    objects: &[Object],
    pairs: &[[u32; 2]],
    x: &[Vec<DVec3>],
) -> Result<Value, String> {
    let surfaces: Vec<Option<Surface>> = objects.iter().zip(x).map(|(o, x)| surface(o, x)).collect();
    let mut issues = vec![];
    for (i, s) in surfaces.iter().enumerate() {
        let hits = s
            .as_ref()
            .map_or_else(Vec::new, |s| self_intersecting_faces(s, 0.).crossing);
        if !hits.is_empty() {
            let faces = original_faces(&objects[i], &objects[i], &hits);
            issues.push(json!({"parts": [names[i], names[i]], "crossing": faces}));
        }
    }
    let mut distances = vec![];
    for &[a, b] in pairs.iter().filter(|[a, b]| a != b) {
        let (a, b) = (a as usize, b as usize);
        let (Some(sa), Some(sb)) = (&surfaces[a], &surfaces[b]) else {
            return Err(format!("{} or {} has no contact face", names[a], names[b]));
        };
        let hits = original_faces(&objects[a], &objects[b], &intersecting_faces(sa, sb, 0.).crossing);
        let gap = if hits.is_empty() {
            gap(&objects[a], &x[a], &objects[b], &x[b])?
        } else {
            0.
        };
        if !hits.is_empty() {
            issues.push(json!({"parts": [names[a], names[b]], "crossing": hits}));
        }
        distances.push(json!({"parts": [names[a], names[b]], "minimum_m": gap}));
    }
    let inverted: BTreeMap<_, _> = names
        .iter()
        .zip(objects.iter().zip(x))
        .filter(|(_, (o, _))| !o.cells.is_empty())
        .map(|(name, (o, x))| (*name, inverted_cells(o, x)))
        .collect();
    Ok(json!({
        "crossing_free": issues.is_empty(),
        "issues": issues,
        "inverted_cells": inverted,
        "distances": distances,
    }))
}

pub(super) fn inverted_cells(object: &Object, x: &[DVec3]) -> Vec<usize> {
    (0..object.cells.len())
        .filter(|&i| object.cells[i].elastic(x).determinant() <= 0.)
        .collect()
}

/// The smallest distance between two surfaces, triangle against triangle in f64.
pub(super) fn gap(a: &Object, xa: &[DVec3], b: &Object, xb: &[DVec3]) -> Result<f64, String> {
    distance::gap(&xa[..a.surface], &a.faces, &xb[..b.surface], &b.faces)
        .ok_or_else(|| "cannot measure the distance between these parts".into())
}

/// For each body with fixed points: how far the farthest one ended from its target, and its point ID.
pub(super) fn reached(objects: &[Object], x: &[Vec<DVec3>]) -> Vec<Option<(f64, u64)>> {
    objects
        .iter()
        .zip(x)
        .map(|(o, x)| {
            let keys = o.mesh.point_keys();
            (0..o.surface)
                .filter(|&i| o.fixed[i])
                .map(|i| (x[i].distance(o.target[i]), keys[i]))
                .max_by(|a, b| a.0.total_cmp(&b.0))
        })
        .collect()
}

pub(super) fn body(object: &Object, x: &[DVec3]) -> Value {
    let xyz = |range: &[DVec3]| range.iter().map(DVec3::to_array).collect::<Vec<_>>();
    let peak = (0..object.surface)
        .map(|i| x[i].distance(object.start[i]))
        .fold(0., f64::max);
    let total: f64 = object.cells.iter().map(|c| c.volume).sum();
    let ratio = (!object.cells.is_empty()).then(|| {
        object
            .cells
            .iter()
            .map(|c| c.volume * c.elastic(x).determinant())
            .sum::<f64>()
            / total
    });
    json!({
        "positions_m": xyz(&x[..object.surface]),
        "interior_m": xyz(&x[object.surface..]),
        "volume_ratio": ratio,
        "peak_m": peak,
        "rest_digest": object.rest_digest,
    })
}
