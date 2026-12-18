//! What the solve produced, checked with Kata's own geometry rather than Stark's.
use super::Object;
use glam::DVec3;
use kata_lib::{
    intersect::{Surface, intersecting_faces, self_intersecting_faces, surface as triangles},
    project::Projector,
};
use serde_json::{Value, json};
use std::collections::BTreeMap;

pub(super) fn surface(object: &Object, x: &[DVec3]) -> Result<Surface, String> {
    triangles(&points(object, x), &object.mesh.indices).ok_or_else(|| "cannot build its surface".into())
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
    let surfaces = objects
        .iter()
        .zip(x)
        .zip(names)
        .map(|((o, x), name)| surface(o, x).map_err(|e| format!("{name}: {e}")))
        .collect::<Result<Vec<_>, _>>()?;
    let mut issues = vec![];
    for (i, s) in surfaces.iter().enumerate() {
        let hits = self_intersecting_faces(s, 0.).crossing;
        if !hits.is_empty() {
            issues.push(json!({"parts": [names[i], names[i]], "crossing": hits}));
        }
    }
    let mut distances = vec![];
    for &[a, b] in pairs.iter().filter(|[a, b]| a != b) {
        let (a, b) = (a as usize, b as usize);
        let hits = intersecting_faces(&surfaces[a], &surfaces[b], 0.).crossing;
        if !hits.is_empty() {
            issues.push(json!({"parts": [names[a], names[b]], "crossing": hits}));
        }
        let gap =
            closest(&objects[a], &x[a], &objects[b], &x[b])?.min(closest(&objects[b], &x[b], &objects[a], &x[a])?);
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

/// The smallest distance from a point of one surface to the other surface.
fn closest(from: &Object, xf: &[DVec3], to: &Object, xt: &[DVec3]) -> Result<f64, String> {
    let mut mesh = to.mesh.clone();
    mesh.positions = points(to, xt).into();
    let projector = Projector::new(&mesh, None)?;
    Ok(points(from, xf)
        .into_iter()
        .map(|p| f64::from(projector.closest(p).distance))
        .fold(f64::INFINITY, f64::min))
}

pub(super) fn fixed_drift(objects: &[Object], x: &[Vec<DVec3>]) -> f64 {
    objects
        .iter()
        .zip(x)
        .filter(|(o, _)| !o.pinned())
        .flat_map(|(o, x)| (0..x.len()).filter(|&i| o.fixed[i]).map(|i| x[i].distance(o.start[i])))
        .fold(0., f64::max)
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
    })
}
