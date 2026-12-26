//! What the solve produced, checked with Kata's own geometry.
use super::Object;
use glam::DVec3;
use kata_lib::{
    distance,
    intersect::{intersecting_faces, self_intersecting_faces},
};
use serde_json::{Value, json};
use std::collections::BTreeMap;

/// Several triangles of a polygon can cross the same neighbour.
pub fn original_faces(a: &Object, b: &Object, hits: &[[u32; 2]]) -> Vec<[u64; 2]> {
    let mut pairs: Vec<_> = hits.iter().map(|&pair| original_pair(a, b, pair)).collect();
    pairs.sort_unstable();
    pairs.dedup();
    pairs
}

fn original_pair(a: &Object, b: &Object, [i, j]: [u32; 2]) -> [u64; 2] {
    let mut keys = [a.face_keys[i as usize], b.face_keys[j as usize]];
    if std::ptr::eq(a, b) {
        keys.sort_unstable();
    }
    keys
}

pub fn mesh<'a>(object: &'a Object, x: &'a [DVec3]) -> Option<distance::Mesh<'a>> {
    distance::Mesh::new(&x[..object.surface], &object.faces)
}

pub fn geometry(
    names: &[&String],
    objects: &[Object],
    problem: &kata_physics::Problem,
    audit_pairs: &[[u32; 2]],
    x: &[Vec<DVec3>],
    overlaps: &super::start::Overlaps,
) -> Result<Value, String> {
    let surfaces: Vec<_> = objects.iter().zip(x).map(|(o, x)| mesh(o, x)).collect();
    let mut issues = vec![];
    let mut self_hits = vec![None; objects.len()];
    for (i, surface) in surfaces.iter().enumerate() {
        let Some(s) = surface else { continue };
        let hits = self_intersecting_faces(&s.search, 0.).crossing;
        if !hits.is_empty() {
            self_hits[i] = hits.first().copied();
            let faces = original_faces(&objects[i], &objects[i], &hits);
            issues.push(json!({"parts": [names[i], names[i]], "crossing": faces}));
        }
    }

    let contacts = problem.pairs.iter().map(|p| (p, true));
    let passive = audit_pairs
        .iter()
        .filter(|p| !problem.pairs.contains(p))
        .map(|p| (p, false));
    let mut distances = vec![];
    let mut inherited = vec![];
    for (&[a, b], is_contact) in contacts.chain(passive) {
        let seen = overlaps.get(&[a, b]);
        let (a, b) = (a as usize, b as usize);
        let parts = [names[a], names[b]];
        let (Some(sa), Some(sb)) = (&surfaces[a], &surfaces[b]) else {
            return Err(format!("{} or {} has no contact face", names[a], names[b]));
        };
        let other = (a != b).then_some(sb);
        let crossing = if a == b {
            self_hits[a]
        } else {
            let mut hits = intersecting_faces(&sa.search, &sb.search, 0.).crossing;
            let first = hits.first().copied();
            if let Some(initial) = seen {
                let faces = original_faces(
                    &objects[a],
                    &objects[b],
                    &initial.pairs.iter().copied().collect::<Vec<_>>(),
                );
                let remaining: Vec<_> = hits.iter().copied().filter(|p| initial.crossing.contains(p)).collect();
                inherited.push(
                    json!({"parts":parts, "rest":faces, "crossing":original_faces(&objects[a],&objects[b],&remaining)}),
                );
                hits.retain(|p| !initial.crossing.contains(p));
            }
            if !hits.is_empty() {
                let faces = original_faces(&objects[a], &objects[b], &hits);
                issues.push(json!({"parts": parts, "crossing": faces}));
            }
            first
        };
        let nearest = crossing.map(|pair| (pair, 0.)).or_else(|| sa.nearest(other));
        if a != b && nearest.is_none() {
            return Err("cannot measure the distance between these parts".into());
        }
        let witness = nearest.map(|(pair, _)| original_pair(&objects[a], &objects[b], pair));
        let active_pairs = if is_contact {
            let cushion = problem.bodies[a].thickness_m + problem.bodies[b].thickness_m;
            sa.within(other, cushion)
                .filter(|(pair, _)| !seen.is_some_and(|s| s.pairs.contains(pair)))
                .count()
        } else {
            0
        };
        distances.push(json!({
            "parts": parts,
            "minimum_m": nearest.map(|(_, d)| d),
            "witness": witness,
            "active_pairs": active_pairs,
            "source": if is_contact { "contact" } else { "audit" },
        }));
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
        "inherited_rest_overlaps": inherited,
        "inverted_cells": inverted,
        "distances": distances,
    }))
}

pub fn inverted_cells(object: &Object, x: &[DVec3]) -> Vec<usize> {
    (0..object.cells.len())
        .filter(|&i| {
            let det = object.cells[i].elastic(x).determinant();
            !det.is_finite() || det <= 0.
        })
        .collect()
}

pub struct Reached {
    pub max_m: f64,
    pub point_id: Option<u64>,
    pub interior: Option<usize>,
    pub worst_excess: Option<(f64, String)>,
}

/// For each body with hard-pinned points (surface or interior): farthest target miss and worst tolerance excess.
pub fn reached(objects: &[Object], x: &[Vec<DVec3>]) -> Vec<Option<Reached>> {
    objects
        .iter()
        .zip(x)
        .map(|(o, x)| {
            let keys = o.mesh.point_keys();
            let mut best: Option<(f64, Option<u64>, Option<usize>)> = None;
            let mut worst_excess: Option<(f64, String)> = None;
            for (i, tol) in o.pin_tolerance.iter().enumerate() {
                let Some(&tol) = tol.as_ref() else { continue };
                let d = x[i].distance(o.target[i]);
                let (pid, int_idx, label) = if i < o.surface {
                    let id = keys[i];
                    (Some(id), None, format!("point ID {id}"))
                } else {
                    let idx = i - o.surface;
                    (None, Some(idx), format!("interior {idx}"))
                };
                if best.is_none_or(|(bd, _, _)| d > bd) {
                    best = Some((d, pid, int_idx));
                }
                if d > tol && worst_excess.as_ref().is_none_or(|(ed, _)| d > *ed) {
                    worst_excess = Some((d, label));
                }
            }
            best.map(|(max_m, point_id, interior)| Reached {
                max_m,
                point_id,
                interior,
                worst_excess,
            })
        })
        .collect()
}

pub fn body(object: &Object, x: &[DVec3]) -> Value {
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Body, prepare};
    use kata_model::Mesh;

    #[test]
    fn polygon_pairs_deduplicate_only_within_their_part_order() {
        let high = u64::MAX;
        let low = high - 1;
        let mesh = Mesh {
            positions: [[0., 0., 0.], [1., 0., 0.], [1., 1., 0.], [0., 1., 0.], [0., 0., 1.]].into(),
            indices: [[0, 1, 2], [0, 2, 3], [0, 3, 4]].into(),
            polygon_sizes: Some([4, 3].into()),
            face_ids: Some([high, low].into()),
            ..Mesh::default()
        };
        let make = || {
            prepare::body(&mesh, &Body::default(), None, false, true, None, (1e6, 1e-6))
                .expect("plate")
                .0
        };
        let part = make();
        let hits = [[0, 2], [1, 2], [2, 0]];
        assert_eq!(original_faces(&part, &part, &hits), [[low, high]]);
        assert_eq!(original_faces(&part, &make(), &hits), [[low, high], [high, low]]);
    }
}
