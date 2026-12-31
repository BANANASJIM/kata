//! The places that a surface leads to, when it moves.
use std::collections::HashMap;

use glam::Vec3;
use kata_model::Mesh;

use super::similarity::Similarity;

/// Places this much closer to each other than to their vertices are one.
const SAME_CENTRE: f32 = 0.01;

/// Shifts of places that several vertices lead to, such as the centre that both lids of an eye go round.
///
/// All of these take it along together, as well as one turn, scale and shift fits them. One or two points do not tell
/// a turn, and take it along as they shift.
pub(super) fn centres(mesh: &Mesh, shifts: &[Vec3], places: &[(usize, Vec3)]) -> Vec<Vec3> {
    let mut groups: Vec<(Vec3, Vec<usize>)> = Vec::new();
    for (row, &(v, p)) in places.iter().enumerate() {
        let near = SAME_CENTRE * p.distance(mesh.positions[v].into());
        match groups.iter_mut().find(|(centre, _)| centre.distance(p) <= near) {
            Some((_, rows)) => rows.push(row),
            None => groups.push((p, vec![row])),
        }
    }
    let mut out: Vec<Vec3> = places.iter().map(|&(v, _)| shifts[v]).collect();
    for (_, rows) in groups {
        let samples: Vec<_> = rows
            .iter()
            .map(|&row| places[row].0)
            .map(|v| (mesh.positions[v].into(), shifts[v]))
            .collect();
        if rows.len() > 2
            && let Ok(motion) = Similarity::fit(&samples)
        {
            for row in rows {
                out[row] = motion.shift(places[row].1);
            }
        }
    }
    out
}

/// Shifts of the places that one morph pushes vertices to. `points` has the first vertex of the point of each vertex.
///
/// The push turns and scales as a whole on each patch of connected faces that it reaches, with the turn and scale that
/// fit the patch best, each face by its area and by how far it is pushed. So the shape of a morph stays as smooth and
/// as even as it was, on any density of mesh, and a turn and an even scale come out exactly. Nothing is pushed between
/// two patches, so that they can go apart. The price is that a patch does not stretch or bend with a surface that does.
pub(super) fn morphs(mesh: &Mesh, shifts: &[Vec3], points: &[usize], places: &[(usize, Vec3)]) -> Vec<Vec3> {
    let mut pushed = vec![0.0; shifts.len()];
    for &(v, p) in places {
        pushed[v] = f64::from(p.distance(mesh.positions[v].into()));
    }
    let mut patches = points.to_vec();
    let mut faces = Vec::new();
    for face in mesh.indices.iter() {
        let vertices = face.map(|v| v as usize);
        let push: f64 = vertices.iter().map(|&v| pushed[v]).sum();
        if push > 0.0 {
            let [a, b, c] = vertices.map(|v| Vec3::from(mesh.positions[v]).as_dvec3());
            faces.push((vertices, push * (b - a).cross(c - a).length()));
            let [a, b, c] = vertices.map(|v| root(&mut patches, v));
            patches[b] = a;
            let c = root(&mut patches, c);
            patches[c] = a;
        }
    }
    let mut samples: HashMap<usize, Vec<_>> = HashMap::new();
    for (vertices, mass) in faces {
        if mass > 0.0 {
            let corners = vertices.map(|v| (mesh.positions[v].into(), shifts[v], mass));
            let patch = root(&mut patches, vertices[0]);
            samples.entry(patch).or_default().extend(corners);
        }
    }
    let motions: HashMap<_, _> = samples
        .iter()
        .filter_map(|(&patch, samples)| Some((patch, Similarity::fit_weighted(samples).ok()?.matrix())))
        .collect();
    places
        .iter()
        .map(|&(v, p)| {
            let arm = (p - Vec3::from(mesh.positions[v])).as_dvec3();
            let turned = motions.get(&root(&mut patches, v)).map_or(arm, |&motion| motion * arm);
            shifts[v] + (turned - arm).as_vec3()
        })
        .collect()
}

const fn root(parents: &mut [usize], mut v: usize) -> usize {
    while parents[v] != v {
        parents[v] = parents[parents[v]];
        v = parents[v];
    }
    v
}
