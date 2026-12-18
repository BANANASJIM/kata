//! What the solve produced, checked with Kata's own geometry rather than Stark's.
use super::Object;
use glam::DVec3;
use kata_lib::{
    intersect::{Surface, intersecting_faces, self_intersecting_faces, surface as triangles},
    project::Projector,
};
use serde_json::{Value, json};
use std::collections::BTreeMap;

/// Widens the triangle search past the f32 corner bound, relative and absolute (metres).
const MARGIN: f32 = 1e-6;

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
        let gap = if hits.is_empty() {
            gap(&objects[a], &x[a], &surfaces[a], &objects[b], &x[b], &surfaces[b])?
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

/// The smallest distance between two surfaces. Corner-to-surface distances bound it; every pair of triangles
/// within that bound is then measured in f64, which also finds edge-to-edge closest points. (parry3d works in
/// f32 here, too coarse for micrometre gaps on parts tens of centimetres across.)
pub(super) fn gap(
    a: &Object,
    xa: &[DVec3],
    sa: &Surface,
    b: &Object,
    xb: &[DVec3],
    sb: &Surface,
) -> Result<f64, String> {
    let bound = closest(a, xa, b, xb)?.min(closest(b, xb, a, xa)?);
    let corners = |o: &Object, x: &[DVec3], f: u32| o.mesh.indices[f as usize].map(|i| x[i as usize]);
    Ok(sa
        .nearby(Some(sb), bound + bound.mul_add(MARGIN, MARGIN))
        .map(|(i, j)| triangles_apart(corners(a, xa, i), corners(b, xb, j)))
        .fold(f64::from(bound), f64::min))
}

/// The smallest distance from a corner of one surface to the other surface.
fn closest(from: &Object, xf: &[DVec3], to: &Object, xt: &[DVec3]) -> Result<f32, String> {
    let mut mesh = to.mesh.clone();
    mesh.positions = points(to, xt).into();
    let projector = Projector::new(&mesh, None)?;
    Ok(points(from, xf)
        .into_iter()
        .map(|p| projector.closest(p).distance)
        .fold(f32::INFINITY, f32::min))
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

/// Distance between two triangles that do not cross: the nearest of the corner-to-triangle and edge-to-edge
/// distances (Ericson, Real-Time Collision Detection, 5.1.5 and 5.1.9).
fn triangles_apart(a: [DVec3; 3], b: [DVec3; 3]) -> f64 {
    let edges = |t: [DVec3; 3]| [[t[0], t[1]], [t[1], t[2]], [t[2], t[0]]];
    let corners = a
        .iter()
        .map(|&p| point_triangle(p, b))
        .chain(b.iter().map(|&p| point_triangle(p, a)));
    let sides = edges(a)
        .into_iter()
        .flat_map(|e| edges(b).into_iter().map(move |f| segments(e, f)));
    corners.chain(sides).fold(f64::INFINITY, f64::min)
}

fn point_triangle(p: DVec3, [a, b, c]: [DVec3; 3]) -> f64 {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0. && d2 <= 0. {
        return p.distance(a);
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0. && d4 <= d3 {
        return p.distance(b);
    }
    let vc = d1.mul_add(d4, -(d3 * d2));
    if vc <= 0. && d1 >= 0. && d3 <= 0. {
        return p.distance(a + ab * (d1 / (d1 - d3)));
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0. && d5 <= d6 {
        return p.distance(c);
    }
    let vb = d5.mul_add(d2, -(d1 * d6));
    if vb <= 0. && d2 >= 0. && d6 <= 0. {
        return p.distance(a + ac * (d2 / (d2 - d6)));
    }
    let va = d3.mul_add(d6, -(d5 * d4));
    if va <= 0. && (d4 - d3) >= 0. && (d5 - d6) >= 0. {
        return p.distance(b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6))));
    }
    let denom = (va + vb + vc).recip();
    p.distance(a + ab * (vb * denom) + ac * (vc * denom))
}

fn segments([start_a, end_a]: [DVec3; 2], [start_b, end_b]: [DVec3; 2]) -> f64 {
    let (dir_a, dir_b, offset) = (end_a - start_a, end_b - start_b, start_a - start_b);
    let (len_a, len_b) = (dir_a.length_squared(), dir_b.length_squared());
    let (on_b, on_a) = (dir_b.dot(offset), dir_a.dot(offset));
    let (along_a, along_b) = if len_a <= f64::EPSILON && len_b <= f64::EPSILON {
        (0., 0.)
    } else if len_a <= f64::EPSILON {
        (0., (on_b / len_b).clamp(0., 1.))
    } else if len_b <= f64::EPSILON {
        ((-on_a / len_a).clamp(0., 1.), 0.)
    } else {
        let cross = dir_a.dot(dir_b);
        let denom = len_a.mul_add(len_b, -(cross * cross));
        let first = if denom > 0. {
            (cross.mul_add(on_b, -(on_a * len_b)) / denom).clamp(0., 1.)
        } else {
            0.
        };
        let second = cross.mul_add(first, on_b) / len_b;
        if second < 0. {
            ((-on_a / len_a).clamp(0., 1.), 0.)
        } else if second > 1. {
            (((cross - on_a) / len_a).clamp(0., 1.), 1.)
        } else {
            (first, second)
        }
    };
    (start_a + dir_a * along_a).distance(start_b + dir_b * along_b)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crossed_edges_count_in_the_gap() {
        let a = [
            DVec3::new(-0.1, 0., 0.003),
            DVec3::new(0.1, 0., 0.003),
            DVec3::new(0.1, 0.01, 0.003),
        ];
        let b = [
            DVec3::new(0., -0.1, 0.),
            DVec3::new(0., 0.1, 0.),
            DVec3::new(-0.01, 0.1, 0.),
        ];
        assert!((triangles_apart(a, b) - 0.003).abs() < 1e-12);
        let above = [
            DVec3::new(0., 0., 1e-6),
            DVec3::new(0.01, 0., 1e-6),
            DVec3::new(0., 0.01, 1e-6),
        ];
        let below = [
            DVec3::new(-0.1, -0.1, 0.),
            DVec3::new(0.1, -0.1, 0.),
            DVec3::new(0., 0.1, 0.),
        ];
        assert!((triangles_apart(above, below) - 1e-6).abs() < 1e-12);
    }
}
