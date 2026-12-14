use super::{check_axis, station};
use crate::subd::{Basis, float};
use glam::DVec3;
use kata_model::{Anchor, Mesh, element_id};

#[must_use]
pub fn lining(id: u64) -> u64 {
    element_id(&[u64::from_le_bytes(*b"shell_in"), id])
}

fn bracket(axis: &[f64], s: f64) -> Result<(f64, f64, f64), String> {
    check_axis(axis, axis.last() != Some(&1.))?;
    if !(0.0..=1.).contains(&s) {
        return Err("material coordinates run from 0 to 1".into());
    }
    let i = axis.partition_point(|&t| t < s).max(1);
    let a = axis[i - 1];
    let b = axis.get(i).copied().unwrap_or(1.);
    Ok((a, axis[i % axis.len()], (s - a) / (b - a)))
}

fn corners(a: f64, b: f64, c: f64, d: f64, inside: bool) -> [u64; 4] {
    let mut keys = [station(a, c), station(b, c), station(b, d), station(a, d)];
    if inside {
        keys = keys.map(lining);
        keys.swap(1, 3);
    }
    keys
}

// Each Catmark child starts at its parent corner, with its u axis along the next edge.
pub fn anchor(
    cage: &Mesh,
    basis: Option<&Basis>,
    columns: &[f64],
    rows: &[f64],
    uv: [f64; 2],
    inside: bool,
) -> Result<Anchor, String> {
    let (a, b, mut u) = bracket(columns, uv[0])?;
    let (c, d, mut v) = bracket(rows, uv[1])?;
    let keys = corners(a, b, c, d, inside);
    if inside {
        std::mem::swap(&mut u, &mut v);
    }
    let ids = cage.point_keys();
    let polygons = cage.polygons();
    let polygon = polygons
        .iter()
        .position(|p| p.corners.iter().map(|&i| ids[i as usize]).eq(keys))
        .ok_or("material cell missing or changed; check the layer and topology")?;
    let first = basis.map_or_else(
        || polygons[polygon].triangles.start,
        |basis| {
            let start = basis.parents.partition_point(|&i| i < polygon);
            let mut sub = 0;
            for _ in 0..basis.level {
                let (corner, x, y) = match (u > 0.5, v > 0.5) {
                    (false, false) => (0, u, v),
                    (true, false) => (1, v, 1. - u),
                    (true, true) => (2, 1. - u, 1. - v),
                    (false, true) => (3, 1. - v, u),
                };
                sub = 4 * sub + corner;
                (u, v) = (2. * x, 2. * y);
            }
            2 * (start + sub)
        },
    );
    let (index, weights) = if u >= v {
        (first, DVec3::new(1. - u, u - v, v))
    } else {
        (first + 1, DVec3::new(1. - v, u, v - u))
    };
    Ok(Anchor {
        face: u32::try_from(index).map_err(|e| e.to_string())?,
        barycentric: float(weights),
    })
}

// Undo the child rotations before converting a triangle hit into material coordinates.
#[must_use]
pub fn locate(
    cage: &Mesh,
    basis: Option<&Basis>,
    columns: &[f64],
    rows: &[f64],
    polygon: usize,
    hit: Anchor,
) -> Option<([f64; 2], bool)> {
    let [_, b, c] = hit.barycentric.map(f64::from);
    let (mut u, mut v) = if hit.face.is_multiple_of(2) {
        (b + c, c)
    } else {
        (b, b + c)
    };
    let parent = basis.map_or(polygon, |basis| {
        let parent = basis.parents[polygon];
        let mut sub = polygon - basis.parents.partition_point(|&i| i < parent);
        for _ in 0..basis.level {
            let (x, y) = (u * 0.5, v * 0.5);
            (u, v) = match sub % 4 {
                0 => (x, y),
                1 => (1. - y, x),
                2 => (1. - x, 1. - y),
                _ => (y, 1. - x),
            };
            sub /= 4;
        }
        parent
    });
    let polys = cage.polygons();
    let vertices = &polys[parent].corners;
    let keys = cage.point_keys();
    let first = keys[vertices[0] as usize];
    for (j, &y) in rows.iter().enumerate() {
        for (i, &x) in columns.iter().enumerate() {
            let id = station(x, y);
            let inside = first == lining(id);
            if !inside && first != id {
                continue;
            }
            let r = columns[(i + 1) % columns.len()];
            let s = rows[(j + 1) % rows.len()];
            let cell = corners(x, r, y, s, inside);
            if inside {
                std::mem::swap(&mut u, &mut v);
            }
            if !vertices.iter().map(|&k| keys[k as usize]).eq(cell) {
                return None;
            }
            let at = |a: f64, b: f64, t: f64| ((if b == 0. { 1. } else { b }) - a).mul_add(t.clamp(0., 1.), a);
            return Some(([at(x, r, u), at(y, s, v)], inside));
        }
    }
    None
}
