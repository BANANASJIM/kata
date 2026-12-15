//! Where the module sits: the skin the shape moves, picked out by the boxes over the ribs.
use std::collections::VecDeque;

use glam::Vec3;
use kata_model::Mesh;
use serde::Serialize;

use crate::{Error, input};

/// Box on the chest wall in meters: x from the midline outward, y up.
#[derive(Clone, Copy, Serialize)]
pub struct Box2 {
    /// Depth of the plane through the middle of the ribs; skin behind it is the back.
    pub front: f32,
    pub medial: f32,
    pub lateral: f32,
    pub upper: f32,
    pub lower: f32,
}

/// The sternal border, the mid-axillary line (the ribs' widest point) and the top and bottom of the front of the
/// first and last rib, between them. `sign` is +1 for the left side.
pub fn wall_box(ribs: &[&Mesh], sternum: &[&Mesh], sign: f32) -> Result<Box2, Error> {
    let (Some(first), Some(last)) = (ribs.first(), ribs.last()) else {
        return Err(input("footprint needs at least one rib"));
    };
    let along = |mesh: &Mesh| mesh.positions.iter().map(|p| p[0] * sign).collect::<Vec<_>>();
    let medial = sternum.iter().flat_map(|m| along(m)).fold(0.0, f32::max);
    let lateral = ribs.iter().flat_map(|m| along(m)).fold(f32::MIN, f32::max);
    let (low, high) = ribs
        .iter()
        .flat_map(|m| m.positions.iter())
        .fold((f32::MAX, f32::MIN), |(lo, hi), p| (lo.min(p[2]), hi.max(p[2])));
    let front = f32::midpoint(low, high);
    let band = |mesh: &Mesh| {
        mesh.positions
            .iter()
            .filter(|p| p[2] > front && (medial..=lateral).contains(&(p[0] * sign)))
            .map(|p| p[1])
            .collect::<Vec<_>>()
    };
    let upper = band(first).into_iter().fold(f32::MIN, f32::max);
    let lower = band(last).into_iter().fold(f32::MAX, f32::min);
    if upper <= lower || lateral <= medial {
        return Err(input(
            "the ribs give an empty footprint; check rib names and the frame (left +x, up +y, front +z)",
        ));
    }
    Ok(Box2 {
        front,
        medial,
        lateral,
        upper,
        lower,
    })
}

/// Skin triangles the shape moves by more than `moving_m` at any corner, connected to the ones nearest the centers of
/// the rib boxes (with the side's sign): the seam falls where the shape stops moving the skin.
pub fn moving(skin: &Mesh, shape: &Mesh, boxes: &[(Box2, f32)], moving_m: f32) -> Result<Vec<u32>, Error> {
    let point = |mesh: &Mesh, v: u32| Vec3::from_array(mesh.positions[v as usize]);
    let inside: Vec<_> = skin
        .indices
        .iter()
        .map(|face| {
            face.iter()
                .any(|&v| point(shape, v).distance(point(skin, v)) > moving_m)
        })
        .collect();
    let seeds = boxes
        .iter()
        .map(|&(area, sign)| {
            let center = [
                sign * f32::midpoint(area.medial, area.lateral),
                f32::midpoint(area.upper, area.lower),
            ];
            (0..inside.len())
                .filter(|&f| inside[f] && centroid(skin, f).z > area.front)
                .min_by(|&a, &b| distance(skin, a, center).total_cmp(&distance(skin, b, center)))
                .ok_or_else(|| input("the shape moves no skin in front of the ribs; check the shape and the frame"))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mut by_vertex = vec![Vec::new(); skin.positions.len()];
    for (f, face) in skin.indices.iter().enumerate() {
        for &v in face {
            by_vertex[v as usize].push(f);
        }
    }
    let mut taken = vec![false; inside.len()];
    for &seed in &seeds {
        taken[seed] = true;
    }
    let mut queue = VecDeque::from(seeds);
    while let Some(f) = queue.pop_front() {
        for &v in &skin.indices[f] {
            for &next in &by_vertex[v as usize] {
                if inside[next] && !taken[next] {
                    taken[next] = true;
                    queue.push_back(next);
                }
            }
        }
    }
    Ok(taken
        .iter()
        .enumerate()
        .filter(|&(_, &t)| t)
        .map(|(f, _)| u32::try_from(f).expect("faces fit u32"))
        .collect())
}

fn centroid(skin: &Mesh, face: usize) -> Vec3 {
    skin.indices[face]
        .map(|v| Vec3::from_array(skin.positions[v as usize]))
        .into_iter()
        .sum::<Vec3>()
        / 3.0
}

fn distance(skin: &Mesh, face: usize, center: [f32; 2]) -> f32 {
    let at = centroid(skin, face);
    (at.x - center[0]).hypot(at.y - center[1])
}
