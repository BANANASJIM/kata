//! The module against the chest wall: keep it outside with a margin, then measure what still touches.
use glam::Vec3;
use kata_garment::fit::{Collider, Contact, Solve, settle};
use kata_lib::intersect;
use kata_lib::project::Projector;
use kata_model::Mesh;
use serde::Serialize;
use serde_json::json;

use super::design::Clear;
use crate::{Error, input};

#[derive(Default, Serialize)]
pub struct Wall {
    /// Module vertices inside the wall solid.
    pub inside: usize,
    /// Module faces crossing wall faces.
    pub crossing: usize,
    /// Smallest distance from a module vertex to the wall, m.
    pub clearance_m: f32,
    /// The wall is not a closed solid, so `inside` is not measured.
    pub open: bool,
}

/// Push module points off the closed walls by the margin; `mobility` 0 holds a point (the seam), 1 frees it. Returns
/// the largest move, m.
pub fn clear(module: &mut Mesh, walls: &[(&str, &Mesh)], mobility: &[f32], clear: &Clear) -> Result<f32, Error> {
    let rules: Vec<Contact> = walls
        .iter()
        .map(|(name, _)| serde_json::from_value(json!({"part": name, "clearance": clear.margin_mm / 1000.0})))
        .collect::<Result<_, _>>()
        .map_err(input)?;
    let colliders: Vec<Collider> = rules
        .iter()
        .zip(walls)
        .map(|(rule, (name, mesh))| Collider::new(rule, mesh).map_err(|e| input(format!("{name}: {e}"))))
        .collect::<Result<_, _>>()?;
    let solve: Solve = serde_json::from_value(
        json!({"contacts": [], "iterations": clear.iterations, "mobility": mobility, "weld": false, "centroids": true}),
    )
    .map_err(input)?;
    let settled = settle(module, module, &colliders, &solve).map_err(input)?;
    let moved = module
        .positions
        .iter()
        .zip(settled.positions.iter())
        .map(|(a, b)| Vec3::from(*a).distance(Vec3::from(*b)))
        .fold(0.0, f32::max);
    module.positions = settled.positions;
    Ok(moved)
}

pub fn against(module: &Mesh, wall: &Mesh, touch: f32) -> Wall {
    let mut out = Wall {
        clearance_m: f32::MAX,
        ..Wall::default()
    };
    let Ok(projector) = Projector::new(wall, None) else {
        out.open = true;
        return out;
    };
    out.open = !projector.is_closed();
    for &p in module.positions.iter() {
        let hit = projector.closest(p);
        out.clearance_m = out.clearance_m.min(hit.distance);
        out.inside += usize::from(hit.signed_distance.is_some_and(|d| d < 0.0));
    }
    if let (Some(a), Some(b)) = (
        intersect::surface(&module.positions, &module.indices),
        intersect::surface(&wall.positions, &wall.indices),
    ) {
        out.crossing = intersect::intersecting_faces(&a, &b, touch).crossing.len();
    }
    out
}
