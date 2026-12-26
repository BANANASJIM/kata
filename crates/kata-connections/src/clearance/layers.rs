//! Carry nearby layers and the turn of a fold with the deepest contact.

use super::{CanonicalMesh, split_local_components};
use glam::DVec3;
use kata_lib::bvh::{Aabb, AabbBvh};
use kata_lib::rays::Rays;

#[derive(Default)]
struct Ring {
    neighbors: Vec<usize>,
    normals: Vec<DVec3>,
}

impl Ring {
    fn across(&self, gap: DVec3) -> bool {
        self.normals.iter().any(|n| gap.dot(*n).abs() > gap.cross(*n).length())
    }
}

fn rings(canon: &CanonicalMesh<'_>) -> Vec<Ring> {
    let mut rings: Vec<_> = (0..canon.positions.len()).map(|_| Ring::default()).collect();
    for triangle in canon.mesh.indices.iter() {
        let [a, b, c] = triangle.map(|i| canon.twins[i as usize] as usize);
        let [origin, second, third] = [a, b, c].map(|i| canon.positions[i]);
        if let Some(normal) = (second - origin).cross(third - origin).try_normalize() {
            for [vertex, left, right] in [[a, b, c], [b, c, a], [c, a, b]] {
                rings[vertex].neighbors.extend([left, right]);
                rings[vertex].normals.push(normal);
            }
        }
    }
    rings
}

// Where the two meshes have different sampling, a whole face can cover a moving point
// without any of its corners being in the point's path.
fn link_faces(
    canon: &CanonicalMesh<'_>,
    pushes: &[DVec3],
    clearance: f64,
    rings: &[Ring],
    links: &mut [Vec<usize>],
) -> Result<(), String> {
    let mut sources = Vec::new();
    let mut origins = Vec::new();
    let mut directions = Vec::new();
    for (i, &push) in pushes.iter().enumerate() {
        if links[i].is_empty() && rings[i].across(push) {
            for dir in [push, -push] {
                sources.push(i);
                origins.push(canon.mesh.positions[i]);
                directions.push(dir.as_vec3().to_array());
            }
        }
    }
    if origins.is_empty() {
        return Ok(());
    }
    let rays = Rays::from_triangles(&canon.mesh.positions, canon.mesh.indices.to_vec(), None)?;
    for hit in rays.cast(&origins, &directions, true)? {
        let i = sources[hit.ray as usize];
        let normal = glam::Vec3::from(hit.normal).as_dvec3();
        if hit.distance <= 0.0 || pushes[i].dot(normal).abs() <= pushes[i].cross(normal).length() {
            continue;
        }
        for vertex in canon.mesh.indices[hit.face as usize] {
            let j = canon.twins[vertex as usize] as usize;
            if canon.active_canon[j]
                && pushes[i].dot(pushes[j]) >= 0.0
                && f64::from(hit.distance) <= clearance.max(pushes[i].length()).max(pushes[j].length())
            {
                links[i].push(j);
                links[j].push(i);
            }
        }
    }
    Ok(())
}

fn link_vertices(
    canon: &CanonicalMesh<'_>,
    pushes: &[DVec3],
    clearance: f64,
    rings: &[Ring],
    links: &mut [Vec<usize>],
) {
    let positions = canon.positions;
    let bounds: Vec<_> = positions.iter().map(|&p| Aabb { min: p, max: p }).collect();
    let tree = AabbBvh::build(&bounds);
    let mut nearby = Vec::new();
    for (i, &push) in pushes.iter().enumerate() {
        let Some(direction) = push.try_normalize() else {
            continue;
        };
        let reach = clearance.max(push.length());
        tree.query(positions[i], reach, &mut nearby);
        for &j in &nearby {
            let gap = positions[j] - positions[i];
            // The gap must run mostly along the push and across both sheets. A slope on a single
            // sheet can run along the push too, but the gap there is tangent to the sheet.
            if !canon.active_canon[j]
                || gap.length() > reach
                || gap.dot(direction) <= gap.cross(direction).length()
                || push.dot(pushes[j]) < 0.0
                || !rings[i].across(gap)
                || !rings[j].across(gap)
            {
                continue;
            }
            links[i].push(j);
            links[j].push(i);
            if rings[i].neighbors.contains(&j) {
                continue;
            }
            // A return fold doubles back through a shared neighbor. Moving only its two ends
            // would pull the crease through the outer layer.
            for &k in &rings[i].neighbors {
                if canon.active_canon[k]
                    && rings[j].neighbors.contains(&k)
                    && (positions[i] - positions[k]).dot(positions[j] - positions[k]) > 0.0
                {
                    links[i].push(k);
                    links[k].push(i);
                }
            }
        }
    }
}

pub(super) fn share_pushes(canon: &CanonicalMesh<'_>, pushes: &mut [DVec3], clearance: f64) -> Result<(), String> {
    if canon.mesh.indices.is_empty() {
        return Ok(());
    }
    let rings = rings(canon);
    let mut links = vec![Vec::new(); canon.positions.len()];
    link_vertices(canon, pushes, clearance, &rings, &mut links);
    link_faces(canon, pushes, clearance, &rings, &mut links)?;
    for stack in split_local_components(links.len(), &links) {
        if stack.len() > 1 {
            let shift = stack
                .iter()
                .map(|&i| pushes[i])
                .max_by(|a, b| a.length_squared().total_cmp(&b.length_squared()))
                .expect("nonempty stack");
            for i in stack {
                pushes[i] = shift;
            }
        }
    }
    Ok(())
}
