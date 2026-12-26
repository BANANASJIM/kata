//! Carry nearby layers and the turn of a fold with the deepest contact.

use super::{CanonicalMesh, split_local_components};
use glam::DVec3;
use kata_lib::bvh::{Aabb, AabbBvh};
use kata_lib::{clearance::swept_contact, intersect::surface};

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

fn strongest(vertices: &[usize], pushes: &[DVec3]) -> DVec3 {
    vertices
        .iter()
        .map(|&i| pushes[i])
        .max_by(|a, b| a.length_squared().total_cmp(&b.length_squared()))
        .expect("nonempty group")
}

// A vertex may already have a partner on one sheet and still sweep through another.
// Test the entire triangle so crossing edges count even when no corner covers the other face.
fn carry_faces(canon: &CanonicalMesh<'_>, pushes: &mut [DVec3], stacks: &[usize]) {
    let Some(sheet) = surface(&canon.mesh.positions, &canon.mesh.indices) else {
        return;
    };
    let original = pushes.to_vec();
    let reach = pushes.iter().map(|d| d.as_vec3().length()).fold(0.0_f32, f32::max);
    let vertices = |face: u32| canon.mesh.indices[face as usize].map(|i| canon.twins[i as usize] as usize);
    let across = |[origin, second, third]: [DVec3; 3], push: DVec3| {
        let normal = (second - origin).cross(third - origin);
        push.dot(normal).abs() > push.cross(normal).length()
    };
    for (first, second) in sheet.nearby(None, reach) {
        let pair = [vertices(first), vertices(second)];
        if pair[0].iter().any(|i| pair[1].contains(i))
            || pair.iter().any(|face| face.iter().all(|&i| !canon.active_canon[i]))
            || pair[0].iter().all(|&i| pair[1].iter().any(|&j| stacks[i] == stacks[j]))
        {
            continue;
        }
        for [from, to] in [pair, [pair[1], pair[0]]] {
            let push = strongest(&from, &original);
            let [moving, other] = [from, to].map(|face| face.map(|i| canon.positions[i]));
            if !across(moving, push) || !across(other, push) || !swept_contact(moving, other, push) {
                continue;
            }
            // A face can receive a stronger push from any overlapping layer, but cannot
            // relay it sideways through a chain of overlapping faces in the same pass.
            for j in to {
                if canon.active_canon[j]
                    && push.dot(original[j]) >= 0.0
                    && push.length_squared() > pushes[j].length_squared()
                {
                    pushes[j] = push;
                }
            }
        }
    }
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

fn move_stacks(stacks: &[Vec<usize>], pushes: &mut [DVec3]) {
    for stack in stacks {
        if stack.len() > 1 {
            let shift = strongest(stack, pushes);
            for &i in stack {
                pushes[i] = shift;
            }
        }
    }
}

pub(super) fn share_pushes(canon: &CanonicalMesh<'_>, pushes: &mut [DVec3], clearance: f64) {
    if canon.mesh.indices.is_empty() {
        return;
    }
    let rings = rings(canon);
    let mut links = vec![Vec::new(); canon.positions.len()];
    link_vertices(canon, pushes, clearance, &rings, &mut links);
    let stacks = split_local_components(links.len(), &links);
    move_stacks(&stacks, pushes);
    let (stack_of, _) = super::component_maps(&stacks, links.len());
    carry_faces(canon, pushes, &stack_of);
    move_stacks(&stacks, pushes);
}
