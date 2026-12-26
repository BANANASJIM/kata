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

fn transfer_push(
    canon: &CanonicalMesh<'_>,
    from: [usize; 3],
    to: [usize; 3],
    push: DVec3,
    before: &[DVec3],
    pushes: &mut [DVec3],
) {
    let receives = to.map(|i| {
        canon.active_canon[i] && push.dot(before[i]) >= 0.0 && push.length_squared() > pushes[i].length_squared()
    });
    if !receives.contains(&true) {
        return;
    }
    let [moving, other] = [from, to].map(|face| face.map(|i| canon.positions[i]));
    for [origin, second, third] in [moving, other] {
        let normal = (second - origin).cross(third - origin);
        if push.dot(normal).abs() <= push.cross(normal).length() {
            return;
        }
    }
    if swept_contact(moving, other, push) {
        for (i, carry) in to.into_iter().zip(receives) {
            if carry {
                pushes[i] = push;
            }
        }
    }
}

// A raised edge alone must not relay a whole triangle's motion sideways across a fold.
// Only sweep again when the displacement shared by all three corners has increased.
fn inherited_push(face: [usize; 3], before: &[DVec3], after: &[DVec3]) -> DVec3 {
    let least = |shifts: &[DVec3]| {
        face.map(|i| shifts[i])
            .into_iter()
            .min_by(|a, b| a.length_squared().total_cmp(&b.length_squared()))
            .expect("three corners")
    };
    let push = least(after);
    if push.length_squared() > least(before).length_squared() && face.iter().all(|&i| push.dot(after[i]) > 0.0) {
        push
    } else {
        DVec3::ZERO
    }
}

// A vertex may already have a partner on one sheet and still sweep through another.
// Test the entire triangle so crossing edges count even when no corner covers the other face.
fn carry_faces(canon: &CanonicalMesh<'_>, pushes: &mut [DVec3], stacks: &[Vec<usize>]) {
    let Some(sheet) = surface(&canon.mesh.positions, &canon.mesh.indices) else {
        return;
    };
    let (stack_of, _) = super::component_maps(stacks, pushes.len());
    let faces: Vec<_> = canon
        .mesh
        .indices
        .iter()
        .map(|face| face.map(|i| canon.twins[i as usize] as usize))
        .collect();
    let mut sweeps: Vec<_> = faces.iter().map(|face| strongest(face, pushes)).collect();
    let mut before = pushes.to_vec();
    let reach = pushes.iter().map(|d| d.as_vec3().length()).fold(0.0_f32, f32::max);
    loop {
        for (first, second) in sheet.nearby(None, reach) {
            let [a, b] = [first as usize, second as usize];
            if sweeps[a] == DVec3::ZERO && sweeps[b] == DVec3::ZERO {
                continue;
            }
            if faces[a].iter().any(|i| faces[b].contains(i))
                || faces[a]
                    .iter()
                    .all(|&i| faces[b].iter().any(|&j| stack_of[i] == stack_of[j]))
            {
                continue;
            }
            for (source, target) in [(a, b), (b, a)] {
                transfer_push(canon, faces[source], faces[target], sweeps[source], &before, pushes);
            }
        }
        move_stacks(stacks, pushes);
        for (sweep, &face) in sweeps.iter_mut().zip(&faces) {
            *sweep = inherited_push(face, &before, pushes);
        }
        if sweeps.iter().all(|&v| v == DVec3::ZERO) {
            break;
        }
        before.copy_from_slice(pushes);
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
    carry_faces(canon, pushes, &stacks);
}
