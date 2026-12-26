//! Starts the solver cannot solve from, refused with the cells, points or faces named.
use super::{Error, Object, audit, config, weld};
use glam::{DVec3, Vec3};
use kata_lib::{
    distance,
    intersect::{intersecting_faces, self_intersecting_faces},
};
use kata_model::Mesh;
use std::collections::{BTreeMap, BTreeSet};

const LISTED: usize = 8;
const LINK_EPS: f64 = 1e-12;

/// Closest triangle gap for a moving surface starting in self-contact and contact with a fixed one.
/// Use the same point and face limits as a solve with default settings.
pub fn contact_gap(moving: &Mesh, fixed: &Mesh) -> Result<f64, String> {
    let points = |mesh: &Mesh| {
        mesh.positions
            .iter()
            .map(|&p| Vec3::from(p).as_dvec3())
            .collect::<Vec<_>>()
    };
    let face_id = |mesh: &Mesh, tri: u32| mesh.face_keys()[mesh.triangle_polygons()[tri as usize] as usize];
    let limits = config();
    let moving_points = points(moving);
    if let (_, Some([i, j])) = distance::close_pairs(&moving_points, limits.near_m) {
        let ids = moving.point_keys();
        return Err(format!(
            "separate moving point IDs {} and {} by more than {} m for contact",
            ids[i], ids[j], limits.near_m
        ));
    }
    let surface = distance::Mesh::new(&moving_points, &moving.indices).ok_or("moving surface needs triangles")?;
    if let Some(([i, j], gap)) = surface.within(None, limits.min_gap_m).next() {
        return Err(format!(
            "self-contact at face IDs {} and {} ({gap} m apart), separate by more than {} m",
            face_id(moving, i),
            face_id(moving, j),
            limits.min_gap_m
        ));
    }
    let fixed_points = points(fixed);
    let collider = distance::Mesh::new(&fixed_points, &fixed.indices).ok_or("fixed surface needs triangles")?;
    let ([i, j], gap) = surface
        .nearest(Some(&collider))
        .ok_or("cannot measure the surface gap")?;
    if gap <= limits.min_gap_m {
        return Err(format!(
            "moving face ID {} and fixed face ID {} are {gap} m apart, separate by more than {} m",
            face_id(moving, i),
            face_id(fixed, j),
            limits.min_gap_m
        ));
    }
    Ok(gap)
}

pub struct Overlap {
    pub pairs: BTreeSet<[u32; 2]>,
    pub crossing: BTreeSet<[u32; 2]>,
}

pub type Overlaps = BTreeMap<[u32; 2], Overlap>;

fn overlapping(a: &Object, xa: &[DVec3], b: &Object, xb: &[DVec3]) -> Result<Overlap, String> {
    let sa = distance::Mesh::new(xa, &a.faces).ok_or("missing contact surface")?;
    let sb = distance::Mesh::new(xb, &b.faces).ok_or("missing contact surface")?;
    let pairs = sa.within(Some(&sb), 0.).map(|(pair, _)| pair).collect();
    let crossing = intersecting_faces(&sa.search, &sb.search, 0.)
        .crossing
        .into_iter()
        .collect();
    Ok(Overlap { pairs, crossing })
}

// The solver also calls a fully pinned soft body pinned. Its material still has a rest pose.
fn reference_positions(object: &Object) -> Result<std::borrow::Cow<'_, [DVec3]>, String> {
    match super::Material::read(&object.mesh)? {
        super::Material::Rigid => Ok(std::borrow::Cow::Borrowed(&object.start[..object.surface])),
        super::Material::Membrane { .. } | super::Material::Solid { .. } => {
            Ok(std::borrow::Cow::Owned(super::material::rest(&object.mesh)?))
        }
    }
}

/// A separated pair is protected again, even if it crossed in the material rest pose.
fn overlaps(objects: &[Object], pairs: &[[u32; 2]], passive: &[[u32; 2]]) -> Result<Overlaps, String> {
    let mut out = BTreeMap::new();
    for &[a, b] in pairs.iter().chain(passive) {
        if a == b {
            continue;
        }
        let (left, right) = (&objects[a as usize], &objects[b as usize]);
        let initial = overlapping(left, &left.start, right, &right.start)?;
        if initial.pairs.is_empty() {
            continue;
        }
        let reference = overlapping(left, &reference_positions(left)?, right, &reference_positions(right)?)?;
        let pairs: BTreeSet<_> = initial.pairs.intersection(&reference.pairs).copied().collect();
        if !pairs.is_empty() {
            // Flush contact has no barrier at zero distance, but a later crossing there is still new.
            let crossing = initial.crossing.intersection(&reference.crossing).copied().collect();
            out.insert([a, b], Overlap { pairs, crossing });
        }
    }
    Ok(out)
}

pub fn check(
    names: &[&String],
    objects: &[Object],
    problem: &mut kata_physics::Problem,
    (near_m, min_gap_m): (f64, f64),
    given: bool,
    mode: super::CrossContactMode,
    passive: &[[u32; 2]],
) -> Result<Overlaps, Error> {
    for (name, object) in names.iter().zip(objects) {
        let inverted = audit::inverted_cells(object, &object.start);
        if inverted.is_empty() {
            continue;
        }
        let pinned: Vec<_> = inverted
            .iter()
            .filter(|&&c| object.cells[c].ids.iter().all(|&i| object.fixed[i]))
            .take(LISTED)
            .collect();
        let advice = if given {
            "step from an earlier accepted result".to_owned()
        } else if pinned.is_empty() {
            "pose in smaller steps".to_owned()
        } else {
            format!("cells {pinned:?} have all four corners fixed, so no solve can restore them: release a corner")
        };
        return Err(Error::Input(format!(
            "{name}: {} cells are inverted at the start (first {:?}); {advice}",
            inverted.len(),
            &inverted[..inverted.len().min(LISTED)]
        )));
    }
    pinned_flips(names, objects)?;
    check_links(names, &problem.links, &problem.bodies)?;
    let pairs = &problem.pairs;
    check_contact_surfaces(names, objects, pairs, near_m)?;
    let overlaps = if mode == super::CrossContactMode::IgnoreRestOverlap {
        overlaps(objects, pairs, passive)?
    } else {
        BTreeMap::new()
    };
    for &[a, b] in pairs {
        let inherited = overlaps.get(&[a, b]);
        let (a, b) = (a as usize, b as usize);
        let no_face = |i: usize| format!("{}: no contact face", names[i]);
        let sa = audit::mesh(&objects[a], &objects[a].start).ok_or_else(|| no_face(a))?;
        let sb = audit::mesh(&objects[b], &objects[b].start).ok_or_else(|| no_face(b))?;
        let crossing = if a == b {
            audit::original_faces(
                &objects[a],
                &objects[a],
                &self_intersecting_faces(&sa.search, 0.).crossing,
            )
        } else {
            let mut hits = intersecting_faces(&sa.search, &sb.search, 0.).crossing;
            hits.retain(|pair| !inherited.is_some_and(|seen| seen.crossing.contains(pair)));
            audit::original_faces(&objects[a], &objects[b], &hits)
        };
        if !crossing.is_empty() {
            return Err(Error::Input(format!(
                "contact {} and {} crosses at the start in {} face pairs (first {:?}); \
                 the solver needs a start without crossings: move the parts apart or pose in smaller steps",
                names[a],
                names[b],
                crossing.len(),
                &crossing[..crossing.len().min(LISTED)]
            )));
        }
        if a == b {
            let o = &objects[a];
            if let Some((pair, gap)) = distance::self_touching(&o.start[..o.surface], &o.faces, min_gap_m) {
                let faces = pair.map(|f| o.face_keys[f as usize]);
                return Err(Error::Input(format!(
                    "{}: faces {faces:?} touch at the start ({gap} m apart) under self contact; contact forces are \
                     undefined at zero distance: separate them by at least {min_gap_m} m",
                    names[a]
                )));
            }
        } else if let Some((_, gap)) = sa
            .within(Some(&sb), min_gap_m)
            .find(|(p, _)| !inherited.is_some_and(|seen| seen.pairs.contains(p)))
        {
            return Err(Error::Input(format!(
                "contact {} and {} touch at the start ({gap} m apart); contact forces are undefined at zero \
                     distance: move them at least {min_gap_m} m apart",
                names[a], names[b]
            )));
        }
    }
    for (&[a, b], hits) in &overlaps {
        if problem.pairs.contains(&[a, b]) {
            problem
                .contact
                .exclusions
                .extend(hits.pairs.iter().map(|&[i, j]| [a, b, i, j]));
        }
    }
    Ok(overlaps)
}

/// Unilateral and elastic segments divide by `||x_b - x_a||` in their gradient; reject coincident endpoints when `rest_m > 0`.
fn check_links(
    names: &[&String],
    links: &[kata_physics::CrossLink],
    bodies: &[kata_physics::Body],
) -> Result<(), Error> {
    for (idx, link) in links.iter().enumerate() {
        if link.rest_m == 0.0 {
            continue;
        }
        let xa = DVec3::from(bodies[link.body_a as usize].start[link.node_a as usize]);
        let xb = DVec3::from(bodies[link.body_b as usize].start[link.node_b as usize]);
        if xa.distance(xb) <= LINK_EPS {
            return Err(Error::Input(format!(
                "links[{idx}] between {} and {} has rest_m = {} > 0 but coincident endpoints at the start; \
                 use rest_m = 0 or separate the endpoints",
                names[link.body_a as usize], names[link.body_b as usize], link.rest_m
            )));
        }
    }
    Ok(())
}

fn check_contact_surfaces(names: &[&String], objects: &[Object], pairs: &[[u32; 2]], near_m: f64) -> Result<(), Error> {
    let touching = |i: usize| pairs.iter().flatten().any(|&p| p as usize == i);
    for (i, (name, object)) in names.iter().zip(objects).enumerate() {
        if object.pinned() || !touching(i) {
            continue;
        }
        for (&face, &orig_id) in object.faces.iter().zip(&object.face_keys) {
            let [a, b, c] = face.map(|v| object.start[v as usize]);
            if distance::triangle_area(a, b, c) <= 0.0 {
                return Err(Error::Input(format!(
                    "{name}: contact face {orig_id} has zero area at the start"
                )));
            }
        }
        // Scope near-point checks strictly to vertices referenced by the contact subset.
        let used: Vec<usize> = object
            .faces
            .iter()
            .flatten()
            .map(|&v| v as usize)
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();
        let subset: Vec<DVec3> = used.iter().map(|&v| object.start[v]).collect();
        let (count, first) = weld::close_pairs(&subset, near_m);
        if let Some([a, b]) = first {
            let keys = object.mesh.point_keys();
            return Err(Error::Input(format!(
                "{name}: {} pairs of contact surface points lie within {near_m} m of each other (first point IDs {} \
                 and {}); contact cannot separate them, weld or move them",
                count, keys[used[a]], keys[used[b]]
            )));
        }
    }
    Ok(())
}

/// Cells with all four corners fixed that are inverted at their targets: no solve can reach that.
fn pinned_flips(names: &[&String], objects: &[Object]) -> Result<(), Error> {
    for (name, object) in names.iter().zip(objects) {
        let flipped: Vec<usize> = audit::inverted_cells(object, &object.target)
            .into_iter()
            .filter(|&c| object.cells[c].ids.iter().all(|&i| object.fixed[i]))
            .collect();
        if let Some(&first) = flipped.first() {
            let keys = object.mesh.point_keys();
            let corners: Vec<String> = object.cells[first]
                .ids
                .iter()
                .map(|&i| {
                    keys.get(i)
                        .map_or_else(|| format!("interior {}", i - object.surface), u64::to_string)
                })
                .collect();
            return Err(Error::Input(format!(
                "{name}: {} cells have all four corners fixed and are inverted at their targets (first {:?}, corners {}); \
                 no solve can reach that: release a corner",
                flipped.len(),
                &flipped[..flipped.len().min(LISTED)],
                corners.join(", ")
            )));
        }
    }
    Ok(())
}
