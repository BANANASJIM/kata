//! Starts Stark cannot solve from, refused with the cells, points or faces named.
use super::{Error, Object, audit, weld};
use kata_lib::{
    distance,
    intersect::{intersecting_faces, self_intersecting_faces},
};

const LISTED: usize = 8;

pub(super) fn check(
    names: &[&String],
    objects: &[Object],
    pairs: &[[u32; 2]],
    (near_m, min_gap_m): (f64, f64),
    given: bool,
) -> Result<(), Error> {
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
    let touching = |i: usize| pairs.iter().flatten().any(|&p| p as usize == i);
    for (i, (name, object)) in names.iter().zip(objects).enumerate() {
        if object.pinned() || !touching(i) {
            continue;
        }
        let (count, first) = weld::close_pairs(&object.start[..object.surface], near_m);
        if let Some([a, b]) = first {
            let keys = object.mesh.point_keys();
            return Err(Error::Input(format!(
                "{name}: {} pairs of surface points lie within {near_m} m of each other (first point IDs {} and {}); \
                 Stark's contact cannot separate them, weld or move them",
                count, keys[a], keys[b]
            )));
        }
    }
    for &[a, b] in pairs {
        let (a, b) = (a as usize, b as usize);
        let no_face = |i: usize| format!("{}: no contact face", names[i]);
        let sa = audit::surface(&objects[a], &objects[a].start).ok_or_else(|| no_face(a))?;
        let crossing = if a == b {
            audit::original_faces(&objects[a], &objects[a], &self_intersecting_faces(&sa, 0.).crossing)
        } else {
            let sb = audit::surface(&objects[b], &objects[b].start).ok_or_else(|| no_face(b))?;
            audit::original_faces(&objects[a], &objects[b], &intersecting_faces(&sa, &sb, 0.).crossing)
        };
        if !crossing.is_empty() {
            return Err(Error::Input(format!(
                "contact {} and {} crosses at the start in {} face pairs (first {:?}); \
                 Stark needs a start without crossings: move the parts apart or pose in smaller steps",
                names[a],
                names[b],
                crossing.len(),
                &crossing[..crossing.len().min(LISTED)]
            )));
        }
        if a == b {
            let o = &objects[a];
            if let Some((pair, gap)) = distance::self_touching(&o.start[..o.surface], &o.faces, min_gap_m) {
                let faces = pair.map(|f| o.face_ids[f as usize]);
                return Err(Error::Input(format!(
                    "{}: faces {faces:?} touch at the start ({gap} m apart) under self contact; contact forces are \
                     undefined at zero distance: separate them by at least {min_gap_m} m",
                    names[a]
                )));
            }
        } else {
            let gap = audit::gap(&objects[a], &objects[a].start, &objects[b], &objects[b].start)?;
            if gap <= min_gap_m {
                return Err(Error::Input(format!(
                    "contact {} and {} touch at the start ({gap} m apart); contact forces are undefined at zero \
                     distance: move them at least {min_gap_m} m apart",
                    names[a], names[b]
                )));
            }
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
