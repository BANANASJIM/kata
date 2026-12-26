//! Where a surface passes through itself, by the parts of the cage that do.
use std::collections::{BTreeMap, BTreeSet};

use glam::DVec3;
use kata_model::{Column, Mesh};
use serde_json::{Value, json};

use super::{Cage, float};
use crate::intersect;
use crate::subd::{Surface, double};

/// Two parts of the cage whose surface passes through each other.
pub(super) struct Crossing {
    pub(super) between: [String; 2],
    /// The start does so there too.
    pub(super) on_start: bool,
    pub(super) faces: BTreeSet<usize>,
    pub(super) at: DVec3,
}

impl Crossing {
    pub(super) fn name(&self) -> String {
        let [a, b] = &self.between;
        if a == b {
            format!("{a} through itself")
        } else {
            format!("{a} through {b}")
        }
    }

    pub(super) fn json(&self, ids: &[u64]) -> Value {
        json!({"between":self.between,"on_start":self.on_start,"at_m":float(self.at),
            "face_ids":self.faces.iter().map(|&f| ids[f]).collect::<Vec<_>>()})
    }
}

/// Pairs of cage faces whose surface passes through each other, with a place, among the triangles that `take` wants by
/// their corners and their cage face.
fn crossed(
    surface: &Surface,
    positions: &[DVec3],
    take: impl Fn([DVec3; 3], usize) -> bool,
) -> Result<BTreeMap<[usize; 2], DVec3>, String> {
    let (parents, triangles): (Vec<_>, Vec<_>) = surface
        .triangles()?
        .into_iter()
        .enumerate()
        .map(|(k, triangle)| (surface.parents[k / 2], triangle))
        .filter(|&(parent, triangle)| take(triangle.map(|i| positions[i as usize]), parent))
        .unzip();
    let points: Vec<_> = positions.iter().map(|&p| float(p)).collect();
    let Some(whole) = intersect::surface(&points, &triangles) else {
        return Ok(BTreeMap::new());
    };
    let mut out = BTreeMap::new();
    for pair in intersect::self_intersecting_faces(&whole, 0.).crossing {
        let mut faces = pair.map(|k| parents[k as usize]);
        faces.sort_unstable();
        out.entry(faces).or_insert_with(|| {
            let corners = pair.iter().flat_map(|&k| triangles[k as usize]);
            corners.map(|i| positions[i as usize]).sum::<DVec3>() / 6.
        });
    }
    Ok(out)
}

/// The parts that pass through each other with the surface at `now`: first those that did not `before`, then those with
/// the most faces. `part` names a face, and places for which `counts` says no are left out.
pub(super) fn crossings(
    cage: &Cage,
    surface: &Surface,
    [before, now]: [&[DVec3]; 2],
    room: Option<[DVec3; 2]>,
    part: impl Fn(usize) -> String,
    counts: impl Fn(DVec3) -> bool,
) -> Result<Vec<Crossing>, String> {
    let inside = |[a, b, c]: [DVec3; 3], _| {
        let (least, most) = (a.min(b).min(c), a.max(b).max(c));
        room.is_none_or(|[low, high]| least.cmple(high).all() && most.cmpge(low).all())
    };
    let passes = crossed(surface, now, inside)?;
    // A place that slides to the next face is still the same one, as long as the same two sides meet there.
    let around: BTreeSet<_> = passes.keys().flatten().flat_map(|&f| &cage.faces[f]).collect();
    let near: Vec<_> = cage
        .faces
        .iter()
        .map(|face| face.iter().any(|i| around.contains(i)))
        .collect();
    let mut old = BTreeMap::<usize, BTreeSet<(usize, bool)>>::new();
    for (k, faces) in crossed(surface, before, |_, parent| near[parent])?
        .into_keys()
        .enumerate()
    {
        for (side, face) in [(false, faces[0]), (true, faces[1])] {
            for &i in &cage.faces[face] {
                old.entry(i).or_default().insert((k, side));
            }
        }
    }
    let beside = |face: usize| {
        let on = cage.faces[face].iter().filter_map(|i| old.get(i));
        on.flatten().copied().collect::<BTreeSet<_>>()
    };
    let mut places = BTreeMap::<_, Vec<DVec3>>::new();
    let mut found = BTreeMap::<_, Crossing>::new();
    for (faces, at) in passes {
        if !counts(at) {
            continue;
        }
        let [one, two] = faces.map(beside);
        let on_start = one.iter().any(|&(k, side)| two.contains(&(k, !side)));
        let mut between = faces.map(&part);
        between.sort();
        let entry = found.entry((on_start, between.clone())).or_insert_with(|| Crossing {
            between,
            on_start,
            faces: BTreeSet::new(),
            at,
        });
        entry.faces.extend(faces);
        places.entry((on_start, entry.between.clone())).or_default().push(at);
    }
    // The one in the middle, which stays about the same while the others come and go.
    for (key, crossing) in &mut found {
        let places = &places[key];
        let middle = places.iter().sum::<DVec3>() / places.len() as f64;
        let away = |p: &&DVec3| p.distance_squared(middle);
        let nearest = places.iter().min_by(|a, b| away(a).total_cmp(&away(b)));
        crossing.at = *nearest.expect("a crossing has places");
    }
    let mut out: Vec<_> = found.into_values().collect();
    out.sort_by(|a, b| a.on_start.cmp(&b.on_start).then(b.faces.len().cmp(&a.faces.len())));
    Ok(out)
}

/// The smallest region a face is in.
pub(super) fn region(cage: &Cage, face: usize) -> Option<&str> {
    let own = cage.regions.iter().filter(|(_, faces)| faces.contains(&face));
    own.min_by_key(|(_, faces)| faces.len()).map(|(name, _)| name.as_str())
}

/// For each shape of a cage where it passes through itself and the same shape of the start does not. A shape is what it
/// adds to the points of the start, and to those of the cage.
pub fn shapes(start: &Mesh, cage: &Mesh, shapes: &[[Column<[f32; 3]>; 2]], level: u32) -> Result<Vec<Value>, String> {
    let [first, last] = [Cage::new(start)?, Cage::new(cage)?];
    let surface = last.surface(level, Vec::new(), false)?;
    let shape = |shape: &[Column<[f32; 3]>; 2]| {
        let moved = |cage: &Cage, by: &[[f32; 3]]| {
            let place = |(i, p): (usize, &DVec3)| *p + double(by[cage.first[i]]);
            surface.positions(&cage.positions.iter().enumerate().map(place).collect::<Vec<_>>())
        };
        let [before, now] = [moved(&first, &shape[0]), moved(&last, &shape[1])];
        // Only what moves can come to pass through something.
        let rest = surface.positions(&last.positions);
        let going = || now.iter().zip(&rest).filter(|(p, q)| p != q).map(|(p, _)| *p);
        if going().next().is_none() {
            return Ok(json!([]));
        }
        let room = [
            going().fold(DVec3::INFINITY, DVec3::min),
            going().fold(DVec3::NEG_INFINITY, DVec3::max),
        ];
        let part = |face| region(&last, face).unwrap_or_default().to_owned();
        let new = crossings(&last, &surface, [&before, &now], Some(room), part, |_| true)?;
        let new = new.iter().filter(|c| !c.on_start);
        Ok(new.map(|c| json!({"between":c.between,"at_m":float(c.at)})).collect())
    };
    shapes.iter().map(shape).collect()
}
