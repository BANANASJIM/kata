//! Where a surface passes through itself, by the parts of the cage that do.
use std::collections::{BTreeMap, BTreeSet};

use glam::DVec3;
use kata_model::{Column, Mesh};
use serde_json::{Value, json};

use super::{Cage, Surface, float};
use crate::intersect;
use crate::subd::double;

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

    /// For a warning, with how many faces of the cage it is about.
    pub(super) fn word(&self, whereabouts: &str) -> String {
        let count = self.faces.len();
        let faces = if count == 1 { "face" } else { "faces" };
        format!("{} {whereabouts} ({count} {faces})", self.name())
    }

    pub(super) fn json(&self, ids: &[u64]) -> Value {
        json!({"between":self.between,"on_start":self.on_start,"at_m":float(self.at),
            "face_ids":self.faces.iter().map(|&f| ids[f]).collect::<Vec<_>>()})
    }
}

/// Pairs of cage faces whose triangles pass through each other, with a place, among the triangles that `take` wants by
/// their corners and their cage face.
fn crossed(
    faces: &[Vec<usize>],
    parent: impl Fn(usize) -> usize,
    positions: &[DVec3],
    take: impl Fn([DVec3; 3], usize) -> bool,
) -> Result<BTreeMap<[usize; 2], DVec3>, String> {
    let mut parents = Vec::new();
    let mut triangles = Vec::new();
    for (f, face) in faces.iter().enumerate() {
        let Some(&first) = face.first() else {
            continue;
        };
        let owner = parent(f);
        let a = u32::try_from(first).map_err(|e| e.to_string())?;
        for k in 1..face.len().saturating_sub(1) {
            let b = u32::try_from(face[k]).map_err(|e| e.to_string())?;
            let c = u32::try_from(face[k + 1]).map_err(|e| e.to_string())?;
            let triangle = [a, b, c];
            if take(triangle.map(|i| positions[i as usize]), owner) {
                parents.push(owner);
                triangles.push(triangle);
            }
        }
    }
    if triangles.is_empty() {
        return Ok(BTreeMap::new());
    }
    let points: Vec<_> = positions.iter().map(|&p| float(p)).collect();
    let Some(whole) = intersect::surface(&points, &triangles) else {
        return Ok(BTreeMap::new());
    };
    let mut out = BTreeMap::<[usize; 2], (DVec3, usize)>::new();
    for pair in intersect::self_intersecting_faces(&whole, 0.).crossing {
        let mut faces = pair.map(|k| parents[k as usize]);
        faces.sort_unstable();
        let corners = pair.iter().flat_map(|&k| triangles[k as usize]);
        let at = corners.map(|i| positions[i as usize]).sum::<DVec3>() / 6.;
        let entry = out.entry(faces).or_insert((DVec3::ZERO, 0));
        entry.0 += at;
        entry.1 += 1;
    }
    Ok(out
        .into_iter()
        .map(|(faces, (sum, count))| (faces, sum / count as f64))
        .collect())
}

/// Crossing pairs among the faces that the target pulls.
pub(super) fn pairs(cage: &Cage, x: &[DVec3], walls: &[bool]) -> BTreeMap<[usize; 2], DVec3> {
    crossed(&cage.faces, |f| f, x, |_, f| walls[f]).expect("control indices come from u32 mesh corners")
}

/// The parts that pass through each other at `now`: first those that did not `before`, then those with the most faces.
/// `faces` are polygons mapped to cage faces by `parent`, `part` names a cage face, and face pairs for which `counts`
/// says no are left out.
pub(super) fn crossings(
    cage: &Cage,
    faces: &[Vec<usize>],
    parent: impl Fn(usize) -> usize,
    [before, now]: [&[DVec3]; 2],
    room: Option<[DVec3; 2]>,
    part: impl Fn(usize) -> String,
    counts: impl Fn([usize; 2], DVec3) -> bool,
) -> Result<Vec<Crossing>, String> {
    let inside = |[a, b, c]: [DVec3; 3], _| {
        let (least, most) = (a.min(b).min(c), a.max(b).max(c));
        room.is_none_or(|[low, high]| least.cmple(high).all() && most.cmpge(low).all())
    };
    let passes = crossed(faces, &parent, now, inside)?;
    if passes.is_empty() {
        return Ok(Vec::new());
    }
    // A place that slides to the next face is still the same one, as long as the same two sides meet there.
    let around: BTreeSet<_> = passes.keys().flatten().flat_map(|&f| &cage.faces[f]).collect();
    let near: Vec<_> = cage
        .faces
        .iter()
        .map(|face| face.iter().any(|i| around.contains(i)))
        .collect();
    let mut old = BTreeMap::<usize, BTreeSet<(usize, bool)>>::new();
    for (k, faces) in crossed(faces, &parent, before, |_, owner| near[owner])?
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
        if !counts(faces, at) {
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

/// Pairs of cage faces whose surface passes through each other, with a place, among those with a mark.
pub(super) fn passing(
    surface: &Surface,
    positions: &[DVec3],
    marked: &[bool],
) -> Result<BTreeMap<[usize; 2], DVec3>, String> {
    crossed(
        &surface.faces,
        |f| surface.parents[f],
        positions,
        |_, owner| marked[owner],
    )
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
        let new = crossings(
            &last,
            &surface.faces,
            |f| surface.parents[f],
            [&before, &now],
            Some(room),
            part,
            |_, _| true,
        )?;
        let new = new.iter().filter(|c| !c.on_start);
        Ok(new.map(|c| json!({"between":c.between,"at_m":float(c.at)})).collect())
    };
    shapes.iter().map(shape).collect()
}
