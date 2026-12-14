use std::collections::{BTreeMap, BTreeSet, HashMap};

use glam::Vec3;
use kata_model::standard::standard;
use kata_model::{Anchor, Attribute, Carry, Column, Field, Level, Mesh, Morph, Spec, Values, element_id};
use serde::Serialize;

use crate::weights::{INFLUENCES, pack_row};

/// How a new part's rows and triangles come from an old part's.
#[derive(Clone, Debug, Default)]
pub struct Stencil {
    /// Names the step; IDs of new elements derive from it and their parents.
    pub step: u64,
    /// For each new row, the old rows its point-level data blends and their weights.
    pub rows: Vec<Vec<(u32, f32)>>,
    /// For each new row, the old rows whose point, edge or face it descends from, when that differs from the rows
    /// it blends: a smoothed vertex descends from its old point alone. A new point that alone descends from one old
    /// point keeps its ID; edges split along their descent.
    pub origins: Option<Vec<Vec<u32>>>,
    /// For each new row, the old rows its corner-level data (UVs, normals) blends, when that differs from `rows`,
    /// such as on one side of a UV seam.
    pub corners: Option<Vec<Vec<(u32, f32)>>>,
    /// The new triangles, over new rows.
    pub indices: Column<[u32; 3]>,
    /// Corners per new polygon, as in [`Mesh::polygon_sizes`].
    pub polygon_sizes: Option<Column<u32>>,
    /// For each new triangle, the old triangle it lies on.
    pub parents: Vec<Option<u32>>,
}

impl Stencil {
    /// Keeps old rows `kept` in order, with `indices` over them; triangles and polygons stay as they are.
    #[must_use]
    pub fn select(mesh: &Mesh, kept: &[u32], indices: Column<[u32; 3]>) -> Self {
        Self {
            step: 0,
            rows: kept.iter().map(|&row| vec![(row, 1.0)]).collect(),
            origins: None,
            corners: None,
            indices,
            polygon_sizes: mesh.polygon_sizes.clone(),
            parents: (0..mesh.indices.len()).map(|face| u32::try_from(face).ok()).collect(),
        }
    }
}

/// The resampled part and the attributes it could not carry.
#[derive(Debug)]
pub struct Resampled {
    pub mesh: Mesh,
    /// Attributes whose carry the generic rules cannot follow here (derive, recompute), dropped.
    pub dropped: Vec<String>,
}

type Sources = [(u32, f32)];

/// A new part whose every row, polygon and edge comes from the old part by `stencil`.
///
/// A row that copies one old row with weight 1 is copied exactly; other rows follow the carry of each column, from
/// `assets/standard.json` for built-in columns and from the attribute itself otherwise. New rows with the same
/// weights over the same points are one point. A point or polygon that copies one parent keeps its ID; others derive
/// theirs from the step and their parents. A triangle keeps its parent's regions. A landmark keeps its barycentric
/// when a child of its triangle has the same corner positions, and otherwise moves to the closest point on the
/// children (on any triangle when there are none).
pub fn resample(mesh: &Mesh, stencil: &Stencil) -> Result<Resampled, String> {
    check(mesh, stencil)?;
    let rows = &stencil.rows;
    let by_level = |level: Level| match (level, &stencil.corners) {
        (Level::Corner, Some(corners)) => corners,
        _ => rows,
    };
    let spec = |name: &str| -> Spec {
        *standard()
            .attributes
            .get(name)
            .unwrap_or_else(|| panic!("the bundled standard lists the built-in column {name}"))
    };
    let fixed = |name: &str, column: &[[f32; 3]]| -> Column<[f32; 3]> {
        let spec = spec(name);
        let values = blend(by_level(spec.level), column.as_flattened(), 3, spec.carry, spec.unit)
            .expect("built-in columns blend");
        values.as_chunks().0.into()
    };
    let (joints, weights) = match (&mesh.joints, &mesh.weights) {
        (Some(joints), Some(weights)) => {
            let (joints, weights) = skin(rows, joints, weights);
            (Some(joints), Some(weights))
        }
        _ => (None, None),
    };
    let points = Points::new(mesh, stencil);
    let polygons = Polygons::new(mesh, stencil);
    let mut out = Mesh {
        positions: fixed("positions", &mesh.positions),
        indices: stencil.indices.clone(),
        polygon_sizes: stencil.polygon_sizes.clone(),
        point_ids: None,
        face_ids: None,
        normals: mesh.normals.as_deref().map(|normals| fixed("normals", normals)),
        uvs: mesh.uvs.as_deref().map(|uvs| {
            let spec = spec("uvs");
            let values = blend(by_level(spec.level), uvs.as_flattened(), 2, spec.carry, spec.unit).expect("uvs blend");
            values.as_chunks().0.into()
        }),
        joints,
        weights,
        attributes: BTreeMap::new(),
        morphs: mesh
            .morphs
            .iter()
            .map(|(name, morph)| {
                let morph = Morph {
                    positions: fixed("morphs.positions", &morph.positions),
                    normals: morph.normals.as_deref().map(|normals| fixed("morphs.normals", normals)),
                };
                (name.clone(), morph)
            })
            .collect(),
        regions: BTreeMap::new(),
        landmarks: BTreeMap::new(),
        ..mesh.clone()
    };
    out.point_ids.clone_from(&points.ids);
    out.face_ids.clone_from(&polygons.ids);
    let mut dropped = Vec::new();
    for (name, attribute) in &mesh.attributes {
        match carried(attribute, by_level(attribute.level), &points, &polygons, &out) {
            Some(attribute) => {
                out.attributes.insert(name.clone(), attribute);
            }
            None => dropped.push(format!("attributes.{name} ({:?})", attribute.carry)),
        }
    }
    let children = children(mesh.indices.len(), &stencil.parents);
    out.regions = mesh
        .regions
        .iter()
        .map(|(name, faces)| {
            let faces = faces.iter().flat_map(|&face| children[face as usize].iter().copied());
            (name.clone(), faces.collect())
        })
        .collect();
    out.landmarks = mesh
        .landmarks
        .iter()
        .filter_map(|(name, &anchor)| Some((name.clone(), landmark(mesh, &out, &children, anchor)?)))
        .collect();
    out.validate()?;
    Ok(Resampled { mesh: out, dropped })
}

fn check(mesh: &Mesh, stencil: &Stencil) -> Result<(), String> {
    let (old, new) = (mesh.positions.len(), stencil.rows.len());
    if let Some((row, source)) = stencil
        .rows
        .iter()
        .enumerate()
        .find_map(|(row, sources)| Some((row, sources.iter().find(|(source, _)| *source as usize >= old)?.0)))
    {
        return Err(format!(
            "stencil row {row} reads old row {source}; old rows are 0..{old}"
        ));
    }
    if let Some(row) = stencil.rows.iter().position(Vec::is_empty) {
        return Err(format!(
            "stencil row {row} has no source; give each new row at least one old row"
        ));
    }
    if let Some(origins) = &stencil.origins {
        if origins.len() != new {
            return Err(format!(
                "stencil has {} origins for {new} rows; give one per row or none",
                origins.len()
            ));
        }
        if let Some(row) = origins
            .iter()
            .position(|origin| origin.is_empty() || origin.iter().any(|&o| o as usize >= old))
        {
            return Err(format!("stencil origin {row} is empty or reads past old rows 0..{old}"));
        }
    }
    if let Some(corners) = &stencil.corners {
        if corners.len() != new {
            return Err(format!(
                "stencil has {} corner rows for {new} rows; give one per row or none",
                corners.len()
            ));
        }
        if let Some((row, source)) = corners
            .iter()
            .enumerate()
            .find_map(|(row, sources)| Some((row, sources.iter().find(|(source, _)| *source as usize >= old)?.0)))
        {
            return Err(format!(
                "stencil corner row {row} reads old row {source}; old rows are 0..{old}"
            ));
        }
        if let Some(row) = corners.iter().position(Vec::is_empty) {
            return Err(format!("stencil corner row {row} has no source"));
        }
    }
    if let Some(index) = stencil.indices.iter().flatten().find(|&&index| index as usize >= new) {
        return Err(format!("stencil indices reference row {index}; new rows are 0..{new}"));
    }
    if stencil.parents.len() != stencil.indices.len() {
        return Err(format!(
            "stencil has {} parents for {} triangles; give one (or None) per triangle",
            stencil.parents.len(),
            stencil.indices.len()
        ));
    }
    let faces = mesh.indices.len();
    if let Some(parent) = stencil
        .parents
        .iter()
        .flatten()
        .find(|&&parent| parent as usize >= faces)
    {
        return Err(format!("stencil parent {parent}; old triangles are 0..{faces}"));
    }
    Ok(())
}

const fn copied(sources: &Sources) -> Option<usize> {
    match sources {
        [(row, weight)] if weight.to_bits() == 1.0_f32.to_bits() => Some(*row as usize),
        _ => None,
    }
}

/// The value the most weight agrees on (the first such value on a tie), as a source row.
fn majority(sources: &Sources, same: impl Fn(usize, usize) -> bool) -> usize {
    let mut tally: Vec<(usize, f32)> = Vec::new();
    for &(row, weight) in sources {
        let row = row as usize;
        match tally.iter_mut().find(|(seen, _)| same(*seen, row)) {
            Some((_, total)) => *total += weight,
            None => tally.push((row, weight)),
        }
    }
    tally
        .iter()
        .fold(None, |best: Option<(usize, f32)>, &(row, total)| match best {
            Some((_, most)) if most >= total => best,
            _ => Some((row, total)),
        })
        .map_or(0, |(row, _)| row)
}

/// Rows of `width` floats by `carry`, or `None` when the carry cannot be followed for blended rows.
fn blend(rows: &[Vec<(u32, f32)>], values: &[f32], width: usize, carry: Carry, unit: bool) -> Option<Vec<f32>> {
    let row = |index: usize| &values[index * width..(index + 1) * width];
    let mut out = Vec::with_capacity(rows.len() * width);
    for sources in rows {
        if let Some(index) = copied(sources) {
            out.extend_from_slice(row(index));
            continue;
        }
        match carry {
            Carry::Linear | Carry::LinearInIsland | Carry::EdgeSplit => {
                let summed: Vec<f32> = (0..width)
                    .map(|axis| {
                        sources.iter().fold(0.0, |total: f32, &(index, weight)| {
                            weight.mul_add(row(index as usize)[axis], total)
                        })
                    })
                    .collect();
                let length = summed.iter().map(|x| x * x).sum::<f32>().sqrt();
                if unit && length > 0.0 {
                    out.extend(summed.iter().map(|x| x / length));
                } else {
                    out.extend(summed);
                }
            }
            Carry::Majority => {
                let same = |a: usize, b: usize| row(a).iter().zip(row(b)).all(|(x, y)| x.to_bits() == y.to_bits());
                out.extend_from_slice(row(majority(sources, same)));
            }
            Carry::Weights | Carry::Derive | Carry::Recompute => return None,
        }
    }
    Some(out)
}

fn skin(rows: &[Vec<(u32, f32)>], joints: &[[u16; 4]], weights: &[[f32; 4]]) -> (Column<[u16; 4]>, Column<[f32; 4]>) {
    let (joints, weights): (Vec<_>, Vec<_>) = rows
        .iter()
        .map(|sources| {
            copied(sources).map_or_else(
                || {
                    let influences = sources.iter().flat_map(|&(row, weight)| {
                        let row = row as usize;
                        joints[row].into_iter().zip(weights[row].map(|value| value * weight))
                    });
                    let packed = pack_row(influences, INFLUENCES).expect("four influences is a valid limit");
                    (packed.joints, packed.weights)
                },
                |row| (joints[row], weights[row]),
            )
        })
        .unzip();
    (joints.into(), weights.into())
}

/// A new point: the old points it descends from, and its weights over old points as bits.
type Group = (Vec<u64>, Vec<(u64, u32)>);

/// New points: each row's point ID, and the old points each new point comes from.
struct Points {
    keys: Vec<u64>,
    ids: Option<Column<u64>>,
    parents: HashMap<u64, BTreeSet<u64>>,
}

impl Points {
    fn new(mesh: &Mesh, stencil: &Stencil) -> Self {
        let old = mesh.point_keys();
        let mut groups: HashMap<Group, usize> = HashMap::new();
        let mut origins: Vec<Vec<u64>> = Vec::new();
        let row_groups: Vec<usize> = stencil
            .rows
            .iter()
            .enumerate()
            .map(|(row, sources)| {
                let mut weights: BTreeMap<u64, f32> = BTreeMap::new();
                for &(source, weight) in sources {
                    *weights.entry(old[source as usize]).or_default() += weight;
                }
                let origin: BTreeSet<u64> = stencil.origins.as_ref().map_or_else(
                    || weights.keys().copied().collect(),
                    |origins| origins[row].iter().map(|&source| old[source as usize]).collect(),
                );
                let origin: Vec<u64> = origin.into_iter().collect();
                let key = (
                    origin.clone(),
                    weights.iter().map(|(&id, w)| (id, w.to_bits())).collect(),
                );
                let next = groups.len();
                *groups.entry(key).or_insert_with(|| {
                    origins.push(origin);
                    next
                })
            })
            .collect();
        let mut per_origin: HashMap<&[u64], u64> = HashMap::new();
        for origin in &origins {
            *per_origin.entry(origin).or_default() += 1;
        }
        let mut ordinal: HashMap<&[u64], u64> = HashMap::new();
        let ids: Vec<u64> = origins
            .iter()
            .map(|origin| match origin.as_slice() {
                [only] if per_origin[origin.as_slice()] == 1 => *only,
                _ => {
                    let count = ordinal.entry(origin).or_default();
                    *count += 1;
                    let words: Vec<u64> = std::iter::once(stencil.step)
                        .chain(origin.iter().copied())
                        .chain(std::iter::once(*count - 1))
                        .collect();
                    element_id(&words)
                }
            })
            .collect();
        let parents = ids
            .iter()
            .zip(&origins)
            .map(|(&id, origin)| (id, origin.iter().copied().collect()))
            .collect();
        let keys: Vec<u64> = row_groups.iter().map(|&group| ids[group]).collect();
        let implicit = Mesh {
            positions: vec![[0.0; 3]; keys.len()].into(),
            ..Mesh::default()
        };
        let ids = (mesh.point_ids.is_some() || *implicit.point_keys() != *keys).then(|| keys.clone().into());
        Self { keys, ids, parents }
    }
}

/// New polygons: their IDs and the old polygons under each.
struct Polygons {
    ids: Option<Column<u64>>,
    parents: Vec<Vec<usize>>,
}

impl Polygons {
    fn new(mesh: &Mesh, stencil: &Stencil) -> Self {
        let old_ids = mesh.face_keys();
        let old_of_triangle = mesh.triangle_polygons();
        let shape = Mesh {
            indices: stencil.indices.clone(),
            polygon_sizes: stencil.polygon_sizes.clone(),
            ..Mesh::default()
        };
        let mut parents: Vec<Vec<usize>> = vec![Vec::new(); shape.polygon_count()];
        for (triangle, polygon) in shape.triangle_polygons().into_iter().enumerate() {
            if let Some(parent) = stencil.parents[triangle] {
                parents[polygon as usize].push(old_of_triangle[parent as usize] as usize);
            }
        }
        let mut children: HashMap<usize, u64> = HashMap::new();
        for parent in parents.iter().filter_map(|under| unique(under)) {
            *children.entry(parent).or_default() += 1;
        }
        let mut ordinal: HashMap<Option<usize>, u64> = HashMap::new();
        let keys: Vec<u64> = parents
            .iter()
            .map(|under| {
                let parent = unique(under);
                if let Some(parent) = parent.filter(|parent| children[parent] == 1) {
                    return old_ids[parent];
                }
                let count = ordinal.entry(parent).or_default();
                *count += 1;
                let from = parent.map_or(u64::MAX, |parent| old_ids[parent]);
                element_id(&[stencil.step, from, *count - 1])
            })
            .collect();
        let ids = (mesh.face_ids.is_some() || *shape.face_keys() != *keys).then(|| keys.into());
        Self { ids, parents }
    }
}

fn unique(under: &[usize]) -> Option<usize> {
    under
        .first()
        .copied()
        .filter(|first| under.iter().all(|other| other == first))
}

fn carried(
    attribute: &Attribute,
    rows: &[Vec<(u32, f32)>],
    points: &Points,
    polygons: &Polygons,
    new: &Mesh,
) -> Option<Attribute> {
    let width = attribute.width;
    let values = match attribute.level {
        Level::Point | Level::Corner => match &attribute.values {
            Values::F32(values) => Values::F32(blend(rows, values, width, attribute.carry, false)?.into()),
            Values::I32(values) => Values::I32(pick_ints(rows, values, width, attribute.carry)?.into()),
        },
        Level::Face => face_values(attribute, &polygons.parents)?,
        Level::Part => attribute.values.clone(),
        Level::Edge if rows.iter().all(|sources| copied(sources).is_some()) => return kept_edges(attribute, points),
        Level::Edge => return edge_attribute(attribute, points, new),
    };
    Some(Attribute {
        values,
        ..attribute.clone()
    })
}

fn pick_ints(rows: &[Vec<(u32, f32)>], values: &[i32], width: usize, carry: Carry) -> Option<Vec<i32>> {
    let row = |index: usize| &values[index * width..(index + 1) * width];
    let mut out = Vec::with_capacity(rows.len() * width);
    for sources in rows {
        let index = match copied(sources) {
            Some(index) => index,
            None if matches!(carry, Carry::Majority | Carry::EdgeSplit) => majority(sources, |a, b| row(a) == row(b)),
            None => return None,
        };
        out.extend_from_slice(row(index));
    }
    Some(out)
}

fn face_values(attribute: &Attribute, parents: &[Vec<usize>]) -> Option<Values> {
    let width = attribute.width;
    let as_sources = |under: &[usize]| -> Vec<(u32, f32)> {
        #[allow(clippy::cast_precision_loss)]
        let share = 1.0 / under.len().max(1) as f32;
        under
            .iter()
            .map(|&parent| (u32::try_from(parent).expect("polygon counts fit u32"), share))
            .collect()
    };
    let rows: Vec<Vec<(u32, f32)>> = parents
        .iter()
        .map(|under| {
            unique(under).map_or_else(
                || as_sources(under),
                |parent| vec![(u32::try_from(parent).expect("polygon counts fit u32"), 1.0)],
            )
        })
        .collect();
    if rows.iter().any(Vec::is_empty) {
        return None;
    }
    Some(match &attribute.values {
        Values::F32(values) => Values::F32(blend(&rows, values, width, attribute.carry, false)?.into()),
        Values::I32(values) => Values::I32(pick_ints(&rows, values, width, attribute.carry)?.into()),
    })
}

fn kept_edges(attribute: &Attribute, points: &Points) -> Option<Attribute> {
    let old = attribute.edges.as_ref()?;
    let present: BTreeSet<u64> = points.keys.iter().copied().collect();
    let rows: Vec<usize> = (0..old.len())
        .filter(|&row| old[row].iter().all(|id| present.contains(id)))
        .collect();
    Some(Attribute {
        values: attribute.values.select(attribute.width, &rows),
        edges: Some(rows.iter().map(|&row| old[row]).collect()),
        ..attribute.clone()
    })
}

fn edge_attribute(attribute: &Attribute, points: &Points, new: &Mesh) -> Option<Attribute> {
    let old = attribute.edges.as_ref()?;
    let mut children: BTreeMap<[u64; 2], BTreeSet<[u64; 2]>> = BTreeMap::new();
    for polygon in new.polygons() {
        let corners: Vec<u64> = polygon.corners.iter().map(|&row| points.keys[row as usize]).collect();
        for (index, &a) in corners.iter().enumerate() {
            let b = corners[(index + 1) % corners.len()];
            let union: BTreeSet<u64> = points.parents[&a].union(&points.parents[&b]).copied().collect();
            if let [p, q] = union.iter().copied().collect::<Vec<_>>().as_slice() {
                children.entry([*p, *q]).or_default().insert([a.min(b), a.max(b)]);
            }
        }
    }
    let width = attribute.width;
    let mut edges = Vec::new();
    let mut rows = Vec::new();
    for (row, &[a, b]) in old.iter().enumerate() {
        for &child in children.get(&[a.min(b), a.max(b)]).into_iter().flatten() {
            if matches!(attribute.carry, Carry::Derive | Carry::Recompute) && child != [a.min(b), a.max(b)] {
                return None;
            }
            edges.push(child);
            rows.push(row);
        }
    }
    let values = match &attribute.values {
        Values::F32(values) => Values::F32(
            rows.iter()
                .flat_map(|&row| values[row * width..(row + 1) * width].iter().copied())
                .collect(),
        ),
        Values::I32(values) => Values::I32(
            rows.iter()
                .flat_map(|&row| values[row * width..(row + 1) * width].iter().copied())
                .collect(),
        ),
    };
    Some(Attribute {
        values,
        edges: Some(edges.into()),
        ..attribute.clone()
    })
}

fn children(faces: usize, parents: &[Option<u32>]) -> Vec<Vec<u32>> {
    let mut children = vec![Vec::new(); faces];
    for (child, parent) in parents.iter().enumerate() {
        if let Some(parent) = parent {
            children[*parent as usize].push(u32::try_from(child).expect("triangle counts fit u32"));
        }
    }
    children
}

fn corners(mesh: &Mesh, face: u32) -> [Vec3; 3] {
    mesh.indices[face as usize].map(|row| Vec3::from(mesh.positions[row as usize]))
}

fn landmark(old: &Mesh, new: &Mesh, children: &[Vec<u32>], anchor: Anchor) -> Option<Anchor> {
    let was = corners(old, anchor.face);
    let bits = |corner: Vec3| corner.to_array().map(f32::to_bits);
    let kept = children[anchor.face as usize].iter().find_map(|&child| {
        let barycentric = corners(new, child).map(|corner| {
            was.iter()
                .position(|&old| bits(old) == bits(corner))
                .map(|slot| anchor.barycentric[slot])
        });
        let [Some(a), Some(b), Some(c)] = barycentric else {
            return None;
        };
        Some(Anchor {
            face: child,
            barycentric: [a, b, c],
        })
    });
    if kept.is_some() {
        return kept;
    }
    let at = was
        .iter()
        .zip(anchor.barycentric)
        .map(|(&corner, weight)| corner * weight)
        .sum::<Vec3>();
    let all: Vec<u32> = (0..u32::try_from(new.indices.len()).expect("triangle counts fit u32")).collect();
    let candidates = Some(&children[anchor.face as usize])
        .filter(|faces| !faces.is_empty())
        .unwrap_or(&all);
    candidates
        .iter()
        .map(|&face| {
            let barycentric = closest(corners(new, face), at);
            let point = corners(new, face)
                .iter()
                .zip(barycentric)
                .map(|(&corner, weight)| corner * weight)
                .sum::<Vec3>();
            (point.distance_squared(at), Anchor { face, barycentric })
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, anchor)| anchor)
}

/// Barycentric weights of the point of triangle `[a, b, c]` closest to `p` (Ericson, Real-Time Collision Detection 5.1.5).
#[allow(clippy::many_single_char_names)]
fn closest([a, b, c]: [Vec3; 3], p: Vec3) -> [f32; 3] {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return [1.0, 0.0, 0.0];
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return [0.0, 1.0, 0.0];
    }
    let vc = d1.mul_add(d4, -(d3 * d2));
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        return [1.0 - v, v, 0.0];
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return [0.0, 0.0, 1.0];
    }
    let vb = d5.mul_add(d2, -(d1 * d6));
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        return [1.0 - w, 0.0, w];
    }
    let va = d3.mul_add(d6, -(d5 * d4));
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        return [0.0, 1.0 - w, w];
    }
    let total = va + vb + vc;
    if total == 0.0 {
        return [1.0, 0.0, 0.0];
    }
    let (v, w) = (vb / total, vc / total);
    [1.0 - v - w, v, w]
}

#[derive(Debug, Default, Serialize)]
pub struct Welded {
    pub vertices: [usize; 2],
    pub differing: BTreeMap<String, usize>,
    pub degenerate_faces: usize,
}

/// Merges each row into `first[row]`, the first row at its position, and counts the rows whose other columns differ
/// from the row they merge into.
#[must_use]
pub fn weld(mesh: &Mesh, first: &[u32]) -> (Mesh, Column<u32>, Welded) {
    let kept: Vec<u32> = (0..)
        .zip(first)
        .filter(|&(row, &into)| row == into)
        .map(|(row, _)| row)
        .collect();
    let mut slot = vec![0; first.len()];
    for (new, &old) in (0_u32..).zip(&kept) {
        slot[old as usize] = new;
    }
    let remap: Column<u32> = first.iter().map(|&into| slot[into as usize]).collect();
    let indices: Column<[u32; 3]> = mesh
        .indices
        .iter()
        .map(|face| face.map(|row| remap[row as usize]))
        .collect();
    let report = Welded {
        vertices: [mesh.positions.len(), kept.len()],
        degenerate_faces: indices.iter().filter(|[a, b, c]| a == b || b == c || a == c).count(),
        differing: mesh
            .fields()
            .iter()
            .filter_map(|(name, field)| {
                let count = (0..first.len())
                    .filter(|&row| same(field, row, first[row] as usize) == Some(false))
                    .count();
                (count > 0).then(|| (name.clone(), count))
            })
            .collect(),
    };
    let welded = resample(mesh, &Stencil::select(mesh, &kept, indices)).expect("a valid part welds");
    (welded.mesh, remap, report)
}

fn same(field: &Field, a: usize, b: usize) -> Option<bool> {
    let floats = |x: &[f32], y: &[f32]| x.iter().zip(y).all(|(x, y)| x.to_bits() == y.to_bits());
    Some(match field {
        Field::Points(rows) => floats(&rows[a], &rows[b]),
        Field::Uvs(rows) => floats(&rows[a], &rows[b]),
        Field::Weights(rows) => floats(&rows[a], &rows[b]),
        Field::Joints(rows) => rows[a] == rows[b],
        Field::PointIds(rows) => rows[a] == rows[b],
        Field::Attribute(attribute) if attribute.is_per_vertex() => attribute.values.same_rows(attribute.width, a, b),
        _ => return None,
    })
}
