mod landmarks;
mod shell_uv;
use landmarks::{Unmoved, landmark, polygon_children};
pub use shell_uv::resample_shell;

use std::cell::OnceCell;
use std::collections::{BTreeMap, BTreeSet, HashMap};

use kata_model::standard::core_standard;
use kata_model::{Attribute, Carry, Column, Level, Mesh, Morph, Spec, Values, bare_name, element_id};

use kata_model::{SkinColumns, SkinRows};

/// How a new part's rows and triangles come from an old part's.
#[derive(Clone, Debug, Default)]
pub struct Stencil {
    /// Names the step; IDs of new elements derive from it and their parents.
    pub step: u64,
    /// Explicit geometry for edits where sampling supplies attributes only. For example, two
    /// layers can share an anchor without sharing an ID or a position.
    pub placement: Option<Placement>,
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

#[derive(Clone, Debug)]
pub struct Placement {
    pub point_ids: Column<u64>,
    pub positions: Column<[f32; 3]>,
}

impl Stencil {
    /// Keeps old rows `kept` in order, with `indices` over them; triangles and polygons stay as they are.
    #[must_use]
    pub fn select(mesh: &Mesh, kept: &[u32], indices: Column<[u32; 3]>) -> Self {
        Self {
            step: 0,
            placement: None,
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
/// `python/kata/core/attributes.json` for built-in columns and from the attribute itself otherwise. New rows with the same
/// weights over the same points are one point. A point or polygon that copies one parent keeps its ID; others derive
/// theirs from the step and their parents. A triangle keeps its parent's regions. A landmark keeps its barycentric
/// when a child of its triangle has the same corner positions, and otherwise moves to the closest point on the
/// children (on any triangle when there are none), measured where they lie on the old part. So one on a point stays on
/// it, however far smoothing moves the point.
pub fn resample(mesh: &Mesh, stencil: &Stencil) -> Result<Resampled, String> {
    check(mesh, stencil)?;
    let rows = &stencil.rows;
    let by_level = |level: Level| match (level, &stencil.corners) {
        (Level::Corner, Some(corners)) => corners,
        _ => rows,
    };
    let spec = |level: Level, name: &str| -> Spec {
        core_standard()
            .carry_spec(level, name)
            .unwrap_or_else(|| panic!("the canonical core standard lists ({level:?}, {name})"))
    };
    let fixed_spec = |spec: Spec, column: &[[f32; 3]]| -> Column<[f32; 3]> {
        let values = blend(by_level(spec.level), column.as_flattened(), 3, spec.carry, spec.unit)
            .expect("built-in columns blend");
        values.as_chunks().0.into()
    };
    let pos_spec = spec(Level::Point, "position");
    let norm_spec = spec(Level::Corner, "normal");
    let uv_spec = spec(Level::Corner, "uv");
    let morph_pos_spec = spec(Level::Point, "morph/*");
    let morph_norm_spec = Spec {
        level: Level::Corner,
        carry: morph_pos_spec.carry,
        unit: false,
    };
    let (joints, weights) = mesh
        .joints
        .as_ref()
        .zip(mesh.weights.as_ref())
        .map(|(j, w)| skin(rows, j, w))
        .unzip();
    let points = Points::new(mesh, stencil);
    let polygons = Polygons::new(mesh, stencil);
    let mut out = Mesh {
        positions: stencil
            .placement
            .as_ref()
            .map_or_else(|| fixed_spec(pos_spec, &mesh.positions), |p| p.positions.clone()),
        indices: stencil.indices.clone(),
        polygon_sizes: stencil.polygon_sizes.clone(),
        point_ids: None,
        face_ids: None,
        normals: mesh.normals.as_deref().map(|normals| fixed_spec(norm_spec, normals)),
        uvs: mesh.uvs.as_deref().map(|uvs| {
            let values = blend(
                by_level(uv_spec.level),
                uvs.as_flattened(),
                2,
                uv_spec.carry,
                uv_spec.unit,
            )
            .expect("uvs blend");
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
                    positions: fixed_spec(morph_pos_spec, &morph.positions),
                    normals: morph
                        .normals
                        .as_deref()
                        .map(|normals| fixed_spec(morph_norm_spec, normals)),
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
    let mut attributes = BTreeMap::new();
    let mut edges = Edges::new(&points, &out, rows);
    for (name, attribute) in &mesh.attributes {
        if attribute.carry == Carry::KeepId {
            let old = attribute.keep_id_rows(name, &mesh.point_keys())?;
            let sources: Vec<_> = points.keys.iter().map(|id| old.get(id).copied()).collect();
            attributes.insert(name.clone(), keep_id(attribute, &sources));
            continue;
        }
        match carried(attribute, by_level(attribute.level), &polygons, &mut edges) {
            Some(attribute) => {
                attributes.insert(name.clone(), attribute);
            }
            None => dropped.push(format!(
                "attributes.{} ({:?})",
                bare_name(name, attribute.level),
                attribute.carry
            )),
        }
    }
    out.attributes = attributes;
    let mut children = children(mesh.indices.len(), &stencil.parents);
    out.regions = mesh
        .regions
        .iter()
        .map(|(name, faces)| {
            let faces = faces.iter().flat_map(|&face| children[face as usize].iter().copied());
            (name.clone(), faces.collect())
        })
        .collect();
    if stencil.placement.is_some() && !mesh.landmarks.is_empty() {
        polygon_children(mesh, &mut children);
    }
    // Smoothing moves the points off the old surface. The corner rows still tell where on it each one lies.
    let flat = stencil.corners.as_ref().map(|corners| {
        let values = blend(corners, mesh.positions.as_flattened(), 3, pos_spec.carry, pos_spec.unit);
        values.expect("built-in columns blend")
    });
    let unmoved = Unmoved {
        positions: flat.as_ref().map_or(&out.positions, |values| values.as_chunks().0),
        indices: &out.indices,
    };
    let landmarks = mesh
        .landmarks
        .iter()
        .filter_map(|(name, &anchor)| Some((name.clone(), landmark(mesh, &unmoved, &children, anchor)?)))
        .collect();
    out.landmarks = landmarks;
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
    if let Some(p) = &stencil.placement
        && (p.positions.len() != new || p.point_ids.len() != new)
    {
        return Err("placement needs one position and point ID per row".into());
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
    if let Some(sizes) = &stencil.polygon_sizes {
        if let Some((polygon, &size)) = sizes.iter().enumerate().find(|&(_, &size)| size < 3) {
            return Err(format!(
                "stencil polygon_sizes[{polygon}] is {size}; a polygon has at least 3 corners"
            ));
        }
        let covered = sizes
            .iter()
            .try_fold(0_usize, |acc, &size| acc.checked_add(size as usize - 2))
            .ok_or_else(|| "stencil polygon_sizes overflows triangle count".to_owned())?;
        if covered != stencil.indices.len() {
            return Err(format!(
                "stencil polygon_sizes covers {covered} triangles; indices has {}",
                stencil.indices.len()
            ));
        }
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
                let total = sources.iter().map(|&(_, w)| f64::from(w)).sum::<f64>();
                let convex = total > 0. && sources.iter().all(|&(_, w)| w >= 0.);
                let mut summed: Vec<_> = (0..width)
                    .map(|axis| {
                        let mut sum = 0.;
                        let mut low = f64::INFINITY;
                        let mut high = f64::NEG_INFINITY;
                        for &(index, weight) in sources {
                            let value = f64::from(row(index as usize)[axis]);
                            sum = f64::from(weight).mul_add(value, sum);
                            low = low.min(value);
                            high = high.max(value);
                        }
                        if convex && sum.is_finite() {
                            (sum / total).clamp(low, high)
                        } else {
                            sum
                        }
                    })
                    .collect();
                if unit {
                    let length = summed.iter().map(|x| x * x).sum::<f64>().sqrt();
                    if length > 0. {
                        for value in &mut summed {
                            *value /= length;
                        }
                    }
                }
                #[allow(clippy::cast_possible_truncation)]
                out.extend(summed.into_iter().map(|x| x as f32));
            }
            Carry::Majority => {
                let same = |a: usize, b: usize| row(a).iter().zip(row(b)).all(|(x, y)| x.to_bits() == y.to_bits());
                out.extend_from_slice(row(majority(sources, same)));
            }
            Carry::Weights
            | Carry::KeepId
            | Carry::Topology
            | Carry::Keep
            | Carry::Slot
            | Carry::Derive
            | Carry::Recompute => return None,
        }
    }
    Some(out)
}

fn skin(rows: &[Vec<(u32, f32)>], joints: &SkinRows<u16>, weights: &SkinRows<f32>) -> SkinColumns {
    let rows = rows
        .iter()
        .map(|sources| {
            if let Some(i) = copied(sources) {
                return joints[i].iter().copied().zip(weights[i].iter().copied()).collect();
            }
            crate::weights::normalized(sources.iter().flat_map(|&(i, factor)| {
                let i = i as usize;
                joints[i]
                    .iter()
                    .copied()
                    .zip(weights[i].iter().map(move |w| w * factor))
            }))
        })
        .collect();
    kata_model::skin_columns(rows, joints.width)
}

/// A new point: the old points it descends from, and its weights over old points as bits.
type Group = (Vec<u64>, Vec<(u64, u32)>);

/// New points: each row's point ID, and the old points each new point comes from.
struct Points {
    placed: bool,
    keys: Vec<u64>,
    ids: Option<Column<u64>>,
    parents: HashMap<u64, BTreeSet<u64>>,
}

impl Points {
    fn new(mesh: &Mesh, stencil: &Stencil) -> Self {
        let old = mesh.point_keys();
        if let Some(p) = &stencil.placement {
            let parents = p
                .point_ids
                .iter()
                .zip(&stencil.rows)
                .enumerate()
                .map(|(i, (&id, row))| {
                    let parents = stencil.origins.as_ref().map_or_else(
                        || row.iter().map(|&(v, _)| old[v as usize]).collect(),
                        |origins| origins[i].iter().map(|&v| old[v as usize]).collect(),
                    );
                    (id, parents)
                })
                .collect();
            return Self {
                placed: true,
                keys: p.point_ids.to_vec(),
                ids: Some(p.point_ids.clone()),
                parents,
            };
        }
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
        Self {
            keys,
            ids,
            parents,
            placed: false,
        }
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

fn keep_id(attribute: &Attribute, sources: &[Option<usize>]) -> Attribute {
    fn gather<T: Copy + Default>(values: &[T], width: usize, sources: &[Option<usize>]) -> Column<T> {
        let mut out = vec![T::default(); sources.len() * width];
        for (target, source) in out.chunks_exact_mut(width).zip(sources) {
            if let Some(row) = source {
                target.copy_from_slice(&values[row * width..(row + 1) * width]);
            }
        }
        out.into()
    }
    let values = match &attribute.values {
        Values::F32(values) => Values::F32(gather(values, attribute.width, sources)),
        Values::I32(values) => Values::I32(gather(values, attribute.width, sources)),
    };
    Attribute {
        values,
        ..attribute.clone()
    }
}

fn carried(
    attribute: &Attribute,
    rows: &[Vec<(u32, f32)>],
    polygons: &Polygons,
    edges: &mut Edges<'_>,
) -> Option<Attribute> {
    let width = attribute.width;
    let values = match attribute.level {
        Level::Point | Level::Corner => match &attribute.values {
            Values::F32(values) => Values::F32(blend(rows, values, width, attribute.carry, false)?.into()),
            Values::I32(values) => Values::I32(pick_ints(rows, values, width, attribute.carry)?.into()),
        },
        Level::Face => face_values(attribute, &polygons.parents)?,
        Level::Part => attribute.values.clone(),
        Level::Edge => return edges.carried(attribute),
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

type Pair = [u64; 2];

const fn sorted([a, b]: Pair) -> Pair {
    if a <= b { [a, b] } else { [b, a] }
}

/// Where the edges of the old part went. A part can have hundreds of named lines over one list of edges, so each list
/// is followed once for all its columns.
struct Edges<'a> {
    points: &'a Points,
    new: &'a Mesh,
    /// Every new row copies an old one, so an edge is still there or gone, and none is split.
    copies: bool,
    /// The new edges under each old one.
    children: OnceCell<BTreeMap<Pair, BTreeSet<Pair>>>,
    followed: Vec<Followed>,
}

/// The new edges of one list of old edges, each with the old row it has its value from. `None` when a list whose
/// edges must stay whole has one that is split.
struct Followed {
    old: Column<Pair>,
    whole: bool,
    new: Option<(Vec<usize>, Column<Pair>)>,
}

impl<'a> Edges<'a> {
    fn new(points: &'a Points, new: &'a Mesh, rows: &[Vec<(u32, f32)>]) -> Self {
        Self {
            points,
            new,
            copies: !points.placed && rows.iter().all(|sources| copied(sources).is_some()),
            children: OnceCell::new(),
            followed: Vec::new(),
        }
    }

    fn carried(&mut self, attribute: &Attribute) -> Option<Attribute> {
        let old = attribute.edges.as_ref()?;
        let whole = !self.copies && matches!(attribute.carry, Carry::Topology | Carry::Derive | Carry::Recompute);
        let known = self
            .followed
            .iter()
            .position(|list| list.whole == whole && list.old == *old);
        let index = known.unwrap_or_else(|| {
            let new = self.follow(old, whole);
            self.followed.push(Followed {
                old: old.clone(),
                whole,
                new,
            });
            self.followed.len() - 1
        });
        let (rows, edges) = self.followed[index].new.as_ref()?;
        Some(Attribute {
            values: attribute.values.select(attribute.width, rows),
            edges: Some(edges.clone()),
            ..attribute.clone()
        })
    }

    fn follow(&self, old: &[Pair], whole: bool) -> Option<(Vec<usize>, Column<Pair>)> {
        let children = self.children.get_or_init(|| self.descents());
        let mut rows = Vec::new();
        let mut edges = Vec::new();
        for (row, &pair) in old.iter().enumerate() {
            for &child in children.get(&sorted(pair)).into_iter().flatten() {
                if whole && child != sorted(pair) {
                    return None;
                }
                rows.push(row);
                // An edge that is still there keeps its direction.
                edges.push(if self.copies { pair } else { child });
            }
        }
        Some((rows, edges.into()))
    }

    fn descents(&self) -> BTreeMap<Pair, BTreeSet<Pair>> {
        let mut children: BTreeMap<Pair, BTreeSet<Pair>> = BTreeMap::new();
        for polygon in self.new.polygons() {
            let corners: Vec<u64> = polygon
                .corners
                .iter()
                .map(|&row| self.points.keys[row as usize])
                .collect();
            for (index, &a) in corners.iter().enumerate() {
                let child = sorted([a, corners[(index + 1) % corners.len()]]);
                if self.copies {
                    children.entry(child).or_default().insert(child);
                    continue;
                }
                let union: BTreeSet<u64> = self.points.parents[&child[0]]
                    .union(&self.points.parents[&child[1]])
                    .copied()
                    .collect();
                if let [p, q] = union.into_iter().collect::<Vec<_>>()[..] {
                    children.entry([p, q]).or_default().insert(child);
                }
            }
        }
        children
    }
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

#[cfg(test)]
mod tests {
    use kata_model::{Attribute, Carry, Level, Mesh, Values};

    use super::{Stencil, blend, resample};

    #[test]
    fn convex_stencils_keep_constants_and_normalize_each_row() {
        let rows = vec![vec![(0, 0.1); 10], vec![(0, 0.25), (1, 0.5)], vec![(0, -1.), (1, 2.)]];
        let out = blend(&rows, &[1., 0., 1., 1.], 2, Carry::Linear, false).expect("linear transfer");
        assert_eq!(out, [1., 0., 1., 2. / 3., 1., 2.]);
    }

    #[test]
    fn check_rejects_invalid_polygon_sizes_and_kept_edges_drops_removed_edges() {
        // Two triangles sharing diagonal (0, 2): [0, 1, 2] and [0, 2, 3].
        let mut mesh = Mesh {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]].into(),
            indices: vec![[0, 1, 2], [0, 2, 3]].into(),
            point_ids: Some(vec![0, 1, 2, 3].into()),
            ..Mesh::default()
        };
        mesh.attributes.insert(
            "crease".into(),
            Attribute {
                level: Level::Edge,
                carry: Carry::EdgeSplit,
                width: 1,
                values: Values::F32(vec![1.0, 0.5].into()),
                edges: Some(vec![[0, 2], [0, 1]].into()),
            },
        );

        let bad_size = Stencil {
            rows: (0..4).map(|i| vec![(i, 1.0)]).collect(),
            indices: vec![[0, 1, 2]].into(),
            polygon_sizes: Some(vec![2].into()),
            parents: vec![Some(0)],
            ..Stencil::default()
        };
        assert!(resample(&mesh, &bad_size).is_err());

        let bad_cover = Stencil {
            rows: (0..4).map(|i| vec![(i, 1.0)]).collect(),
            indices: vec![[0, 1, 2]].into(),
            polygon_sizes: Some(vec![4].into()),
            parents: vec![Some(0)],
            ..Stencil::default()
        };
        assert!(resample(&mesh, &bad_cover).is_err());

        // Flip diagonal from (0, 2) to (1, 3): vertices 0 and 2 both remain, but edge [0, 2] no longer exists.
        let flipped = Stencil {
            rows: (0..4).map(|i| vec![(i, 1.0)]).collect(),
            indices: vec![[0, 1, 3], [1, 2, 3]].into(),
            polygon_sizes: None,
            parents: vec![Some(0), Some(1)],
            ..Stencil::default()
        };
        let out = resample(&mesh, &flipped).expect("resampled");
        let crease = &out.mesh.attributes["crease"];
        assert_eq!(crease.edges.as_deref(), Some(&[[0, 1]][..]));
        assert!(
            crease
                .as_floats()
                .is_some_and(|v| v.len() == 1 && (v[0] - 0.5).abs() < 1e-6)
        );
    }
}
