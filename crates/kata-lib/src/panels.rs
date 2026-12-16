//! Open sheets with independent UV charts and coincident sewn boundaries.
pub mod states;
pub mod station;
use crate::blend::Driver;
use crate::mesh::position_remap;
use crate::polyline::arc_lengths;
use crate::project::Projector;
use crate::strip::{Profile, Strip};
use crate::topology::{average_by_leader, edge_key};
use glam::{Vec2, Vec3};
use kata_model::{Attribute, Column, HAIR_FLOW, Mesh, Morph, SemanticPath};
use serde::{Deserialize, Deserializer, Serialize};
use states::{States, flat};
use std::collections::BTreeMap;

type Point = [f32; 3];
type Rows = Vec<Vec<Point>>;

#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Panel {
    pub rows: Option<Vec<Vec<Point>>>,
    pub band: Option<Band>,
    /// The same grid in other states, by morph name.
    #[serde(default)]
    pub states: BTreeMap<String, Vec<Vec<Point>>>,
    pub columns: Option<u16>,
    #[serde(default, deserialize_with = "row_major")]
    pub uvs: Option<Vec<[f32; 2]>>,
    #[serde(default, deserialize_with = "row_major")]
    pub normals: Option<Vec<Point>>,
    #[serde(default)]
    pub closed: bool,
    #[serde(default)]
    pub flip: bool,
    #[serde(default)]
    pub mirror: bool,
    pub joint: Option<Driver>,
}

/// One value per sample, as a grid like `rows` or already flat.
fn row_major<'de, D: Deserializer<'de>, T: Deserialize<'de>>(input: D) -> Result<Option<Vec<T>>, D::Error> {
    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Samples<T> {
        Flat(Vec<T>),
        Grid(Vec<Vec<T>>),
    }
    Ok(Option::deserialize(input)?.map(|samples| match samples {
        Samples::Flat(flat) => flat,
        Samples::Grid(rows) => rows.into_iter().flatten().collect(),
    }))
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Band {
    pub points: Vec<Point>,
    pub width: Profile,
    pub offset: Profile,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Boundary {
    pub panel: SemanticPath,
    pub edge: Side,
    pub range: Option<[usize; 2]>,
}

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Side {
    Left,
    Right,
    Top,
    Bottom,
}

#[derive(Serialize)]
pub struct Chart {
    pub start: usize,
    pub rows: usize,
    pub columns: usize,
}

impl Chart {
    /// Vertex and rootward/tipward neighbours, with one-sided differences at each end.
    pub fn along(&self) -> impl Iterator<Item = (usize, usize, usize)> {
        let end = self.start + self.rows * self.columns;
        (self.start..end).map(move |i| {
            let a = if i < self.start + self.columns {
                i
            } else {
                i - self.columns
            };
            let b = if i + self.columns >= end { i } else { i + self.columns };
            (i, a, b)
        })
    }
}

pub type Layout = BTreeMap<SemanticPath, Chart>;

pub fn boundary(layout: &Layout, edge: &Boundary) -> Result<Vec<usize>, String> {
    let &Chart { start, rows, columns } = layout
        .get(&edge.panel)
        .ok_or_else(|| format!("no panel {}", edge.panel))?;
    let (first, step, len) = match edge.edge {
        Side::Left => (start, columns, rows),
        Side::Right => (start + columns - 1, columns, rows),
        Side::Top => (start, 1, columns),
        Side::Bottom => (start + (rows - 1) * columns, 1, columns),
    };
    let [a, b] = edge.range.unwrap_or([0, len - 1]);
    if a.max(b) >= len {
        return Err(format!("{}: edge indices are 0..{len}", edge.panel));
    }
    let mut result: Vec<_> = (a.min(b)..=a.max(b)).map(|i| first + step * i).collect();
    if a > b {
        result.reverse();
    }
    Ok(result)
}

/// Explicit stitch equivalence, even when unrelated sheets share a position.
#[must_use]
pub fn leaders(count: usize, pairs: impl IntoIterator<Item = (usize, usize)>) -> Vec<usize> {
    let mut parent: Vec<_> = (0..count).collect();
    let root = |parent: &[usize], mut i: usize| {
        while parent[i] != i {
            i = parent[i];
        }
        i
    };
    for (j, k) in pairs {
        let (p, q) = (root(&parent, j), root(&parent, k));
        parent[p.max(q)] = p.min(q);
    }
    for i in 0..count {
        parent[i] = parent[parent[i]];
    }
    parent
}

fn sew(points: &mut [Point], layout: &Layout, seams: &[[Boundary; 2]]) -> Result<(), String> {
    let mut pairs = Vec::new();
    for (i, [a, b]) in seams.iter().enumerate() {
        let x = boundary(layout, a)?;
        let y = boundary(layout, b)?;
        if x.len() != y.len() {
            return Err(format!(
                "seam {i}: match sample counts ({} vs {}), use columns or range",
                x.len(),
                y.len()
            ));
        }
        pairs.extend(x.into_iter().zip(y));
    }
    let parent = leaders(points.len(), pairs);
    let mut xyz: Vec<Vec3> = points.iter().map(|&p| p.into()).collect();
    average_by_leader(&mut xyz, &parent, |_| true);
    for (p, v) in points.iter_mut().zip(xyz) {
        *p = v.to_array();
    }
    Ok(())
}

/// Equal arc intervals as (sample, fraction toward the next).
fn stations(row: &[Point], columns: u16) -> Vec<(usize, f32)> {
    let lengths = arc_lengths(row, |a, b| Vec3::from(a).distance(b.into()));
    let total = lengths[lengths.len() - 1];
    let mut result = vec![(0, 0.0)];
    for j in 1..columns - 1 {
        let distance = total * (f32::from(j) / f32::from(columns - 1));
        let i = lengths.partition_point(|&s| s <= distance);
        result.push(if i == row.len() {
            (i - 1, 0.0)
        } else {
            (i - 1, (distance - lengths[i - 1]) / (lengths[i] - lengths[i - 1]))
        });
    }
    result.push((row.len() - 1, 0.0));
    result
}

fn resample(row: &[Point], stations: &[(usize, f32)]) -> Vec<Point> {
    stations
        .iter()
        .map(|&(i, fraction)| {
            let next = row[(i + 1).min(row.len() - 1)];
            Vec3::from(row[i]).lerp(next.into(), fraction).to_array()
        })
        .collect()
}

/// Repeat the first sample of each row after its last.
fn close<T: Copy>(flat: &[T], columns: usize) -> Vec<T> {
    flat.chunks(columns)
        .flat_map(|row| row.iter().copied().chain([row[0]]))
        .collect()
}

/// How much longer than any other step the closing step of a ring's UVs may be.
const CLOSING: f32 = 1.5;
/// UV steps below this are rounding.
const TEXEL: f32 = 1e-4;

/// Whether UVs run along the ring and jump back over its last edge. UVs that circle around a point do not.
fn returns(uvs: &[[f32; 2]], columns: usize) -> bool {
    let step = |a: [f32; 2], b: [f32; 2]| Vec2::from(a).distance(b.into());
    uvs.chunks(columns).any(|row| {
        let widest = row.windows(2).map(|w| step(w[0], w[1])).fold(0.0, f32::max);
        step(row[columns - 1], row[0]) > CLOSING.mul_add(widest, TEXEL)
    })
}

impl Band {
    fn rows(&self, surface: &Projector, columns: u16) -> Result<Vec<Vec<Point>>, String> {
        let n = self.points.len();
        let width = self.width.values("width", n)?;
        let offset = self.offset.values("offset", n)?;
        let project = |p| {
            let (hit, normal) = surface.oriented(p);
            normal
                .map(|v| (Vec3::from(hit.point), v))
                .ok_or_else(|| format!("degenerate face {}", hit.anchor.face))
        };
        let centers = self
            .points
            .iter()
            .copied()
            .map(project)
            .collect::<Result<Vec<_>, _>>()?;
        let mut rows = Vec::new();
        for (i, &(center, normal)) in centers.iter().enumerate() {
            let tangent = centers[(i + 1).min(n - 1)].0 - centers[i.saturating_sub(1)].0;
            let side = normal
                .cross(tangent)
                .try_normalize()
                .ok_or_else(|| format!("band point {i}: no tangent after projection"))?;
            let mut row = Vec::new();
            for j in 0..columns {
                let t = f32::from(j) / f32::from(columns - 1) - 0.5;
                let (p, v) = project((center + side * (t * width[i])).to_array())?;
                row.push((p + offset[i] * v).to_array());
            }
            rows.push(row);
        }
        Ok(rows)
    }
}

impl Panel {
    /// The sampled rest rows and the same samples in each state.
    fn grids(&self, surface: Option<&Projector>) -> Result<(Rows, BTreeMap<String, Rows>), String> {
        if self.columns.is_some_and(|c| c < 2) {
            return Err("give at least two columns".into());
        }
        let mut shaped = self.states.clone();
        let mut rows = match (&self.rows, &self.band) {
            (Some(rows), None) => rows.clone(),
            (None, Some(b)) if self.states.is_empty() => {
                b.rows(surface.ok_or("a band needs a body")?, self.columns.unwrap_or(2))?
            }
            (None, Some(_)) => return Err("states need rows".into()),
            _ => return Err("give either rows or a band".into()),
        };
        if rows.len() < 2 {
            return Err("give at least two rows".into());
        }
        if rows.iter().any(Vec::is_empty) {
            return Err("empty row".into());
        }
        if let Some((name, _)) = shaped
            .iter()
            .find(|(_, state)| !state.iter().map(Vec::len).eq(rows.iter().map(Vec::len)))
        {
            return Err(format!("state {name}: give one point for each point of rows"));
        }
        if self.closed {
            for row in shaped.values_mut().flatten().chain(&mut rows) {
                row.push(row[0]);
            }
        }
        if let (Some(n), Some(_)) = (self.columns, &self.rows) {
            for (i, row) in rows.iter_mut().enumerate() {
                let stations = stations(row, n + u16::from(self.closed));
                for row in shaped.values_mut().map(|state| &mut state[i]).chain([row]) {
                    *row = resample(row, &stations);
                }
            }
        }
        Ok((rows, shaped))
    }

    fn append(&self, strip: &mut Strip, states: &mut States, surface: Option<&Projector>) -> Result<Chart, String> {
        let (rows, shaped) = self.grids(surface)?;
        let (start, faces) = (strip.positions.len(), strip.indices.len());
        let last = u16::try_from(rows.len() - 1).map_err(|_| "too many rows")?;
        for (i, row) in (0..=last).zip(&rows) {
            strip
                .row(row, f32::from(i) / f32::from(last), i == 0)
                .map_err(|e| format!("row {i}: {e}"))?;
        }
        for (name, points) in states.iter_mut() {
            match shaped.get(name) {
                Some(state) => points.extend(state.iter().flatten()),
                None => points.extend_from_slice(&strip.positions[start..]),
            }
        }
        let columns = rows[0].len();
        if let Some(uvs) = &self.uvs {
            if self.closed && uvs.len() == rows.len() * (columns - 1) && returns(uvs, columns - 1) {
                return Err(format!(
                    "uvs jump back where the ring closes, which squeezes the image into one column. Give \
                     {columns} columns, the last for the seam"
                ));
            }
            strip.uvs[start..].copy_from_slice(&self.samples("UVs", uvs, rows.len(), columns)?);
        }
        if self.mirror {
            for points in states.values_mut().chain([&mut strip.positions]) {
                for point in &mut points[start..] {
                    point[0] = -point[0];
                }
            }
        }
        if self.mirror != self.flip {
            for face in &mut strip.indices[faces..] {
                face.swap(1, 2);
            }
        }
        Ok(Chart {
            start,
            rows: rows.len(),
            columns,
        })
    }

    /// Per-sample values of the chart. A closed panel may leave out the repeated seam.
    fn samples<T: Copy>(&self, what: &str, given: &[T], rows: usize, columns: usize) -> Result<Vec<T>, String> {
        if self.closed && given.len() == rows * (columns - 1) {
            return Ok(close(given, columns - 1));
        }
        if given.len() != rows * columns {
            return Err(format!("give {} {what} in row order", rows * columns));
        }
        Ok(given.to_vec())
    }

    /// The place of a chart sample among the panel's points, without the repeated seam, and their count.
    #[must_use]
    pub const fn place(&self, chart: &Chart, sample: usize) -> (usize, usize) {
        let width = chart.columns - self.closed as usize;
        let (row, column) = (sample / chart.columns, sample % chart.columns % width);
        (row * width + column, chart.rows * width)
    }
}

/// Collapsing a row to a point leaves UV copies with no incident face.
/// Give them the normal of a used copy, including after refitting.
#[must_use]
pub fn sheet_normals(positions: &[Point], faces: &[[u32; 3]]) -> (Vec<Point>, Vec<u32>) {
    let twin = position_remap(positions);
    (states::normals(positions, faces, &twin), twin)
}

pub fn sheets(
    panels: &BTreeMap<SemanticPath, Panel>,
    seams: &[[Boundary; 2]],
    surface: Option<&Projector>,
    thickness: f32,
    hair: bool,
) -> Result<(Mesh, Layout), String> {
    if panels.is_empty() {
        return Err("give at least one named panel".into());
    }
    let mut strip = Strip::default();
    let mut layout = Layout::new();
    let mut states: States = panels
        .values()
        .flat_map(|panel| panel.states.keys())
        .map(|name| (name.clone(), Vec::new()))
        .collect();
    for (name, panel) in panels {
        let chart = panel
            .append(&mut strip, &mut states, surface)
            .map_err(|e| format!("{name}: {e}"))?;
        layout.insert(name.clone(), chart);
    }
    for points in states.values_mut().chain([&mut strip.positions]) {
        sew(points, &layout, seams)?;
    }
    // Collapsed edges (a parting point or pointed tip) make a fan.
    let mut regions = BTreeMap::new();
    let mut faces = std::mem::take(&mut strip.indices).into_iter();
    let mut flow = Vec::new();
    for (name, c) in &layout {
        let start = strip.indices.len();
        for face in faces.by_ref().take(2 * (c.rows - 1) * (c.columns - 1)) {
            if states
                .values()
                .chain([&strip.positions])
                .any(|points| !flat(points, face))
            {
                strip.indices.push(face);
            }
        }
        if start == strip.indices.len() {
            return Err(format!("{name}: no nondegenerate faces"));
        }
        regions.insert(name.to_string(), face_range(start, strip.indices.len())?);
        if hair {
            for (_, a, b) in c.along() {
                flow.extend(
                    (Vec2::from(strip.uvs[b]) - Vec2::from(strip.uvs[a]))
                        .normalize_or_zero()
                        .to_array(),
                );
            }
        }
    }
    let mut mesh = finish(strip, states, regions, thickness)?;
    if thickness > 0. {
        flow.extend_from_within(..);
    }
    let normals = std::sync::Arc::make_mut(mesh.normals.as_mut().expect("sheet normals"));
    for (name, c) in &layout {
        let panel = &panels[name];
        if let Some(rows) = &panel.normals {
            let side = if panel.mirror { -1.0 } else { 1.0 };
            for (normal, [x, y, z]) in normals[c.start..]
                .iter_mut()
                .zip(panel.samples("normals", rows, c.rows, c.columns)?)
            {
                *normal = [side * x, y, z];
            }
        }
    }
    if hair {
        mesh.attributes.insert(HAIR_FLOW.into(), Attribute::floats(2, flow));
    }
    Ok((mesh, layout))
}

/// Build a render surface for arbitrary triangulated panels, with the same
/// normal and lining treatment as rectangular sheets. States become morphs.
pub fn finish(
    mut strip: Strip,
    mut states: States,
    mut regions: BTreeMap<String, Column<u32>>,
    thickness: f32,
) -> Result<Mesh, String> {
    let mut points = states::merge(&mut strip.positions, &mut states);
    let mut normals = states::normals(&strip.positions, &strip.indices, &points);
    let mut turned: States = states
        .iter()
        .map(|(name, state)| (name.clone(), states::normals(state, &strip.indices, &points)))
        .collect();
    states::fill(&mut normals, &mut turned);
    if thickness != 0.0 {
        if thickness < 0.0 {
            return Err("give nonnegative thickness".into());
        }
        if regions.contains_key("lining") || regions.contains_key("rim") {
            return Err("rename panel lining or rim when adding thickness".into());
        }
        thicken(&mut strip, &mut regions, &points)?;
        for (state, turned) in states.values_mut().zip(turned.values_mut()) {
            line(state, turned, thickness);
        }
        line(&mut strip.positions, &mut normals, thickness);
        let stride = count_u32(points.len())?;
        points.extend_from_within(..);
        for id in &mut points[stride as usize..] {
            *id += stride;
        }
    }
    let delta = |from: &[Point], to: &[Point]| {
        from.iter()
            .zip(to)
            .map(|(&a, &b)| (Vec3::from(b) - Vec3::from(a)).to_array())
            .collect()
    };
    let mut mesh = Mesh {
        morphs: states
            .iter()
            .zip(turned.values())
            .map(|((name, state), turned)| {
                let morph = Morph {
                    positions: delta(&strip.positions, state),
                    normals: Some(delta(&normals, turned)),
                };
                (name.clone(), morph)
            })
            .collect(),
        positions: strip.positions.into(),
        indices: strip.indices.into(),
        uvs: Some(strip.uvs.into()),
        normals: Some(normals.into()),
        regions,
        ..Mesh::default()
    };
    mesh.share_points(&points);
    Ok(mesh)
}

fn count_u32(count: usize) -> Result<u32, String> {
    u32::try_from(count).map_err(|e| e.to_string())
}

pub fn face_range(start: usize, end: usize) -> Result<Column<u32>, String> {
    (start..end)
        .map(u32::try_from)
        .collect::<Result<_, _>>()
        .map_err(|e| e.to_string())
}

/// Faces and UVs of the inner wall, whose samples follow the outer ones in the same order.
fn thicken(strip: &mut Strip, regions: &mut BTreeMap<String, Column<u32>>, twin: &[u32]) -> Result<(), String> {
    let stride = count_u32(strip.positions.len())?;
    let mut edges = BTreeMap::new();
    let count = strip.indices.len();
    for i in 0..count {
        let [a, b, c] = strip.indices[i];
        strip.indices.push([c + stride, b + stride, a + stride]);
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let (first, second) = (twin[u as usize], twin[v as usize]);
            edges
                .entry(edge_key(first, second))
                .and_modify(|e| *e = None)
                .or_insert(Some((u, v)));
        }
    }
    regions.insert("lining".into(), face_range(count, 2 * count)?);
    for (a, b) in edges.into_values().flatten() {
        strip.indices.extend([[b, a, a + stride], [b, a + stride, b + stride]]);
    }
    regions.insert("rim".into(), face_range(2 * count, strip.indices.len())?);
    strip.uvs.extend_from_within(..);
    Ok(())
}

fn line(points: &mut Vec<Point>, normals: &mut Vec<Point>, depth: f32) {
    for i in 0..points.len() {
        let normal = Vec3::from(normals[i]);
        points.push((Vec3::from(points[i]) - depth * normal).to_array());
        normals.push((-normal).to_array());
    }
}
