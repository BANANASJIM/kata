//! Open sheets with independent UV charts and coincident sewn boundaries.
mod sheets;
pub mod station;
use crate::mesh::{position_remap, vertex_normals};
use crate::polyline::arc_lengths;
use crate::project::Projector;
use crate::strip::{Profile, Strip};
use crate::topology::{average_by_leader, edge_key};
use glam::{DVec3, Vec2, Vec3};
use kata_model::{Attribute, Column, Mesh, SemanticPath};
use serde::{Deserialize, Serialize};
pub use sheets::{BuiltSheets, Sheet, build_sheets};
use std::collections::BTreeMap;

type Point = [f32; 3];

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Panel {
    pub rows: Option<Vec<Vec<Point>>>,
    pub band: Option<Band>,
    pub columns: Option<u16>,
    pub uvs: Option<Vec<[f32; 2]>>,
    pub normals: Option<Vec<Point>>,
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

#[derive(Serialize, Deserialize)]
pub struct Chart {
    pub start: usize,
    pub rows: usize,
    pub columns: usize,
}

impl Chart {
    /// The outer grid sampled evenly over this chart.
    pub fn grid(&self, name: SemanticPath) -> Result<station::Grid, String> {
        Ok(station::Grid {
            name,
            wall: station::Wall::Outer,
            segments: None,
            steps: u16::try_from(self.rows - 1).map_err(|_| "too many rows")?,
            columns: u16::try_from(self.columns).map_err(|_| "too many columns")?,
        })
    }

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

impl Boundary {
    fn forward(&self) -> bool {
        matches!(self.edge, Side::Left | Side::Bottom) ^ self.range.is_some_and(|[a, b]| a > b)
    }

    fn flip(&self) -> String {
        let change = match self.edge {
            Side::Left | Side::Right => "columns and swap left with right",
            Side::Top | Side::Bottom => "rows and swap top with bottom",
        };
        format!("reverse {}'s {change}", self.panel)
    }
}

fn sew(points: &mut [Point], layout: &Layout, seams: &[[Boundary; 2]], quads: bool) -> Result<Vec<usize>, String> {
    let mut used = BTreeMap::<(usize, usize), usize>::new();
    let mut pairs = Vec::new();
    for (i, [a, b]) in seams.iter().enumerate() {
        let label = || format!("seam {i} ({} and {})", a.panel, b.panel);
        let side = |edge| boundary(layout, edge).map_err(|why| format!("{}: {why}", label()));
        let x = side(a)?;
        let y = side(b)?;
        if x.len() != y.len() {
            return Err(format!(
                "{}: match sample counts ({} vs {}), use columns or range",
                label(),
                x.len(),
                y.len()
            ));
        }
        if quads {
            if x.len() < 2 {
                return Err(format!(
                    "{}: sew at least two consecutive points to share an edge",
                    label()
                ));
            }
            for run in [&x, &y] {
                for &[u, v] in run.array_windows() {
                    if let Some(previous) = used.insert((u.min(v), u.max(v)), i) {
                        let [first, second] = &seams[previous];
                        return Err(format!(
                            "{}: edge already sewn at seam {previous} ({} and {}); split the ranges so each edge is sewn once",
                            label(),
                            first.panel,
                            second.panel
                        ));
                    }
                }
            }
            if a.forward() == b.forward() {
                return Err(format!(
                    "{}: faces run in the same direction along the seam; {} to keep corresponding points together",
                    label(),
                    b.flip()
                ));
            }
        }
        pairs.extend(x.into_iter().zip(y));
    }
    let parent = leaders(points.len(), pairs);
    let mut xyz: Vec<Vec3> = points.iter().map(|&p| p.into()).collect();
    average_by_leader(&mut xyz, &parent, |_| true);
    for (p, v) in points.iter_mut().zip(xyz) {
        *p = v.to_array();
    }
    Ok(parent)
}

fn resample(row: &[Point], columns: u16) -> Result<Vec<Point>, String> {
    let lengths = arc_lengths(row, |a, b| Vec3::from(a).distance(b.into()));
    let total = lengths[lengths.len() - 1];
    let Some(&first) = row.first() else {
        return Err("empty row".into());
    };
    let mut result = vec![first];
    for j in 1..columns - 1 {
        let distance = total * (f32::from(j) / f32::from(columns - 1));
        let i = lengths.partition_point(|&s| s <= distance);
        result.push(if i == row.len() {
            row[i - 1]
        } else {
            let fraction = (distance - lengths[i - 1]) / (lengths[i] - lengths[i - 1]);
            Vec3::from(row[i - 1]).lerp(row[i].into(), fraction).to_array()
        });
    }
    result.push(row[row.len() - 1]);
    Ok(result)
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
    fn append(&self, strip: &mut Strip, surface: Option<&Projector>) -> Result<Chart, String> {
        if self.columns.is_some_and(|c| c < 2) {
            return Err("give at least two columns".into());
        }
        let rows = match (&self.rows, &self.band) {
            (Some(rows), None) => {
                if let Some(n) = self.columns {
                    rows.iter().map(|r| resample(r, n)).collect::<Result<_, _>>()?
                } else {
                    rows.clone()
                }
            }
            (None, Some(b)) => b.rows(surface.ok_or("a band needs a body")?, self.columns.unwrap_or(2))?,
            _ => return Err("give either rows or a band".into()),
        };
        let chart = append_rows(strip, &rows)?;
        let start = chart.start;
        let n = strip.positions.len() - start;
        if self.uvs.as_ref().is_some_and(|v| v.len() != n) || self.normals.as_ref().is_some_and(|v| v.len() != n) {
            return Err(format!("give {n} UVs or normals in row order"));
        }
        if let Some(uvs) = &self.uvs {
            strip.uvs[start..].copy_from_slice(uvs);
        }
        Ok(chart)
    }
}

pub fn append_rows(strip: &mut Strip, rows: &[Vec<Point>]) -> Result<Chart, String> {
    if rows.len() < 2 {
        return Err("give at least two rows".into());
    }
    let start = strip.positions.len();
    let last = u16::try_from(rows.len() - 1).map_err(|_| "too many rows")?;
    for (i, row) in (0..=last).zip(rows) {
        strip
            .row(row, f32::from(i) / f32::from(last), i == 0)
            .map_err(|e| format!("row {i}: {e}"))?;
    }
    Ok(Chart {
        start,
        rows: rows.len(),
        columns: rows[0].len(),
    })
}

/// Collapsing a row to a point leaves UV copies with no incident face.
/// Give them the normal of a used copy, including after refitting.
#[must_use]
pub fn sheet_normals(positions: &[Point], faces: &[[u32; 3]]) -> (Vec<Point>, Vec<u32>) {
    let mut normals = vertex_normals(positions, faces).to_vec();
    let twin = position_remap(positions);
    for &i in faces.as_flattened() {
        normals[twin[i as usize] as usize] = normals[i as usize];
    }
    for (i, &j) in twin.iter().enumerate() {
        normals[i] = normals[j as usize];
    }
    (normals, twin)
}

pub fn sheets(
    panels: &BTreeMap<SemanticPath, Panel>,
    seams: &[[Boundary; 2]],
    surface: Option<&Projector>,
    thickness: f32,
    flow_attribute: Option<&str>,
    quads: bool,
) -> Result<(Mesh, Layout, Vec<usize>), String> {
    if panels.is_empty() {
        return Err("give at least one named panel".into());
    }
    let mut strip = Strip::default();
    let mut layout = Layout::new();
    for (name, panel) in panels {
        let chart = panel.append(&mut strip, surface).map_err(|e| format!("{name}: {e}"))?;
        layout.insert(name.clone(), chart);
    }
    let sewn = sew(&mut strip.positions, &layout, seams, quads)?;
    // Collapsed edges (a parting point or pointed tip) make a fan.
    let mut regions = BTreeMap::new();
    let mut faces = std::mem::take(&mut strip.indices).into_iter();
    let mut flow = Vec::new();
    for (name, c) in &layout {
        let start = strip.indices.len();
        for face in faces.by_ref().take(2 * (c.rows - 1) * (c.columns - 1)) {
            let [a, b, d] = face.map(|i| Vec3::from(strip.positions[i as usize]));
            if (b - a).cross(d - a).length_squared() > 0.0 {
                strip.indices.push(face);
            }
        }
        if start == strip.indices.len() {
            return Err(format!("{name}: no nondegenerate faces"));
        }
        regions.insert(name.to_string(), face_range(start, strip.indices.len())?);
        if flow_attribute.is_some() {
            for (_, a, b) in c.along() {
                flow.extend(
                    (Vec2::from(strip.uvs[b]) - Vec2::from(strip.uvs[a]))
                        .normalize_or_zero()
                        .to_array(),
                );
            }
        }
    }
    let mut mesh = finish(strip, regions, thickness)?;
    if thickness > 0. {
        flow.extend_from_within(..);
    }
    let normals = std::sync::Arc::make_mut(mesh.normals.as_mut().expect("sheet normals"));
    for (name, c) in &layout {
        if let Some(rows) = &panels[name].normals {
            normals[c.start..c.start + rows.len()].copy_from_slice(rows);
        }
    }
    if let Some(name) = flow_attribute {
        mesh.attributes.insert(name.into(), Attribute::floats(2, flow));
    }
    Ok((mesh, layout, sewn))
}

/// Build a render surface for arbitrary triangulated panels, with the same
/// normal and lining treatment as rectangular sheets.
pub fn finish(mut strip: Strip, mut regions: BTreeMap<String, Column<u32>>, thickness: f32) -> Result<Mesh, String> {
    let (mut normals, twin) = sheet_normals(&strip.positions, &strip.indices);
    if thickness != 0.0 {
        thicken(
            &mut strip.positions,
            &mut strip.indices,
            &mut regions,
            &twin,
            thickness,
            |i| i as u64,
        )?;
        strip.uvs.extend_from_within(..);
        for i in 0..twin.len() {
            normals.push(normals[i].map(|v| -v));
        }
    }
    Ok(Mesh {
        positions: strip.positions.into(),
        indices: strip.indices.into(),
        uvs: Some(strip.uvs.into()),
        normals: Some(normals.into()),
        regions,
        ..Mesh::default()
    })
}

pub fn face_range(start: usize, end: usize) -> Result<Column<u32>, String> {
    (start..end)
        .map(u32::try_from)
        .collect::<Result<_, _>>()
        .map_err(|e| e.to_string())
}

/// The lining repeats every outer vertex after the last one.
#[must_use]
pub fn exterior(mesh: &Mesh, vertex: u32) -> usize {
    let vertex = vertex as usize;
    if mesh.regions.contains_key("lining") && mesh.regions.contains_key("rim") {
        vertex % (mesh.positions.len() / 2).max(1)
    } else {
        vertex
    }
}

// Smallest spherical cap of the incident unit normals. At a knife edge its
// axis bisects the two walls regardless of their areas. Limiting the miter
// length to the requested depth lets the lining taper at a tight return.
#[must_use]
pub fn offset_axis(normals: &[DVec3]) -> DVec3 {
    let mut axis = DVec3::ZERO;
    let mut cosine = 1.;
    for (i, &a) in normals.iter().enumerate() {
        if axis.dot(a) >= cosine {
            continue;
        }
        axis = a;
        cosine = 1.;
        for (j, &b) in normals[..i].iter().enumerate() {
            if axis.dot(b) >= cosine {
                continue;
            }
            axis = (a + b).normalize_or_zero();
            cosine = axis.dot(a);
            for &c in &normals[..j] {
                if axis.dot(c) < cosine
                    && let Some(pole) = (b - a).cross(c - a).try_normalize()
                {
                    axis = pole * pole.dot(a).signum();
                    cosine = axis.dot(a);
                }
            }
        }
    }
    axis
}

/// Append the reversed lining and close the open boundary. Each new triangle
/// inherits the outer face it copies or the one bordering its rim edge.
pub fn thicken(
    positions: &mut Vec<Point>,
    indices: &mut Vec<[u32; 3]>,
    regions: &mut BTreeMap<String, Column<u32>>,
    twin: &[u32],
    depth: f32,
    face_id: impl Fn(usize) -> u64,
) -> Result<Vec<Option<u32>>, String> {
    if !depth.is_finite() || depth <= 0. {
        return Err("give positive finite thickness".into());
    }
    if regions.contains_key("lining") || regions.contains_key("rim") {
        return Err("rename panel lining or rim when adding thickness".into());
    }
    let stride = u32::try_from(positions.len()).map_err(|e| e.to_string())?;
    let mut edges = BTreeMap::new();
    let count = indices.len();
    let mut parents: Vec<_> = (0_u32..).take(count).map(Some).collect();
    parents.extend_from_within(..);
    let mut incident = vec![Vec::new(); positions.len()];
    for (i, face) in (0_u32..).zip(0..count) {
        let [a, b, c] = indices[face];
        let [origin, left, right] = indices[face].map(|v| Vec3::from(positions[v as usize]).as_dvec3());
        let normal = (left - origin).cross(right - origin).try_normalize().ok_or_else(|| {
            format!(
                "degenerate triangle on face {}, repair it before shelling",
                face_id(face)
            )
        })?;
        indices.push([a + stride, c + stride, b + stride]);
        for (u, v) in [(a, b), (b, c), (c, a)] {
            let (first, second) = (twin[u as usize], twin[v as usize]);
            incident[first as usize].push(normal);
            let edge = edges.entry(edge_key(first, second)).or_insert(Some((u, v, i)));
            match edge {
                Some((_, _, owner)) if *owner == i => {}
                Some(_) => *edge = None,
                None => {
                    return Err(format!(
                        "non-manifold edge on face {}, more than two incident faces",
                        face_id(face)
                    ));
                }
            }
        }
    }
    regions.insert("lining".into(), face_range(count, 2 * count)?);
    for (a, b, i) in edges.into_values().flatten() {
        indices.extend([[b, a, a + stride], [b, a + stride, b + stride]]);
        parents.extend([Some(i); 2]);
    }
    regions.insert("rim".into(), face_range(2 * count, indices.len())?);
    for &i in twin {
        let first = Vec3::from(positions[i as usize]);
        let axis = offset_axis(&incident[i as usize]).as_vec3();
        positions.push((first - depth * axis).to_array());
    }
    Ok(parents)
}
