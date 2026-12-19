//! Sew in material space, relax a single skin, then derive a regular editable part.
mod contact;
mod edit;
mod fabric;
mod geometry;

mod guide;
mod machine;
mod metric;
mod pleat;
mod report;
mod route;
mod solve;
mod stage;
pub use edit::{align, apply_folds, shell};
pub use geometry::{measure, seam_anchors};
pub use stage::Built;

pub use guide::{Fold, Local, Offsets, Region};
pub use report::Measures;
pub use solve::{Cloth, Fit, Fitted, Layer, MotionReport, MotionSettings, cloth_motion, garment_motion};
use std::collections::BTreeMap;

use glam::{Vec2, Vec3};
use kata_lib::panels::station::{self, Grid, Station, Wall};
use kata_lib::panels::{Boundary, Chart, Layout, Side, boundary, leaders};
use kata_lib::strip::Strip;
use kata_lib::topology::edge_key;
use kata_model::{Mesh, SemanticPath as Id};
use serde::{Deserialize, Serialize};

use crate::{
    blend::Blend,
    fit::{Collider, Contact},
};

type Named<T> = BTreeMap<Id, T>;
type Point = [f32; 3];
type Edge = [usize; 2];

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Draft {
    pub panels: Named<Cut>,
    #[serde(default = "fabric::presets")]
    fabrics: BTreeMap<String, fabric::Fabric>,
    #[serde(default)]
    pub interfaces: Named<Interface>,
    #[serde(default)]
    pub seams: Named<[Id; 2]>,
    #[serde(default)]
    pub folds: Named<Fold>,
    #[serde(default)]
    pub pins: Vec<Id>,
    #[serde(default)]
    pub solve: Cloth,
    sew: Option<machine::Sewing>,
    #[serde(default)]
    pub contacts: Vec<Contact>,
    #[serde(default)]
    pub thickness: f32,
    pub body: Option<Id>,
    pub region: Option<String>,
    pub layer: Option<i32>,
    pub blend: Option<Blend>,
    pub material: Option<String>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cut {
    rest: Rest,
    fabric: Option<fabric::Material>,
    bend_scale: Option<f32>,
    pleat: Option<pleat::Pleat>,
    #[serde(default)]
    grain: f32,
    #[serde(default)]
    shape_rest: [f32; 2],
    #[serde(default)]
    rows: Vec<Vec<Point>>,
    route: Option<route::Route>,
    #[serde(default)]
    pulls: Vec<route::Pull>,
    resolution: Option<[u16; 2]>,
    uv: Option<[f32; 4]>,
    guide: Option<f32>,
    #[serde(default)]
    pins: Vec<[f32; 2]>,
}

#[derive(Serialize, Deserialize)]
#[serde(untagged)]
enum Rest {
    Rectangle([f32; 2]),
    Grid(Vec<Vec<[f32; 2]>>),
    Shape(Shape),
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Shape {
    outline: Vec<[f32; 2]>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Perimeter {
    panel: Id,
    range: [usize; 2],
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Interface {
    perimeter: Option<Perimeter>,
    #[serde(default)]
    edges: Vec<Boundary>,
    #[serde(default = "one")]
    gather: f32,
    #[serde(default)]
    allowance: f32,
    machine: Option<machine::Machine>,
}

const fn one() -> f32 {
    1.0
}

fn size<const N: usize>(grid: &[Vec<[f32; N]>]) -> Result<[u16; 2], String> {
    let cols = grid.first().map_or(0, Vec::len);
    if grid.len() < 2 || cols < 2 || grid.iter().any(|r| r.len() != cols) {
        return Err("give a rectangular grid with at least two rows and columns".into());
    }
    Ok([
        u16::try_from(grid.len()).map_err(|_| "too many rows")?,
        u16::try_from(cols).map_err(|_| "too many columns")?,
    ])
}

// Integer indexing keeps authored samples exact when the input is already dense.
fn sample<const N: usize>(grid: &[Vec<[f32; N]>], [y, x]: [u16; 2], [rows, cols]: [u16; 2]) -> [f32; N] {
    let span = |index: u16, count: u16, len: usize| {
        let scaled = usize::from(index) * (len - 1);
        let right = usize::from(count - 1);
        let top = scaled / right;
        (
            top,
            (top + 1).min(len - 1),
            f32::from(u16::try_from(scaled % right).expect("remainder fits")) / f32::from(count - 1),
        )
    };
    let (top, bottom, v) = span(y, rows, grid.len());
    let (left, right, u) = span(x, cols, grid[0].len());
    std::array::from_fn(|k| {
        let row = |r: usize| (grid[r][right][k] - grid[r][left][k]).mul_add(u, grid[r][left][k]);
        (row(bottom) - row(top)).mul_add(v, row(top))
    })
}

impl Cut {
    fn dimensions(&self) -> Result<[u16; 2], String> {
        if self.shape_rest.iter().any(|a| !(0.0..=1.).contains(a)) {
            return Err("shape_rest needs top and bottom weights in 0..1".into());
        }
        let dims = self.resolution.unwrap_or(size(&self.placement()?)?);
        if dims.iter().any(|&n| n < 2) || self.guide.is_some_and(|s| s < 0.0) {
            return Err("resolution needs at least two rows and columns, guide must be nonnegative".into());
        }
        match &self.rest {
            Rest::Grid(grid) => {
                size(grid)?;
            }
            Rest::Rectangle([w, h]) if *w <= 0.0 || *h <= 0.0 => {
                return Err("give positive material width and height".into());
            }
            Rest::Rectangle(_) | Rest::Shape(_) => {}
        }
        Ok(dims)
    }

    fn append(&self, dst: &mut Strip, rest: &mut Vec<Vec2>, dims: [u16; 2]) -> Result<Chart, String> {
        let placement = self.placement()?;
        let [rows, cols] = dims;
        let start = rest.len();
        if let Rest::Shape(shape) = &self.rest {
            let mesh = kata_lib::outline::triangulate(&shape.outline, dims)?;
            let columns = mesh.points.len();
            let [h, w] = size(&placement)?;
            for uv in mesh.uv {
                let grid = uv * Vec2::new(f32::from(w - 1), f32::from(h - 1));
                let [x, y] = grid.as_usizevec2().to_array();
                let row = |i: usize| {
                    Vec3::from(placement[i][x])
                        .lerp(placement[i][(x + 1).min(usize::from(w - 1))].into(), grid.x.fract())
                };
                dst.positions.push(
                    row(y)
                        .lerp(row((y + 1).min(usize::from(h - 1))), grid.y.fract())
                        .to_array(),
                );
                dst.uvs.push(uv.to_array());
            }
            rest.extend(mesh.points);
            u32::try_from(rest.len()).map_err(|e| e.to_string())?;
            let offset = u32::try_from(start).expect("checked count");
            dst.indices.extend(mesh.faces.iter().map(|f| f.map(|i| i + offset)));
            return Ok(Chart {
                start,
                rows: 1,
                columns,
            });
        }
        for i in 0..rows {
            let v = f32::from(i) / f32::from(rows - 1);
            let mut points = Vec::with_capacity(cols.into());
            for j in 0..cols {
                let u = f32::from(j) / f32::from(cols - 1);
                points.push(sample(&placement, [i, j], dims));
                rest.push(match &self.rest {
                    Rest::Rectangle([w, h]) => Vec2::new(u * w, v * h),
                    Rest::Shape(_) => unreachable!(),
                    Rest::Grid(grid) => sample(grid, [i, j], dims).into(),
                });
            }
            dst.row(&points, v, i == 0)?;
        }
        Ok(Chart {
            start,
            rows: rows.into(),
            columns: cols.into(),
        })
    }
}

fn axis(edge: &Boundary) -> usize {
    usize::from(matches!(edge.edge, Side::Top | Side::Bottom))
}

impl Perimeter {
    fn len(&self, draft: &Draft) -> Result<usize, String> {
        match draft.panels.get(&self.panel).map(|p| &p.rest) {
            Some(Rest::Shape(shape)) => Ok(shape.outline.len()),
            _ => Err(format!("perimeter needs an outline on {}", self.panel)),
        }
    }
}

impl Interface {
    fn count(&self, draft: &Draft, sizes: &Named<[u16; 2]>) -> Result<usize, String> {
        if self.perimeter.is_some() != self.edges.is_empty() || self.gather <= 0.0 || self.allowance < 0.0 {
            return Err("give edges or perimeter, positive gather and nonnegative allowance".into());
        }
        if let Some(edge) = &self.perimeter {
            let n = edge.len(draft)?;
            let [a, b] = edge.range;
            if a.max(b) > n || a == b {
                return Err(format!("{}: give two distinct outline indices in 0..={n}", edge.panel));
            }
            return Ok(a.abs_diff(b));
        }
        let mut count = 0;
        for e in &self.edges {
            let dims = sizes.get(&e.panel).ok_or_else(|| format!("no panel {}", e.panel))?;
            if matches!(draft.panels[&e.panel].rest, Rest::Shape(_)) {
                return Err(format!("{}: use perimeter for an outline", e.panel));
            }
            let n = usize::from(dims[axis(e)]);
            let [a, b] = e.range.unwrap_or([0, n - 1]);
            if a.max(b) >= n || a == b {
                return Err(format!("{}: give two distinct edge indices in 0..{n}", e.panel));
            }
            count += a.abs_diff(b);
        }
        Ok(count)
    }

    fn segments(&self, draft: &Draft, layout: &Layout) -> Result<Vec<Edge>, String> {
        if let Some(edge) = &self.perimeter {
            let start = layout[&edge.panel].start;
            let n = edge.len(draft)?;
            let [a, b] = edge.range;
            return Ok((a.min(b)..a.max(b))
                .map(|k| {
                    let i = if a < b { k } else { a - (k - b) - 1 };
                    let pair = [start + i, start + (i + 1) % n];
                    if a < b { pair } else { [pair[1], pair[0]] }
                })
                .collect());
        }
        let mut segments = Vec::new();
        for edge in &self.edges {
            segments.extend(boundary(layout, edge)?.windows(2).map(|s| [s[0], s[1]]));
        }
        Ok(segments)
    }
}

// Compensate the running sum so arc fractions at authored stitches
// round back to the vertex even on a long, unevenly gathered hem.
fn arc(rest: &[Vec2], edges: &[Edge]) -> Vec<f32> {
    let mut distances = Vec::with_capacity(edges.len() + 1);
    let (mut length, mut correction) = (0., 0.);
    distances.push(length);
    for &[i, j] in edges {
        let step = rest[i].distance(rest[j]) - correction;
        let next = length + step;
        correction = (next - length) - step;
        length = next;
        distances.push(length);
    }
    distances
}

/// Match a continuous binding strip to a chain of panel edges by material
/// arc length. An 8 + 12 cm chain takes 40% + 60% of a gathered strip,
/// independently of how finely either panel was sampled.
fn distribute(
    strip: &mut Strip,
    rest: &mut [Vec2],
    chart: &Chart,
    edge: &Boundary,
    whole: &[Edge],
    chain: &[Edge],
) -> Result<(), String> {
    let source = arc(rest, whole);
    let target = arc(rest, chain);
    let n = whole.len();
    if source[n] == 0. || target[n] == 0. {
        return Err(format!("{}: zero length interface", edge.panel));
    }
    let mapping: Vec<_> = target
        .iter()
        .map(|&arc| {
            let at = arc / target[n] * source[n];
            let right = source.partition_point(|&d| d < at).clamp(1, n);
            let left = right - 1;
            let span = source[right] - source[left];
            (left, if span > 0. { (at - source[left]) / span } else { 0. })
        })
        .collect();
    let (count, step, stride) = if axis(edge) == 1 {
        (chart.rows, 1, chart.columns)
    } else {
        (chart.columns, chart.columns, 1)
    };
    for row in 0..count {
        let index = |k: usize| chart.start + row * stride + k * step;
        let old: Vec<_> = (0..=n)
            .map(|k| {
                let i = index(k);
                (rest[i], Vec3::from(strip.positions[i]), Vec2::from(strip.uvs[i]))
            })
            .collect();
        for (k, &(left, t)) in mapping.iter().enumerate().take(n).skip(1) {
            let (r, p, uv) = old[left];
            let (r1, p1, uv1) = old[left + 1];
            rest[index(k)] = r.lerp(r1, t);
            strip.positions[index(k)] = p.lerp(p1, t).to_array();
            strip.uvs[index(k)] = uv.lerp(uv1, t).to_array();
        }
    }
    Ok(())
}

pub struct Assembly {
    pub layout: Layout,
    strip: Strip,
    faces: Named<std::ops::Range<usize>>,
    rest: Vec<Vec2>,
    edges: Named<Vec<Edge>>,
    leader: Vec<usize>,
    pub tracks: Named<Vec<machine::Track>>,
    hems: Vec<machine::Hem>,
    pinned: Vec<bool>,
    pub construction: Named<pleat::Construction>,
}

impl Draft {
    // A whole edge can accept the notches of a longer interface. Propagate
    // the increased grid density to other seams sharing that panel axis.
    fn sizes(&self) -> Result<Named<[u16; 2]>, String> {
        let mut sizes = self
            .panels
            .iter()
            .map(|(id, p)| Ok((id.clone(), p.dimensions().map_err(|e| format!("{id}: {e}"))?)))
            .collect::<Result<Named<_>, String>>()?;
        for (id, side) in &self.interfaces {
            side.count(self, &sizes).map_err(|e| format!("{id}: {e}"))?;
        }
        for _ in 0..=2 * sizes.len() {
            let mut changed = false;
            for (name, ids) in &self.seams {
                let count = |id: &Id| {
                    self.interfaces
                        .get(id)
                        .ok_or_else(|| format!("seam {name}: no interface {id}"))?
                        .count(self, &sizes)
                };
                let (a, b) = (count(&ids[0])?, count(&ids[1])?);
                if a == b {
                    continue;
                }
                let shorter = &self.interfaces[&ids[usize::from(a > b)]];
                if let [e] = shorter.edges.as_slice()
                    && e.range.is_none()
                {
                    sizes.get_mut(&e.panel).expect("known panel")[axis(e)] =
                        u16::try_from(a.max(b) + 1).map_err(|_| format!("seam {name}: too many samples"))?;
                    changed = true;
                } else {
                    return Err(format!(
                        "seam {name}: match {a} vs {b} intervals using resolution or ranges"
                    ));
                }
            }
            if !changed {
                return Ok(sizes);
            }
        }
        Err("cyclic seam refinement: match interface counts with resolution or split the seams".into())
    }

    fn walls(&self) -> impl Iterator<Item = Wall> {
        std::iter::once(Wall::Outer).chain((self.thickness > 0.).then_some(Wall::Inner))
    }

    /// Outlines and seams redistributed by arc length need the assembled material coordinates.
    pub fn grids(&self) -> Result<Option<Vec<Grid>>, String> {
        let sizes = self.sizes()?;
        if self.panels.values().any(|cut| matches!(cut.rest, Rest::Shape(_)))
            || self
                .seams
                .values()
                .flatten()
                .any(|id| self.interfaces[id].edges.len() > 1)
        {
            return Ok(None);
        }
        Ok(Some(
            self.walls()
                .flat_map(|wall| {
                    sizes.iter().map(move |(name, &[rows, columns])| Grid {
                        name: name.clone(),
                        wall,
                        segments: None,
                        steps: rows - 1,
                        columns,
                    })
                })
                .collect(),
        ))
    }

    pub fn assemble(&self) -> Result<Assembly, String> {
        self.compile(true, !self.sew.as_ref().is_some_and(|s| s.preview))
    }

    fn compile(&self, physical: bool, weld: bool) -> Result<Assembly, String> {
        let sizes = self.sizes()?;
        let mut strip = Strip::default();
        let mut layout = Layout::new();
        let mut rest = Vec::new();
        let mut faces = Named::new();
        for (id, cut) in &self.panels {
            if physical {
                cut.material(self).map_err(|e| format!("{id}: {e}"))?;
            }
            let start = strip.indices.len();
            layout.insert(
                id.clone(),
                cut.append(&mut strip, &mut rest, sizes[id])
                    .map_err(|e| format!("{id}: {e}"))?,
            );
            faces.insert(id.clone(), start..strip.indices.len());
        }
        let edges = self
            .interfaces
            .iter()
            .map(|(id, side)| Ok((id.clone(), side.segments(self, &layout)?)))
            .collect::<Result<Named<_>, String>>()?;
        for [a, b] in self.seams.values() {
            for (one, many) in [(a, b), (b, a)] {
                if let [edge] = self.interfaces[one].edges.as_slice()
                    && edge.range.is_none()
                    && self.interfaces[many].edges.len() > 1
                {
                    distribute(
                        &mut strip,
                        &mut rest,
                        &layout[&edge.panel],
                        edge,
                        &edges[one],
                        &edges[many],
                    )?;
                }
            }
        }
        let mut construction = Named::new();
        for (id, cut) in &self.panels {
            if let Some(fold) = &cut.pleat {
                let built = fold
                    .form(
                        &layout[id],
                        &mut strip,
                        &mut rest,
                        if physical { cut.material(self)?.thickness } else { 0. },
                    )
                    .map_err(|e| format!("panel {id}: {e}"))?;
                construction.insert(id.clone(), built);
            }
        }
        let mut a = Assembly {
            layout,
            strip,
            faces,
            rest,
            edges,
            construction,
            tracks: Named::new(),
            hems: vec![],
            pinned: vec![],
            leader: vec![],
        };
        a.sew(self)?;
        a.leader = if weld {
            leaders(
                a.rest.len(),
                self.seams.values().flat_map(|[left, right]| a.pairs(left, right)),
            )
        } else {
            (0..a.rest.len()).collect()
        };
        a.pinned = vec![false; a.rest.len()];
        for id in &self.pins {
            for &i in a
                .edges
                .get(id)
                .ok_or_else(|| format!("pin: no interface {id}"))?
                .as_flattened()
            {
                a.pinned[i] = true;
            }
        }
        for (id, cut) in &self.panels {
            for &uv in &cut.pins {
                let i = a.nearest(id, uv);
                a.pinned[i] = true;
            }
        }
        Ok(a)
    }

    fn samples<'a>(&'a self, a: &'a Assembly) -> impl Iterator<Item = u64> + 'a {
        self.walls().flat_map(move |wall| {
            a.layout.iter().flat_map(move |(name, c)| {
                a.strip.uvs[c.start..c.start + c.rows * c.columns]
                    .iter()
                    .map(move |&[u, v]| {
                        Station {
                            name: name.clone(),
                            wall,
                            segment: None,
                            u,
                            v,
                        }
                        .id()
                    })
            })
        })
    }

    fn sheet(&self, a: &Assembly, xyz: &[Vec3]) -> Result<Mesh, String> {
        if self.panels.is_empty() {
            return Err("give at least one named panel".into());
        }
        let mut strip = Strip::default();
        strip.positions = xyz.iter().map(Vec3::to_array).collect();
        let mut regions = BTreeMap::new();
        for (id, c) in &a.layout {
            let [u0, v0, u1, v1] = self.panels[id].uv.unwrap_or([0., 0., 1., 1.]);
            strip.uvs.extend(
                a.strip.uvs[c.start..c.start + c.rows * c.columns]
                    .iter()
                    .map(|&[s, t]| [(u1 - u0).mul_add(s, u0), (v1 - v0).mul_add(t, v0)]),
            );
            let start = strip.indices.len();
            for &f in &a.strip.indices[a.faces[id].clone()] {
                let [p, q, r] = f.map(|i| xyz[i as usize]);
                if (q - p).cross(r - p).length_squared() > 0. {
                    strip.indices.push(f);
                }
            }
            if strip.indices.len() == start {
                return Err(format!("{id}: no nondegenerate faces"));
            }
            regions.insert(
                id.to_string(),
                kata_lib::panels::face_range(start, strip.indices.len())?,
            );
        }
        kata_lib::panels::finish(strip, regions, self.thickness)
    }

    fn render(&self, a: &Assembly, xyz: &[Vec3], body: Option<&Mesh>, names: &[String]) -> Result<Mesh, String> {
        let mut mesh = self.sheet(a, xyz)?;
        if body.is_none() && self.region.is_some() {
            return Err("a region needs a body".into());
        }
        let surface = body
            .map(|m| kata_lib::project::Projector::new(m, self.region.as_deref()))
            .transpose()?;

        station::identify(&mut mesh, self.samples(a));
        mesh.layer = self.layer;
        mesh.material.clone_from(&self.material);
        let count = xyz.len();
        crate::bind(
            &mut mesh,
            body.zip(surface.as_ref()),
            names,
            self.blend.as_ref(),
            count,
            |i| a.leader[i % count],
        )?;
        Ok(mesh)
    }
}

impl Assembly {
    fn pairs(&self, left: &Id, right: &Id) -> impl Iterator<Item = (usize, usize)> {
        self.edges[left]
            .as_flattened()
            .iter()
            .copied()
            .zip(self.edges[right].as_flattened().iter().copied())
    }

    fn nearest(&self, id: &Id, uv: [f32; 2]) -> usize {
        let c = &self.layout[id];
        let d = |i: usize| Vec2::from(uv).distance_squared(self.strip.uvs[i].into());
        (c.start..c.start + c.rows * c.columns)
            .min_by(|&i, &j| d(i).total_cmp(&d(j)))
            .expect("chart")
    }

    /// Parameterize by flat arc length so a decoration stays on the same
    /// material point through relaxation, pose changes and resampling.
    pub fn anchors(&self, draft: &Draft, mesh: &Mesh, id: &Id, at: &[f32]) -> Result<Vec<kata_model::Anchor>, String> {
        let side = draft.seams.get(id).map_or(id, |pair| &pair[0]);
        let edges = self
            .edges
            .get(side)
            .ok_or_else(|| format!("no seam or interface {id}"))?;
        let distance = arc(&self.rest, edges);
        let ends = &distance[1..];
        let length = distance[edges.len()];
        let mut faces = BTreeMap::new();
        for (index, &corners) in (0_u32..).zip(mesh.indices.iter()) {
            for [p, q] in [[0, 1], [1, 2], [2, 0]] {
                let (a, b) = (corners[p] as usize, corners[q] as usize);
                faces.entry(edge_key(a, b)).or_insert(index);
            }
        }
        at.iter()
            .map(|&t| {
                if !(0.0..=1.).contains(&t) {
                    return Err(format!("{id}: at must be in [0,1]"));
                }
                let dist = t * length;
                let k = ends.partition_point(|&v| v < dist).min(edges.len() - 1);
                let [i, j] = edges[k];
                let face = *faces
                    .get(&edge_key(i, j))
                    .ok_or_else(|| format!("{id}: missing boundary segment {k}"))?;
                let start = distance[k];
                if ends[k] <= start {
                    return Err(format!("{id}: zero material edge at {k}"));
                }
                let f = if (t - start / length).abs() <= f32::EPSILON {
                    0.
                } else if (t - ends[k] / length).abs() <= f32::EPSILON {
                    1.
                } else {
                    (dist - start) / (ends[k] - start)
                };
                let barycentric = mesh.indices[face as usize].map(|v| {
                    if v as usize == i {
                        1. - f
                    } else if v as usize == j {
                        f
                    } else {
                        0.
                    }
                });
                Ok(kata_model::Anchor { face, barycentric })
            })
            .collect()
    }
}
