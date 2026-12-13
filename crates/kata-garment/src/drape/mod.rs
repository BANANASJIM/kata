//! Sew in material space, relax a single skin, then derive a regular editable part.
mod contact;
mod fabric;
mod guide;

mod report;
mod solve;

pub use guide::{Fold, Local, Region};
pub use report::{Measures, Outline, Review};
pub use solve::Cloth;
use std::collections::BTreeMap;

use glam::{Vec2, Vec3};
use kata_lib::panels::{Boundary, Chart, Layout, Panel, Side, boundary, leaders};
use kata_lib::strip::Strip;
use kata_model::{Mesh, SemanticPath as Id};
use serde::{Deserialize, Serialize};

use crate::{
    Pattern,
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
    #[serde(default)]
    grain: f32,
    rows: Vec<Vec<Point>>,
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
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Interface {
    edges: Vec<Boundary>,
    #[serde(default = "one")]
    gather: f32,
    #[serde(default)]
    allowance: f32,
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
        let dims = self.resolution.unwrap_or(size(&self.rows)?);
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
            Rest::Rectangle(_) => {}
        }
        Ok(dims)
    }

    fn append(&self, dst: &mut Strip, rest: &mut Vec<Vec2>, dims: [u16; 2]) -> Result<Chart, String> {
        let [rows, cols] = dims;
        let start = rest.len();
        for i in 0..rows {
            let v = f32::from(i) / f32::from(rows - 1);
            let mut points = Vec::with_capacity(cols.into());
            for j in 0..cols {
                let u = f32::from(j) / f32::from(cols - 1);
                points.push(sample(&self.rows, [i, j], dims));
                rest.push(match &self.rest {
                    Rest::Rectangle([w, h]) => Vec2::new(u * w, v * h),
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

impl Interface {
    fn count(&self, sizes: &Named<[u16; 2]>) -> Result<usize, String> {
        if self.edges.is_empty() || self.gather <= 0.0 || self.allowance < 0.0 {
            return Err("give edges, positive gather and nonnegative allowance".into());
        }
        let mut count = 0;
        for e in &self.edges {
            let dims = sizes.get(&e.panel).ok_or_else(|| format!("no panel {}", e.panel))?;
            let n = usize::from(dims[axis(e)]);
            let [a, b] = e.range.unwrap_or([0, n - 1]);
            if a.max(b) >= n || a == b {
                return Err(format!("{}: give two distinct edge indices in 0..{n}", e.panel));
            }
            count += a.abs_diff(b);
        }
        Ok(count)
    }

    fn segments(&self, layout: &Layout) -> Result<Vec<Edge>, String> {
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
    rest: Vec<Vec2>,
    edges: Named<Vec<Edge>>,
    leader: Vec<usize>,
    pinned: Vec<bool>,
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
            side.count(&sizes).map_err(|e| format!("{id}: {e}"))?;
        }
        for _ in 0..=2 * sizes.len() {
            let mut changed = false;
            for (name, ids) in &self.seams {
                let count = |id: &Id| {
                    self.interfaces
                        .get(id)
                        .ok_or_else(|| format!("seam {name}: no interface {id}"))?
                        .count(&sizes)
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

    pub fn assemble(&self) -> Result<Assembly, String> {
        let sizes = self.sizes()?;
        let mut strip = Strip::default();
        let mut layout = Layout::new();
        let mut rest = Vec::new();
        for (id, cut) in &self.panels {
            cut.material(self).map_err(|e| format!("{id}: {e}"))?;
            layout.insert(id.clone(), cut.append(&mut strip, &mut rest, sizes[id])?);
        }
        let edges = self
            .interfaces
            .iter()
            .map(|(id, side)| Ok((id.clone(), side.segments(&layout)?)))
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
        let pairs = self.seams.values().flat_map(|[a, b]| {
            edges[a]
                .as_flattened()
                .iter()
                .copied()
                .zip(edges[b].as_flattened().iter().copied())
        });
        let leader = leaders(rest.len(), pairs);
        let mut pinned = vec![false; rest.len()];
        for id in &self.pins {
            for &i in edges
                .get(id)
                .ok_or_else(|| format!("pin: no interface {id}"))?
                .as_flattened()
            {
                pinned[i] = true;
            }
        }
        for (id, cut) in &self.panels {
            let c = &layout[id];
            for &p in &cut.pins {
                let uv = Vec2::from(p);
                let i = (c.start..c.start + c.rows * c.columns)
                    .min_by(|&a, &b| {
                        let dist = |i: usize| uv.distance_squared(strip.uvs[i].into());
                        dist(a).total_cmp(&dist(b))
                    })
                    .expect("nonempty chart");
                pinned[i] = true;
            }
        }
        Ok(Assembly {
            layout,
            strip,
            rest,
            edges,
            leader,
            pinned,
        })
    }

    fn render(&self, a: &Assembly, xyz: &[Vec3], body: Option<&Mesh>, names: &[String]) -> Result<Mesh, String> {
        let mut panels = Named::new();
        for (id, c) in &a.layout {
            let range = c.start..c.start + c.rows * c.columns;
            let rows = xyz[range.clone()]
                .chunks(c.columns)
                .map(|r| r.iter().map(Vec3::to_array).collect())
                .collect();
            let [u0, v0, u1, v1] = self.panels[id].uv.unwrap_or([0., 0., 1., 1.]);
            let uvs = Some(
                a.strip.uvs[range]
                    .iter()
                    .map(|&[s, t]| [(u1 - u0).mul_add(s, u0), (v1 - v0).mul_add(t, v0)])
                    .collect(),
            );
            panels.insert(
                id.clone(),
                Panel {
                    rows: Some(rows),
                    columns: None,
                    uvs,
                    normals: None,
                    band: None,
                },
            );
        }
        let pattern = Pattern {
            panels,
            seams: vec![],
            thickness: self.thickness,
            hair: false,
            body: self.body.clone(),
            region: self.region.clone(),
            layer: self.layer,
            blend: None,
            material: self.material.clone(),
        };
        crate::build_panels(body, names, &pattern, self.blend.as_ref()).map(|(mesh, _)| mesh)
    }
}

pub struct Built {
    pub mesh: Mesh,
    pub last_step_m: f32,
    pub backend: String,
    pub selected: usize,
}

impl Assembly {
    pub fn drape(
        &self,
        draft: &Draft,
        body: Option<&Mesh>,
        names: &[String],
        colliders: &[Collider],
        region: Option<&Region>,
    ) -> Result<Built, String> {
        draft.solve.validate()?;
        let guides = self.guides(draft)?;
        let active = if let Some(r) = region {
            if draft.sizes()? != r.old.sizes()? || r.mesh.positions.len() < self.rest.len() {
                return Err("layout changed, omit local for a full drape".into());
            }
            self.active(draft, r.old, r.local)?
        } else {
            vec![true; self.rest.len()]
        };
        let freeze = |xyz: &mut [Vec3]| {
            if let Some(r) = region {
                for (i, p) in xyz.iter_mut().enumerate() {
                    if !active[i] {
                        *p = r.mesh.positions[i].into();
                    }
                }
            }
        };
        let solve = |fields: &[guide::Guide]| -> Result<_, String> {
            let mut xyz: Vec<_> = self.strip.positions.iter().copied().map(Vec3::from).collect();
            self.displace(&mut xyz, fields, |g| g.depth);
            freeze(&mut xyz);
            let residual = self.relax(draft, &mut xyz, fields, &active, colliders)?;
            self.displace(&mut xyz, fields, |g| g.post);
            Ok((xyz, residual))
        };
        let (mut xyz, (last_step_m, backend)) = solve(&guides)?;
        if let Some(r) = region.filter(|r| r.fold_patch) {
            // The frozen boundary differs from the original full solve.
            // Subtract its response under the old guides, preserving sculpt
            // detail and making repeated edits to the same value drift-free.
            let (baseline, _) = solve(&self.guides(r.old)?)?;
            for (i, p) in xyz.iter_mut().enumerate() {
                *p = Vec3::from(r.mesh.positions[i]) + (*p - baseline[i]);
            }
        }
        freeze(&mut xyz);
        let mesh = draft.render(self, &xyz, body, names)?;
        Ok(Built {
            mesh,
            last_step_m,
            backend,
            selected: active.iter().filter(|&&v| v).count(),
        })
    }
}

impl Assembly {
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
                faces.entry((a.min(b), a.max(b))).or_insert(index);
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
                    .get(&(i.min(j), i.max(j)))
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
