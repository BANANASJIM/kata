//! Interpolating pairs of rails. A fork joins controls, independent of tessellation.
mod edit;
mod fan;
mod mass;
mod wall;

pub use edit::Batch;
pub use fan::Fan;
pub use mass::Mass;

use std::collections::{BTreeMap, BTreeSet};

use glam::{Mat4, Vec3};
use kata_lib::panels::station::{self, Grid, Wall};
use kata_lib::panels::{Layout, Panel, sheets};
use kata_lib::polyline::arc_lengths;
use kata_model::{Attribute, Mesh, SemanticPath as Id, Skeleton, TANGENT};
use serde::{Deserialize, Serialize};

type Point = [f32; 3];

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Scalp {
    center: Point,
    radii: Point,
}

impl Scalp {
    fn local(&self, root: Point) -> Vec3 {
        Vec3::from(root).mul_add(self.radii.into(), self.center.into())
    }
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Lock {
    left: Vec<Point>,
    right: Vec<Point>,
    tip: Point,
    #[serde(default)]
    tip_span: Point,
    #[serde(default)]
    thickness: f32,
    ridge: Option<Vec<Point>>,
    #[serde(default = "bulge")]
    bulge: f32,
    #[serde(default)]
    tilt: f32,
    #[serde(default = "island")]
    uv: [f32; 4],
    #[serde(default)]
    frozen: bool,
}

const fn bulge() -> f32 {
    0.1
}

const fn island() -> [f32; 4] {
    [0., 0., 1., 1.]
}

const fn steps() -> u16 {
    4
}

const fn columns() -> u16 {
    7
}

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Style {
    pub head: Option<String>,
    pub material: Option<String>,
    pub layer: Option<i32>,
    scalp: Scalp,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    masses: BTreeMap<Id, Mass>,
    #[serde(default)]
    locks: BTreeMap<Id, Lock>,
    #[serde(default)]
    forks: Vec<(Id, Id, usize)>,
    #[serde(default = "steps")]
    steps: u16,
    #[serde(default = "columns")]
    columns: u16,
    fan: Option<Fan>,
}

// Limit the shared tangent at a fork to upstream data. Editing one tip cannot
// pull the other rail's last shared interval open.
fn rail(points: &[Point], tip: Point, scalp: Option<&Scalp>, steps: u16, fork: Option<usize>) -> Vec<Vec3> {
    let mut p = points.iter().copied().map(Vec3::from).collect::<Vec<_>>();
    if let Some(frame) = scalp {
        p[0] = frame.local(points[0]);
    }
    p.push(tip.into());
    let tangent = |i| {
        if i == 0 {
            p[1] - p[0]
        } else if i == p.len() - 1 || fork == Some(i) {
            p[i] - p[i - 1]
        } else {
            (p[i + 1] - p[i - 1]) * 0.5
        }
    };
    let mut samples = Vec::new();
    for (i, pair) in p.windows(2).enumerate() {
        let (a, b) = (pair[0], pair[1]);
        // A short return after a long shared trunk must not inherit its full speed.
        let outgoing = if fork == Some(i) {
            tangent(i).clamp_length_max(a.distance(b))
        } else {
            tangent(i)
        };
        let (start, end) = (a + outgoing / 3., b - tangent(i + 1) / 3.);
        for j in 0..steps {
            let t = f32::from(j) / f32::from(steps);
            let mid = start.lerp(end, t);
            samples.push(a.lerp(start, t).lerp(mid, t).lerp(mid.lerp(end.lerp(b, t), t), t));
        }
    }
    samples.push(tip.into());
    samples
}

impl Lock {
    fn samples(&self, steps: u16, columns: usize) -> usize {
        (self.left.len() * usize::from(steps) + 1) * columns
    }

    // Freeze is editing metadata. Tilt changes the tangent only.
    fn same_surface(&self, other: &Self) -> bool {
        self.left == other.left
            && self.right == other.right
            && self.tip.map(f32::to_bits) == other.tip.map(f32::to_bits)
            && self.tip_span.map(f32::to_bits) == other.tip_span.map(f32::to_bits)
            && self.thickness.to_bits() == other.thickness.to_bits()
            && self.ridge == other.ridge
            && self.bulge.to_bits() == other.bulge.to_bits()
            && self.uv.map(f32::to_bits) == other.uv.map(f32::to_bits)
    }

    fn panel(&self, style: &Style, bind: Mat4, forks: [Option<usize>; 2]) -> Panel {
        let half = Vec3::from(self.tip_span) * 0.5;
        let tip = Vec3::from(self.tip);
        let l = rail(
            &self.left,
            (tip - half).to_array(),
            Some(&style.scalp),
            style.steps,
            forks[0],
        );
        let r = rail(
            &self.right,
            (tip + half).to_array(),
            Some(&style.scalp),
            style.steps,
            forks[1],
        );
        let centers: Vec<_> = l.iter().zip(&r).map(|(a, b)| (*a + *b) * 0.5).collect();
        let offsets = self
            .ridge
            .as_ref()
            .map(|ridge| rail(ridge, [0.; 3], None, style.steps, None));
        let last = centers.len() - 1;
        let heights: Vec<_> = (0..=last)
            .map(|i| {
                let down = centers[(i + 1).min(last)] - centers[i.saturating_sub(1)];
                let width = r[i] - l[i];
                let offset = offsets.as_ref().map_or(Vec3::ZERO, |v| v[i]);
                down.cross(width).normalize_or_zero() * (self.bulge * width.length()) + offset
            })
            .collect();
        let spine: Vec<_> = centers.iter().zip(&heights).map(|(a, b)| *a + *b).collect();
        let lengths = arc_lengths(&spine, Vec3::distance);
        let mut rows = Vec::new();
        let mut uvs = Vec::new();
        let [u0, v0, u1, v1] = self.uv;
        for (i, &length) in lengths.iter().enumerate() {
            let mut row = Vec::new();
            for j in 0..style.columns {
                let u = f32::from(j) / f32::from(style.columns - 1);
                let v = length / lengths[last].max(f32::MIN_POSITIVE);
                uvs.push([(u1 - u0).mul_add(u, u0), (v1 - v0).mul_add(v, v0)]);
                let point = if j == 0 || (l[i] == r[i] && heights[i] == Vec3::ZERO) {
                    l[i]
                } else if j + 1 == style.columns {
                    r[i]
                } else {
                    l[i].lerp(r[i], u) + heights[i] * (4. * u * (1. - u))
                };
                row.push(bind.transform_point3(point).to_array());
            }
            rows.push(row);
        }
        panel(rows, uvs)
    }
}

const fn panel(rows: Vec<Vec<Point>>, uvs: Vec<[f32; 2]>) -> Panel {
    Panel {
        rows: Some(rows),
        uvs: Some(uvs),
        band: None,
        columns: None,
        normals: None,
    }
}

type Forks = BTreeMap<Id, [Option<usize>; 2]>;

impl Style {
    /// Sample pairs along the forks. A fork has two UV islands, so triangle adjacency misses a gap opened by
    /// freezing one side.
    #[must_use]
    pub fn joins(&self) -> Vec<[u64; 2]> {
        let columns = usize::from(self.columns);
        let charts: BTreeMap<_, Vec<_>> = self
            .grids()
            .filter(|grid| grid.wall == Wall::Outer)
            .map(|grid| (grid.name.clone(), grid.samples().map(|s| s.id()).collect()))
            .collect();
        let mut pairs = Vec::new();
        for (a, b, end) in &self.forks {
            for row in 0..=end * usize::from(self.steps) {
                pairs.push([charts[a][row * columns + columns - 1], charts[b][row * columns]]);
            }
        }
        pairs
    }

    pub fn edited(&self, batch: &Batch, mesh: &Mesh, skeleton: Option<&Skeleton>) -> Result<(Self, Built), String> {
        let mut style = self.clone();
        style.material.clone_from(&mesh.material);
        style.layer = mesh.layer;
        let requested = style.edit(batch)?;
        let mut built = style.build(skeleton, Some((self, mesh)))?;
        built.requested = requested;
        Ok((style, built))
    }

    fn validate(&self) -> Result<Forks, String> {
        if self.steps == 0 || self.columns < 2 {
            return Err("give at least one step per interval and two columns".into());
        }
        let mut limits = Forks::new();
        for (name, lock) in &self.locks {
            if lock.thickness < 0. || (lock.thickness > 0. && self.columns < 3) {
                return Err(format!(
                    "{name}: give nonnegative thickness and at least 3 columns for an inner wall"
                ));
            }
            if lock.left.is_empty() || lock.left.len() != lock.right.len() {
                return Err(format!(
                    "{name}: give a root and equal numbers of controls on left and right"
                ));
            }
            if lock.ridge.as_ref().is_some_and(|v| v.len() != lock.left.len()) {
                return Err(format!("{name}: give one ridge offset per rail control, excluding tip"));
            }
            if lock.left.len() * usize::from(self.steps) > usize::from(u16::MAX) {
                return Err(format!("{name}: reduce steps, a panel holds at most 65536 rows"));
            }
            let [u, v, x, y] = lock.uv;
            if (u - x).abs() == 0. || (v - y).abs() == 0. {
                return Err(format!("{name}: give a UV island with nonzero width and height"));
            }
        }
        for (a, b, end) in &self.forks {
            for (id, side) in [(a, 1), (b, 0)] {
                let lock = self.locks.get(id).ok_or_else(|| format!("fork: no lock {id}"))?;
                if *end >= lock.left.len() {
                    return Err(format!("{id}: end fork before tip at {}", lock.left.len()));
                }
                if limits.entry(id.clone()).or_default()[side].replace(*end).is_some() {
                    return Err(format!("{id}: only one fork per edge"));
                }
            }
        }
        Ok(limits)
    }

    /// Vertex rows still correspond by lock, wall, rail interval and column, even when a
    /// collapsed tip or fork changes which triangles survive assembly.
    #[must_use]
    pub fn same_grid(&self, other: &Self) -> bool {
        self.steps == other.steps
            && self.columns == other.columns
            && self
                .locks
                .iter()
                .map(|(id, l)| (id, l.left.len(), l.thickness > 0.))
                .eq(other.locks.iter().map(|(id, l)| (id, l.left.len(), l.thickness > 0.)))
    }

    pub fn grids(&self) -> impl Iterator<Item = Grid> {
        [Wall::Outer, Wall::Inner].into_iter().flat_map(move |wall| {
            self.locks
                .iter()
                .filter(move |(_, lock)| wall == Wall::Outer || lock.thickness > 0.)
                .map(move |(name, lock)| Grid {
                    name: name.clone(),
                    wall,
                    segments: Some(lock.left.len()),
                    steps: self.steps,
                    columns: self.columns,
                })
        })
    }

    /// Reuse unchanged sampled charts. Assembly and seam normals use all charts,
    /// since even a local edit can change the face count and smooth neighbours.
    pub fn build(&self, skeleton: Option<&Skeleton>, cache: Option<(&Self, &Mesh)>) -> Result<Built, String> {
        let limits = self.validate()?;
        let (head, bind) = if let Some(name) = &self.head {
            let (rig, i) = skeleton
                .and_then(|s| Some((s, s.index(name)?)))
                .ok_or_else(|| format!("no head joint {name}, name a joint in the skeleton"))?;
            (
                Some(u16::try_from(i).map_err(|e| e.to_string())?),
                kata_kernel::matrix(&rig.inverse_binds[i]).inverse(),
            )
        } else {
            (None, Mat4::IDENTITY)
        };
        let mut panels = BTreeMap::new();
        let mut rebuilt = BTreeSet::new();
        let mut start = 0;
        let columns = usize::from(self.columns);
        for (id, lock) in &self.locks {
            let mut cached = None;
            if let Some((old, mesh)) = cache {
                let prev = &old.locks[id];
                let end = start + prev.samples(old.steps, columns);
                if prev.same_surface(lock) {
                    let positions = mesh
                        .positions
                        .get(start..end)
                        .ok_or("stale chart positions, run hair_layout")?;
                    let uvs = mesh
                        .uvs
                        .as_ref()
                        .and_then(|uv| uv.get(start..end))
                        .ok_or("stale UVs, run hair_layout")?;
                    cached = Some(panel(
                        positions.chunks_exact(columns).map(<[Point]>::to_vec).collect(),
                        uvs.to_vec(),
                    ));
                }
                start = end;
            }
            let chart = cached.unwrap_or_else(|| {
                rebuilt.insert(id.clone());
                lock.panel(self, bind, limits.get(id).copied().unwrap_or_default())
            });
            panels.insert(id.clone(), chart);
        }
        // Rails are already identical along every shared interval. Keep split UVs.
        let (mut mesh, charts) = sheets(&panels, &[], None, 0., Some(kata_model::FLOW))?;
        let inner = wall::append(&mut mesh, &charts, &self.locks, self.columns)?;
        let grids: Vec<_> = self.grids().collect();
        station::identify(&mut mesh, grids.iter().flat_map(Grid::samples).map(|p| p.id()));
        let n = mesh.positions.len();
        mesh.joints = head.map(|j| vec![[j, 0, 0, 0]; n].into());
        mesh.weights = head.map(|_| vec![[1., 0., 0., 0.]; n].into());
        mesh.material.clone_from(&self.material);
        mesh.layer = self.layer;
        let normals = mesh.normals.as_ref().expect("sheet normals");
        let mut tangents = Vec::with_capacity(3 * n);
        for (id, chart) in charts.iter().chain(&inner) {
            let (sin, cos) = self.locks[id].tilt.to_radians().sin_cos();
            for (i, a, b) in chart.along() {
                let p = |index| Vec3::from(mesh.positions[index]);
                let normal = Vec3::from(normals[i]);
                let along = (p(b) - p(a))
                    .reject_from(normal)
                    .try_normalize()
                    .unwrap_or_else(|| normal.any_orthonormal_vector());
                tangents.extend((cos * along + sin * normal.cross(along)).to_array());
            }
        }
        mesh.attributes.insert(TANGENT.into(), Attribute::floats(3, tangents));
        Ok(Built {
            mesh,
            charts,
            inner,
            requested: self.locks.keys().cloned().collect(),
            rebuilt,
        })
    }
}

pub struct Built {
    pub mesh: Mesh,
    pub charts: Layout,
    pub inner: Layout,
    pub requested: BTreeSet<Id>,
    pub rebuilt: BTreeSet<Id>,
}

#[cfg(test)]
mod tests {
    use super::*;
    use kata_model::Values;

    #[test]
    fn tangent_aligns_with_strand_axis_and_rotates_with_tilt() {
        let make = |tilt: f32| {
            let mut locks = BTreeMap::new();
            locks.insert(
                "strand".parse::<Id>().expect("id"),
                Lock {
                    left: vec![[-0.1, 1.0, 0.0], [-0.1, 0.0, 0.0]],
                    right: vec![[0.1, 1.0, 0.0], [0.1, 0.0, 0.0]],
                    tip: [0.0, -1.0, 0.0],
                    tip_span: [0.0, 0.0, 0.0],
                    thickness: 0.0,
                    ridge: None,
                    bulge: 0.0,
                    tilt,
                    uv: island(),
                    frozen: false,
                },
            );
            let style = Style {
                head: None,
                material: None,
                layer: None,
                scalp: Scalp {
                    center: [0.0, 0.0, 0.0],
                    radii: [1.0, 1.0, 1.0],
                },
                masses: BTreeMap::new(),
                locks,
                forks: Vec::new(),
                steps: steps(),
                columns: columns(),
                fan: None,
            };
            style.build(None, None).expect("build")
        };

        let straight = make(0.0);
        let tilted = make(90.0);
        let Values::F32(straight_t) = &straight.mesh.attributes[TANGENT].values else {
            panic!("expected float tangent");
        };
        let Values::F32(tilted_t) = &tilted.mesh.attributes[TANGENT].values else {
            panic!("expected float tangent");
        };
        let mut count = 0usize;
        for (&a, &b) in straight_t
            .as_chunks::<3>()
            .0
            .iter()
            .zip(tilted_t.as_chunks::<3>().0.iter())
        {
            let va = Vec3::from(a);
            let vb = Vec3::from(b);
            assert!(va.y < -0.7, "zero-tilt tangent should follow downward strand: {va:?}");
            assert!(
                va.dot(vb).abs() < 0.05,
                "90-degree tilt should rotate tangent: {va:?} vs {vb:?}"
            );
            count += 1;
        }
        assert!(count > 0);
    }
}
