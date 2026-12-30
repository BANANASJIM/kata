//! Catmull-Clark limit samples and their sparse, position-independent Jacobian.
//!
//! The masks follow `OpenSubdiv` Sdc Catmark (edge-only boundary, uniform crease decay).
//! Subdivide at least once so even a mixed polygon cage has quad limit masks.
#![allow(clippy::cast_precision_loss, clippy::many_single_char_names)]

mod coverage;
pub mod crease;
pub mod curve;
mod fit;
pub mod guide;
mod inspect;
mod interpolate;
pub mod offset;
pub mod patch;
pub mod relief;
pub(crate) mod solve;
mod view;

pub use curve::TOLERANCE_M;
pub use fit::{Constraints, Settings, Smoothing, Stage, Tolerance, fair, fit, measure, mirror_pairs, read, shapes};
pub use inspect::{ProbeQuery, QueryTarget};
pub use view::{Basis, Evaluation, Sampling, evaluate, sampling};

use std::collections::{BTreeMap, BTreeSet};

use crease::Sharpness;
use glam::DVec3;
use kata_model::{Attribute, Carry, Level, Mesh, Values};

use crate::topology::edge_key;
use interpolate::interpolate;

pub(crate) type Row = Vec<(usize, f64)>;
type Edge = (usize, usize);

fn blend<'a>(rows: impl IntoIterator<Item = (f64, &'a Row)>) -> Row {
    let mut out = BTreeMap::new();
    for (scale, row) in rows {
        for &(i, w) in row {
            let v = out.entry(i).or_default();
            *v = scale.mul_add(w, *v);
        }
    }
    out.into_iter().collect()
}

fn apply(row: &Row, values: &[DVec3]) -> DVec3 {
    row.iter().map(|&(i, w)| values[i] * w).sum()
}

fn float(p: DVec3) -> [f32; 3] {
    p.as_vec3().to_array()
}

fn double(p: [f32; 3]) -> DVec3 {
    DVec3::from(p.map(f64::from))
}

/// Name for the faces without a region, of the cage and of a target.
const UNMARKED: &str = "unmarked";

/// A column is one geometric control. Indices in the public API refer to
/// input vertices, including when `point_ids` are sparse or UVs split a fan.
struct Cage {
    sharp: Sharpness,
    point_ids: Vec<u64>,
    face_ids: Vec<u64>,
    column: Vec<usize>,
    first: Vec<usize>,
    positions: Vec<DVec3>,
    faces: Vec<Vec<usize>>,
    regions: BTreeMap<String, BTreeSet<usize>>,
}

impl Cage {
    fn new(mesh: &Mesh) -> Result<Self, String> {
        mesh.validate()?;
        if mesh.indices.is_empty() {
            return Err("provide a polygon cage with faces".into());
        }
        let mut ids = BTreeMap::new();
        let keys = mesh.point_keys();
        let mut first = Vec::new();
        let mut positions = Vec::new();
        let mut column = Vec::new();
        for (v, &p) in mesh.positions.iter().enumerate() {
            let id = keys[v];
            let i = *ids.entry(id).or_insert_with(|| {
                first.push(v);
                positions.push(double(p));
                first.len() - 1
            });
            if !positions[i].is_finite() || positions[i] != double(p) {
                return Err(format!(
                    "point {id} needs a single finite position across all its seam copies"
                ));
            }
            column.push(i);
        }
        let parent = mesh.triangle_polygons();
        let mut faces = Vec::new();
        for (id, poly) in mesh.polygons().into_iter().enumerate() {
            let face: Vec<_> = poly.corners.iter().map(|&v| column[v as usize]).collect();
            if face.iter().collect::<BTreeSet<_>>().len() != face.len() {
                return Err(format!("polygon {id} repeats a control point"));
            }
            faces.push(face);
        }
        let regions = mesh
            .regions
            .iter()
            .map(|(name, ids)| (name.clone(), ids.iter().map(|&i| parent[i as usize] as usize).collect()))
            .collect();
        Ok(Self {
            sharp: Sharpness::read(mesh, &column)?,
            point_ids: first.iter().map(|&i| keys[i]).collect(),
            face_ids: mesh.face_keys().into_owned(),
            column,
            first,
            positions,
            faces,
            regions,
        })
    }

    fn controls(&self, vertices: &[usize]) -> Result<Vec<usize>, String> {
        vertices
            .iter()
            .map(|&v| {
                self.column
                    .get(v)
                    .copied()
                    .ok_or_else(|| format!("no cage vertex {v}, expected 0..{}", self.column.len()))
            })
            .collect()
    }

    fn edges(&self) -> BTreeSet<Edge> {
        self.faces
            .iter()
            .flat_map(|f| (0..f.len()).map(|k| edge_key(f[k], f[(k + 1) % f.len()])))
            .collect()
    }

    /// Name for the faces without a region, as long as no region has it.
    fn unmarked(&self) -> String {
        let mut name = UNMARKED.to_owned();
        while self.regions.contains_key(&name) {
            name.push('_');
        }
        name
    }

    /// Shortest way over the faces from given (control, distance) pairs to each control.
    fn distances(&self, from: &[(usize, f64)]) -> Vec<f64> {
        let mut near = vec![Vec::new(); self.positions.len()];
        for f in &self.faces {
            for &i in f {
                near[i].extend(f.iter().copied().filter(|&j| j != i));
            }
        }
        let mut out = vec![f64::INFINITY; self.positions.len()];
        // Positive floats order like their bits.
        let mut open: BTreeSet<_> = from.iter().map(|&(i, d)| (d.to_bits(), i)).collect();
        while let Some((d, i)) = open.pop_first() {
            let d = f64::from_bits(d);
            if d < out[i] {
                out[i] = d;
                open.extend(
                    near[i]
                        .iter()
                        .map(|&j| ((d + self.positions[i].distance(self.positions[j])).to_bits(), j)),
                );
            }
        }
        out
    }

    /// Mean length of the edges at each control.
    fn edges_at(&self) -> Vec<f64> {
        let mut out = vec![(0., 0.); self.positions.len()];
        for (a, b) in self.edges() {
            let length = self.positions[a].distance(self.positions[b]);
            for i in [a, b] {
                out[i] = (out[i].0 + length, out[i].1 + 1.);
            }
        }
        out.into_iter()
            .map(|(sum, count): (f64, f64)| sum / count.max(1.))
            .collect()
    }

    fn mean_edge(&self) -> f64 {
        let edges = self.edges();
        edges
            .iter()
            .map(|&(a, b)| self.positions[a].distance(self.positions[b]))
            .sum::<f64>()
            / edges.len() as f64
    }

    fn creased(&self, a: usize, b: usize) -> bool {
        self.sharp.edge(edge_key(a, b)) > 0.
    }

    fn surface(&self, level: u32, chains: Vec<Vec<usize>>, corners: bool) -> Result<Surface, String> {
        let steps = level.max(self.sharp.levels());
        let count = self.faces.iter().map(Vec::len).sum::<usize>();
        if level == 0
            || 4_usize
                .checked_pow(steps - 1)
                .is_none_or(|n| n > u32::MAX as usize / 2 / count)
        {
            return Err("level must be positive with output triangles addressable by u32".into());
        }
        let mut s = self.base(chains, corners);
        for step in 0..level {
            let topology = Topology::new(&s)?;
            if step == 0 {
                topology.check_fans(&s, &self.first)?;
            }
            s.refine(&topology)?;
        }
        if steps > level {
            let mut fine = s.clone();
            fine.linear.clear();
            for _ in level..steps {
                fine.refine(&Topology::new(&fine)?)?;
            }
            s.rows = fine.limit(s.rows.len())?;
        } else {
            s.rows = s.limit(s.rows.len())?;
        }
        Ok(s)
    }

    fn base(&self, chains: Vec<Vec<usize>>, corners: bool) -> Surface {
        let rows: Vec<Row> = (0..self.first.len()).map(|i| vec![(i, 1.)]).collect();
        Surface {
            sharp: self.sharp.clone(),
            linear: if corners { rows.clone() } else { Vec::new() },
            rows,
            faces: self.faces.clone(),
            parents: (0..self.faces.len()).collect(),
            chains,
        }
    }
}

pub fn validate_cage(mesh: &Mesh) -> Result<(), String> {
    let cage = Cage::new(mesh)?;
    let s = cage.base(vec![], false);
    Topology::new(&s)?.check_fans(&s, &cage.first)
}

#[derive(Default)]
struct Ring {
    neighbors: Vec<usize>,
    boundary: Vec<usize>,
    // Face index, local corner
    corners: Vec<(usize, usize)>,
}

impl Ring {
    fn mask(&self, s: &Surface, i: usize, centers: Option<&[Row]>) -> Row {
        if self.neighbors.is_empty() {
            return s.rows[i].clone();
        }
        let refinement = centers.is_some();
        if let &[a, b] = self.boundary.as_slice() {
            let w = if refinement { 0.125 } else { 1. / 6. };
            return blend([(2_f64.mul_add(-w, 1.), &s.rows[i]), (w, &s.rows[a]), (w, &s.rows[b])]);
        }
        let n = self.neighbors.len() as f64;
        let (p, e, f) = if refinement {
            ((n - 2.) / n, 1. / (n * n), 1. / (n * n))
        } else {
            (n / (n + 5.), 4. / (n * (n + 5.)), 1. / (n * (n + 5.)))
        };
        let around = self.neighbors.iter().map(|&j| (e, &s.rows[j]));
        let across = self.corners.iter().map(|&(face, k)| {
            (
                f,
                centers.map_or_else(|| &s.rows[s.faces[face][(k + 2) % 4]], |c| &c[face]),
            )
        });
        blend(std::iter::once((p, &s.rows[i])).chain(around).chain(across))
    }

    fn limit(&self, s: &Surface, i: usize) -> Row {
        self.mask(s, i, None)
    }
}

struct Topology {
    rings: Vec<Ring>,
    edges: BTreeMap<Edge, Vec<usize>>,
}

impl Topology {
    fn new(s: &Surface) -> Result<Self, String> {
        let mut rings: Vec<Ring> = (0..s.rows.len()).map(|_| Ring::default()).collect();
        let mut edges: BTreeMap<_, Vec<_>> = BTreeMap::new();
        for (id, face) in s.faces.iter().enumerate() {
            for (k, &a) in face.iter().enumerate() {
                let b = face[(k + 1) % face.len()];
                rings[a].corners.push((id, k));
                edges.entry(edge_key(a, b)).or_default().push(id);
            }
        }
        for (&(a, b), ids) in &edges {
            if ids.len() > 2 {
                return Err(format!("non-manifold edge {a}-{b} has {} incident polygons", ids.len()));
            }
            for (i, j) in [(a, b), (b, a)] {
                rings[i].neighbors.push(j);
                if ids.len() == 1 {
                    rings[i].boundary.push(j);
                }
            }
        }
        if let Some(edge) = s.sharp.edges.keys().find(|e| !edges.contains_key(e)) {
            return Err(format!("crease on missing edge {edge:?}"));
        }
        Ok(Self { rings, edges })
    }

    /// Where a line that comes from `a` goes on beyond `b`: straight across a point with four edges, or along the border.
    fn next(&self, a: usize, b: usize) -> Option<usize> {
        let ring = &self.rings[b];
        let faces = &self.edges[&edge_key(a, b)];
        if faces.len() == 1 {
            let along = ring.boundary.iter().copied().find(|&c| c != a);
            return along.filter(|_| ring.neighbors.len() == 3);
        }
        let across = |c: &usize| self.edges[&edge_key(b, *c)].iter().all(|f| !faces.contains(f));
        let regular = ring.boundary.is_empty() && ring.neighbors.len() == 4;
        ring.neighbors.iter().copied().find(across).filter(|_| regular)
    }

    fn check_fans(&self, s: &Surface, first: &[usize]) -> Result<(), String> {
        for (i, ring) in self.rings.iter().enumerate() {
            if ring.neighbors.is_empty() {
                continue;
            }
            let mut link = BTreeMap::new();
            let bad = || format!("vertex {} needs a single consistently wound polygon fan", first[i]);
            for &(id, k) in &ring.corners {
                let face = &s.faces[id];
                let n = face.len();
                if link.insert(face[(k + n - 1) % n], face[(k + 1) % n]).is_some() {
                    return Err(bad());
                }
            }
            let mut cur = match ring.boundary.as_slice() {
                [] if ring.neighbors.len() >= 3 => ring.neighbors[0],
                [a, b] => {
                    if link.contains_key(a) {
                        *a
                    } else {
                        *b
                    }
                }
                _ => return Err(bad()),
            };
            while let Some(next) = link.remove(&cur) {
                cur = next;
            }
            if !link.is_empty() {
                return Err(bad());
            }
        }
        Ok(())
    }
}

#[derive(Clone)]
struct Surface {
    sharp: Sharpness,
    // Bilinear (unsmoothed) weights locate each sample in its original face.
    linear: Vec<Row>,
    rows: Vec<Row>,
    faces: Vec<Vec<usize>>,
    parents: Vec<usize>,
    chains: Vec<Vec<usize>>,
}

impl Surface {
    fn limit(&self, n: usize) -> Result<Vec<Row>, String> {
        Ok(Topology::new(self)?
            .rings
            .iter()
            .take(n)
            .enumerate()
            .map(|(i, r)| r.limit(self, i))
            .collect())
    }

    fn triangles(&self) -> Result<Vec<[u32; 3]>, String> {
        let mut indices = Vec::with_capacity(self.faces.len() * 2);
        for face in &self.faces {
            let at = |j: usize| u32::try_from(face[j]).map_err(|e| e.to_string());
            let [a, b, c, d] = [at(0)?, at(1)?, at(2)?, at(3)?];
            indices.extend([[a, b, c], [a, c, d]]);
        }
        Ok(indices)
    }

    fn refine(&mut self, t: &Topology) -> Result<(), String> {
        let centers: Vec<_> = self
            .faces
            .iter()
            .map(|face| blend(face.iter().map(|&i| (1. / face.len() as f64, &self.rows[i]))))
            .collect();
        let mut next: Vec<_> = t
            .rings
            .iter()
            .enumerate()
            .map(|(i, r)| r.sharpen(self, i, r.mask(self, i, Some(&centers))))
            .collect();
        let center = next.len();
        next.extend(centers);
        if !self.linear.is_empty() {
            for face in &self.faces {
                self.linear
                    .push(blend(face.iter().map(|&i| (1. / face.len() as f64, &self.linear[i]))));
            }
        }
        let mut mids = BTreeMap::new();
        for (&(a, b), ids) in &t.edges {
            let mid = if let &[u, v] = ids.as_slice() {
                let w = self.sharp.edge((a, b));
                let vertex = (1. + w) * 0.25;
                let face = (1. - w) * 0.25;
                blend([
                    (vertex, &self.rows[a]),
                    (vertex, &self.rows[b]),
                    (face, &next[center + u]),
                    (face, &next[center + v]),
                ])
            } else {
                blend([(0.5, &self.rows[a]), (0.5, &self.rows[b])])
            };
            if !self.linear.is_empty() {
                self.linear
                    .push(blend([(0.5, &self.linear[a]), (0.5, &self.linear[b])]));
            }
            mids.insert((a, b), next.len());
            next.push(mid);
        }
        self.sharp.decay(&mids);
        for chain in &mut self.chains {
            let mut refined = vec![chain[0]];
            for pair in chain.windows(2) {
                let mid = mids
                    .get(&edge_key(pair[0], pair[1]))
                    .ok_or_else(|| format!("curve must follow cage edges, missing edge {pair:?}"))?;
                refined.extend([*mid, pair[1]]);
            }
            *chain = refined;
        }
        let mut faces = Vec::new();
        let mut parents = Vec::new();
        for (id, face) in self.faces.iter().enumerate() {
            let n = face.len();
            for (k, &a) in face.iter().enumerate() {
                let mid = |j| mids[&edge_key(a, face[j % n])];
                faces.push(vec![a, mid(k + 1), center + id, mid(k + n - 1)]);
                parents.push(self.parents[id]);
            }
        }
        self.rows = next;
        self.faces = faces;
        self.parents = parents;
        Ok(())
    }

    fn positions(&self, values: &[DVec3]) -> Vec<DVec3> {
        self.rows.iter().map(|r| apply(r, values)).collect()
    }

    /// Unit normals with its points at these `positions`.
    fn normals(&self, positions: &[DVec3]) -> Vec<DVec3> {
        let mut out = vec![DVec3::ZERO; positions.len()];
        for f in &self.faces {
            let n = (positions[f[2]] - positions[f[0]]).cross(positions[f[3]] - positions[f[1]]);
            for &i in f {
                out[i] += n;
            }
        }
        out.into_iter().map(DVec3::normalize_or_zero).collect()
    }
}

/// Join corresponding points on consecutive rows. Closed rows are loops,
/// without a duplicate seam column. Columns cross rows to face outward.
pub fn cage(points: &[[f32; 3]], columns: usize, closed: bool) -> Result<Mesh, String> {
    grid(points, columns, closed, false)
}

/// Local indices, row major.
fn quads(columns: usize, rows: usize, closed: bool, wrap_rows: bool) -> impl Iterator<Item = [usize; 4]> {
    (0..rows.saturating_sub(usize::from(!wrap_rows))).flat_map(move |r| {
        (0..columns.saturating_sub(usize::from(!closed))).map(move |i| {
            let j = (i + 1) % columns;
            let a = r * columns;
            let b = ((r + 1) % rows) * columns;
            [a + i, a + j, b + j, b + i]
        })
    })
}

fn grid(points: &[[f32; 3]], columns: usize, closed: bool, wrap_rows: bool) -> Result<Mesh, String> {
    if columns < if closed { 3 } else { 2 }
        || !points.len().is_multiple_of(columns)
        || points.len() / columns < 2 + usize::from(wrap_rows)
    {
        return Err("give at least two rows of equal width, with >=2 columns (>=3 for closed loops)".into());
    }
    if points.iter().flatten().any(|x| !x.is_finite()) {
        return Err("cage rows must contain finite points".into());
    }
    u32::try_from(points.len()).map_err(|e| e.to_string())?;
    let mut triangles = Vec::new();
    for face in quads(columns, points.len() / columns, closed, wrap_rows) {
        let [a, b, c, d] = face.map(|i| u32::try_from(i).expect("checked grid size"));
        triangles.extend([[a, b, c], [a, c, d]]);
    }
    Ok(Mesh {
        positions: points.to_vec().into(),
        polygon_sizes: Some(vec![4; triangles.len() / 2].into()),
        indices: triangles.into(),
        ..Mesh::default()
    })
}

pub const LEVEL_KEY: &str = "subd_level";

pub fn set_level(mesh: &mut Mesh, level: u32) -> Result<(), String> {
    if level == 0 {
        return Err("subdivision level must be positive".into());
    }
    mesh.attributes.insert(
        LEVEL_KEY.into(),
        Attribute {
            level: Level::Part,
            carry: Carry::Majority,
            width: 1,
            edges: None,
            values: Values::I32(vec![i32::try_from(level).map_err(|e| e.to_string())?].into()),
        },
    );
    Ok(())
}

pub fn saved_level(mesh: &Mesh) -> Result<Option<u32>, String> {
    let Some(attr) = mesh.attributes.get(LEVEL_KEY) else {
        return Ok(None);
    };
    if let (Level::Part, Carry::Majority, Values::I32(values)) = (attr.level, attr.carry, &attr.values)
        && let &[n] = &values[..]
        && n > 0
    {
        return Ok(u32::try_from(n).ok());
    }
    Err("subd_level is reserved for one positive part-level i32 with majority carry".into())
}
