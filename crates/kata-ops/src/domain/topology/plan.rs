use glam::Vec3;
use kata_kernel::resample::{Placement, Stencil, resample};
use kata_lib::subd::crease;
use kata_model::{Mesh, Polygon, Values, element_id};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

pub type Edge = [u32; 2];
pub type Key = [u64; 2];

pub fn sides(row: &[u32]) -> impl Iterator<Item = Edge> {
    row.iter()
        .copied()
        .zip(row.iter().copied().cycle().skip(1))
        .map(Into::into)
}

pub struct Plan<'a> {
    pub old: &'a Mesh,
    pub faces: Vec<Polygon>,
    pub ids: Vec<u64>,
    pub positions: Vec<[f32; 3]>,
    pub around: BTreeMap<Key, Vec<usize>>,
    pub step: u64,
    pub details: Value,
    pub region: Option<String>,
    removed: BTreeSet<usize>,
    added: Vec<(Vec<u32>, Vec<u32>)>,
    pub(super) rows: Vec<Vec<(u32, f32)>>,
    pub(super) row: Vec<u32>,
}

impl<'a> Plan<'a> {
    pub fn new(old: &'a Mesh, name: &str) -> Self {
        let faces = old.polygons();
        let mut plan = Self {
            old,
            faces,
            ids: old.point_keys().into_owned(),
            positions: old.positions.to_vec(),
            around: BTreeMap::new(),
            step: element_id(&name.bytes().map(u64::from).collect::<Vec<_>>()),
            removed: BTreeSet::new(),
            added: Vec::new(),
            row: Vec::new(),
            rows: (0..).take(old.positions.len()).map(|i| vec![(i, 1.)]).collect(),
            details: json!({}),
            region: None,
        };
        for (i, poly) in plan.faces.iter().enumerate() {
            for edge in sides(&poly.corners) {
                let key = plan.key(edge);
                plan.around.entry(key).or_default().push(i);
            }
        }
        plan
    }

    pub fn key(&self, edge: Edge) -> Key {
        let mut key = edge.map(|i| self.ids[i as usize]);
        key.sort_unstable();
        key
    }

    pub fn incident(&self, edge: Edge) -> Result<&[usize], String> {
        if edge.iter().all(|&i| (i as usize) < self.old.positions.len())
            && let Some(fs) = self.around.get(&self.key(edge))
        {
            return Ok(fs);
        }
        Err(format!("missing cage edge {edge:?}"))
    }

    pub fn point(&mut self, weights: Vec<(u32, f32)>, id: u64, p: [f32; 3]) -> u32 {
        let i = self.rows.len() as u32;
        self.positions.push(p);
        self.ids.push(id);
        self.rows.push(weights);
        i
    }

    pub fn split(&mut self, [a, b]: Edge, t: f32, ordinal: u64) -> u32 {
        let (a, b, t) = if self.ids[a as usize] < self.ids[b as usize] {
            (a, b, t)
        } else {
            (b, a, 1. - t)
        };
        let [u, v] = self.key([a, b]);
        let p = Vec3::from(self.positions[a as usize]).lerp(self.positions[b as usize].into(), t);
        self.point(
            vec![(a, 1. - t), (b, t)],
            element_id(&[self.step, u, v, ordinal]),
            p.to_array(),
        )
    }

    pub fn remove(&mut self, i: usize) -> Result<(), String> {
        if !self.removed.insert(i) {
            return Err(format!("strips overlap at polygon {i}"));
        }
        Ok(())
    }

    pub fn add(&mut self, corners: Vec<u32>, parents: &[usize]) {
        let from: Vec<_> = parents
            .iter()
            .flat_map(|&i| self.faces[i].triangles.clone())
            .map(|i| i as u32)
            .collect();
        let n = corners.len() - 2;
        let sources = (0..n).map(|i| from[i * from.len() / n]).collect();
        self.added.push((corners, sources));
    }

    pub fn finish(mut self) -> Result<(Mesh, Value), String> {
        let old_ids = self.old.face_keys();
        let mut polys = Vec::new();
        let mut ids = Vec::new();
        let mut unused = BTreeSet::new();
        for (i, f) in self.faces.into_iter().enumerate() {
            if self.removed.contains(&i) {
                unused.extend(f.corners);
            } else {
                polys.push((f.corners, f.triangles.map(|t| t as u32).collect::<Vec<_>>()));
                ids.push(old_ids[i]);
            }
        }
        let first = polys.iter().map(|p| p.1.len()).sum::<usize>();
        for (corners, _) in &self.added {
            let key: Vec<_> = std::iter::once(self.step)
                .chain(corners.iter().map(|&i| self.ids[i as usize]))
                .collect();
            ids.push(element_id(&key));
        }
        polys.extend(self.added);
        for (f, _) in &polys {
            for i in f {
                unused.remove(i);
            }
        }
        let mut remap = vec![None; self.rows.len()];
        let mut rows = Vec::new();
        let mut positions = Vec::new();
        let mut point_ids = Vec::new();
        for (i, row) in self.rows.into_iter().enumerate() {
            if !unused.contains(&(i as u32)) {
                remap[i] = Some(rows.len() as u32);
                rows.push(row);
                positions.push(self.positions[i]);
                point_ids.push(self.ids[i]);
            }
        }
        let mut triangles = Vec::new();
        let mut sizes = Vec::new();
        let mut parents = Vec::new();
        for (corners, from) in polys {
            sizes.push(corners.len() as u32);
            for k in 1..corners.len() - 1 {
                triangles
                    .push([corners[0], corners[k], corners[k + 1]].map(|i| remap[i as usize].expect("used corner")));
                parents.push(Some(from[k - 1]));
            }
        }
        let stencil = Stencil {
            step: self.step,
            placement: Some(Placement {
                point_ids: point_ids.into(),
                positions: positions.into(),
            }),
            rows,
            indices: triangles.into(),
            parents,
            polygon_sizes: Some(sizes.into()),
            ..Stencil::default()
        };
        let sampled = resample(self.old, &stencil)?;
        let mut mesh = sampled.mesh;
        mesh.face_ids = Some(ids.into());
        if let Some(name) = self.region {
            if self.old.regions.contains_key(&name) {
                return Err(format!("choose a new region instead of {name}"));
            }
            for region in mesh.regions.values_mut() {
                *region = region.iter().copied().filter(|&i| (i as usize) < first).collect();
            }
            mesh.regions
                .insert(name, (first as u32..mesh.indices.len() as u32).collect());
        }
        let old_count = self.old.positions.len();
        let kept = remap[..old_count].iter().flatten().count();
        clear_new_corners(&mut mesh, kept);
        mesh.normals = Some(kata_lib::mesh::vertex_normals(&mesh.positions, &mesh.indices));
        if !self.row.is_empty() {
            self.details["row"] = json!(self.row.iter().map(|&i| remap[i as usize]).collect::<Vec<_>>());
        }
        self.details["remap"] = json!(&remap[..old_count]);
        self.details["new_vertices"] = json!((kept..mesh.positions.len()).collect::<Vec<_>>());
        self.details["omitted_attributes"] = json!(sampled.dropped);
        Ok((mesh, self.details))
    }
}

fn clear_new_corners(mesh: &mut Mesh, kept: usize) {
    if let Some(attr) = mesh.attributes.get_mut(crease::CORNER_KEY)
        && let Values::F32(values) = &mut attr.values
    {
        *values = values
            .iter()
            .take(kept)
            .copied()
            .chain(std::iter::repeat_n(0., mesh.positions.len() - kept))
            .collect();
    }
}
