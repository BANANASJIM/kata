//! A single limit point can have a different UV on each side of a seam.
//! Duplicate only the output rows whose polygon corners actually differ.
use kata_model::{Column, Mesh};
use serde_json::{Value, json};
use std::collections::BTreeMap;

use super::{Cage, Surface, float};

type Sources = Vec<(u32, f32)>;

pub struct Basis {
    pub level: u32,
    pub parents: Vec<usize>,
    controls: Vec<usize>,
    columns: Vec<usize>,
    samples: Vec<usize>,
    rows: Vec<super::Row>,
}

impl Basis {
    pub fn edge_anchor(&self, view: &Mesh, samples: [usize; 2], fraction: f64) -> Result<kata_model::Anchor, String> {
        for (face, tri) in (0u32..).zip(view.indices.iter()) {
            let ids = tri.map(|v| self.samples[v as usize]);
            if samples.iter().all(|id| ids.contains(id)) {
                let [a, b, _] = float(glam::DVec3::new(1. - fraction, fraction, 0.));
                return Ok(kata_model::Anchor {
                    face,
                    barycentric: ids.map(|id| {
                        if id == samples[0] {
                            a
                        } else if id == samples[1] {
                            b
                        } else {
                            0.
                        }
                    }),
                });
            }
        }
        Err("no evaluated edge between curve samples".into())
    }

    #[must_use]
    pub fn info(&self, derivatives: bool) -> Value {
        let mut info = json!({"level":self.level,"parents":self.parents,"controls":self.controls,"columns":self.columns,"samples":self.samples});
        if derivatives {
            info["jacobian"] = self.jacobian(self.samples.iter().copied());
        }
        info
    }

    /// One row per geometric point, in first occurrence order on both meshes.
    #[must_use]
    pub fn point_info(&self, cage: &Mesh, derivatives: bool) -> Value {
        let points = cage.point_keys();
        let faces = cage.face_keys();
        let controls: Vec<_> = self.controls.iter().map(|&i| points[i]).collect();
        let parents: Vec<_> = self.parents.iter().map(|&i| faces[i]).collect();
        let mut info = json!({"level":self.level,"parents":parents,"controls":controls});
        if derivatives {
            info["jacobian"] = self.jacobian(0..self.rows.len());
        }
        info
    }

    fn jacobian(&self, samples: impl Iterator<Item = usize>) -> Value {
        let mut offsets = vec![0];
        let mut indices = Vec::new();
        let mut weights = Vec::new();
        for sample in samples {
            for &(col, w) in &self.rows[sample] {
                indices.push(col);
                weights.push(w);
            }
            offsets.push(indices.len());
        }
        json!({"offsets":offsets,"indices":indices,"weights":weights})
    }

    /// Combine corner rows before mapping seam copies to their shared control.
    #[must_use]
    pub fn support(&self, vertices: [u32; 3], weights: [f32; 3]) -> Vec<(usize, f64)> {
        let rows = vertices
            .into_iter()
            .zip(weights)
            .map(|(v, w)| (f64::from(w), &self.rows[self.samples[v as usize]]));
        let mut support: Vec<_> = super::blend(rows)
            .into_iter()
            .filter(|&(_, w)| w != 0.)
            .map(|(i, w)| (self.controls[i], w))
            .collect();
        support.sort_by(|a, b| b.1.total_cmp(&a.1));
        support
    }
}

pub struct Evaluation {
    pub basis: Basis,
    pub positions: Column<[f32; 3]>,
    pub rows: Vec<Sources>,
    pub corners: Vec<Sources>,
    pub indices: Column<[u32; 3]>,
    pub parents: Vec<Option<u32>>,
    pub regions: BTreeMap<String, Column<u32>>,
}

#[allow(clippy::cast_possible_truncation)]
fn sources(row: &[(usize, f64)], first: &[usize]) -> Result<Sources, String> {
    row.iter()
        .map(|&(i, w)| Ok((u32::try_from(first[i]).map_err(|e| e.to_string())?, w as f32)))
        .collect()
}

struct Layout {
    samples: Vec<usize>,
    corners: Vec<Sources>,
    indices: Vec<[u32; 3]>,
    parents: Vec<Option<u32>>,
}

impl Layout {
    fn new(mesh: &Mesh, cage: &Cage, surface: &Surface) -> Result<Self, String> {
        let polygons = mesh.polygons();
        let mut indices = surface.triangles()?;
        let mut samples: Vec<_> = (0..surface.rows.len()).collect();
        let mut corners = surface
            .linear
            .iter()
            .map(|r| sources(r, &cage.first))
            .collect::<Result<Vec<_>, _>>()?;
        let mut copies = BTreeMap::new();
        let mut seen = vec![false; samples.len()];
        let mut parents = Vec::with_capacity(indices.len());
        for (face, pair) in surface.parents.iter().zip(indices.as_chunks_mut::<2>().0) {
            let poly = &polygons[*face];
            let parent = u32::try_from(poly.triangles.start).map_err(|e| e.to_string())?;
            parents.extend([Some(parent); 2]);
            if cage.first.len() == cage.column.len() {
                continue;
            }
            for id in pair.iter_mut().flatten() {
                let sample = *id as usize;
                let local: Vec<u32> = surface.linear[sample]
                    .iter()
                    .map(|&(control, _)| {
                        let k = cage.faces[*face]
                            .iter()
                            .position(|&i| i == control)
                            .expect("linear support belongs to parent");
                        poly.corners[k]
                    })
                    .collect();
                if let Some(&copy) = copies.get(&(sample, local.clone())) {
                    *id = copy;
                    continue;
                }
                let row = local.iter().zip(&corners[sample]).map(|(&v, &(_, w))| (v, w)).collect();
                if seen[sample] {
                    *id = u32::try_from(samples.len()).map_err(|e| e.to_string())?;
                    samples.push(sample);
                    corners.push(row);
                } else {
                    seen[sample] = true;
                    corners[sample] = row;
                }
                copies.insert((sample, local), *id);
            }
        }
        Ok(Self {
            samples,
            corners,
            indices,
            parents,
        })
    }
}

pub fn evaluate(mesh: &Mesh, level: u32) -> Result<Evaluation, String> {
    let cage = Cage::new(mesh)?;
    for (key, m) in &mesh.morphs {
        if cage
            .column
            .iter()
            .enumerate()
            .any(|(v, &i)| super::double(m.positions[cage.first[i]]) != super::double(m.positions[v]))
        {
            return Err(format!("morph {key} splits a geometric point, align seam deltas first"));
        }
    }
    let surface = cage.surface(level, vec![], true)?;
    let layout = Layout::new(mesh, &cage, &surface)?;
    let positions = surface.positions(&cage.positions);
    let regions = cage
        .regions
        .iter()
        .map(|(key, ids)| {
            let selected = (0_u32..)
                .zip(&surface.parents)
                .filter(|(_, p)| ids.contains(p))
                .flat_map(|(i, _)| [2 * i, 2 * i + 1])
                .collect();
            (key.clone(), selected)
        })
        .collect();
    Ok(Evaluation {
        positions: layout.samples.iter().map(|&i| float(positions[i])).collect(),
        rows: layout
            .samples
            .iter()
            .map(|&i| sources(&surface.rows[i], &cage.first))
            .collect::<Result<_, _>>()?,
        basis: Basis {
            level,
            parents: surface.parents,
            controls: cage.first,
            columns: cage.column,
            samples: layout.samples,
            rows: surface.rows,
        },
        corners: layout.corners,
        indices: layout.indices.into(),
        parents: layout.parents,
        regions,
    })
}

/// One row per geometric sample, independent of corner attributes.
pub struct Sampling {
    pub controls: Vec<glam::DVec3>,
    pub columns: Vec<usize>,
    pub rows: Vec<Vec<(usize, f64)>>,
    pub triangles: Vec<[usize; 3]>,
}

pub fn sampling(mesh: &Mesh, level: u32) -> Result<Sampling, String> {
    let cage = Cage::new(mesh)?;
    let (rows, triangles) = if level == 0 {
        let rows = (0..cage.first.len()).map(|i| vec![(i, 1.)]).collect();
        let triangles = mesh
            .indices
            .iter()
            .map(|f| f.map(|i| cage.column[i as usize]))
            .collect();
        (rows, triangles)
    } else {
        let surface = cage.surface(level, Vec::new(), false)?;
        let triangles = surface
            .triangles()?
            .into_iter()
            .map(|f| f.map(|i| i as usize))
            .collect();
        (surface.rows, triangles)
    };
    Ok(Sampling {
        controls: cage.positions,
        columns: cage.column,
        rows,
        triangles,
    })
}
