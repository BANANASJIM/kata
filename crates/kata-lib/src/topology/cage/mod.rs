#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::many_single_char_names
)]
mod bridge;
pub mod guide;
mod inspect;
mod plan;
mod rotate;
mod row;
mod strip;
use kata_model::{Mesh, Polygon};
use plan::{Edge, Plan};
use serde::{Deserialize, Serialize};
use serde_json::Value;

#[derive(Default, Deserialize, Serialize)]
pub struct Cage {
    positions: Vec<[f32; 3]>,
    point_ids: Vec<u64>,
    corner_points: Vec<u32>,
    #[serde(skip_serializing)]
    corner_groups: Vec<u32>,
    face_sizes: Vec<u32>,
    face_ids: Vec<u64>,
}

#[derive(Serialize)]
struct Sources {
    offsets: Vec<usize>,
    indices: Vec<u32>,
    weights: Vec<f32>,
}

impl Sources {
    fn new(rows: Vec<Vec<(u32, f32)>>) -> Self {
        let mut offsets = vec![0];
        let mut indices = Vec::new();
        let mut weights = Vec::new();
        for row in rows {
            for (i, w) in row {
                indices.push(i);
                weights.push(w);
            }
            offsets.push(indices.len());
        }
        Self {
            offsets,
            indices,
            weights,
        }
    }
}

#[derive(Serialize)]
pub struct Stencil {
    #[serde(flatten)]
    cage: Cage,
    point_sources: Sources,
    point_origins: Vec<Vec<u64>>,
    corner_sources: Sources,
    face_parents: Vec<Vec<u32>>,
    new_region: Option<(String, usize)>,
}

fn fan(face: &[u32]) -> impl Iterator<Item = [u32; 3]> {
    face[1..].windows(2).map(|p| [face[0], p[0], p[1]])
}

impl Cage {
    fn validated(&self) -> Result<Vec<Polygon>, String> {
        if self.point_ids.iter().collect::<std::collections::BTreeSet<_>>().len() != self.point_ids.len() {
            return Err("cage points need unique stable IDs".into());
        }
        let mut indices = Vec::new();
        let mut rest = self.corner_points.as_slice();
        for &size in &self.face_sizes {
            if size < 3 || size as usize > rest.len() {
                return Err("invalid polygon size".into());
            }
            let (face, tail) = rest.split_at(size as usize);
            rest = tail;
            indices.extend(fan(face));
        }
        if !rest.is_empty() {
            return Err("extra corners".into());
        }
        let mesh = Mesh {
            positions: self.positions.clone().into(),
            point_ids: Some(self.point_ids.clone().into()),
            indices: indices.into(),
            polygon_sizes: Some(self.face_sizes.clone().into()),
            face_ids: Some(self.face_ids.clone().into()),
            ..Mesh::default()
        };
        crate::subd::validate_cage(&mesh)?;
        Ok(mesh.polygons())
    }

    pub fn validate(&self) -> Result<(), String> {
        self.validated().map(drop)
    }

    pub fn metrics(&self) -> Result<Value, String> {
        Ok(inspect::metrics(&Plan::new(self, self.validated()?, "")))
    }

    pub fn edit(&self, name: &str, params: &Value) -> Result<(Stencil, Value), String> {
        let faces = self.validated()?;
        if self.corner_groups.len() != self.corner_points.len() {
            return Err("need one group per corner".into());
        }
        let action: Action = serde_json::from_value(serde_json::json!({(name):params})).map_err(|e| e.to_string())?;
        let mut p = Plan::new(self, faces, name);
        let before = inspect::metrics(&p);
        match action {
            Action::RingInsert { edge, fraction } => strip::insert(&mut p, &[edge], fraction, &[])?,
            Action::RingRemove { vertices, closed } => strip::remove(&mut p, &vertices, closed)?,
            Action::Resample {
                vertices,
                closed,
                count,
                transition,
                all_quad,
            } => row::resample(&mut p, &vertices, count, closed, transition, all_quad)?,
            Action::Densify { edges, stops } => strip::insert(&mut p, &edges, 0.5, &stops)?,
            Action::Reroute { edge, to } => rotate::reroute(&mut p, edge, to)?,
            Action::PoleMove { pole, toward } => rotate::move_pole(&mut p, pole, toward)?,
            Action::RollIn {
                vertices,
                offsets,
                region,
            } => {
                p.region = region;
                strip::roll(&mut p, &vertices, &offsets)?;
            }
            Action::PatchReplace {
                polygons,
                positions,
                faces,
                all_quad,
            } => bridge::replace(&mut p, &polygons, &positions, &faces, all_quad)?,
            Action::SurfaceLayer {
                polygons,
                offset,
                region,
            } => {
                p.region = Some(region);
                bridge::layer(&mut p, &polygons, offset)?;
            }
            Action::Crease { sharpness } => crate::subd::crease::check(f64::from(sharpness))?,
        }
        let (stencil, mut report) = p.finish()?;
        report["before"] = before;
        report["after"] = stencil.cage.metrics()?;
        Ok((stencil, report))
    }
}

const fn default_true() -> bool {
    true
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case", deny_unknown_fields)]
enum Action {
    RingInsert {
        edge: Edge,
        fraction: f32,
    },
    RingRemove {
        vertices: Vec<u32>,
        closed: bool,
    },
    Resample {
        vertices: Vec<u32>,
        closed: bool,
        count: usize,
        transition: Option<usize>,
        #[serde(default)]
        all_quad: bool,
    },
    Densify {
        edges: Vec<Edge>,
        stops: Vec<usize>,
    },
    Reroute {
        edge: Edge,
        to: u32,
    },
    PoleMove {
        pole: u32,
        toward: u32,
    },
    RollIn {
        vertices: Vec<u32>,
        offsets: Vec<Vec<[f32; 3]>>,
        region: Option<String>,
    },
    PatchReplace {
        polygons: Vec<usize>,
        positions: Vec<[f32; 3]>,
        faces: Vec<Vec<u32>>,
        #[serde(default = "default_true")]
        all_quad: bool,
    },
    SurfaceLayer {
        polygons: Vec<usize>,
        offset: [f32; 3],
        region: String,
    },
    Crease {
        sharpness: f32,
    },
}
