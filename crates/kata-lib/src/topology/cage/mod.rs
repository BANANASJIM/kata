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
mod trace;
use kata_model::{Mesh, Polygon};
use plan::{Edge, Plan};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Default, Deserialize, Serialize)]
pub struct Cage {
    positions: Vec<[f32; 3]>,
    point_ids: Vec<u64>,
    corner_points: Vec<u32>,
    #[serde(skip_serializing)]
    corner_groups: Vec<u32>,
    face_sizes: Vec<u32>,
    face_ids: Vec<u64>,
    #[serde(default, skip_serializing)]
    pub(super) face_regions: BTreeMap<String, Vec<bool>>,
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
    fn parse_mesh(&self) -> Result<Mesh, String> {
        if self.point_ids.len() != self.positions.len() {
            return Err("point_ids and positions must have the same length".into());
        }
        if self.face_ids.len() != self.face_sizes.len() {
            return Err("face_ids and face_sizes must have the same length".into());
        }
        if self.point_ids.iter().collect::<BTreeSet<_>>().len() != self.point_ids.len() {
            return Err("cage points need unique stable IDs".into());
        }
        if !self.positions.iter().flatten().all(|v| v.is_finite()) {
            return Err("cage positions must be finite".into());
        }
        let mut indices = Vec::new();
        let mut rest = self.corner_points.as_slice();
        for (face_idx, &size) in self.face_sizes.iter().enumerate() {
            if size < 3 || size as usize > rest.len() {
                return Err("invalid polygon size".into());
            }
            let (face, tail) = rest.split_at(size as usize);
            rest = tail;
            if face.iter().any(|&v| v as usize >= self.positions.len()) {
                return Err(format!("polygon {face_idx} references an unknown point"));
            }
            if face.iter().collect::<BTreeSet<_>>().len() != face.len() {
                return Err(format!("polygon {face_idx} repeats a control point"));
            }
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
        mesh.validate()?;
        Ok(mesh)
    }

    fn validated(&self) -> Result<Vec<Polygon>, String> {
        let mesh = self.parse_mesh()?;
        crate::subd::validate_cage(&mesh)?;
        Ok(mesh.polygons())
    }

    pub fn validate(&self) -> Result<(), String> {
        self.validated().map(drop)
    }

    pub fn metrics(&self) -> Result<Value, String> {
        let mesh = self.parse_mesh()?;
        Ok(inspect::metrics(&Plan::new(self, mesh.polygons(), "")))
    }

    pub fn trace(&self, edge: Edge, mode: &str) -> Result<Value, String> {
        let mesh = self.parse_mesh()?;
        trace::trace_loop(&Plan::new(self, mesh.polygons(), ""), edge, mode)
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

#[cfg(test)]
mod tests {
    use super::*;

    fn grid_cage(n: usize) -> Cage {
        let mut positions = Vec::new();
        let mut point_ids = Vec::new();
        for y in 0..n {
            for x in 0..n {
                positions.push([x as f32, y as f32, 0.0]);
                point_ids.push((100 + y * n + x) as u64);
            }
        }
        let mut corner_points = Vec::new();
        let mut face_sizes = Vec::new();
        let mut face_ids = Vec::new();
        for y in 0..(n - 1) {
            for x in 0..(n - 1) {
                let i = (y * n + x) as u32;
                corner_points.extend([i, i + 1, i + n as u32 + 1, i + n as u32]);
                face_sizes.push(4);
                face_ids.push((700 + y * (n - 1) + x) as u64);
            }
        }
        let corner_groups = corner_points.clone();
        Cage {
            positions,
            point_ids,
            corner_points,
            corner_groups,
            face_sizes,
            face_ids,
            face_regions: BTreeMap::new(),
        }
    }

    #[test]
    fn metrics_reports_defects_without_throwing() {
        let mut cage = grid_cage(3);
        let ok = cage.metrics().expect("valid grid metrics");
        assert_eq!(ok["valid"], true);
        assert_eq!(ok["quad_count"], 4);
        assert_eq!(ok["tri_count"], 0);
        assert_eq!(ok["ngon_count"], 0);
        assert_eq!(ok["max_valence"], 4);

        // Flip one face and verify metrics does not throw.
        cage.corner_points[12..16].reverse();
        let flipped = cage.metrics().expect("flipped metrics");
        assert_eq!(flipped["valid"], false);
        assert_eq!(flipped["flipped_faces"], serde_json::json!([703]));
        assert_eq!(flipped["non_manifold_edges"], serde_json::json!([]));
    }

    #[test]
    fn trace_loop_and_ring_on_grid() {
        let cage = grid_cage(4);
        let loop_res = cage.trace([5, 6], "loop").expect("trace loop");
        assert_eq!(loop_res["closed"], false);
        assert_eq!(loop_res["point_ids"], serde_json::json!([104, 105, 106, 107]));

        let ring_res = cage.trace([1, 5], "ring").expect("trace ring");
        assert_eq!(ring_res["closed"], false);
        assert_eq!(ring_res["face_ids"].as_array().expect("faces").len(), 3);
        assert_eq!(ring_res["edges"].as_array().expect("edges").len(), 4);

        assert!(cage.trace([0, 5], "loop").is_err());
        assert!(cage.trace([0, 1], "bad").is_err());
    }
}
