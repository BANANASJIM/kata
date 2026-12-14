//! Independent area samples catch missing surface even when every fitted
//! sample touches the target. These observations never enter the solve.
use glam::DVec3;
use kata_model::{Mesh, element_id};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{Cage, Surface, blend, double, float};
use crate::project::Projector;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Coverage {
    samples: u32,
    region: Option<String>,
}

fn corners(mesh: &Mesh, face: usize) -> [DVec3; 3] {
    mesh.indices[face].map(|i| double(mesh.positions[i as usize]))
}

impl Coverage {
    fn points(&self, target: &Mesh) -> Result<Vec<(usize, [f32; 3])>, String> {
        if self.samples == 0 {
            return Err("coverage needs a positive sample count".into());
        }
        let ids = match &self.region {
            Some(name) => target
                .regions
                .get(name)
                .ok_or_else(|| format!("no coverage region {name}"))?
                .iter()
                .map(|&i| i as usize)
                .collect(),
            None => (0..target.indices.len()).collect::<Vec<_>>(),
        };
        let mut total = 0.;
        let mut ends = Vec::new();
        for &i in &ids {
            let [a, b, c] = corners(target, i);
            total += (b - a).cross(c - a).length();
            ends.push(total);
        }
        if total <= 0. {
            return Err("coverage requires target triangles of positive area".into());
        }
        let uniform = |i: u32, k: u64| {
            let hash = element_id(&[u64::from(i), k]);
            ((hash >> 12) as f64 + 0.5) / 4_503_599_627_370_496.
        };
        Ok((0..self.samples)
            .map(|i| {
                let area = (f64::from(i) + 0.5) / f64::from(self.samples) * total;
                let face = ids[ends.partition_point(|&v| v <= area).min(ids.len() - 1)];
                let [a, b, c] = corners(target, face);
                (face, float(a.lerp(b.lerp(c, uniform(i, 0)), uniform(i, 1).sqrt())))
            })
            .collect())
    }

    pub(super) fn audit(&self, target: &Mesh, cage: &Cage, surface: &Surface, x: &[DVec3]) -> Result<Value, String> {
        let points = self.points(target)?;
        let view = Mesh {
            positions: surface.positions(x).into_iter().map(float).collect(),
            indices: surface.triangles()?.into(),
            ..Mesh::default()
        };
        let projector = Projector::new(&view, None)?;
        let mut distances: Vec<_> = points
            .par_iter()
            .enumerate()
            .map(|(i, &(_, p))| (projector.closest(p).distance, i))
            .collect();
        distances.sort_by(|a, b| a.0.total_cmp(&b.0));
        let n = distances.len();
        let (max, i) = distances[n - 1];
        let (id, point) = points[i];
        let hit = projector.closest(point);
        let tri = hit.anchor.face as usize;
        let parent = surface.parents[tri / 2];
        let row = blend(
            view.indices[tri]
                .into_iter()
                .zip(hit.anchor.barycentric)
                .map(|(s, w)| (f64::from(w), &surface.rows[s as usize])),
        );
        let controls: Vec<_> = row
            .iter()
            .map(|&(j, w)| (cage.first[j], cage.point_ids[j], w))
            .collect();
        Ok(json!({
            "count":n,"target_region":self.region,"mean_m":distances.iter().map(|r|f64::from(r.0)).sum::<f64>()/n as f64,
            "p99_m":distances[(99*n).div_ceil(100)-1].0,"p95_m":distances[(95*n).div_ceil(100)-1].0,"max_m":max,
            "worst":{"target_triangle":id,"at_m":point,"surface_m":hit.point,"polygon":parent,
                "face_id":cage.face_ids[parent],"controls":controls}
        }))
    }
}
