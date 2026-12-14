//! Independent area samples catch missing surface even when every fitted
//! sample touches the target. These observations never enter the solve.
use glam::DVec3;
use kata_model::Mesh;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{Cage, Surface, blend, float};
use crate::project::{Projector, Sample};

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Coverage {
    samples: u32,
    region: Option<String>,
}

impl Coverage {
    fn points(&self, target: &Mesh) -> Result<Vec<Sample>, String> {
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
        crate::project::area_samples(target, &ids, self.samples)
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
            .map(|(i, sample)| (projector.closest(sample.point).distance, i))
            .collect();
        distances.sort_by(|a, b| a.0.total_cmp(&b.0));
        let n = distances.len();
        let (max, i) = distances[n - 1];
        let Sample { face: id, point, .. } = points[i];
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
