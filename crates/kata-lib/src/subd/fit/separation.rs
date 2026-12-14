use glam::DVec3;
use kata_model::Mesh;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeSet;

use super::{Goal, Projector, double, float};

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Separation {
    region: String,
    clearance_m: f64,
    passes: usize,
}

impl Goal<'_> {
    pub(super) fn separate(&self, mesh: &Mesh, x: &mut [DVec3]) -> Result<Option<Value>, String> {
        let Some(request) = &self.settings.separate else {
            return Ok(None);
        };
        if request.clearance_m < 0. || request.passes == 0 {
            return Err("separate needs nonnegative clearance_m and positive passes".into());
        }
        let faces = self
            .cage
            .regions
            .get(&request.region)
            .ok_or("unknown separate region")?;
        let mut layer = BTreeSet::<usize>::new();
        let mut rest = BTreeSet::<usize>::new();
        let mut triangles = Vec::new();
        for (i, f) in mesh.polygons().iter().enumerate() {
            if faces.contains(&i) {
                layer.extend(&self.cage.faces[i]);
            } else {
                rest.extend(&self.cage.faces[i]);
                triangles.extend_from_slice(&mesh.indices[f.triangles.clone()]);
            }
        }
        if layer.is_empty() || triangles.is_empty() || !layer.is_disjoint(&rest) {
            return Err("separate needs a nonempty detached layer and a base".into());
        }
        let base = Mesh {
            positions: self.cage.column.iter().map(|&i| float(x[i])).collect(),
            indices: triangles.into(),
            ..Mesh::default()
        };
        let projector = Projector::new(&base, None)?;
        let mut max = 0_f64;
        for &i in &layer {
            let start = x[i];
            for _ in 0..request.passes {
                let (hit, n) = projector.oriented(float(x[i]));
                let normal = n.ok_or("degenerate clearance triangle")?.as_dvec3();
                let gap = normal.dot(x[i] - double(hit.point));
                if gap >= request.clearance_m {
                    break;
                }
                let dir = self.free[i] * normal;
                if dir.length_squared() == 0. {
                    break;
                }
                x[i] += dir * ((request.clearance_m - gap) / dir.length_squared());
            }
            max = max.max(start.distance(x[i]));
        }
        Ok(Some(json!({"region":request.region,"max_move_m":max})))
    }
}
