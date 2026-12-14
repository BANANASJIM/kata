use glam::DVec3;
use kata_model::Mesh;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeSet;

use super::{Cage, Goal, Projector, double, float};

#[derive(Clone, Deserialize, Serialize)]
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
        let (layer, projector) = request.layer(mesh, self.cage, x)?;
        let mut max = 0_f64;
        for &i in &layer {
            let start = x[i];
            for _ in 0..request.passes {
                let (gap, normal) = clearance(&projector, x[i])?;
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

fn clearance(projector: &Projector, point: DVec3) -> Result<(f64, DVec3), String> {
    let (hit, n) = projector.oriented(float(point));
    let normal = n.ok_or("degenerate clearance triangle")?.as_dvec3();
    Ok((normal.dot(point - double(hit.point)), normal))
}

impl Separation {
    fn layer(&self, mesh: &Mesh, cage: &Cage, x: &[DVec3]) -> Result<(BTreeSet<usize>, Projector), String> {
        let faces = cage.regions.get(&self.region).ok_or("unknown separate region")?;
        let mut layer = BTreeSet::<usize>::new();
        let mut rest = BTreeSet::<usize>::new();
        let mut triangles = Vec::new();
        for (i, f) in mesh.polygons().iter().enumerate() {
            if faces.contains(&i) {
                layer.extend(&cage.faces[i]);
            } else {
                rest.extend(&cage.faces[i]);
                triangles.extend_from_slice(&mesh.indices[f.triangles.clone()]);
            }
        }
        if layer.is_empty() || triangles.is_empty() || !layer.is_disjoint(&rest) {
            return Err("separate needs a nonempty detached layer and a base".into());
        }
        let base = Mesh {
            positions: cage.column.iter().map(|&i| float(x[i])).collect(),
            indices: triangles.into(),
            ..Mesh::default()
        };
        let projector = Projector::new(&base, None)?;
        Ok((layer, projector))
    }

    pub(super) fn check(&self, mesh: &Mesh) -> Result<Value, String> {
        let cage = Cage::new(mesh)?;
        let (layer, projector) = self.layer(mesh, &cage, &cage.positions)?;
        let mut violated = 0;
        let mut minimum = f64::INFINITY;
        let mut worst = Value::Null;
        let ids = mesh.point_keys();
        for &i in &layer {
            let point = cage.positions[i];
            let (gap, _) = clearance(&projector, point)?;
            if f64::from(f32::EPSILON).mul_add(point.length(), gap) < self.clearance_m {
                violated += 1;
            }
            if gap < minimum {
                let v = cage.first[i];
                worst = json!({"vertex":v,"point_id":ids[v],"gap_m":gap});
                minimum = gap;
            }
        }
        Ok(
            json!({"region":self.region,"clearance_m":self.clearance_m,"points":layer.len(),
            "violated":violated,"missing_ids":[],"worst":worst,
            "max_mm":(self.clearance_m-minimum).max(0.)*f64::from(kata_model::MM_PER_M)}),
        )
    }
}
