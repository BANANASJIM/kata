use glam::DVec3;
use kata_model::Mesh;
use serde_json::{Value, json};
use std::collections::BTreeMap;

use super::{Goal, Grid, Group, float};

impl Goal<'_> {
    pub(super) fn audit(&self, grid: &Grid, x: &[DVec3], target: &Mesh, maps: bool) -> Result<Value, String> {
        let mut report = self.report(grid, x, maps);
        if let Some(check) = &self.settings.coverage {
            report["coverage"] = check.audit(target, self.cage, &grid.surface, x)?;
        }
        Ok(report)
    }

    pub(super) fn report(&self, grid: &Grid, x: &[DVec3], maps: bool) -> Value {
        let pos = grid.surface.positions(x);
        let hits = self.correspond(grid, &pos);
        let mut groups: BTreeMap<_, (f64, Vec<_>)> = BTreeMap::new();
        let mut map = Vec::new();
        for (i, (pr, h)) in grid.probes.iter().zip(&hits).enumerate() {
            let (kind, name, tolerance) = match pr.group {
                Group::Patch(r, _) => ("regions", self.patches[r].name.as_str(), self.patches[r].tolerance),
                Group::Line(name, c, ..) => ("curves", name, c.tolerance_m.unwrap_or(self.settings.feature_m)),
            };
            let delta = pos[pr.sample] - h.point;
            let d = delta.length();
            groups
                .entry((kind, name))
                .or_insert_with(|| (tolerance, Vec::new()))
                .1
                .push((d, i));
            if maps {
                map.push(json!([kind, name, pr.sample, d, delta.dot(h.normal)]));
            }
        }
        let mut report = json!({"regions":{},"curves":{}});
        for ((kind, name), (tol, mut list)) in groups {
            list.sort_by(|a, b| a.0.total_cmp(&b.0));
            let n = list.len();
            let (d, i) = list[n - 1];
            let pr = &grid.probes[i];
            let hit = &hits[i];
            let p = pos[pr.sample];
            let delta = p - hit.point;
            let mut controls = Vec::new();
            let mut movable = 0.;
            for &(j, w) in &grid.surface.rows[pr.sample] {
                let correction = self.free[j] * -delta;
                movable = w.mul_add(correction.length(), movable);
                controls.push((self.cage.first[j], w, float(correction)));
            }
            controls.sort_by(|a, b| b.1.total_cmp(&a.1));
            let location = match pr.group {
                Group::Patch(_, id) => {
                    json!({"polygon":id,"face_id":self.cage.face_ids[id],"target_triangle":hit.index,"normal_m":delta.dot(hit.normal)})
                }
                Group::Line(_, _, k, stride) => {
                    json!({"edge_parameter":k as f64/stride as f64,"target_segment":hit.index})
                }
            };
            report[kind][name] = json!({
                "count":n,"tolerance_m":tol,"over":list.iter().filter(|a|a.0>tol).count(),
                "mean_m":list.iter().map(|a|a.0).sum::<f64>()/n as f64,
                "p99_m":list[(99*n).div_ceil(100)-1].0,"p95_m":list[(95*n).div_ceil(100)-1].0,"max_m":d,
                "worst":{"sample":pr.sample,"at_m":float(p),"delta_m":float(-delta),"location":location,
                    "point_ids":controls.iter().map(|c| self.cage.point_ids[self.cage.column[c.0]]).collect::<Vec<_>>(),"controls":controls,"movable_fraction":if d>0.{movable/d}else{1.}}
            });
        }
        if maps {
            report["map"] = Value::Array(map);
        }
        report
    }
}

pub(super) fn crossings(positions: &[[f32; 3]], indices: &[[u32; 3]]) -> Value {
    use crate::intersect::{self_intersecting_faces, surface};
    let Some(s) = surface(positions, indices) else {
        return Value::Null;
    };
    let pairs = self_intersecting_faces(&s, 0.).crossing;
    json!({"count":pairs.len(),"first":pairs.first()})
}
