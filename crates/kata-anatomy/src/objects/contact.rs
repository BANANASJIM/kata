use super::{Object, Scene};
use glam::{DVec3, Vec3};
use kata_lib::{
    intersect::{intersecting_faces, self_intersecting_faces, surface},
    project::Projector,
};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Pair {
    points: String,
    pub(super) surface: String,
    inside: bool,
    gap_m: f64,
    stiffness_n_m: f64,
}

impl Object {
    pub(super) fn projector(&self, x: &[DVec3]) -> Result<Projector, String> {
        let mut mesh = self.mesh.clone();
        mesh.positions = self.positions(x).into();
        Projector::new(&mesh, None)
    }
    fn positions(&self, x: &[DVec3]) -> Vec<[f32; 3]> {
        x[self.surface.clone()].iter().map(|v| v.as_vec3().to_array()).collect()
    }
}

impl Pair {
    pub(super) fn validate(&self, scene: &Scene) -> Result<(), String> {
        if self.points == self.surface
            || !scene.bodies.contains_key(&self.points)
            || !scene.bodies.contains_key(&self.surface)
            || self.gap_m < 0.
            || self.stiffness_n_m <= 0.
        {
            return Err(format!(
                "contact {} to {} needs distinct selected bodies, nonnegative gap_m and positive stiffness_n_m",
                self.points, self.surface
            ));
        }
        Ok(())
    }

    pub(super) fn energy(
        &self,
        scene: &Scene,
        shape: &Projector,
        x: &[DVec3],
        g: &mut [DVec3],
    ) -> Result<(f64, Value), String> {
        let a = &scene.bodies[&self.points];
        let b = &scene.bodies[&self.surface];
        let sign = if self.inside { -1. } else { 1. };
        let mut energy = 0.;
        let mut minimum = f64::INFINITY;
        let mut active = 0;
        let mut worst = None;
        let ids = a.mesh.point_keys();
        for i in a.surface.clone() {
            let hit = shape.closest(x[i].as_vec3().to_array());
            let tri = b.mesh.indices[hit.anchor.face as usize].map(|j| j as usize + b.surface.start);
            let [p, q, r] = tri.map(|j| x[j]);
            let weights = hit.anchor.barycentric.map(f64::from);
            let delta = x[i] - p * weights[0] - q * weights[1] - r * weights[2];
            let behind = hit.signed_distance.map_or(hit.behind, |d| d < 0.);
            let side = if behind { -sign } else { sign };
            let gap = side * f64::from(hit.distance);
            if gap < minimum {
                minimum = gap;
                worst = Some(ids[i - a.surface.start]);
            }
            if gap >= self.gap_m {
                continue;
            }
            active += 1;
            let normal = if hit.distance > 0. {
                (x[i].as_vec3() - Vec3::from(hit.point))
                    .as_dvec3()
                    .try_normalize()
                    .unwrap_or_else(|| delta.normalize_or_zero())
                    * side
            } else {
                (q - p).cross(r - p).try_normalize().ok_or("degenerate contact face")? * sign
            };
            let depth = self.gap_m - gap;
            let force = normal * (self.stiffness_n_m * depth);
            g[i] -= force;
            for (j, w) in tri.into_iter().zip(weights) {
                g[j] += w * force;
            }
            energy = (0.5 * self.stiffness_n_m * depth).mul_add(depth, energy);
        }
        Ok((
            energy,
            json!({"points":self.points,"surface":self.surface,"minimum_m":minimum,"point_id":worst,"active":active,"shortfall_m":(self.gap_m-minimum).max(0.)}),
        ))
    }
}

impl Scene {
    pub(super) fn audit(&self, x: &[DVec3]) -> Result<Value, String> {
        let mut surfaces = BTreeMap::new();
        let mut issues = vec![];
        for (path, body) in &self.bodies {
            let s = surface(&body.positions(x), &body.mesh.indices).ok_or_else(|| format!("cannot audit {path}"))?;
            let hits = self_intersecting_faces(&s, 0.).crossing;
            if !hits.is_empty() {
                issues.push(json!({"parts":[path,path],"crossing":hits}));
            }
            surfaces.insert(path, s);
        }
        for pair in &self.pairs {
            let hits = intersecting_faces(&surfaces[&pair.points], &surfaces[&pair.surface], 0.).crossing;
            if !hits.is_empty() {
                issues.push(json!({"parts":[pair.points,pair.surface],"crossing":hits}));
            }
        }
        Ok(json!({"crossing_free":issues.is_empty(),"issues":issues}))
    }
}
