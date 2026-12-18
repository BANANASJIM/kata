use super::{Object, Scene};
use glam::DVec3;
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
        if self.points == self.surface {
            return Err(format!(
                "contact {} requires distinct points and surface parts",
                self.points
            ));
        }
        for name in [&self.points, &self.surface] {
            if !scene.bodies.contains_key(name) {
                return Err(format!("contact part {name} is missing from bodies"));
            }
        }
        if self.gap_m < 0. {
            return Err(format!(
                "contact {} to {} needs nonnegative gap_m, got {}",
                self.points, self.surface, self.gap_m
            ));
        }
        if self.stiffness_n_m <= 0. {
            return Err(format!(
                "contact {} to {} needs positive stiffness_n_m, got {}",
                self.points, self.surface, self.stiffness_n_m
            ));
        }
        Ok(())
    }

    pub(super) fn energy(
        &self,
        scene: &Scene,
        shape: &Projector,
        positions: &[DVec3],
        gradient: &mut [DVec3],
    ) -> Result<(f64, Value), String> {
        let source = &scene.bodies[&self.points];
        let surface_body = &scene.bodies[&self.surface];
        let sign = if self.inside { -1. } else { 1. };
        let mut energy = 0.;
        let mut minimum = f64::INFINITY;
        let mut active = 0;
        let mut worst = None;
        let ids = source.mesh.point_keys();
        for point in source.surface.clone() {
            let hit = shape.closest(positions[point].as_vec3().to_array());
            let tri = surface_body.mesh.indices[hit.anchor.face as usize]
                .map(|node| node as usize + surface_body.surface.start);
            let [origin, q, r] = tri.map(|node| positions[node]);
            // Parry selects the feature in f32. Evaluate the gap and its derivative in
            // the local frame in f64 so small line search steps still change the energy.
            let [_, u, v] = hit.anchor.barycentric.map(f64::from);
            let weights = [1. - u - v, u, v];
            let delta = (positions[point] - origin) - (q - origin) * u - (r - origin) * v;
            let behind = hit.signed_distance.map_or(hit.behind, |d| d < 0.);
            let side = if behind { -sign } else { sign };
            let gap = side * delta.length();
            if gap < minimum {
                minimum = gap;
                worst = Some(ids[point - source.surface.start]);
            }
            if gap >= self.gap_m {
                continue;
            }
            active += 1;
            let normal = if let Some(unit) = delta.try_normalize() {
                unit * side
            } else {
                (q - origin)
                    .cross(r - origin)
                    .try_normalize()
                    .ok_or("degenerate contact face")?
                    * sign
            };
            let depth = self.gap_m - gap;
            let force = normal * (self.stiffness_n_m * depth);
            gradient[point] -= force;
            for (node, weight) in tri.into_iter().zip(weights) {
                gradient[node] += weight * force;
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
