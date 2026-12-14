//! Linearize hinge angles about the solved surface, keeping its intentional folds.
use super::Target;
use crate::hinge::{self, Hinge};
use glam::{DMat3, DVec3, Mat4, Vec3};
use kata_model::{Mesh, area_sums};
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bending {
    pub length_m: f64,
    pub normal_weight: f64,
}

pub struct Sample<'a> {
    pub positions: &'a [[f32; 3]],
    pub transforms: &'a [Mat4],
    pub importance: Option<&'a [f64]>,
    normals: Vec<Vec3>,
    normal_weight: f64,
}

fn outer(v: DVec3) -> DMat3 {
    DMat3::from_cols(v * v.x, v * v.y, v * v.z)
}

impl<'a> Sample<'a> {
    pub fn new(
        mesh: &Mesh,
        positions: &'a [[f32; 3]],
        transforms: &'a [Mat4],
        importance: Option<&'a [f64]>,
        bending: Option<&Bending>,
        leaders: &[usize],
    ) -> Result<Self, String> {
        if let Some(weights) = importance
            && (weights.len() != positions.len() || weights.iter().any(|&v| v <= 0.))
        {
            return Err("supply positive importance per sample vertex".into());
        }
        let normal_weight = bending.map_or(0., |b| b.normal_weight);
        let normals = if normal_weight > 0. {
            area_sums(
                &mesh.indices,
                positions.len(),
                |i| positions[i as usize].into(),
                |i| leaders[i as usize],
            )
        } else {
            Vec::new()
        };
        Ok(Self {
            positions,
            transforms,
            importance,
            normals,
            normal_weight,
        })
    }
    #[must_use]
    pub fn target(&self, i: usize) -> Target<'_> {
        let mut matrix = DMat3::IDENTITY;
        if let Some(n) = self.normals.get(i) {
            matrix += outer(n.as_dvec3().normalize_or_zero()) * self.normal_weight;
        }
        Target {
            transforms: self.transforms,
            position: self.positions[i].into(),
            matrix: matrix * self.importance.map_or(1., |v| v[i]),
            rhs: DVec3::ZERO,
        }
    }
}

pub(super) struct Bends {
    hinges: Vec<Hinge>,
    incident: Vec<Vec<(usize, usize)>>,
}

impl Bends {
    pub fn new(mesh: &Mesh, leaders: &[usize], spec: Option<&Bending>) -> Result<Self, String> {
        let mut incident = vec![Vec::new(); leaders.len()];
        let mut hinges = Vec::new();
        if let Some(b) = spec {
            if b.length_m <= 0. || b.normal_weight < 0. {
                return Err("bending needs positive length_m and nonnegative normal_weight".into());
            }
            hinges = hinge::pairs(
                mesh.indices
                    .iter()
                    .enumerate()
                    .map(|(f, t)| (f, t.map(|v| leaders[v as usize]))),
            );
            for (h, edge) in hinges.iter().enumerate() {
                for (slot, &i) in edge.points.iter().enumerate() {
                    incident[i].push((h, slot));
                }
            }
        }
        Ok(Self { hinges, incident })
    }

    pub fn gradients(&self, points: &[[f32; 3]], spec: Option<&Bending>) -> Result<Vec<[DVec3; 4]>, String> {
        let Some(b) = spec else { return Ok(Vec::new()) };
        self.hinges
            .iter()
            .map(|edge| {
                let (_, gradient) = hinge::measure(edge.points.map(|i| points[i].into()))
                    .ok_or("bending needs nondegenerate solved triangles")?;
                Ok(gradient.map(|v| v.as_dvec3() * b.length_m))
            })
            .collect()
    }

    pub fn neighbors(&self, i: usize) -> impl Iterator<Item = usize> {
        self.incident[i].iter().flat_map(|&(h, _)| self.hinges[h].points)
    }

    pub fn adjust(&self, i: usize, gradients: &[[DVec3; 4]], errors: &[DVec3], target: &mut Target<'_>) {
        for &(h, slot) in &self.incident[i] {
            let g = gradients[h];
            let mut others = 0.;
            for (j, &id) in self.hinges[h].points.iter().enumerate() {
                if j != slot {
                    others += g[j].dot(errors[id]);
                }
            }
            target.matrix += outer(g[slot]);
            target.rhs -= others * g[slot];
        }
    }
}
