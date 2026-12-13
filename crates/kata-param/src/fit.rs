use std::collections::BTreeMap;

use glam::Vec3;
use kata_kernel::{least_squares, spec::point};
use kata_lib::project::Projector;
use kata_model::{Anchor, Mesh, PartTree};
use serde::Serialize;

use super::{Params, Template, Transfer, corresponds, shift};

#[derive(Serialize)]
pub struct Fit {
    #[serde(skip)]
    pub params: Params,
    pub support: Params,
    pub steps: usize,
    pub rms_m: f64,
    pub max_m: f32,
    #[serde(skip)]
    pub transfer: Transfer,
    #[serde(skip)]
    pub value: PartTree,
}

#[derive(Default)]
struct Samples {
    anchors: Vec<Anchor>,
    weights: Vec<f64>,
}

impl Samples {
    fn project(model: &Mesh, target: &Mesh, radius: f64) -> Result<Self, String> {
        let surface = Projector::new(model, None)?;
        let (anchors, weights) = target
            .positions
            .iter()
            .map(|&p| {
                let hit = surface.closest(p);
                let d = f64::from(hit.distance) / radius;
                (hit.anchor, 1.0 / d.hypot(1.0))
            })
            .unzip();
        Ok(Self { anchors, weights })
    }

    fn sample(&self, mesh: &Mesh, rows: &[[f32; 3]], i: usize) -> Vec3 {
        self.anchors
            .get(i)
            .map_or_else(|| rows[i].into(), |&a| point(mesh, rows, a))
    }

    fn residual(&self, model: &Mesh, target: &Mesh) -> Vec<[f32; 3]> {
        target
            .positions
            .iter()
            .enumerate()
            .map(|(i, &p)| (self.sample(model, &model.positions, i) - Vec3::from(p)).to_array())
            .collect()
    }

    fn solve(&self, template: &Template, target: &Mesh) -> Result<(Params, Params), String> {
        let mesh = &template.rest.parts[&template.driver];
        let mut support = BTreeMap::new();
        let mut columns = Vec::new();
        let mut penalty = Vec::new();
        let mut rhs = Vec::new();
        for (i, &w) in self.weights.iter().enumerate() {
            let b = Vec3::from(target.positions[i]) - self.sample(mesh, &mesh.positions, i);
            rhs.extend((w * b.as_dvec3()).to_array());
        }
        for (key, rows) in &template.bases[&template.driver].columns {
            let mut energy = 0.0;
            let mut weighted = 0.0;
            let mut column = Vec::with_capacity(rhs.len());
            for (i, &w) in self.weights.iter().enumerate() {
                let d = self.sample(mesh, rows, i).as_dvec3();
                energy += d.length_squared();
                weighted += (d * w).length_squared();
                column.extend((w * d).to_array());
            }
            support.insert(key.clone(), if energy > 0.0 { weighted / energy } else { 0.0 });
            penalty.push(template.definition.controls[key].penalty_m);
            columns.push(column);
        }
        let solution = least_squares::solve(&columns, &rhs, &penalty)?;
        let mut params = template.defaults();
        for (value, change) in params.values_mut().zip(solution) {
            *value += change;
        }
        Ok((params, support))
    }
}

fn landmarks(model: &Mesh, target: &mut Mesh, direct: bool) -> Result<(), String> {
    let surface = (!direct && !model.landmarks.is_empty())
        .then(|| Projector::new(target, None))
        .transpose()?;
    for (name, &anchor) in &model.landmarks {
        target.landmarks.entry(name.clone()).or_insert_with(|| {
            surface.as_ref().map_or(anchor, |surface| {
                surface
                    .closest(point(model, &model.positions, anchor).to_array())
                    .anchor
            })
        });
    }
    Ok(())
}

impl Template {
    /// Equal topology gives exact vertex observations. Otherwise freeze
    /// the final ICP correspondences so later edits do not slide over D.
    pub fn fit(&self, tree: &PartTree, detail: bool) -> Result<Fit, String> {
        let target = tree
            .parts
            .get(&self.driver)
            .ok_or_else(|| format!("missing {}", self.driver))?;
        let base = &self.rest.parts[&self.driver];
        let n = target.positions.len();
        if n == 0 {
            return Err(format!("{} needs vertices to fit", self.driver));
        }
        let direct = corresponds(base, target);
        let steps = if direct { 1 } else { self.definition.steps };
        let mut model = base.clone();
        let defaults = self.defaults();
        let mut samples = Samples {
            anchors: Vec::new(),
            weights: vec![1.0; n],
        };
        let mut params = defaults.clone();
        let mut support = Params::new();
        for _ in 0..steps {
            if !direct {
                samples = Samples::project(&model, target, self.definition.radius_m)?;
            }
            (params, support) = samples.solve(self, target)?;
            model = base.clone();
            let offsets = self.offsets(&self.driver, &defaults, &params, false);
            shift(&mut model, &offsets)?;
        }
        let residual = samples.residual(&model, target);
        let squared: f64 = residual
            .iter()
            .map(|&p| Vec3::from(p).as_dvec3().length_squared())
            .sum();
        let max_m = residual.iter().map(|&p| Vec3::from(p).length()).fold(0.0, f32::max);
        let mut transfer = Transfer::new();
        if !direct {
            transfer.insert(self.driver.clone(), samples.anchors);
        }
        let mut value = tree.clone();
        let driver = value.parts.get_mut(&self.driver).expect("fit target");
        landmarks(&model, driver, direct)?;
        if !detail {
            shift(driver, &residual)?;
        }
        for path in self.paths().filter(|p| **p != self.driver) {
            let Some(follower) = value.parts.get_mut(path) else {
                continue;
            };
            let mut layer = self.rest.parts[path].clone();
            let direct = corresponds(&layer, follower);
            if direct && detail {
                continue;
            }
            shift(&mut layer, &self.offsets(path, &defaults, &params, false))?;
            let bindings = if direct {
                Samples::default()
            } else {
                Samples::project(&layer, follower, self.definition.radius_m)?
            };
            if !detail {
                shift(follower, &bindings.residual(&layer, follower))?;
            }
            if !direct {
                transfer.insert(path.clone(), bindings.anchors);
            }
        }
        Ok(Fit {
            value,
            params,
            support,
            steps,
            transfer,
            rms_m: (squared / f64::from(u32::try_from(n).map_err(|e| e.to_string())?)).sqrt(),
            max_m,
        })
    }
}
