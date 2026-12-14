//! Fit and audit a directed chain on the limit surface, moving only its cage controls.
use std::collections::BTreeMap;

use glam::{DMat3, DVec3};
use kata_model::{MM_PER_M, Mesh};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{Cage, Row, Settings, apply, curve::Curve, double, float, solve};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plane {
    pub origin: [f64; 3],
    pub normal: [f64; 3],
}

impl Plane {
    fn axis(&self) -> Result<DVec3, String> {
        DVec3::from(self.normal)
            .try_normalize()
            .ok_or_else(|| "give a nonzero plane normal".into())
    }
}

pub struct Guide<'a> {
    pub curve: &'a Curve,
    pub chain: Vec<(u64, f64)>,
    pub pins: BTreeMap<u64, [f32; 3]>,
    pub plane: Option<&'a Plane>,
    pub level: u32,
    pub tolerance_m: f64,
}

struct Grid {
    cage: Cage,
    chain: Vec<usize>,
    rows: Vec<Row>,
    samples: Vec<usize>,
    t: Vec<f64>,
    targets: Vec<DVec3>,
}

impl Grid {
    fn errors(&self, x: &[DVec3], tol: f64) -> Value {
        let distances: Vec<_> = self
            .rows
            .iter()
            .zip(&self.targets)
            .map(|(row, &p)| apply(row, x).distance(p))
            .collect();
        let (i, &peak) = distances
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .expect("edge chain");
        let mm = f64::from(MM_PER_M);
        json!({"points":distances.len(),"tolerance_m":tol,"max_mm":peak*mm,
            "p95_mm":kata_model::interpolated_percentile(&distances,95.)*mm,
            "violated":distances.iter().filter(|&&e|e>tol).count(),"missing_ids":[],
            "worst":{"t":self.t[i],"sample":self.samples[i],"point":apply(&self.rows[i],x).to_array(),"target":self.targets[i].to_array()}})
    }
}

impl Guide<'_> {
    fn grid(&self, mesh: &Mesh, level: u32) -> Result<Grid, String> {
        let cage = Cage::new(mesh)?;
        let columns: BTreeMap<_, _> = cage.point_ids.iter().copied().zip(0..).collect();
        let mut chain: Vec<_> = self
            .chain
            .iter()
            .map(|(id, _)| {
                columns
                    .get(id)
                    .copied()
                    .ok_or_else(|| format!("missing curve point {id}"))
            })
            .collect::<Result<_, _>>()?;
        let mut knots: Vec<_> = self.chain.iter().map(|&(_, t)| t).collect();
        if self.curve.closed {
            chain.push(chain[0]);
            knots.push(1.);
        }
        let surface = cage.surface(level, vec![chain.clone()], false)?;
        let mut samples = surface.chains.into_iter().next().expect("one chain");
        if self.curve.closed {
            samples.pop();
            chain.pop();
        }
        let stride = 1_usize << level;
        let path = self.curve.path()?;
        let mut t = Vec::new();
        for span in knots.windows(2) {
            t.extend((0..stride).map(|k| (span[1] - span[0]).mul_add(k as f64 / stride as f64, span[0])));
        }
        if !self.curve.closed {
            t.push(1.);
        }
        let targets = t.iter().map(|&u| path.point(u)).collect();
        let rows = samples.iter().map(|&i| surface.rows[i].clone()).collect();
        Ok(Grid {
            cage,
            chain,
            rows,
            samples,
            t,
            targets,
        })
    }

    pub fn fit(&self, mesh: &mut Mesh) -> Result<Value, String> {
        let grid = self.grid(mesh, self.level)?;
        let mut x = grid.cage.positions.clone();
        let before = grid.errors(&x, self.tolerance_m);
        let mut free = vec![DMat3::ZERO; x.len()];
        for &i in &grid.chain {
            if let Some(&pin) = self.pins.get(&grid.cage.point_ids[i]) {
                x[i] = double(pin);
            } else if let Some(plane) = self.plane {
                let n = plane.axis()?;
                x[i] -= (grid.cage.positions[i] - DVec3::from(plane.origin)).project_onto_normalized(n);
                free[i] = DMat3::IDENTITY - DMat3::from_cols(n * n.x, n * n.y, n * n.z);
            } else {
                free[i] = DMat3::IDENTITY;
            }
        }
        let terms: Vec<_> = grid
            .rows
            .iter()
            .zip(&grid.targets)
            .map(|(row, &goal)| solve::Term {
                row,
                metric: DMat3::IDENTITY,
                goal,
            })
            .collect();
        let delta = solve::step(&terms, &free, &x, Settings::default().cg_iterations);
        for &i in &grid.chain {
            x[i] = double(float(x[i] + delta[i]));
        }
        mesh.positions = grid.cage.column.iter().map(|&i| float(x[i])).collect();
        mesh.normals = Some(crate::mesh::vertex_normals(&mesh.positions, &mesh.indices));
        Ok(json!({"before":before,"after":grid.errors(&x,self.tolerance_m)}))
    }

    pub fn check(&self, mesh: &Mesh) -> Result<Value, String> {
        let mut check = super::Constraints::guide(
            &self.pins,
            &self.chain,
            self.plane
                .map(|plane| Ok::<_, String>((plane.origin, plane.axis()?.to_array())))
                .transpose()?,
        )
        .check(mesh);
        let grid = match self.grid(mesh, self.level) {
            Ok(grid) => grid,
            Err(reason) => {
                check["satisfied"] = Value::Null;
                check["groups"]["limit"] = json!({"unknown":reason});
                return Ok(check);
            }
        };
        let errors = grid.errors(&grid.cage.positions, self.tolerance_m);
        check["satisfied"] = json!(check["satisfied"] == true && errors["violated"] == 0);
        check["groups"]["limit"] = errors;
        check["guide_distances"] = json!("paired");
        Ok(check)
    }

    pub fn bracket(&self, mesh: &Mesh, level: u32, t: f64) -> Result<([usize; 2], f64), String> {
        if !(0. ..=1.).contains(&t) {
            return Err("curve t outside [0,1]".into());
        }
        let mut grid = self.grid(mesh, level)?;
        if self.curve.closed {
            grid.t.push(1.);
            grid.samples.push(grid.samples[0]);
        }
        let j = grid.t.partition_point(|&u| u < t).max(1);
        Ok((
            [grid.samples[j - 1], grid.samples[j]],
            (t - grid.t[j - 1]) / (grid.t[j] - grid.t[j - 1]),
        ))
    }
}
