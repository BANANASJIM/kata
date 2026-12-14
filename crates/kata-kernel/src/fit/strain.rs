//! Coupled fitting with a penalty on the surface gradient of positional error.
use super::{
    Target,
    bend::{Bending, Bends, Sample},
    fit,
};
use glam::{DMat3, DVec3, Vec3};
use kata_model::Mesh;
use serde::{Deserialize, Serialize};
use std::sync::Arc;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Strain {
    pub length_m: f64,
    pub ceiling_m: f64,
    pub target: f64,
    pub ratio: [f64; 2],
    pub passes: Vec<usize>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub bending: Option<Bending>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub seed: Option<Vec<String>>,
}

pub struct Training<'a> {
    pub samples: Vec<Sample<'a>>,
    pub candidates: &'a [u16],
    pub prior_m: f64,
    pub limit: usize,
}

struct Metric {
    cot: [f64; 3],
    penalty: f64,
}

fn point(v: [f32; 3]) -> DVec3 {
    Vec3::from(v).as_dvec3()
}

impl Metric {
    // The three coefficients are cotangents divided by double area. Their
    // edge quadratic is the squared Frobenius norm in the solved triangle.
    fn new([a, b, c]: [DVec3; 3], length: f64) -> Result<Self, String> {
        let [bc, ca, ab] = [b - c, c - a, a - b];
        let area2 = bc.cross(ca).length_squared();
        if area2 == 0. {
            return Err("strain fitting needs nondegenerate solved triangles".into());
        }
        Ok(Self {
            cot: [-ca.dot(ab) / area2, -ab.dot(bc) / area2, -bc.dot(ca) / area2],
            penalty: length * length,
        })
    }

    fn adapt(&mut self, [a, b, c]: [DVec3; 3], spec: &Strain) {
        let norm = DVec3::new(b.distance_squared(c), c.distance_squared(a), a.distance_squared(b))
            .dot(self.cot.into())
            .max(0.)
            .sqrt();
        let ratio = (norm / spec.target).clamp(spec.ratio[0], spec.ratio[1]);
        self.penalty = (self.penalty * ratio).clamp(spec.length_m.powi(2), spec.ceiling_m.powi(2));
    }
}

struct Frame<'a> {
    sample: &'a Sample<'a>,
    gradients: Vec<[DVec3; 4]>,
    errors: Vec<DVec3>,
    metrics: Vec<Metric>,
}

struct Corner {
    face: usize,
    across: [(usize, usize); 2],
}

impl Frame<'_> {
    // With neighbouring residuals fixed, the local gradient penalty just
    // shifts the target and changes this sample's least-squares weight.
    fn adjusted(&self, i: usize, star: &[Corner], bends: &Bends) -> Target<'_> {
        let mut sum = DVec3::ZERO;
        let mut weight = 0.;
        for corner in star {
            let m = &self.metrics[corner.face];
            for (j, opposite) in corner.across {
                let w = m.penalty * m.cot[opposite];
                sum += self.errors[j] * w;
                weight += w;
            }
        }
        let mut target = self.sample.target(i);
        target.matrix += weight * DMat3::IDENTITY;
        target.rhs = sum;
        bends.adjust(i, &self.gradients, &self.errors, &mut target);
        target
    }
}

fn stars(mesh: &Mesh, leaders: &[usize]) -> Vec<Vec<Corner>> {
    let mut stars: Vec<Vec<Corner>> = (0..leaders.len()).map(|_| Vec::new()).collect();
    for (face, tri) in mesh.indices.iter().enumerate() {
        let ids = tri.map(|i| leaders[i as usize]);
        for i in 0..3 {
            let (j, k) = ((i + 1) % 3, (i + 2) % 3);
            stars[ids[i]].push(Corner {
                face,
                across: [(ids[j], k), (ids[k], j)],
            });
        }
    }
    stars
}

impl Training<'_> {
    pub fn refine(
        &self,
        mesh: &mut Mesh,
        prior: &Mesh,
        selected: &[Vec<usize>],
        leaders: &[usize],
        spec: &Strain,
    ) -> Result<(), String> {
        if spec.length_m <= 0.
            || spec.ceiling_m < spec.length_m
            || spec.target <= 0.
            || spec.ratio[0] <= 0.
            || spec.ratio[0] > 1.
            || spec.ratio[1] < 1.
            || spec.passes.is_empty()
            || spec.passes.contains(&0)
        {
            return Err("strain needs positive lengths, ceiling_m >= length_m, positive target and passes, and positive ratio bounds spanning one".into());
        }
        let stars = stars(mesh, leaders);
        let mut frames = Vec::new();
        let bends = Bends::new(mesh, leaders, spec.bending.as_ref())?;
        for sample in &self.samples {
            let target = sample.positions;
            let errors = crate::skin_points(mesh, sample.transforms)
                .iter()
                .zip(target)
                .map(|(&x, &y)| point(x) - point(y))
                .collect();
            let metrics = mesh
                .indices
                .iter()
                .map(|tri| Metric::new(tri.map(|v| point(target[v as usize])), spec.length_m))
                .collect::<Result<_, _>>()?;
            frames.push(Frame {
                sample,
                gradients: bends.gradients(target, spec.bending.as_ref())?,
                errors,
                metrics,
            });
        }
        let order = selected.iter().map(|copies| copies[0]);
        // Match the independent batches of a parallel sweep. Keep the original
        // point order for existing gradient-only recipes.
        let sweep: Vec<_> = if spec.bending.is_some() {
            crate::graph::colors(stars.len(), order, |i| {
                stars[i]
                    .iter()
                    .flat_map(|c| c.across.map(|(j, _)| j))
                    .chain(bends.neighbors(i))
            })
            .into_iter()
            .flatten()
            .collect()
        } else {
            order.collect()
        };
        let joints = Arc::make_mut(mesh.joints.as_mut().expect("initial fit"));
        let weights = Arc::make_mut(mesh.weights.as_mut().expect("initial fit"));
        for (round, &passes) in spec.passes.iter().enumerate() {
            if round > 0 {
                for frame in &mut frames {
                    for (m, tri) in frame.metrics.iter_mut().zip(mesh.indices.iter()) {
                        m.adapt(tri.map(|v| frame.errors[leaders[v as usize]]), spec);
                    }
                }
            }
            for _ in 0..passes {
                for &i in &sweep {
                    let x = Vec3::from(mesh.positions[i]);
                    let targets = frames.iter().map(|f| f.adjusted(i, &stars[i], &bends));
                    let reference = prior
                        .joints
                        .iter()
                        .zip(&prior.weights)
                        .flat_map(|(j, w)| j[i].into_iter().zip(w[i]));
                    let row = fit(self.candidates, x, targets, reference, self.prior_m, self.limit)?;
                    joints[i] = row.joints;
                    weights[i] = row.weights;
                    for f in &mut frames {
                        let y = row
                            .joints
                            .into_iter()
                            .zip(row.weights)
                            .map(|(j, w)| f.sample.transforms[usize::from(j)].transform_point3(x) * w)
                            .sum::<Vec3>();
                        f.errors[i] = y.as_dvec3() - point(f.sample.positions[i]);
                    }
                }
            }
        }
        for copies in selected {
            for &id in &copies[1..] {
                joints[id] = joints[copies[0]];
                weights[id] = weights[copies[0]];
            }
        }
        Ok(())
    }
}
