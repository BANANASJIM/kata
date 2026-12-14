//! Restricted simplex regression. Search supports before packing, so dropping a
//! fifth influence never invalidates the optimum on the surviving four.
pub mod bend;
pub mod strain;
use crate::weights::{self, INFLUENCES, Weights};
use glam::{DMat3, DVec3, Mat4, Vec3};
use nalgebra::{DMatrix, Matrix3, Vector3};

/// The sample cost of residual r is rᵀ matrix r − 2 rhsᵀ r, up to a constant.
pub struct Target<'a> {
    pub transforms: &'a [Mat4],
    pub position: Vec3,
    pub matrix: DMat3,
    pub rhs: DVec3,
}

struct Fit {
    gram: DMatrix<f64>,
    indices: [usize; INFLUENCES],
    best: Vec<(usize, f64)>,
    loss: f64,
}

impl Fit {
    fn search(&mut self, start: usize, depth: usize, limit: usize) {
        for index in start..self.gram.nrows() {
            self.indices[depth] = index;
            let ids = self.indices;
            self.solve(&ids[..=depth]);
            if depth + 1 < limit {
                self.search(index + 1, depth + 1, limit);
            }
        }
    }

    // Eliminate the last coefficient by sum(w)=1. Singular faces have
    // minimizers on a lower-dimensional face, which we also visit.
    fn solve(&mut self, ids: &[usize]) {
        let (&last, rest) = ids.split_last().expect("nonempty support");
        let g = |i, j| self.gram[(i, j)];
        let mut a = Matrix3::<f64>::identity();
        let mut b = Vector3::<f64>::zeros();
        for (r, &i) in rest.iter().enumerate() {
            b[r] = g(last, last) - g(i, last);
            for (c, &j) in rest.iter().enumerate() {
                a[(r, c)] = g(i, j) - g(last, j) + b[r];
            }
        }
        let Some(factor) = a.cholesky() else { return };
        let x = factor.solve(&b);
        let residual = 1. - x.sum();
        let loss = g(last, last) - x.dot(&b);
        if residual >= 0. && x.min() >= 0. && loss < self.loss {
            self.loss = loss;
            self.best.clear();
            self.best.extend(rest.iter().copied().zip(x.iter().copied()));
            self.best.push((last, residual));
        }
    }
}

#[allow(clippy::cast_possible_truncation)]
pub fn fit<'a>(
    joint_ids: &[u16],
    point: Vec3,
    samples: impl Iterator<Item = Target<'a>>,
    prior: impl Iterator<Item = (u16, f32)>,
    penalty: f64,
    limit: usize,
) -> Result<Weights, String> {
    let n = joint_ids.len();
    if !(1..=INFLUENCES).contains(&limit) || n == 0 || penalty < 0. {
        return Err(format!(
            "supply candidate joints, nonnegative prior_m and a limit in 1..={INFLUENCES}"
        ));
    }
    let mut fit = Fit {
        gram: DMatrix::zeros(n, n),
        indices: [0; INFLUENCES],
        best: vec![],
        loss: f64::INFINITY,
    };
    let mut errors = vec![DVec3::ZERO; n];
    for target in samples {
        for (error, &id) in errors.iter_mut().zip(joint_ids) {
            *error = (target.transforms[usize::from(id)].transform_point3(point) - target.position).as_dvec3();
        }
        for (i, u) in errors.iter().enumerate() {
            let weighted = target.matrix * *u - target.rhs;
            let linear = target.rhs.dot(*u);
            for (j, &v) in errors.iter().enumerate() {
                fit.gram[(i, j)] += weighted.dot(v) - linear;
            }
        }
    }
    let mut reference = vec![0.; n];
    for (id, w) in prior {
        if let Some(index) = joint_ids.iter().position(|&joint| joint == id) {
            reference[index] += f64::from(w);
        }
    }
    for i in 0..n {
        for j in 0..n {
            fit.gram[(i, j)] =
                (penalty * penalty).mul_add(f64::from(i == j) - reference[i] - reference[j], fit.gram[(i, j)]);
        }
    }
    fit.search(0, 0, limit);
    weights::pack_row(fit.best.into_iter().map(|(i, w)| (joint_ids[i], w as f32)), limit).map_err(|e| e.to_string())
}
