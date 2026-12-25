//! One Gauss-Newton step by sparse Cholesky. A row is a scalar stencil times the identity in XYZ. Both sides of
//! J' W J are projected onto the allowed motion subspaces, so pins and slides stay exact.
use faer::{
    Mat, Side,
    linalg::solvers::Solve,
    sparse::{SparseColMat, SymbolicSparseColMat},
};
use glam::{DMat3, DVec3};
use rayon::prelude::*;

use super::{Row, apply};

/// A tiny pull to stay put, which holds the controls that no term reaches.
const RIDGE: f64 = 1e-7;
const FLIP: DMat3 = DMat3::from_diagonal(DVec3::new(-1., 1., 1.));

pub struct Term<'a> {
    pub row: &'a Row,
    pub metric: DMat3,
    pub goal: DVec3,
}

/// Which control stands for each one. In a solve that is the same on both sides of x = 0, one of two twins does, and the
/// other makes the same move in the mirror.
struct Sides<'a>(Option<&'a [usize]>);

impl Sides<'_> {
    const fn of(&self, i: usize) -> (usize, DMat3) {
        match self.0 {
            Some(twins) if twins[i] < i => (twins[i], FLIP),
            _ => (i, DMat3::IDENTITY),
        }
    }

    /// Directions in which a control may move. In the plane x = 0 it stays there.
    fn free(&self, free: &[DMat3]) -> Vec<DMat3> {
        let middle = |i: usize| self.0.is_some_and(|twins| twins[i] == i);
        let within = DMat3::from_diagonal(DVec3::new(0., 1., 1.));
        (free.iter().enumerate())
            .map(|(i, &p)| match self.of(i).0 {
                own if own != i => DMat3::ZERO,
                _ if middle(i) => within * p * within,
                _ => p,
            })
            .collect()
    }
}

/// Blocks of the normal matrix on and below the diagonal, by column.
fn blocks(terms: &[Term], free: &[DMat3], sides: &Sides) -> Vec<Vec<(usize, DMat3)>> {
    let mut uses = vec![Vec::new(); free.len()];
    for (k, term) in terms.iter().enumerate() {
        for &(i, w) in term.row {
            let (i, flip) = sides.of(i);
            if free[i] != DMat3::ZERO {
                uses[i].push((k, flip * w));
            }
        }
    }
    uses.par_iter()
        .enumerate()
        .map_init(
            || vec![DMat3::ZERO; free.len()],
            |sums, (i, uses)| {
                let mut below = vec![i];
                sums[i] = DMat3::IDENTITY * RIDGE;
                for &(k, w) in uses {
                    let metric = terms[k].metric * w;
                    for &(j, v) in terms[k].row {
                        let (j, flip) = sides.of(j);
                        if j < i || free[j] == DMat3::ZERO {
                            continue;
                        }
                        if j != i && sums[j] == DMat3::ZERO {
                            below.push(j);
                        }
                        sums[j] += flip * metric * v;
                    }
                }
                below.sort_unstable();
                below.dedup();
                below
                    .into_iter()
                    .map(|j| (j, free[j] * std::mem::replace(&mut sums[j], DMat3::ZERO) * free[i]))
                    .collect()
            },
        )
        .collect()
}

/// The move of each control that brings the terms nearest to their goals.
pub fn step(terms: &[Term], free: &[DMat3], x: &[DVec3]) -> Result<Vec<DVec3>, String> {
    solve(terms, free, x, &Sides(None))
}

/// The same where the terms, the controls and their freedom are mirror images across x = 0. `twins` has the control on
/// the other side of each. It takes half the unknowns, and the two sides move alike to the last bit.
pub fn step_mirrored(terms: &[Term], free: &[DMat3], x: &[DVec3], twins: &[usize]) -> Result<Vec<DVec3>, String> {
    solve(terms, free, x, &Sides(Some(twins)))
}

fn solve(terms: &[Term], free: &[DMat3], x: &[DVec3], sides: &Sides) -> Result<Vec<DVec3>, String> {
    let n = x.len();
    let free = &sides.free(free);
    let mut pull = vec![DVec3::ZERO; n];
    for term in terms {
        let g = term.metric * (term.goal - apply(term.row, x));
        for &(i, w) in term.row {
            let (i, flip) = sides.of(i);
            pull[i] += flip * g * w;
        }
    }
    let mut ends = vec![0];
    let mut rows = Vec::new();
    let mut values = Vec::new();
    for (i, (column, &p)) in blocks(terms, free, sides).iter().zip(free).enumerate() {
        for a in 0..3 {
            for (j, block) in column {
                // Directions in which a control may not move get a 1 on the diagonal, and no pull.
                let block = if *j == i { *block + DMat3::IDENTITY - p } else { *block };
                for b in if *j == i { a } else { 0 }..3 {
                    if block.col(a)[b] != 0. {
                        rows.push(3 * j + b);
                        values.push(block.col(a)[b]);
                    }
                }
            }
            ends.push(rows.len());
        }
    }
    let shape = SymbolicSparseColMat::new_checked(3 * n, 3 * n, ends, None, rows);
    let solver = SparseColMat::new(shape, values)
        .sp_cholesky(Side::Lower)
        .map_err(|e| format!("cannot solve for the step, check weights and positions: {e:?}"))?;
    let step = solver.solve(Mat::from_fn(3 * n, 1, |k, _| (free[k / 3] * pull[k / 3])[k % 3]));
    Ok((0..n)
        .map(|k| {
            let (i, flip) = sides.of(k);
            flip * free[i] * DVec3::from_array(std::array::from_fn(|a| step[(3 * i + a, 0)]))
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A long strip held softly at one end and pulled at the other, with stencils of three points.
    #[test]
    fn a_large_step_balances_every_force() {
        let n = 2000;
        let rows: Vec<Row> = (1..n - 1).map(|i| vec![(i - 1, 0.5), (i, -1.), (i + 1, 0.5)]).collect();
        let cross: Vec<Row> = (0..n - 40).map(|i| vec![(i, 1.), (i + 40, -1.)]).collect();
        let ends: Vec<Row> = vec![vec![(0, 1.)], vec![(n - 1, 1.)]];
        let lean = DVec3::new(0.6, 0.8, 0.);
        let tilt = DMat3::IDENTITY - DMat3::from_cols(lean * lean.x, lean * lean.y, lean * lean.z) * 0.99;
        let mut terms: Vec<_> = rows
            .iter()
            .chain(&cross)
            .map(|row| Term {
                row,
                metric: DMat3::IDENTITY,
                goal: DVec3::ZERO,
            })
            .collect();
        terms.push(Term {
            row: &ends[0],
            metric: tilt,
            goal: DVec3::ZERO,
        });
        terms.push(Term {
            row: &ends[1],
            metric: tilt * 50.,
            goal: DVec3::new(1., 2., 3.),
        });
        let mut free = vec![DMat3::IDENTITY; n];
        free[7] = DMat3::ZERO;
        free[9] = DMat3::from_diagonal(DVec3::new(0., 1., 1.));
        let x = vec![DVec3::ZERO; n];
        let step = step(&terms, &free, &x).expect("a held strip");
        assert_eq!(step[7], DVec3::ZERO);
        assert_eq!(step[9].x, 0.);
        let mut force = vec![DVec3::ZERO; n];
        for term in &terms {
            let g = term.metric * (term.goal - apply(term.row, &step));
            for &(i, w) in term.row {
                force[i] += g * w;
            }
        }
        let most = force
            .iter()
            .zip(&free)
            .map(|(&f, &p)| (p * f).length())
            .fold(0., f64::max);
        assert!(most < 1e-6, "{most}");
    }

    /// Two arms that meet in a middle on x = 0 and are pulled alike.
    #[test]
    fn half_the_unknowns_give_the_same_step_when_both_sides_are_alike() {
        let last = 12;
        let twins: Vec<_> = (0..=last).rev().collect();
        let x: Vec<_> = (0..=last)
            .map(|i| DVec3::new(i as f64 - last as f64 / 2., 0., 0.))
            .collect();
        let rows: Vec<Row> = (1..last).map(|i| vec![(i - 1, 0.5), (i, -1.), (i + 1, 0.5)]).collect();
        let held: [Row; 3] = [1, last - 1, last / 2].map(|i| vec![(i, 1.)]);
        let lean = DVec3::new(0.6, 0.8, 0.);
        let metric = DMat3::from_cols(lean * lean.x, lean * lean.y, lean * lean.z) * 3. + DMat3::IDENTITY;
        let pulls = [
            (metric, DVec3::new(-4., 2., 1.)),
            (FLIP * metric * FLIP, DVec3::new(4., 2., 1.)),
            (DMat3::IDENTITY, DVec3::new(0., -1., 0.)),
        ];
        let smooth = rows.iter().map(|row| (row, (DMat3::IDENTITY, DVec3::ZERO)));
        let terms: Vec<_> = smooth
            .chain(held.iter().zip(pulls))
            .map(|(row, (metric, goal))| Term { row, metric, goal })
            .collect();
        let free = vec![DMat3::IDENTITY; x.len()];
        let whole = step(&terms, &free, &x).expect("a held chain");
        let half = step_mirrored(&terms, &free, &x, &twins).expect("a held chain");
        for (k, (a, b)) in whole.iter().zip(&half).enumerate() {
            // The ridge counts once for a pair instead of twice.
            assert!(a.distance(*b) < 1e-5, "{k}: {a} {b}");
            assert_eq!(half[twins[k]], FLIP * *b);
        }
    }
}
