//! Harmonic extension of one-hot boundary values on a connected, positively weighted graph.
use faer::{
    Mat, Side,
    linalg::solvers::Solve,
    sparse::{SparseColMat, Triplet},
};

/// Write row-major weights. Factor the free block once for all boundary labels.
#[allow(clippy::cast_possible_truncation)]
pub fn extend(
    edges: &[(usize, usize, f64)],
    labels: &[Option<usize>],
    columns: usize,
    weights: &mut [f32],
) -> Result<(), String> {
    let mut free = vec![0; labels.len()];
    let mut n = 0;
    weights.fill(0.);
    for (i, label) in labels.iter().enumerate() {
        if let Some(k) = label {
            weights[i * columns + k] = 1.;
        } else {
            free[i] = n;
            n += 1;
        }
    }
    if n == 0 {
        return Ok(());
    }

    let mut entries = Vec::with_capacity(edges.len() + n);
    let mut diagonal = vec![0.; n];
    let mut rhs = Mat::<f64>::zeros(n, columns);
    for &(a, b, w) in edges {
        for (i, j) in [(a, b), (b, a)] {
            if labels[i].is_some() {
                continue;
            }
            let row = free[i];
            diagonal[row] += w;
            if let Some(k) = labels[j] {
                rhs[(row, k)] += w;
            } else if row > free[j] {
                entries.push(Triplet::new(row, free[j], -w));
            }
        }
    }
    entries.extend(diagonal.into_iter().enumerate().map(|(i, d)| Triplet::new(i, i, d)));
    let matrix = SparseColMat::try_new_from_triplets(n, n, &entries)
        .map_err(|e| format!("cannot build Dirichlet matrix: {e:?}"))?;
    let factor = matrix
        .sp_cholesky(Side::Lower)
        .map_err(|e| format!("cannot factor Dirichlet matrix: {e:?}"))?;
    factor.solve_in_place(&mut rhs);

    for (i, row) in weights.chunks_exact_mut(columns).enumerate() {
        if labels[i].is_some() {
            continue;
        }
        let value = |k| rhs[(free[i], k)].clamp(0., 1.);
        let sum: f64 = (0..columns).map(value).sum();
        if !sum.is_finite() || sum <= 0. {
            return Err("harmonic solve produced invalid weights".into());
        }
        for (k, weight) in row.iter_mut().enumerate() {
            *weight = (value(k) / sum) as f32;
        }
    }
    Ok(())
}

#[test]
fn harmonic_values_satisfy_weighted_flux_balance() {
    let mut weights = [0.; 8];
    extend(
        &[(0, 1, 1.), (1, 2, 2.), (2, 3, 1.)],
        &[Some(0), None, None, Some(1)],
        2,
        &mut weights,
    )
    .expect("path");
    assert_eq!(weights, [1., 0., 0.6, 0.4, 0.4, 0.6, 0., 1.]);
}
