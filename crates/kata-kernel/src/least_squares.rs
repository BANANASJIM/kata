use nalgebra::{DMatrix, DVector};

/// Minimize ‖Ax - b‖² + ‖diag(penalty)x‖². Columns and observations have
/// already been weighted by the square root of each sample's confidence.
pub fn solve(columns: &[Vec<f64>], observations: &[f64], penalty: &[f64]) -> Result<Vec<f64>, String> {
    let rows = observations.len();
    if columns.len() != penalty.len() || columns.iter().any(|c| c.len() != rows) {
        return Err("need one penalty per column and one row per observation".into());
    }
    let a = DMatrix::from_iterator(rows, columns.len(), columns.iter().flatten().copied());
    let mut gram = a.transpose() * &a;
    for (i, w) in penalty.iter().enumerate() {
        gram[(i, i)] += w * w;
    }
    let rhs = a.tr_mul(&DVector::from_column_slice(observations));
    gram.cholesky()
        .map(|factor| factor.solve(&rhs).as_slice().to_vec())
        .ok_or_else(|| "singular shape basis, increase the per-column penalty".into())
}
