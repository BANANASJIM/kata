/// Least squares of `rows * x = y` by the normal equations; the systems here have at most four unknowns.
pub fn lstsq(rows: &[Vec<f64>], y: &[f64]) -> Vec<f64> {
    let n = rows[0].len();
    let mut a: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let mut line: Vec<f64> = (0..n).map(|j| rows.iter().map(|row| row[i] * row[j]).sum()).collect();
            line.push(rows.iter().zip(y).map(|(row, y)| row[i] * y).sum());
            line
        })
        .collect();
    for col in 0..n {
        let pivot = (col..n)
            .max_by(|&i, &j| a[i][col].abs().total_cmp(&a[j][col].abs()))
            .expect("a pivot");
        a.swap(col, pivot);
        for row in col + 1..n {
            let factor = a[row][col] / a[col][col];
            for k in col..=n {
                a[row][k] -= factor * a[col][k];
            }
        }
    }
    let mut x = vec![0.; n];
    for i in (0..n).rev() {
        x[i] = (i + 1..n).fold(a[i][n], |sum, k| sum - a[i][k] * x[k]) / a[i][i];
    }
    x
}

const REACH_STEPS: usize = 7;

/// Last fitting value between a safe starting point and the requested limit.
pub fn limit(fits: impl Fn(f64) -> bool, near: f64, far: f64) -> Option<f64> {
    let (mut good, mut bad) = (near, far);
    fits(near).then(|| {
        for _ in 0..REACH_STEPS {
            let half = f64::midpoint(good, bad);
            *(if fits(half) { &mut good } else { &mut bad }) = half;
        }
        good
    })
}
