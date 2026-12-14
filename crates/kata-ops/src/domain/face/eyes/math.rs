/// Least squares of `rows * x = y` by the normal equations; the systems here have at most four unknowns.
pub(super) fn lstsq(rows: &[Vec<f64>], y: &[f64]) -> Vec<f64> {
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

/// The polynomial of this degree that fits `y` over `t`, evaluated at `t`.
pub(super) fn polyfit(t: &[f64], y: &[f64], degree: usize) -> Vec<f64> {
    let power = |t: f64| {
        (0..=degree)
            .map(|k| t.powi(i32::try_from(k).expect("small degree")))
            .collect()
    };
    let coefficients = lstsq(&t.iter().map(|&t| power(t)).collect::<Vec<_>>(), y);
    t.iter()
        .map(|&t| power(t).iter().zip(&coefficients).map(|(p, c): (&f64, _)| p * c).sum())
        .collect()
}

/// `numpy.gradient` along the first axis with unit spacing.
pub(super) fn gradient(points: &[glam::DVec2]) -> Vec<glam::DVec2> {
    let n = points.len();
    (0..n)
        .map(|i| match i {
            0 => points[1] - points[0],
            i if i == n - 1 => points[i] - points[i - 1],
            i => (points[i + 1] - points[i - 1]) / 2.,
        })
        .collect()
}
