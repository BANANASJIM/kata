use glam::DVec3;

pub(super) fn normal([a, b, c]: [usize; 3], x: &[DVec3]) -> DVec3 {
    (x[b] - x[a]).cross(x[c] - x[a])
}

pub(super) fn spring(
    positions: &[DVec3],
    gradient: &mut [DVec3],
    [a, b]: [usize; 2],
    length: f64,
    stiffness: f64,
) -> f64 {
    let d = positions[b] - positions[a];
    let stretch = d.length() - length;
    let force = d.normalize() * (stiffness * stretch);
    gradient[b] += force;
    gradient[a] -= force;
    0.5 * stiffness * stretch * stretch
}

// Symmetric area strain diverges as a hinge loses its normal.
pub(super) fn membrane(positions: &[DVec3], gradient: &mut [DVec3], tri: [usize; 3], area: f64, stiffness: f64) -> f64 {
    let [a, b, c] = tri;
    let n = normal(tri, positions);
    let ratio = 0.5 * n.length() / area;
    let derivative = n.normalize() * (0.25 * stiffness * (ratio.recip().mul_add(-ratio.recip(), 1.)));
    let db = (positions[c] - positions[a]).cross(derivative);
    let dc = derivative.cross(positions[b] - positions[a]);
    gradient[a] -= db + dc;
    gradient[b] += db;
    gradient[c] += dc;
    area * stiffness * 0.5 * (ratio - 1.).powi(2) / ratio
}
