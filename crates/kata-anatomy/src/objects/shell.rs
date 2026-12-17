use glam::DVec3;

pub(super) fn normal([a, b, c]: [usize; 3], x: &[DVec3]) -> DVec3 {
    (x[b] - x[a]).cross(x[c] - x[a])
}

pub(super) fn spring(p: &[DVec3], g: &mut [DVec3], [a, b]: [usize; 2], length: f64, k: f64) -> f64 {
    let d = p[b] - p[a];
    let stretch = d.length() - length;
    let force = d.normalize() * (k * stretch);
    g[b] += force;
    g[a] -= force;
    0.5 * k * stretch * stretch
}

// Symmetric area strain diverges as a hinge loses its normal.
pub(super) fn membrane(p: &[DVec3], g: &mut [DVec3], tri: [usize; 3], area: f64, k: f64) -> f64 {
    let [a, b, c] = tri;
    let n = normal(tri, p);
    let ratio = 0.5 * n.length() / area;
    let derivative = n.normalize() * (0.25 * k * (ratio.recip().mul_add(-ratio.recip(), 1.)));
    let db = (p[c] - p[a]).cross(derivative);
    let dc = derivative.cross(p[b] - p[a]);
    g[a] -= db + dc;
    g[b] += db;
    g[c] += dc;
    area * k * 0.5 * (ratio - 1.).powi(2) / ratio
}
