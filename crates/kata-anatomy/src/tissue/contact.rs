use glam::DVec3;

use super::slide::normal;

pub struct Wedge {
    pub ids: [usize; 4],
    area: f64,
    clearance: f64,
    compression: f64,
}

// Sweep the triangle one corner at a time. Ordering by shared edge endpoints
// makes adjacent prisms choose the same diagonal, even with opposite windings.
pub fn wedges(a: [usize; 3], b: [usize; 3], area: f64, clearance: f64, compression: f64) -> Vec<Wedge> {
    let mut order = [0, 1, 2];
    order.sort_unstable_by_key(|&i| a[i].min(b[i]));
    let mut side = a;
    let mut result = Vec::new();
    for i in order {
        if a[i] != b[i] {
            result.push(Wedge {
                ids: [a[i], side[(i + 1) % 3], side[(i + 2) % 3], b[i]],
                area,
                clearance,
                compression,
            });
            side[i] = b[i];
        }
    }
    result
}

impl Wedge {
    pub fn height(&self, x: &[DVec3]) -> f64 {
        let [a, b, c, d] = self.ids;
        normal([a, b, c], x).dot(x[d] - x[a]) / (2. * self.area)
    }

    // A finite penalty also works at the coincident reference configuration.
    pub fn energy(&self, x: &[DVec3], g: &mut [DVec3]) -> f64 {
        let strain = (self.height(x) / self.clearance - 1.).min(0.);
        let pressure = self.compression * self.clearance * strain.powi(3);
        let [a, b, c, d] = self.ids;
        let [u, v, w] = [b, c, d].map(|i| x[i] - x[a]);
        let [db, dc, dd] = [v.cross(w), w.cross(u), u.cross(v)].map(|n| n * (pressure / 6.));
        g[a] -= db + dc + dd;
        g[b] += db;
        g[c] += dc;
        g[d] += dd;
        self.area * pressure * self.clearance * strain / 12.
    }
}
