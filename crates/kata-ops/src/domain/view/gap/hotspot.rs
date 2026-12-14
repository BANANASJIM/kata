//! Coherent patches of error, with the source triangle under each.
use serde_json::{Value, json};

use super::bands::boxed;
use super::compare::Gap;
use super::field::KEYS;

impl Gap<'_> {
    /// Rank coherent patches, not isolated maxima at a seam, and suppress their neighbours.
    pub(super) fn hotspots(&self) -> Value {
        let (grid, config) = (self.settings.grid, &self.settings.hotspots);
        let mut spots = serde_json::Map::new();
        for (k, key) in KEYS.iter().enumerate() {
            let error: Vec<f64> = self.fields[1][k]
                .iter()
                .zip(&self.fields[0][k])
                .map(|(c, r)| c - r)
                .collect();
            let good: Vec<[f64; 1]> = error.iter().map(|e| [f64::from(u8::from(e.is_finite()))]).collect();
            let count = boxed(&good, grid, config.radius);
            let total = boxed(
                &error
                    .iter()
                    .map(|e| [if e.is_finite() { *e } else { 0.0 }])
                    .collect::<Vec<_>>(),
                grid,
                config.radius,
            );
            let average: Vec<f64> = total.iter().zip(&count).map(|(t, c)| t[0] / c[0].max(1.0)).collect();
            let mut sites: Vec<(f64, Value)> = Vec::new();
            // Both excess and deficit. Near-symmetric faces can otherwise bury a whole sign.
            for sign in [1.0, -1.0] {
                let mut score: Vec<f64> = (0..error.len())
                    .map(|i| {
                        if error[i].is_finite() && count[i][0] >= config.min_samples {
                            sign * average[i]
                        } else {
                            0.0
                        }
                    })
                    .collect();
                for _ in 0..config.per_sign {
                    let (best, top) = score
                        .iter()
                        .enumerate()
                        .fold((0, f64::NEG_INFINITY), |m, (i, &s)| if s > m.1 { (i, s) } else { m });
                    if top < config.min_delta {
                        break;
                    }
                    let [x, t] = grid.center(best);
                    let mut site = self.probe(best);
                    site["patch_delta"] = json!(average[best]);
                    sites.push((average[best], site));
                    for (i, s) in score.iter_mut().enumerate() {
                        let [px, pt] = grid.center(i);
                        if (px - x).powi(2) + (pt - t).powi(2) < config.suppress * config.suppress {
                            *s = 0.0;
                        }
                    }
                }
            }
            sites.sort_by(|a, b| b.0.abs().total_cmp(&a.0.abs()));
            spots.insert(
                (*key).to_owned(),
                Value::Array(sites.into_iter().map(|s| s.1).collect()),
            );
        }
        Value::Object(spots)
    }
}
