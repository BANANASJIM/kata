//! Greedy experimental design for uncertain surface measurements.
use crate::cuda::triangles::index;
use crate::cuda::{floats, ids, response, run};
use serde::Serialize;

#[derive(Serialize)]
pub struct Order {
    device: String,
    prior_m2: f64,
    picks: Vec<Pick>,
}

#[derive(Serialize)]
struct Pick {
    row: usize,
    reduction_m2: f64,
}

pub fn rank(candidates: &[f32], targets: &[f32], noise: &[f32], columns: usize, count: usize) -> Result<Order, String> {
    if columns == 0 || candidates.len() != noise.len() * columns || !targets.len().is_multiple_of(columns) {
        return Err("probe responses need matching control columns and one noise value per candidate".into());
    }
    if targets.is_empty() || !candidates.iter().chain(targets).all(|x| x.is_finite()) {
        return Err("provide finite responses and at least one target".into());
    }
    if !noise.iter().all(|x| x.is_finite() && *x > 0.) {
        return Err("noise must contain positive finite standard deviations".into());
    }
    let n = noise.len();
    let bytes = run("probes", |out| {
        ids(out, [n, targets.len() / columns, columns, count.min(n)])?;
        floats(
            out,
            candidates.iter().chain(targets).chain(noise).copied().map(f64::from),
        )
    })?;
    let (device, data) = response(&bytes)?;
    let (words, tail) = data.as_chunks::<8>();
    let (first, rest) = words.split_first().ok_or("missing prior variance")?;
    let (rows, extra) = rest.as_chunks::<2>();
    if !tail.is_empty() || !extra.is_empty() {
        return Err("incomplete probe order".into());
    }
    let picks = rows
        .iter()
        .map(|[id, reduction]| Pick {
            row: index(*id),
            reduction_m2: f64::from_le_bytes(*reduction),
        })
        .collect();
    Ok(Order {
        device,
        prior_m2: f64::from_le_bytes(*first),
        picks,
    })
}
