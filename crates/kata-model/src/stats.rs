/// The `percent`th percentile, interpolated linearly between ranks; NaN when empty.
#[must_use]
pub fn interpolated_percentile(values: &[f64], percent: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let last = sorted.len().saturating_sub(1);
    let rank = percent / 100.0 * real(last);
    let low = (0..=last).rev().find(|&i| real(i) <= rank).unwrap_or(0);
    let high = (low + 1).min(last);
    sorted.get(low).map_or(f64::NAN, |&below| {
        (sorted[high] - below).mul_add(rank - real(low), below)
    })
}

/// The value at the rank nearest to quantile `q` of a non-empty ascending list.
#[must_use]
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_precision_loss
)]
pub fn nearest_rank_quantile(sorted: &[f32], q: f32) -> f32 {
    sorted[((sorted.len() - 1) as f32 * q).round() as usize]
}

fn real(count: usize) -> f64 {
    f64::from(u32::try_from(count).unwrap_or(u32::MAX))
}
