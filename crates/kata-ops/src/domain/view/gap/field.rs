//! Per-pixel quantities shared by every shell, and their statistics over windows.
use super::bands::angle;
use super::grid::{float, index};
use super::section::ROLES;
use super::settings::Window;
use super::shell::Shell;

pub(super) const KEYS: [&str; 4] = ["z", "normal", "ripple", "turn"];
/// Depth is reported in percent of E.
const PERCENT: f64 = 100.0;

pub(super) type Fields = [Vec<f64>; 4];

/// RMS over only those section directions available on every shell.
fn strength(sections: &[&[[f64; 2]]]) -> Vec<Vec<f64>> {
    let mut out = vec![vec![f64::NAN; sections[0].len()]; sections.len()];
    for i in 0..sections[0].len() {
        let shared: Vec<usize> = (0..2)
            .filter(|&k| sections.iter().all(|s| s[i][k].is_finite()))
            .collect();
        if shared.is_empty() {
            continue;
        }
        for (o, s) in out.iter_mut().zip(sections) {
            let sum: f64 = shared.iter().map(|&k| s[i][k] * s[i][k]).sum();
            o[i] = (sum / float(shared.len())).sqrt();
        }
    }
    out
}

/// The valid rays common to every shell, then the four fields of each.
pub(super) fn fields(shells: &[Shell]) -> Vec<Fields> {
    let common: Vec<bool> = (0..shells[0].valid.len())
        .map(|i| shells.iter().all(|s| s.valid[i]))
        .collect();
    let mut ripple = strength(&shells.iter().map(|s| s.shape.ripple.as_slice()).collect::<Vec<_>>()).into_iter();
    let mut turn = strength(&shells.iter().map(|s| s.shape.turn.as_slice()).collect::<Vec<_>>()).into_iter();
    shells
        .iter()
        .map(|shell| {
            let masked = |f: &dyn Fn(usize) -> f64| -> Vec<f64> {
                common
                    .iter()
                    .enumerate()
                    .map(|(i, &ok)| if ok { f(i) } else { f64::NAN })
                    .collect()
            };
            [
                masked(&|i| shell.depth[i] * PERCENT),
                masked(&|i| angle(shell.shape.broad[i], shells[0].shape.broad[i])),
                ripple.next().expect("one per shell"),
                turn.next().expect("one per shell"),
            ]
        })
        .collect()
}

/// Whether each pixel lies in a window, optionally one side of the face only.
pub(super) fn mask(centres: &[[f64; 2]], window: &Window, side: Option<f64>) -> Vec<bool> {
    centres
        .iter()
        .map(|&[x, t]| {
            (window.t[0] <= t)
                && (window.t[1] > t)
                && (x.abs() >= window.x[0])
                && (x.abs() < window.x[1])
                && side.is_none_or(|s| x * s > 0.0)
        })
        .collect()
}

/// Linear-interpolation percentile of sorted values, `q` in 0..=100.
fn percentile(sorted: &[f64], q: f64) -> f64 {
    let at = (float(sorted.len()) - 1.0) * q / 100.0;
    let (low, w) = (at.floor(), at.fract());
    let index = |v: f64| index(v).min(sorted.len() - 1);
    sorted[index(low)] + (sorted[index(low + 1.0)] - sorted[index(low)]) * w
}

fn sorted(mut values: Vec<f64>) -> Vec<f64> {
    values.sort_by(f64::total_cmp);
    values
}

fn mean(values: impl Iterator<Item = f64>) -> f64 {
    let (sum, n) = values.fold((0.0, 0usize), |(s, n), v| (s + v, n + 1));
    sum / float(n)
}

/// A paired error still responds to a structure that moved but kept the same strength.
pub(super) fn stats(values: &[&Vec<f64>], mask: &[bool]) -> serde_json::Value {
    use serde_json::json;
    let on: Vec<usize> = (0..mask.len())
        .filter(|&i| mask[i] && values[0][i].is_finite())
        .collect();
    if on.is_empty() {
        return json!({"samples": 0, "unknown": "No common section in this window"});
    }
    let pick = |v: &Vec<f64>| -> Vec<f64> { on.iter().map(|&i| v[i]).collect() };
    let arrays: Vec<Vec<f64>> = values.iter().map(|v| pick(v)).collect();
    let delta: Vec<f64> = arrays[1].iter().zip(&arrays[0]).map(|(a, b)| a - b).collect();
    let absolute = sorted(delta.iter().map(|d| d.abs()).collect());
    let mut item = json!({
        "samples": on.len(),
        "median": percentile(&sorted(delta.clone()), 50.0),
        "mae": mean(delta.iter().map(|d| d.abs())),
        "p90_abs": percentile(&absolute, 90.0),
        "p90": ROLES.iter().zip(&arrays).map(|(role, a)| ((*role).to_owned(), percentile(&sorted(a.clone()), 90.0))).collect::<std::collections::BTreeMap<_, _>>(),
    });
    if let Some(baseline) = arrays.get(2) {
        let old = mean(baseline.iter().zip(&arrays[0]).map(|(a, b)| (a - b).abs()));
        item["baseline_mae"] = json!(old);
        item["change_mae"] = json!(item["mae"].as_f64().map(|m| m - old));
    }
    item
}
