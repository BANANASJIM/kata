//! Per-strand UV slots in the shared atlas.

use std::collections::BTreeMap;

use crate::spec::{UvDensity, UvLayout};

const MIN_LEN: f64 = 1e-9;

/// Grouping key for [`UvLayout::SharedSlots`] deterministic slot assignment.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum SharedSlotKey {
    Attr(i32),
    MirrorBase(String),
    Index(usize),
}

/// Strips a canonical `.L`/`.R` or `_L`/`_R` side suffix (and leading `region/` prefix) if present.
#[must_use]
pub fn mirror_base_name(raw: &str) -> Option<String> {
    let stripped = raw.strip_prefix("region/").unwrap_or(raw);
    for suffix in [".L", ".R", "_L", "_R"] {
        if let Some(base) = stripped.strip_suffix(suffix)
            && !base.is_empty()
        {
            return Some(base.to_owned());
        }
    }
    None
}

/// Resolves deterministic shared-slot keys from optional integer attribute values or `.L`/`.R` region names.
#[must_use]
pub fn resolve_shared_slot_keys(
    n: usize,
    attr_vals: Option<&[i32]>,
    region_names: &[Option<String>],
) -> Vec<SharedSlotKey> {
    if let Some(vals) = attr_vals {
        return vals.iter().map(|&v| SharedSlotKey::Attr(v)).collect();
    }
    let bases: Vec<Option<String>> = (0..n)
        .map(|i| {
            region_names
                .get(i)
                .and_then(|opt| opt.as_deref())
                .and_then(mirror_base_name)
        })
        .collect();
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for base in bases.iter().flatten() {
        *counts.entry(base.as_str()).or_insert(0) += 1;
    }
    (0..n)
        .map(|i| match &bases[i] {
            Some(base) if counts.get(base.as_str()).copied().unwrap_or(0) >= 2 => {
                SharedSlotKey::MirrorBase(base.clone())
            }
            _ => SharedSlotKey::Index(i),
        })
        .collect()
}

pub struct StrandUvSlot {
    pub u0_range: [f64; 2],
    pub v0_range: [f64; 2],
    pub uv1_outer_u: [f64; 2],
    pub uv1_inner_u: [f64; 2],
    pub uv1_v_range: [f64; 2],
}

const MIN_AREA_SLOT_RATIO: f64 = 0.08;

/// Clamps raw 3D area weights so ultra-thin flyaways retain a readable minimum slot width while
/// broad/long locks receive proportionally wider UV allocations.
#[allow(clippy::cast_precision_loss)]
fn clamped_area_weights(area_weights: &[f64]) -> Vec<f64> {
    let n = area_weights.len();
    if n == 0 {
        return Vec::new();
    }
    let mean_a = (area_weights.iter().sum::<f64>() / (n as f64)).max(MIN_LEN);
    let floor = mean_a * MIN_AREA_SLOT_RATIO;
    area_weights.iter().map(|&a| a.max(floor)).collect()
}

/// Packs strands into area-proportional atlas rows using greedy LPT row balancing and proportional row heights.
///
/// For any strand `i` in row `r`: `raw_u_span * raw_v_height = u_span * (w_i / row_sum_r) * (row_sum_r / total_w)`
/// `= u_span * (w_i / total_w)`, yielding uniform texel density across every row regardless of row imbalance.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::similar_names
)]
fn pack_atlas_rows_area(
    area_weights: &[f64],
    phys_aspects: &[f64],
    u_span: f64,
    uv_pad: f64,
    is_uv1: bool,
) -> Vec<([f64; 2], [f64; 2])> {
    let n = area_weights.len();
    if n == 0 {
        return Vec::new();
    }
    let clamped = clamped_area_weights(area_weights);
    let total_w: f64 = clamped.iter().sum::<f64>().max(MIN_LEN);

    // Choose row count balancing both area-weighted geometric aspect ratio and per-strand pixel budget.
    let log_wa_mean: f64 = clamped
        .iter()
        .zip(phys_aspects)
        .map(|(&w, &ar)| (w / total_w) * pxfm::f_log(w * ar.max(0.5)))
        .sum();
    let rows_area = ((total_w / u_span) / pxfm::f_exp(log_wa_mean)).max(1.0).sqrt();
    let mean_ar = (phys_aspects.iter().sum::<f64>() / (n as f64)).max(0.5);
    let rows_count = ((n as f64) / (u_span * mean_ar)).max(1.0).sqrt();
    let rows = (rows_area.max(rows_count).round() as usize).clamp(1, n);

    // Greedy LPT (Longest Processing Time): assign largest-area strands first to the lightest row.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| clamped[b].total_cmp(&clamped[a]).then_with(|| a.cmp(&b)));
    let mut row_bins: Vec<Vec<usize>> = vec![Vec::new(); rows];
    let mut row_sums: Vec<f64> = vec![0.0; rows];
    for idx in order {
        let target = row_sums
            .iter()
            .enumerate()
            .min_by(|&(ra, sa), &(rb, sb)| sa.total_cmp(sb).then_with(|| ra.cmp(&rb)))
            .map_or(0, |(r, _)| r);
        row_bins[target].push(idx);
        row_sums[target] += clamped[idx];
    }
    for bin in &mut row_bins {
        bin.sort_unstable();
    }

    let mut out = vec![([0.0, 0.0], [0.0, 0.0]); n];
    let mut v_cursor = 0.0_f64;
    for (r, bin) in row_bins.iter().enumerate() {
        let row_sum = row_sums[r].max(MIN_LEN);
        let row_h = if r + 1 == rows {
            (1.0 - v_cursor).max(MIN_LEN)
        } else {
            row_sum / total_w
        };
        let raw_v0 = v_cursor;
        let raw_v1 = if r + 1 == rows { 1.0 } else { v_cursor + row_h };
        v_cursor = raw_v1;
        let row_margin = if is_uv1 {
            (0.5 * uv_pad).min(row_h * 0.15)
        } else if rows > 1 {
            (uv_pad * row_h).min(row_h * 0.1)
        } else {
            0.0
        };
        let v_range = [raw_v0 + row_margin, raw_v1 - row_margin];

        let mut u_cursor = 0.0_f64;
        for (pos, &si) in bin.iter().enumerate() {
            let span = u_span * (clamped[si] / row_sum);
            let raw_u0 = u_cursor;
            let raw_u1 = if pos + 1 == bin.len() { u_span } else { u_cursor + span };
            u_cursor = raw_u1;
            let margin = if is_uv1 {
                (0.5 * uv_pad).min(span * 0.2)
            } else {
                (uv_pad * span).min(span * 0.25)
            };
            out[si] = ([raw_u0 + margin, raw_u1 - margin], v_range);
        }
    }
    out
}

/// Computes unique, padded `atlas_rows` UV1 slots separating outer `[0, 0.5]` and inner `[0.5, 1.0]` walls.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn compute_uv1_atlas_rows(
    root_weights: &[f64],
    area_weights: &[f64],
    phys_aspects: &[f64],
    density: UvDensity,
    uv_pad: f64,
) -> Vec<([f64; 2], [f64; 2], [f64; 2])> {
    let n = root_weights.len();
    if n == 0 {
        return Vec::new();
    }
    if density == UvDensity::Area {
        let packed = pack_atlas_rows_area(area_weights, phys_aspects, 0.5, uv_pad, true);
        return packed
            .into_iter()
            .map(|(outer_u, v1_range)| (outer_u, [outer_u[0] + 0.5, outer_u[1] + 0.5], v1_range))
            .collect();
    }
    let mean_ar = (phys_aspects.iter().sum::<f64>() / (n as f64)).max(0.5);
    // Each wall (outer/inner) occupies width 0.5, so effective width-to-height ratio doubles the row target.
    let rows = (((2.0 * (n as f64)) / mean_ar).sqrt().round() as usize).clamp(1, n);
    let base_per_row = n / rows;
    let extra = n % rows;
    let row_h = 1.0 / (rows as f64);
    let row_margin = (0.5 * uv_pad).min(row_h * 0.15);

    let mut out = Vec::with_capacity(n);
    let mut idx = 0_usize;
    for r in 0..rows {
        let count = base_per_row + usize::from(r < extra);
        let row_end = idx + count;
        let row_w_sum: f64 = root_weights[idx..row_end].iter().sum::<f64>().max(MIN_LEN);
        let v1_range = [
            (r as f64).mul_add(row_h, row_margin),
            ((r + 1) as f64).mul_add(row_h, -row_margin),
        ];
        let mut cursor = 0.0_f64;
        for (ri, &rw) in root_weights.iter().enumerate().take(row_end).skip(idx) {
            let half_span = 0.5 * (rw / row_w_sum);
            let raw_u0 = cursor;
            let raw_u1 = if ri + 1 == row_end { 0.5 } else { cursor + half_span };
            cursor = raw_u1;
            let col_margin = (0.5 * uv_pad).min(half_span * 0.2);
            let outer_u = [raw_u0 + col_margin, raw_u1 - col_margin];
            let inner_u = [0.5 + raw_u0 + col_margin, 0.5 + raw_u1 - col_margin];
            out.push((outer_u, inner_u, v1_range));
        }
        idx = row_end;
    }
    out
}

/// Computes per-strand UV0/UV1 slots according to `layout` and `density`.
///
/// UV1 always uses padded `atlas_rows` with outer `[0, 0.5]` and inner `[0.5, 1.0]` strictly separated
/// for zero-overlap baking regardless of UV0 layout.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_arguments,
    clippy::too_many_lines
)]
pub fn compute_uv_slots(
    root_weights: &[f64],
    area_weights: &[f64],
    phys_aspects: &[f64],
    layout: UvLayout,
    density: UvDensity,
    uv_pad: f64,
    uv_slots: usize,
    shared_keys: Option<&[SharedSlotKey]>,
) -> Vec<StrandUvSlot> {
    let n = root_weights.len();
    let uv1_ranges = compute_uv1_atlas_rows(root_weights, area_weights, phys_aspects, density, uv_pad);

    let mut out = Vec::with_capacity(n);
    match layout {
        UvLayout::SingleRow => {
            let single_w = match density {
                UvDensity::Area => clamped_area_weights(area_weights),
                UvDensity::Equal => root_weights.to_vec(),
            };
            let total_w: f64 = single_w.iter().sum::<f64>().max(MIN_LEN);
            let mut row_u = 0.0_f64;
            for (ri, &w) in single_w.iter().enumerate() {
                let span = w / total_w;
                let raw_u0 = row_u;
                let raw_u1 = if ri + 1 == n { 1.0 } else { row_u + span };
                row_u = raw_u1;
                let pad = (uv_pad * span).min(span * 0.25);
                let (uv1_outer_u, uv1_inner_u, uv1_v_range) = uv1_ranges[ri];
                out.push(StrandUvSlot {
                    u0_range: [raw_u0 + pad, raw_u1 - pad],
                    v0_range: [0.0, 1.0],
                    uv1_outer_u,
                    uv1_inner_u,
                    uv1_v_range,
                });
            }
        }
        UvLayout::AtlasRows => match density {
            UvDensity::Area => {
                let packed = pack_atlas_rows_area(area_weights, phys_aspects, 1.0, uv_pad, false);
                for (ri, (u0_range, v0_range)) in packed.into_iter().enumerate() {
                    let (uv1_outer_u, uv1_inner_u, uv1_v_range) = uv1_ranges[ri];
                    out.push(StrandUvSlot {
                        u0_range,
                        v0_range,
                        uv1_outer_u,
                        uv1_inner_u,
                        uv1_v_range,
                    });
                }
            }
            UvDensity::Equal => {
                let mean_ar = if n > 0 {
                    (phys_aspects.iter().sum::<f64>() / (n as f64)).max(0.5)
                } else {
                    4.0
                };
                let rows = (((n as f64) / mean_ar).sqrt().round() as usize).clamp(1, n.max(1));
                let base_per_row = n / rows;
                let extra = n % rows;
                let row_h = 1.0 / (rows as f64);
                let row_margin = if rows > 1 {
                    (uv_pad * row_h).min(row_h * 0.1)
                } else {
                    0.0
                };
                let mut idx = 0_usize;
                for r in 0..rows {
                    let count = base_per_row + usize::from(r < extra);
                    let row_end = idx + count;
                    let row_w_sum: f64 = root_weights[idx..row_end].iter().sum::<f64>().max(MIN_LEN);
                    let v0_range = [
                        (r as f64).mul_add(row_h, row_margin),
                        ((r + 1) as f64).mul_add(row_h, -row_margin),
                    ];
                    let mut row_u = 0.0_f64;
                    for ri in idx..row_end {
                        let span = root_weights[ri] / row_w_sum;
                        let raw_u0 = row_u;
                        let raw_u1 = if ri + 1 == row_end { 1.0 } else { row_u + span };
                        row_u = raw_u1;
                        let pad = (uv_pad * span).min(span * 0.25);
                        let (uv1_outer_u, uv1_inner_u, uv1_v_range) = uv1_ranges[ri];
                        out.push(StrandUvSlot {
                            u0_range: [raw_u0 + pad, raw_u1 - pad],
                            v0_range,
                            uv1_outer_u,
                            uv1_inner_u,
                            uv1_v_range,
                        });
                    }
                    idx = row_end;
                }
            }
        },
        UvLayout::SharedSlots => {
            let fallback_keys: Vec<SharedSlotKey> = if shared_keys.is_none() {
                (0..n).map(SharedSlotKey::Index).collect()
            } else {
                Vec::new()
            };
            let keys = shared_keys.unwrap_or(&fallback_keys);
            let mut key_to_group: BTreeMap<&SharedSlotKey, usize> = BTreeMap::new();
            for key in keys {
                key_to_group.entry(key).or_insert(0);
            }
            for (gid, slot_ref) in key_to_group.values_mut().enumerate() {
                *slot_ref = gid;
            }
            let n_groups = key_to_group.len();
            let n_slots = uv_slots.min(n_groups).max(1);
            let slot_w = 1.0 / (n_slots as f64);
            let pad = (uv_pad * slot_w).min(slot_w * 0.25);
            for (ri, &(uv1_outer_u, uv1_inner_u, uv1_v_range)) in uv1_ranges.iter().enumerate() {
                let group_id = keys.get(ri).and_then(|k| key_to_group.get(k).copied()).unwrap_or(ri);
                let slot = group_id % n_slots;
                let u0_range = [
                    (slot as f64).mul_add(slot_w, pad),
                    ((slot + 1) as f64).mul_add(slot_w, -pad),
                ];
                out.push(StrandUvSlot {
                    u0_range,
                    v0_range: [0.0, 1.0],
                    uv1_outer_u,
                    uv1_inner_u,
                    uv1_v_range,
                });
            }
        }
    }
    out
}
