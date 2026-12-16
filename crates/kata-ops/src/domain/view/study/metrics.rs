use kata_model::{MM_PER_M, nearest_rank_quantile};
use kata_view::{Difference, Render};
use serde_json::{Value, json};

use super::Study;
use super::plan::Region;
use crate::Error;

const METRICS: &[&str] = &[
    "iou",
    "dz_abs_p95_mm",
    "overlap_mean_mm",
    "overlap_p95_mm",
    "missing_pixels",
    "extra_pixels",
];

pub(super) fn delta(after: &Value, before: &Value, keys: &[&str]) -> Value {
    let mut diff = json!({});
    for &key in keys {
        diff[key] = json!(after[key].as_f64().zip(before[key].as_f64()).map(|(a, b)| a - b));
    }
    diff
}

fn mask(image: &Render, region: &Region) -> Vec<bool> {
    let mut mask = kata_view::mask(image, &region.select);
    if region.bounds.is_some() {
        for (i, on) in mask.iter_mut().enumerate() {
            *on = *on && region.contains(image.pixel_point(i));
        }
    }
    mask
}

fn metrics(target: &Render, fit: &Render, diff: &Difference, name: &str, region: &Region) -> Value {
    let a = mask(target, region);
    let b = mask(fit, region);
    let measured = kata_view::measure(target, fit, diff, (&a, &b), name);
    let mut row = json!(measured);
    let mut raw = Vec::new();
    let mut worst = None;
    for (i, (&t, &f)) in a.iter().zip(&b).enumerate() {
        if t && f {
            let d = (target.depth[i] - fit.depth[i]) * MM_PER_M;
            if worst.is_none_or(|(_, v): (_, f32)| v.abs() < d.abs()) {
                worst = Some((i, d));
            }
            raw.push(d.abs());
        } else if t || f {
            let key = if t { "missing_pixel" } else { "extra_pixel" };
            if row.get(key).is_none() {
                row[key] = json!(target.pixel(i));
            }
        }
    }
    row["missing_pixels"] = json!(measured.target_pixels - raw.len());
    row["extra_pixels"] = json!(measured.fit_pixels - raw.len());
    row["overlap_pixels"] = json!(raw.len());
    row["overlap_mean_mm"] = Value::Null;
    row["overlap_p95_mm"] = Value::Null;
    row["depth_status"] = json!(if measured.paired_pixels > 0 { "known" } else { "unknown" });
    if let Some((index, dz)) = worst {
        raw.sort_by(f32::total_cmp);
        #[allow(clippy::cast_precision_loss)]
        let mean = raw.iter().copied().map(f64::from).sum::<f64>() / raw.len() as f64;
        row["overlap_mean_mm"] = json!(mean);
        row["overlap_p95_mm"] = json!(nearest_rank_quantile(&raw, 0.95));
        row["overlap_worst"] = json!({"pixel":target.pixel(index),"dz_mm":dz});
    }
    row
}

fn rank(worst: &mut Value, row: &Value, view: usize, role: super::Role) {
    if row["status"] == "unknown" {
        return;
    }
    for &key in METRICS {
        let Some(value) = row[key].as_f64() else {
            continue;
        };
        if worst[key]["value"]
            .as_f64()
            .is_none_or(|old| if key == "iou" { value < old } else { value > old })
        {
            let pixel = match key {
                "iou" => row.get("extra_pixel").unwrap_or_else(|| &row["missing_pixel"]),
                "missing_pixels" => &row["missing_pixel"],
                "extra_pixels" => &row["extra_pixel"],
                "overlap_mean_mm" | "overlap_p95_mm" => &row["overlap_worst"]["pixel"],
                _ => &row["worst"]["pixel"],
            };
            let side = if key == "missing_pixels" || (key == "iou" && row.get("extra_pixel").is_none()) {
                super::Role::Reference
            } else {
                role
            };
            worst[key] = json!({"view":view,"value":value,"pixel":pixel,"role":side});
        }
    }
}

pub(super) fn compare(study: &Study, receipt: &mut Value) -> Result<Vec<Render>, Error> {
    let mut visible = Vec::new();
    let mut views = Vec::new();
    let mut worst = json!({});
    let mut warnings = super::missed::warnings(&study.plan, &study.inputs)?;
    for index in 0..study.plan.views.len() {
        let images = study.row(index, true)?;
        warnings.extend(study.unseen(index, &images));
        let reference = &images[0];
        let mut row = json!({"view":index,"camera":reference.camera});
        for ((role, _), image) in study.inputs[1..].iter().zip(&images[1..]) {
            let difference = study.difference(reference, image)?;
            for (name, region) in &study.plan.regions {
                let data = metrics(reference, image, &difference, name, region);
                rank(&mut worst[role.name()][name], &data, index, *role);
                if *role == super::Role::Candidate
                    && let Some(before) = row.get("baseline")
                {
                    row["delta"][name] = delta(&data, &before[name], METRICS);
                }
                row[role.name()][name] = data;
            }
        }
        if matches!(study.plan.samples,super::plan::Sampling::Visible{view} if view==index) {
            visible = images;
        }
        views.push(row);
    }
    receipt["views"] = Value::Array(views);
    receipt["worst"] = worst;
    receipt["warnings"] = json!(warnings);
    Ok(visible)
}
