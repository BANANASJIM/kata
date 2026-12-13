//! Fidelity per part: the sheet's own part masks against the character's visible parts, view by view and ranked.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::suboptimal_flops,
    clippy::similar_names
)]

use std::collections::BTreeMap;
use std::path::Path;

use image::RgbaImage;
use kata_model::glob;
use kata_view::Render;
use serde::Deserialize;
use serde_json::{Value, json};

use super::shape::Signed;
use super::{Bundle, Context, Drawing, open_image, rounded};
use crate::Error;

/// Sheet part name to the patterns its character parts match (`*` matches any run of characters).
pub type Mapping = BTreeMap<String, Vec<String>>;

/// One flat-colour label image of a view: `file` (the drawing itself when absent) and the colour of each part.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Labels {
    file: Option<String>,
    legend: BTreeMap<String, [u8; 3]>,
    tolerance: Option<f32>,
}

/// What a view of the sheet says about its parts.
pub struct Sources<'a> {
    pub masks: &'a BTreeMap<String, String>,
    pub labels: Option<&'a Labels>,
}

/// The sheet's parts of one view as pixel masks over the drawing's canvas.
pub fn load(
    root: &Path,
    from: &Sources,
    drawing: &Drawing,
    bundle: &Bundle,
) -> Result<BTreeMap<String, Vec<bool>>, Error> {
    let size = [drawing.image.width(), drawing.image.height()];
    let mut found = BTreeMap::new();
    let open = |file: &str| -> Result<RgbaImage, Error> {
        let path = root.join(file);
        let image = open_image(&path)?;
        if [image.width(), image.height()] != size {
            return Err(Error::Input(format!(
                "{}: {}x{} but the {} view's drawing is {}x{}",
                path.display(),
                image.width(),
                image.height(),
                drawing.name,
                size[0],
                size[1]
            )));
        }
        Ok(image)
    };
    for (name, file) in from.masks {
        let image = open(file)?;
        let (alpha_min, level) = (bundle.alpha_min, bundle.parts.mask_level);
        let see_through = image.pixels().any(|pixel| pixel.0[3] < alpha_min);
        found.insert(
            name.clone(),
            image
                .pixels()
                .map(|pixel| {
                    let [r, g, b, a] = pixel.0;
                    if see_through {
                        a >= alpha_min
                    } else {
                        r.max(g).max(b) >= level
                    }
                })
                .collect(),
        );
    }
    if let Some(labels) = from.labels {
        let image = match &labels.file {
            Some(file) => open(file)?,
            None => drawing.image.clone(),
        };
        let tolerance = labels.tolerance.unwrap_or(bundle.parts.tolerance);
        for (name, key) in &labels.legend {
            found.insert(
                name.clone(),
                image
                    .pixels()
                    .map(|pixel| {
                        let [r, g, b, a] = pixel.0;
                        let distance = [r, g, b]
                            .iter()
                            .zip(key)
                            .map(|(&seen, &want)| (f32::from(seen) - f32::from(want)).powi(2))
                            .sum::<f32>()
                            .sqrt();
                        a >= bundle.alpha_min && distance <= tolerance
                    })
                    .collect(),
            );
        }
    }
    Ok(found)
}

/// The patterns of a sheet part: the request's, else the registration's, else the name itself and what lies under it.
pub fn patterns(name: &str, given: Option<&Mapping>, registered: &Mapping) -> Vec<String> {
    given
        .and_then(|map| map.get(name))
        .or_else(|| registered.get(name))
        .cloned()
        .unwrap_or_else(|| vec![name.to_owned(), format!("{name}.*")])
}

/// The character's pixels that belong to the sheet part: the visible pixels of the parts the patterns match.
pub fn character_mask(render: &Render, patterns: &[String]) -> (Vec<bool>, Vec<String>) {
    let parts: Vec<String> = render.parts.iter().map(ToString::to_string).collect();
    let chosen: Vec<bool> = parts
        .iter()
        .map(|path| patterns.iter().any(|pattern| glob(pattern, path)))
        .collect();
    let mask = render
        .id
        .iter()
        .map(|id| id[0] >= 0 && chosen[id[0] as usize])
        .collect();
    let names = parts
        .into_iter()
        .zip(chosen)
        .filter(|(_, on)| *on)
        .map(|(path, _)| path)
        .collect();
    (mask, names)
}

/// One part of one view.
pub struct Row {
    pub part: String,
    pub view: String,
    pub character_parts: Vec<String>,
    pub iou: f32,
    pub sticks_out_mm: Option<f32>,
    pub falls_short_mm: Option<f32>,
    pub color_distance: Option<f64>,
    pub value: Value,
}

/// The farthest pixel of `flags` from the other silhouette, as a record.
fn worst(flags: &[bool], reach: &[f32], context: &Context, width: usize) -> Option<(f32, Value)> {
    let (pixel, far) = (0..flags.len())
        .filter(|&p| flags[p])
        .map(|p| (p, reach[p]))
        .max_by(|a, b| a.1.total_cmp(&b.1))?;
    let frame = context.frame;
    let (x, y) = ((pixel % width) as f32 + 0.5, (pixel / width) as f32 + 0.5);
    Some((
        far * frame.mm_per_px,
        json!({
            "offset_mm": rounded(far * frame.mm_per_px),
            "height_above_sole_mm": rounded((frame.sole_px - y) * frame.mm_per_px),
            "lateral_mm": rounded((x - frame.axis_px) * frame.mm_per_px),
            "center_px": [rounded(x), rounded(y)],
        }),
    ))
}

fn colour(
    (render, image): (&Render, &RgbaImage),
    (dp, cp): (&Signed, &Signed),
    context: &Context,
) -> Option<(f64, Value)> {
    let interior = context.bundle.interior_px;
    let (mut seen, mut made, mut count) = ([0.0f64; 3], [0.0f64; 3], 0usize);
    for pixel in 0..render.id.len() {
        if dp.inside[pixel] <= interior || cp.inside[pixel] <= interior {
            continue;
        }
        for channel in 0..3 {
            seen[channel] += f64::from(image.as_raw()[pixel * 4 + channel]);
            made[channel] += f64::from(render.color[pixel][channel]);
        }
        count += 1;
    }
    if count < context.bundle.colors.min_pixels {
        return None;
    }
    let mean = |sum: [f64; 3]| sum.map(|total| (total / count as f64).round());
    let (seen, made) = (mean(seen), mean(made));
    let distance = (0..3).map(|c| (seen[c] - made[c]).powi(2)).sum::<f64>().sqrt();
    Some((
        distance,
        json!({"pixels": count, "drawing_rgb": seen, "render_rgb": made, "distance": distance.round()}),
    ))
}

/// Every part the view's masks name, worst first.
pub fn review_view(
    render: &Render,
    drawing: &Drawing,
    masks: &BTreeMap<String, Vec<bool>>,
    patterns_of: &dyn Fn(&str) -> Vec<String>,
    context: &Context,
) -> Vec<Row> {
    let size = [drawing.image.width() as usize, drawing.image.height() as usize];
    let mm = context.frame.mm_per_px;
    let count = |mask: &[bool]| mask.iter().filter(|&&on| on).count();
    let mut rows: Vec<Row> = masks
        .iter()
        .filter(|(_, dp)| dp.iter().any(|&on| on))
        .map(|(name, dp)| {
            let (cp, character_parts) = character_mask(render, &patterns_of(name));
            let (area_d, area_c) = (count(dp), count(&cp));
            let shared = (0..dp.len()).filter(|&p| dp[p] && cp[p]).count();
            let iou = shared as f32 / (area_d + area_c - shared).max(1) as f32;
            let mut value = json!({
                "part": name,
                "character_parts": character_parts,
                "iou": rounded(iou),
                "drawing_area_mm2": rounded(area_d as f32 * mm * mm),
                "character_area_mm2": rounded(area_c as f32 * mm * mm),
                "sticks_out_mm2": rounded((area_c - shared) as f32 * mm * mm),
                "falls_short_mm2": rounded((area_d - shared) as f32 * mm * mm),
            });
            let (mut sticks, mut short, mut distance) = (None, None, None);
            if area_c == 0 {
                value["status"] = json!("no visible character part matches this sheet part");
            } else {
                let (drawn, built) = (Signed::new(dp, size), Signed::new(&cp, size));
                let over: Vec<bool> = (0..dp.len()).map(|p| cp[p] && !dp[p]).collect();
                let under: Vec<bool> = (0..dp.len()).map(|p| dp[p] && !cp[p]).collect();
                sticks = worst(&over, &drawn.outside, context, size[0]);
                short = worst(&under, &built.outside, context, size[0]);
                let tint = colour((render, &drawing.image), (&drawn, &built), context);
                distance = tint.as_ref().map(|t| t.0);
                value["sticks_out"] = sticks.as_ref().map_or(Value::Null, |s| s.1.clone());
                value["falls_short"] = short.as_ref().map_or(Value::Null, |s| s.1.clone());
                value["color"] = tint.map_or(Value::Null, |t| t.1);
            }
            Row {
                part: name.clone(),
                view: drawing.name.clone(),
                character_parts,
                iou,
                sticks_out_mm: sticks.map(|s| s.0),
                falls_short_mm: short.map(|s| s.0),
                color_distance: distance,
                value,
            }
        })
        .collect();
    rows.sort_by(|a, b| a.iou.total_cmp(&b.iou));
    rows
}

/// Each part across the views, worst first.
pub fn summary(views: &[&[Row]]) -> Vec<Value> {
    let mut by_part: BTreeMap<&str, Vec<&Row>> = BTreeMap::new();
    for row in views.iter().flat_map(|rows| rows.iter()) {
        by_part.entry(&row.part).or_default().push(row);
    }
    let top = |rows: &[&Row], pick: &dyn Fn(&Row) -> Option<f32>| {
        rows.iter()
            .filter_map(|row| pick(row).map(|v| (v, row.view.as_str())))
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .map_or(Value::Null, |(v, view)| json!({"offset_mm": rounded(v), "view": view}))
    };
    let mut out: Vec<(f32, Value)> = by_part
        .into_iter()
        .map(|(part, rows)| {
            let worst = rows.iter().min_by(|a, b| a.iou.total_cmp(&b.iou)).expect("a row per part");
            let mean = rows.iter().map(|row| row.iou).sum::<f32>() / rows.len() as f32;
            let colour = rows
                .iter()
                .filter_map(|row| row.color_distance.map(|d| (d, row.view.as_str())))
                .max_by(|a, b| a.0.total_cmp(&b.0))
                .map_or(Value::Null, |(d, view)| json!({"distance": d.round(), "view": view}));
            (
                worst.iou,
                json!({
                    "part": part,
                    "character_parts": worst.character_parts,
                    "worst_iou": rounded(worst.iou),
                    "worst_view": worst.view,
                    "mean_iou": rounded(mean),
                    "iou_by_view": rows.iter().map(|row| (row.view.clone(), rounded(row.iou))).collect::<BTreeMap<_, _>>(),
                    "sticks_out_max": top(&rows, &|row| row.sticks_out_mm),
                    "falls_short_max": top(&rows, &|row| row.falls_short_mm),
                    "color_worst": colour,
                }),
            )
        })
        .collect();
    out.sort_by(|a, b| a.0.total_cmp(&b.0));
    out.into_iter().map(|(_, value)| value).collect()
}
