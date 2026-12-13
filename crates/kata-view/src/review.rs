//! Geometry review tools over two renders from one camera: signed depth difference, feature overlay, per-feature
//! metrics and relief clay. They read the geometry pass (ID, normal, depth) and never the shading.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

use std::collections::BTreeMap;

use glam::Vec3;
use kata_model::SemanticPath;
use serde::{Deserialize, Serialize};

use crate::image::{byte, encode_png};
use crate::scene::matches_name;
use crate::{Error, Render};

const MM: f32 = 1000.0;

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub scale_mm: f32,
    pub fine_scale_mm: f32,
    pub ramp: Vec<RampStop>,
    pub panel: [u8; 3],
    pub unpaired: [u8; 3],
    pub stripe: [u32; 2],
    pub min_facing: f32,
    pub max_jump_mm: f32,
    pub expand: u32,
    pub overlay: OverlayColors,
    pub relief: Relief,
    pub features: BTreeMap<String, Vec<String>>,
    pub overlay_features: Vec<String>,
}

/// A colour of the signed scale at `at`, in units of the scale (-1 is the most behind, 1 the most in front).
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RampStop {
    pub at: f32,
    pub color: [u8; 3],
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OverlayColors {
    pub target: [u8; 3],
    pub fit: [u8; 3],
    pub both: [u8; 3],
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Relief {
    pub light: [f32; 2],
    pub detail_mm: f32,
    pub context_mm: f32,
    pub detail_gain: f32,
    pub contrast_gain: f32,
    pub amplitude: f32,
    pub offset: f32,
    pub facing_gain: f32,
    pub tint: [f32; 3],
}

#[derive(Clone, Debug)]
pub struct Picture {
    pub size: [u32; 2],
    pub rgba: Vec<[u8; 4]>,
}

impl Picture {
    pub fn png(&self) -> Result<Vec<u8>, Error> {
        encode_png(
            self.size,
            png::ColorType::Rgba,
            png::BitDepth::Eight,
            self.rgba.as_flattened(),
        )
    }

    fn filled(size: [u32; 2], color: [u8; 3]) -> Self {
        Self {
            size,
            rgba: vec![[color[0], color[1], color[2], u8::MAX]; size[0] as usize * size[1] as usize],
        }
    }
}

fn same_camera(target: &Render, fit: &Render) -> Result<(), Error> {
    let aligned = crate::Camera {
        far: target.camera.far,
        ..fit.camera
    };
    if aligned == target.camera {
        Ok(())
    } else {
        Err(Error::Review(
            "the two renders came from different cameras; render both through one camera, as the review ops do".into(),
        ))
    }
}

/// Signed depth difference in millimetres: target depth minus fit depth, so positive is the fit nearer the camera.
/// NaN where the pixel has no trustworthy pair.
#[derive(Clone, Debug)]
pub struct Difference {
    pub size: [u32; 2],
    pub signed_mm: Vec<f32>,
    covered: Vec<bool>,
}

impl Difference {
    /// Pairs the pixels both renders cover with the same layer label, facing the camera, within the jump limit.
    pub fn new(
        target: &Render,
        fit: &Render,
        layer: &dyn Fn(&SemanticPath) -> String,
        settings: &Settings,
    ) -> Result<Self, Error> {
        same_camera(target, fit)?;
        let labels = |render: &Render| -> Vec<String> { render.parts.iter().map(layer).collect() };
        let (target_labels, fit_labels) = (labels(target), labels(fit));
        let forward = Vec3::from(target.camera.forward);
        let facing = |normal: [f32; 3]| Vec3::from(normal).dot(forward).abs() > settings.min_facing;
        let mut covered = Vec::with_capacity(target.id.len());
        let signed_mm = (0..target.id.len())
            .map(|pixel| {
                let (t, f) = (target.id[pixel], fit.id[pixel]);
                covered.push(t[0] >= 0 || f[0] >= 0);
                let paired = t[0] >= 0
                    && f[0] >= 0
                    && target_labels[t[0] as usize] == fit_labels[f[0] as usize]
                    && facing(target.normal[pixel])
                    && facing(fit.normal[pixel]);
                let dz = (target.depth[pixel] - fit.depth[pixel]) * MM;
                if paired && dz.abs() < settings.max_jump_mm {
                    dz
                } else {
                    f32::NAN
                }
            })
            .collect();
        Ok(Self {
            size: target.size,
            signed_mm,
            covered,
        })
    }

    #[must_use]
    pub fn paired(&self) -> usize {
        self.signed_mm.iter().filter(|dz| dz.is_finite()).count()
    }

    /// Pixels whose difference lies beyond `scale_mm` and so show the end colour.
    #[must_use]
    pub fn clipped(&self, scale_mm: f32) -> usize {
        self.signed_mm.iter().filter(|dz| dz.abs() > scale_mm).count()
    }

    /// The difference on the fixed colour scale, ±`scale_mm`; striped where a pixel is covered but unpaired.
    #[must_use]
    pub fn picture(&self, scale_mm: f32, settings: &Settings) -> Picture {
        let [width, _] = self.size;
        let rgba = self
            .signed_mm
            .iter()
            .zip(&self.covered)
            .enumerate()
            .map(|(pixel, (&dz, &covered))| {
                let [x, y] = [pixel as u32 % width, pixel as u32 / width];
                let [period, thick] = settings.stripe;
                let color = if dz.is_finite() {
                    ramp(&settings.ramp, dz / scale_mm)
                } else if covered && (x + y) % period < thick {
                    settings.unpaired
                } else {
                    settings.panel
                };
                [color[0], color[1], color[2], u8::MAX]
            })
            .collect();
        Picture { size: self.size, rgba }
    }
}

fn ramp(stops: &[RampStop], at: f32) -> [u8; 3] {
    let at = at.clamp(-1.0, 1.0);
    let upper = stops
        .iter()
        .position(|stop| stop.at >= at)
        .unwrap_or(stops.len() - 1)
        .max(1);
    let (low, high) = (&stops[upper - 1], &stops[upper]);
    let t = ((at - low.at) / (high.at - low.at)).clamp(0.0, 1.0);
    [0, 1, 2].map(|axis| {
        byte((f32::from(high.color[axis]) - f32::from(low.color[axis])).mul_add(t, f32::from(low.color[axis])) / 255.0)
    })
}

/// Match semantic names on whole parts and on the original triangle IDs of their regions.
#[must_use]
pub fn mask(render: &Render, patterns: &[String]) -> Vec<bool> {
    let matches = |name: &str| patterns.iter().any(|p| matches_name(p, name));
    let selected: Vec<_> = render
        .parts
        .iter()
        .zip(&render.regions)
        .map(|(path, regions)| {
            let mut faces = std::collections::BTreeSet::new();
            for (name, ids) in regions {
                if matches(name) {
                    faces.extend(ids.iter().copied());
                }
            }
            (matches(path.as_str()), faces)
        })
        .collect();
    render
        .id
        .iter()
        .map(|&[part, face]| {
            part >= 0 && (selected[part as usize].0 || selected[part as usize].1.contains(&(face as u32)))
        })
        .collect()
}

/// Target-only, fit-only and shared pixels of a feature, two colours over a panel; `expand` widens only the
/// differences on screen.
#[must_use]
pub fn overlay(target: &[bool], fit: &[bool], size: [u32; 2], expand: u32, settings: &Settings) -> Picture {
    let only = |a: &[bool], b: &[bool]| -> Vec<bool> { a.iter().zip(b).map(|(&a, &b)| a && !b).collect() };
    let (target_only, fit_only) = (only(target, fit), only(fit, target));
    let widen = |grown: &[bool], other: &[bool]| {
        let mut grown = grown.to_vec();
        for _ in 0..expand {
            grown = dilate(&grown, size);
        }
        grown
            .iter()
            .zip(other)
            .map(|(&on, &blocked)| on && !blocked)
            .collect::<Vec<_>>()
    };
    let (target_shown, fit_shown) = (widen(&target_only, &fit_only), widen(&fit_only, &target_only));
    let mut picture = Picture::filled(size, settings.panel);
    for (pixel, texel) in picture.rgba.iter_mut().enumerate() {
        let color = if target_shown[pixel] {
            Some(settings.overlay.target)
        } else if fit_shown[pixel] {
            Some(settings.overlay.fit)
        } else if target[pixel] && fit[pixel] {
            Some(settings.overlay.both)
        } else {
            None
        };
        if let Some([r, g, b]) = color {
            *texel = [r, g, b, u8::MAX];
        }
    }
    picture
}

fn dilate(mask: &[bool], [width, height]: [u32; 2]) -> Vec<bool> {
    let (width, height) = (width as usize, height as usize);
    (0..mask.len())
        .map(|pixel| {
            let (x, y) = (pixel % width, pixel / width);
            mask[pixel]
                || (x > 0 && mask[pixel - 1])
                || (x + 1 < width && mask[pixel + 1])
                || (y > 0 && mask[pixel - width])
                || (y + 1 < height && mask[pixel + width])
        })
        .collect()
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Known,
    Unknown,
}

#[derive(Clone, Debug, Serialize)]
pub struct Hit {
    pub part: String,
    pub face: i32,
}

#[derive(Clone, Debug, Serialize)]
pub struct Worst {
    pub pixel: [u32; 2],
    pub dz_mm: f32,
    pub point: [f32; 3],
    pub target: Hit,
    pub fit: Hit,
}

#[derive(Clone, Debug, Serialize)]
pub struct FeatureReport {
    pub status: Status,
    pub reason: Option<String>,
    pub target_pixels: usize,
    pub fit_pixels: usize,
    pub iou: Option<f32>,
    pub centroid_shift_mm: Option<[f32; 2]>,
    pub paired_pixels: usize,
    pub dz_median_mm: Option<f32>,
    pub dz_abs_p95_mm: Option<f32>,
    pub worst: Option<Worst>,
}

fn centroid(mask: &[bool], width: usize) -> Option<[f32; 2]> {
    let (mut sum, mut count) = ([0.0f64; 2], 0usize);
    for pixel in (0..mask.len()).filter(|&pixel| mask[pixel]) {
        sum[0] += (pixel % width) as f64 + 0.5;
        sum[1] += (pixel / width) as f64 + 0.5;
        count += 1;
    }
    (count > 0).then(|| sum.map(|total| (total / count as f64) as f32))
}

fn quantile(sorted: &[f32], q: f32) -> f32 {
    sorted[((sorted.len() - 1) as f32 * q).round() as usize]
}

/// One feature of a view, `unknown` when the reference does not show it at all.
///
/// Coverage overlap, centroid shift in the view plane (right and up, mm), the signed depth difference where both
/// renders show it, and the worst pixel with the faces to go back to.
#[must_use]
pub fn measure(
    target: &Render,
    fit: &Render,
    difference: &Difference,
    (target_mask, fit_mask): (&[bool], &[bool]),
    name: &str,
) -> FeatureReport {
    let count = |mask: &[bool]| mask.iter().filter(|&&on| on).count();
    let (target_pixels, fit_pixels) = (count(target_mask), count(fit_mask));
    let empty = FeatureReport {
        status: Status::Known,
        reason: None,
        target_pixels,
        fit_pixels,
        iou: None,
        centroid_shift_mm: None,
        paired_pixels: 0,
        dz_median_mm: None,
        dz_abs_p95_mm: None,
        worst: None,
    };
    if target_pixels == 0 {
        return FeatureReport {
            status: Status::Unknown,
            reason: Some(format!("the reference shows no {name} in this view")),
            ..empty
        };
    }
    let width = target.size[0] as usize;
    let shared = target_mask.iter().zip(fit_mask).filter(|&(&a, &b)| a && b).count();
    let union = target_pixels + fit_pixels - shared;
    let mut depths: Vec<f32> = (0..target_mask.len())
        .filter(|&pixel| target_mask[pixel])
        .map(|pixel| target.depth[pixel])
        .collect();
    depths.sort_by(f32::total_cmp);
    let millimetres = target.camera.pixel(quantile(&depths, 0.5)) * MM;
    let shift = centroid(target_mask, width)
        .zip(centroid(fit_mask, width))
        .map(|(t, f)| [(f[0] - t[0]) * millimetres, (t[1] - f[1]) * millimetres]);
    let paired: Vec<usize> = (0..target_mask.len())
        .filter(|&pixel| target_mask[pixel] && fit_mask[pixel] && difference.signed_mm[pixel].is_finite())
        .collect();
    let mut signed: Vec<f32> = paired.iter().map(|&pixel| difference.signed_mm[pixel]).collect();
    signed.sort_by(f32::total_cmp);
    let mut magnitudes: Vec<f32> = signed.iter().map(|dz| dz.abs()).collect();
    magnitudes.sort_by(f32::total_cmp);
    let worst = paired
        .iter()
        .copied()
        .max_by(|&a, &b| difference.signed_mm[a].abs().total_cmp(&difference.signed_mm[b].abs()))
        .map(|pixel| {
            let at = [(pixel % width) as u32, (pixel / width) as u32];
            let hit = |render: &Render| Hit {
                part: render.parts[render.id[pixel][0] as usize].to_string(),
                face: render.id[pixel][1],
            };
            Worst {
                pixel: at,
                dz_mm: difference.signed_mm[pixel],
                point: target
                    .camera
                    .unproject([at[0] as f32 + 0.5, at[1] as f32 + 0.5], target.depth[pixel]),
                target: hit(target),
                fit: hit(fit),
            }
        });
    FeatureReport {
        iou: Some(shared as f32 / union as f32),
        centroid_shift_mm: shift,
        paired_pixels: paired.len(),
        dz_median_mm: (!signed.is_empty()).then(|| quantile(&signed, 0.5)),
        dz_abs_p95_mm: (!magnitudes.is_empty()).then(|| quantile(&magnitudes, 0.95)),
        worst,
        ..empty
    }
}

/// Grazing light plus local normal contrast: a clay view that shows relief a flat face hides. Only normals and
/// coverage are read, so decals and colours play no part.
#[must_use]
pub fn relief(render: &Render, covered: &[bool], settings: &Settings) -> Picture {
    let tuning = &settings.relief;
    let (right, up, forward) = (
        Vec3::from(render.camera.right),
        Vec3::from(render.camera.up),
        Vec3::from(render.camera.forward),
    );
    let weight: Vec<f32> = covered.iter().map(|&on| f32::from(u8::from(on))).collect();
    let view: Vec<[f32; 3]> = render
        .normal
        .iter()
        .map(|&normal| {
            let normal = Vec3::from(normal);
            let [x, y, z] = [normal.dot(right), normal.dot(up), -normal.dot(forward)];
            if z < 0.0 { [-x, -y, -z] } else { [x, y, z] }
        })
        .collect();
    let mut depths: Vec<f32> = (0..covered.len())
        .filter(|&pixel| covered[pixel])
        .map(|pixel| render.depth[pixel])
        .collect();
    depths.sort_by(f32::total_cmp);
    let pixel_mm = depths
        .first()
        .map_or(1.0, |_| render.camera.pixel(quantile(&depths, 0.5)) * MM);
    let light: Vec<f32> = view
        .iter()
        .map(|[x, y, _]| tuning.light[0].mul_add(*x, tuning.light[1] * y))
        .collect();
    let detail = blur(&light, &weight, render.size, tuning.detail_mm / pixel_mm);
    let context = blur(&light, &weight, render.size, tuning.context_mm / pixel_mm);
    let mut picture = Picture::filled(render.size, settings.panel);
    for (pixel, texel) in picture.rgba.iter_mut().enumerate() {
        if !covered[pixel] {
            continue;
        }
        let [_, _, facing] = view[pixel];
        let local = detail[pixel];
        let swing = tuning
            .detail_gain
            .mul_add(local, tuning.contrast_gain * (local - context[pixel]));
        let tone = tuning
            .facing_gain
            .mul_add(facing, tuning.amplitude.mul_add(swing.tanh(), tuning.offset));
        let [r, g, b] = tuning.tint.map(|tint| byte(tone * tint / 255.0));
        *texel = [r, g, b, u8::MAX];
    }
    picture
}

/// Mask-normalised Gaussian blur, as three box passes.
fn blur(values: &[f32], weight: &[f32], [width, height]: [u32; 2], sigma: f32) -> Vec<f32> {
    let radius = ((12.0 * sigma * sigma / 3.0 + 1.0).sqrt() - 1.0)
        .mul_add(0.5, 0.0)
        .round()
        .max(0.0) as usize;
    let smooth = |array: &[f32]| {
        let mut array = array.to_vec();
        for _ in 0..3 {
            array = boxed(&array, [width as usize, height as usize], radius);
        }
        array
    };
    let top = smooth(&values.iter().zip(weight).map(|(v, w)| v * w).collect::<Vec<_>>());
    let bottom = smooth(weight);
    top.iter().zip(&bottom).map(|(t, b)| t / b.max(1e-3)).collect()
}

fn boxed(array: &[f32], [width, height]: [usize; 2], radius: usize) -> Vec<f32> {
    let line = |get: &dyn Fn(usize) -> f32, put: &mut dyn FnMut(usize, f32), length: usize| {
        let mut sum: f32 = (0..=radius.min(length - 1)).map(get).sum();
        for at in 0..length {
            put(at, sum);
            if at + radius + 1 < length {
                sum += get(at + radius + 1);
            }
            if at >= radius {
                sum -= get(at - radius);
            }
        }
    };
    let mut across = vec![0.0; array.len()];
    for row in 0..height {
        let mut out = vec![0.0; width];
        line(&|x| array[row * width + x], &mut |x, value| out[x] = value, width);
        across[row * width..][..width].copy_from_slice(&out);
    }
    let mut down = vec![0.0; array.len()];
    for column in 0..width {
        let mut out = vec![0.0; height];
        line(&|y| across[y * width + column], &mut |y, value| out[y] = value, height);
        for (y, value) in out.into_iter().enumerate() {
            down[y * width + column] = value;
        }
    }
    down
}
