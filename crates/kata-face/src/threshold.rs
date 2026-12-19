//! An angular shadow chart stays attached under skinning and morphs.
use std::collections::BTreeMap;

use glam::Vec3;
use image::{ExtendedColorType, ImageEncoder, codecs::png::PngEncoder};
use kata_model::{Image, Mesh};
use serde::{Deserialize, Serialize};

use crate::Error;

pub const FACE: &str = include_str!("../../../assets/shading/face.json");

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Face {
    pub resolution: u16,
    pub detail: f32,
    pub nose: String,
    pub nose_height: f32,
    pub nose_radius: f32,
    pub nose_shadow: f32,
    pub cheek: f32,
    pub contours: Vec<[f32; 2]>,
    pub targets: Vec<(f32, String)>,
}

pub struct Chart {
    pub uv: Vec<[f32; 2]>,
    pub png: Vec<u8>,
    pub conflicts: Vec<Conflict>,
}

#[derive(Serialize)]
pub struct Conflict {
    yaw: f32,
    pixels: usize,
    // Inclusive horizontal runs let an editor select the exact conflicting texels.
    runs: Vec<[usize; 3]>,
}

impl Face {
    pub fn chart(&self, mesh: &Mesh, images: &BTreeMap<String, Image>) -> Result<Chart, Error> {
        let [lo, hi] = kata_model::bounds(mesh.positions.iter().copied()).map(Vec3::from);
        let size = hi - lo;
        if size.x <= 0. || size.y <= 0. || self.resolution == 0 {
            return Err(Error("face needs positive XY extent and resolution".into()));
        }
        let nose = mesh.landmarks.get(&self.nose).map_or_else(
            || Vec3::new(f32::midpoint(hi.x, lo.x), self.nose_height.mul_add(size.y, lo.y), hi.z),
            |anchor| {
                mesh.indices[anchor.face as usize]
                    .iter()
                    .zip(anchor.barycentric)
                    .map(|(&i, w)| Vec3::from(mesh.positions[i as usize]) * w)
                    .sum()
            },
        );
        let radius = (hi.x - nose.x).max(nose.x - lo.x);
        let uv = mesh
            .positions
            .iter()
            .map(|&[x, y, _]| [0.5 + (x - nose.x) / (2. * radius), (hi.y - y) / size.y])
            .collect();
        let mut fit = Fit::new(self.resolution);
        if self.targets.is_empty() {
            self.contour_map((hi.y - nose.y) / size.y, &mut fit)?;
        } else {
            if self.targets.len() < 2 || self.targets.windows(2).any(|p| p[0].0 >= p[1].0) {
                return Err(Error("targets need at least two increasing [yaw, image] pairs".into()));
            }
            for (yaw, key) in &self.targets {
                let image = images
                    .get(key)
                    .ok_or_else(|| Error(format!("unknown face target {key}")))?;
                fit.paint(*yaw, key, image)?;
            }
        }
        let dimension = u32::from(self.resolution);
        let mut png = Vec::new();
        PngEncoder::new(&mut png)
            .write_image(&fit.pixels(), dimension, dimension, ExtendedColorType::L16)
            .map_err(|e| Error(e.to_string()))?;
        Ok(Chart {
            uv,
            png,
            conflicts: fit.conflicts,
        })
    }

    fn contour_map(&self, nose: f32, fit: &mut Fit) -> Result<(), Error> {
        if self.nose_radius <= 0.
            || self.contours.len() < 2
            || self
                .contours
                .windows(2)
                .any(|p| p[0][0] >= p[1][0] || p[0][1] >= p[1][1])
        {
            return Err(Error(
                "need positive nose_radius and increasing contours [yaw, shadow edge]".into(),
            ));
        }
        let n = self.resolution;
        let half = f32::from(n) * 0.5;
        for &[yaw, center] in &self.contours {
            let mut distances = Vec::with_capacity(fit.angles.len());
            for row in 0..n {
                let y = (f32::from(row) + 0.5) / f32::from(n) - nose;
                let ridge = self.nose_shadow * (-(y / self.nose_radius).powi(2)).exp();
                let cheek = self.cheek * (y / self.nose_radius).tanh() * (1. - center.abs()).max(0.);
                let edge = (center + ridge + cheek + 1.) * half;
                distances.extend((0..n).map(|col| f32::from(col) + 0.5 - edge));
            }
            fit.add(yaw, distances)?;
        }
        Ok(())
    }
}

struct Fit {
    side: u16,
    angles: Vec<f32>,
    previous: Vec<f32>,
    yaw: f32,
    conflicts: Vec<Conflict>,
}

impl Fit {
    fn new(side: u16) -> Self {
        Self {
            side,
            angles: vec![0.; usize::from(side).pow(2)],
            previous: Vec::new(),
            yaw: 0.,
            conflicts: Vec::new(),
        }
    }

    fn paint(&mut self, yaw: f32, key: &str, image: &Image) -> Result<(), Error> {
        let mask = image::load_from_memory(&image.data).map_err(|e| Error(format!("{key}: {e}")))?;
        let size = u32::from(self.side);
        if mask.width() != size || mask.height() != size {
            return Err(Error(format!("face target {key} must be {size} by {size}")));
        }
        let mut lit: Vec<_> = mask
            .into_luma8()
            .into_raw()
            .into_iter()
            .map(|x| x > u8::MAX / 2)
            .collect();
        let mut conflict = Conflict {
            yaw,
            pixels: 0,
            runs: Vec::new(),
        };
        let n = usize::from(self.side);
        for (i, (&d, on)) in self.previous.iter().zip(&mut lit).enumerate() {
            if d < 0. && *on {
                *on = false;
                conflict.pixels += 1;
                let (y, x) = (i / n, i % n);
                if let Some([row, _, end]) = conflict.runs.last_mut()
                    && *row == y
                    && *end + 1 == x
                {
                    *end = x;
                } else {
                    conflict.runs.push([y, x, x]);
                }
            }
        }
        if conflict.pixels > 0 {
            self.conflicts.push(conflict);
        }
        self.add(yaw, mask_edges(&lit, n))
    }

    fn add(&mut self, yaw: f32, mut distances: Vec<f32>) -> Result<(), Error> {
        if !(0.0..=180.).contains(&yaw) {
            return Err(Error("face yaw must be in [0, 180] degrees".into()));
        }
        propagate(&mut distances, usize::from(self.side));
        for (i, (angle, &d)) in self.angles.iter_mut().zip(&distances).enumerate() {
            if d >= 0. {
                *angle = 180.;
            } else if let Some(&prev) = self.previous.get(i)
                && prev >= 0.
            {
                *angle = (yaw - self.yaw).mul_add(prev / (prev - d), self.yaw);
            }
        }
        self.previous = distances;
        self.yaw = yaw;
        Ok(())
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn pixels(&self) -> Vec<u8> {
        self.angles
            .iter()
            .flat_map(|yaw| ((yaw / 180. * f32::from(u16::MAX)).round() as u16).to_ne_bytes())
            .collect()
    }
}

fn mask_edges(lit: &[bool], n: usize) -> Vec<f32> {
    let mut distances = vec![f32::INFINITY; lit.len()];
    for (i, &on) in lit.iter().enumerate() {
        for other in [(i % n != 0).then(|| i - 1), i.checked_sub(n)].into_iter().flatten() {
            if on != lit[other] {
                distances[i] = 0.5;
                distances[other] = 0.5;
            }
        }
    }
    // A uniform key has no internal edge. Put it just outside the chart.
    if distances.iter().all(|d| d.is_infinite()) {
        for row in distances.chunks_exact_mut(n) {
            row[if lit[0] { 0 } else { n - 1 }] = 0.5;
        }
    }
    for (d, &on) in distances.iter_mut().zip(lit) {
        if !on {
            *d = -*d;
        }
    }
    distances
}

/// Two chamfer sweeps. Preserve the side of the original boundary at each pixel.
fn propagate(distances: &mut [f32], width: usize) {
    for _ in 0..2 {
        for i in 0..distances.len() {
            let mut d = distances[i].abs();
            if !i.is_multiple_of(width) {
                d = d.min(distances[i - 1].abs() + 1.);
            }
            if let Some(above) = i.checked_sub(width) {
                d = d.min(distances[above].abs() + 1.);
                if !i.is_multiple_of(width) {
                    d = d.min(distances[above - 1].abs() + std::f32::consts::SQRT_2);
                }
                if !(i + 1).is_multiple_of(width) {
                    d = d.min(distances[above + 1].abs() + std::f32::consts::SQRT_2);
                }
            }
            distances[i] = d.copysign(distances[i]);
        }
        distances.reverse();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn encodes_l16_png_in_native_endian_order() {
        let mut fit = Fit::new(2);
        fit.angles = vec![0., 90., 180., 90.];
        let mut png = Vec::new();
        PngEncoder::new(&mut png)
            .write_image(&fit.pixels(), 2, 2, ExtendedColorType::L16)
            .expect("encode l16 png");
        let decoded = image::load_from_memory(&png).expect("decode l16 png").into_luma16();
        assert_eq!(decoded.get_pixel(0, 0)[0], 0);
        assert_eq!(decoded.get_pixel(1, 0)[0], 0x8000);
        assert_eq!(decoded.get_pixel(0, 1)[0], u16::MAX);
        assert_eq!(decoded.get_pixel(1, 1)[0], 0x8000);
    }
}
