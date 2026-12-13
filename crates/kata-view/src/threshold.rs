//! A face chart stays attached to the head under skinning and morphs.
//!
//! Each yaw
//! defines a binary shadow to one side of a contour. Interpolate its signed
//! distance to the next contour to get the light angle at the zero crossing.
use glam::Vec3;
use kata_model::Mesh;
use serde::Deserialize;

use crate::{Error, image::encode_png};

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
}

impl Face {
    pub fn chart(&self, mesh: &Mesh) -> Result<(Vec<[f32; 2]>, Vec<u8>), Error> {
        let [lo, hi] = kata_model::bounds(mesh.positions.iter().copied()).map(Vec3::from);
        let size = hi - lo;
        if size.x <= 0. || size.y <= 0. || self.resolution == 0 || self.nose_radius <= 0. {
            return Err(Error::Image(
                "face needs positive XY extent, resolution and nose_radius".into(),
            ));
        }
        if self.contours.len() < 2
            || self
                .contours
                .windows(2)
                .any(|pair| pair[0][0] >= pair[1][0] || pair[0][1] >= pair[1][1])
        {
            return Err(Error::Image(
                "contours needs increasing pairs [yaw, shadow edge]".into(),
            ));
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
        let pixels = self.map((hi.y - nose.y) / size.y);
        let dimension = u32::from(self.resolution);
        let png = encode_png(
            [dimension, dimension],
            png::ColorType::Grayscale,
            png::BitDepth::Sixteen,
            &pixels,
        )?;
        Ok((uv, png))
    }

    fn map(&self, nose: f32) -> Vec<u8> {
        let n = self.resolution;
        let coord = |i| (f32::from(i) + 0.5) / f32::from(n);
        let count = usize::from(n).pow(2);
        let mut angles = vec![0.; count];
        let mut prev = vec![0.; count];
        let mut start = 0.;
        for &[yaw, center] in &self.contours {
            let contour: Vec<_> = (0..n)
                .map(|i| {
                    let y = coord(i) - nose;
                    let ridge = self.nose_shadow * (-(y / self.nose_radius).powi(2)).exp();
                    self.cheek.mul_add(y * y, center + ridge)
                })
                .collect();
            let distances = signed_distance(&contour, n);
            for ((angle, &a), &b) in angles.iter_mut().zip(&prev).zip(&distances) {
                if a >= 0. && b < 0. {
                    *angle = (yaw - start).mul_add(a / (a - b), start);
                } else if b >= 0. {
                    *angle = yaw;
                }
            }
            prev = distances;
            start = yaw;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        angles
            .into_iter()
            .flat_map(|yaw| ((yaw / 180. * f32::from(u16::MAX)).round() as u16).to_be_bytes())
            .collect()
    }
}

/// Two chamfer sweeps with subpixel initialization at each row's edge.
fn signed_distance(contour: &[f32], resolution: u16) -> Vec<f32> {
    let width = usize::from(resolution);
    let half = f32::from(resolution) * 0.5;
    let mut distances: Vec<_> = contour
        .iter()
        .flat_map(|&x| {
            let edge = (x + 1.) * half;
            (0..resolution).map(move |col| f32::from(col) + 0.5 - edge)
        })
        .collect();
    for _ in 0..2 {
        for i in width..distances.len() {
            let above = i - width;
            let mut d = distances[above].abs() + 1.;
            if !i.is_multiple_of(width) {
                d = d.min(distances[above - 1].abs() + std::f32::consts::SQRT_2);
            }
            if !(i + 1).is_multiple_of(width) {
                d = d.min(distances[above + 1].abs() + std::f32::consts::SQRT_2);
            }
            distances[i] = d.min(distances[i].abs()).copysign(distances[i]);
        }
        distances.reverse();
    }
    distances
}
