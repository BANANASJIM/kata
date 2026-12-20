//! Resolve visible pixels on the triangles actually drawn, including posed and cropped views.
use glam::{DVec3, Vec3};
use rayon::prelude::*;

use crate::{Camera, Scene, scene::Shown};

impl Shown<'_> {
    /// The rasterizer rounds edges to a fraction of a pixel, so a ray just outside meets the nearest edge.
    fn meet(&self, face: u32, start: DVec3, ray: DVec3) -> Option<DVec3> {
        let [a, b, c] = self.mesh.indices[face as usize].map(|v| Vec3::from(self.points[v as usize]).as_dvec3());
        let axis = ray * (b - a).cross(c - a).dot(ray).signum();
        let sample = start + ray * ((a - start).dot(ray) / ray.length_squared());
        let weights = [(b, c), (c, a), (a, b)].map(|(u, v)| (u - sample).cross(v - sample).dot(axis).max(0.));
        let sum = weights.iter().sum::<f64>();
        (sum > 0. && sum.is_finite()).then(|| {
            let weights = weights.map(|weight| weight / sum);
            a * weights[0] + b * weights[1] + c * weights[2]
        })
    }
}

/// The depth of every pixel where its own ray meets the triangle it shows, in metres along the forward axis. This
/// holds on any adapter, while what a GPU interpolates is off by its rounding of edges.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn depths(camera: &Camera, size: [u32; 2], scene: &Scene, id: &[[i32; 2]]) -> Vec<f32> {
    let eye = camera.eye();
    let [.., forward] = camera.axes();
    id.par_iter()
        .enumerate()
        .map(|(index, &[part, face])| {
            if part < 0 {
                return f32::INFINITY;
            }
            let surface = &scene.shown[part as usize];
            let [start, ray] = camera.ray(size, centre(at(size, index)));
            let point = surface.meet(face.cast_unsigned(), start, ray).unwrap_or_else(|| {
                Vec3::from(surface.points[surface.mesh.indices[face as usize][0] as usize]).as_dvec3()
            });
            (point - eye).dot(forward) as f32
        })
        .collect()
}

#[allow(clippy::cast_possible_truncation)]
const fn at([width, _]: [u32; 2], index: usize) -> [u32; 2] {
    [(index % width as usize) as u32, (index / width as usize) as u32]
}

fn centre(pixel: [u32; 2]) -> [f64; 2] {
    pixel.map(|side| f64::from(side) + 0.5)
}
