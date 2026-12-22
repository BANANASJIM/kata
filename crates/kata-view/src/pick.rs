//! Resolve visible pixels on the triangles and curve ribbons actually drawn, including posed and cropped views.
use glam::{DVec3, Vec3};
use rayon::prelude::*;

use crate::scene::Shown;
use crate::vertices::{curve_widths, edge_direction, ribbon_tangents};
use crate::{Camera, Scene};

struct CurveCache {
    tangents: Vec<Option<[f32; 3]>>,
    widths: Vec<f32>,
}

fn meet_triangle_exact(a: DVec3, b: DVec3, c: DVec3, start: DVec3, ray: DVec3) -> Option<DVec3> {
    let axis = ray * (b - a).cross(c - a).dot(ray).signum();
    let sample = start + ray * ((a - start).dot(ray) / ray.length_squared());
    let raw = [(b, c), (c, a), (a, b)].map(|(u, v)| (u - sample).cross(v - sample).dot(axis));
    let sum = raw.iter().sum::<f64>();
    let eps = -1e-9 * sum.abs().max(1.0);
    if sum > 0. && sum.is_finite() && raw.iter().all(|&w| w >= eps) {
        let weights = raw.map(|w| w.max(0.) / sum);
        return Some(a * weights[0] + b * weights[1] + c * weights[2]);
    }
    None
}

fn meet_triangle_clamped(a: DVec3, b: DVec3, c: DVec3, start: DVec3, ray: DVec3) -> Option<DVec3> {
    let axis = ray * (b - a).cross(c - a).dot(ray).signum();
    let sample = start + ray * ((a - start).dot(ray) / ray.length_squared());
    let weights = [(b, c), (c, a), (a, b)].map(|(u, v)| (u - sample).cross(v - sample).dot(axis).max(0.));
    let sum = weights.iter().sum::<f64>();
    (sum > 0. && sum.is_finite()).then(|| {
        let weights = weights.map(|weight| weight / sum);
        a * weights[0] + b * weights[1] + c * weights[2]
    })
}

fn ribbon_offset(
    pos: DVec3,
    tangent: DVec3,
    half_width: f64,
    eye: DVec3,
    axes: [DVec3; 3],
    perspective: bool,
) -> DVec3 {
    let [right, up, forward] = axes;
    let view_dir = if perspective {
        (eye - pos).try_normalize().unwrap_or(-forward)
    } else {
        -forward
    };
    let side = view_dir
        .cross(tangent)
        .try_normalize()
        .or_else(|| up.cross(tangent).try_normalize())
        .unwrap_or(right);
    side * half_width
}

fn ray_distance_sq(point: DVec3, start: DVec3, ray: DVec3) -> f64 {
    let diff = point - start;
    let proj = diff - ray * (diff.dot(ray) / ray.length_squared());
    proj.length_squared()
}

impl Shown<'_> {
    /// The rasterizer rounds edges to a fraction of a pixel, so a ray just outside meets the nearest edge.
    fn meet(&self, face: u32, start: DVec3, ray: DVec3) -> Option<DVec3> {
        let [a, b, c] = self.mesh.indices[face as usize].map(|v| Vec3::from(self.points[v as usize]).as_dvec3());
        meet_triangle_clamped(a, b, c, start, ray)
    }

    fn meet_ribbon(
        &self,
        edge_idx: u32,
        cache: &CurveCache,
        camera: &Camera,
        start: DVec3,
        ray: DVec3,
    ) -> Option<DVec3> {
        let [u_raw, v_raw] = self.edges[edge_idx as usize];
        let (u, v) = (u_raw as usize, v_raw as usize);
        let p_u = Vec3::from(self.points[u]).as_dvec3();
        let p_v = Vec3::from(self.points[v]).as_dvec3();
        let dir = edge_direction(self.points[u], self.points[v]);
        let t_u = Vec3::from(cache.tangents[u].unwrap_or(dir)).as_dvec3();
        let t_v = Vec3::from(cache.tangents[v].unwrap_or(dir)).as_dvec3();
        let eye = camera.eye();
        let axes = camera.axes();
        let perspective = camera.is_perspective();
        let off_u = ribbon_offset(p_u, t_u, 0.5 * f64::from(cache.widths[u]), eye, axes, perspective);
        let off_v = ribbon_offset(p_v, t_v, 0.5 * f64::from(cache.widths[v]), eye, axes, perspective);
        let (u_minus, u_plus) = (p_u - off_u, p_u + off_u);
        let (v_minus, v_plus) = (p_v - off_v, p_v + off_v);

        if let Some(hit) = meet_triangle_exact(u_minus, v_minus, v_plus, start, ray) {
            return Some(hit);
        }
        if let Some(hit) = meet_triangle_exact(u_minus, v_plus, u_plus, start, ray) {
            return Some(hit);
        }
        let c0 = meet_triangle_clamped(u_minus, v_minus, v_plus, start, ray);
        let c1 = meet_triangle_clamped(u_minus, v_plus, u_plus, start, ray);
        match (c0, c1) {
            (Some(h0), Some(h1)) => {
                if ray_distance_sq(h0, start, ray) <= ray_distance_sq(h1, start, ray) {
                    Some(h0)
                } else {
                    Some(h1)
                }
            }
            (Some(h), None) | (None, Some(h)) => Some(h),
            (None, None) => None,
        }
    }
}

/// The depth of every pixel where its own ray meets the triangle or curve ribbon it shows, in metres along the
/// forward axis. This holds on any adapter, while what a GPU interpolates is off by its rounding of edges.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn depths(camera: &Camera, size: [u32; 2], scene: &Scene, id: &[[i32; 2]], default_curve_width: f32) -> Vec<f32> {
    let eye = camera.eye();
    let [.., forward] = camera.axes();
    let caches: Vec<Option<CurveCache>> = scene
        .shown
        .iter()
        .map(|part| {
            part.is_curves().then(|| CurveCache {
                tangents: ribbon_tangents(part.points, part.edges),
                widths: curve_widths(part.mesh, default_curve_width),
            })
        })
        .collect();
    id.par_iter()
        .enumerate()
        .map(|(index, &[part, prim])| {
            if part < 0 {
                return f32::INFINITY;
            }
            let surface = &scene.shown[part as usize];
            let [start, ray] = camera.ray(size, centre(at(size, index)));
            let point = caches[part as usize].as_ref().map_or_else(
                || {
                    surface.meet(prim.cast_unsigned(), start, ray).unwrap_or_else(|| {
                        Vec3::from(surface.points[surface.mesh.indices[prim as usize][0] as usize]).as_dvec3()
                    })
                },
                |cache| {
                    surface
                        .meet_ribbon(prim.cast_unsigned(), cache, camera, start, ray)
                        .unwrap_or_else(|| {
                            let [u, v] = surface.edges[prim as usize];
                            0.5 * (Vec3::from(surface.points[u as usize]).as_dvec3()
                                + Vec3::from(surface.points[v as usize]).as_dvec3())
                        })
                },
            );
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
