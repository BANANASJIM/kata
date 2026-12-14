//! Resolve visible pixels on the triangles actually drawn, including posed and cropped views.
use glam::Vec3;
use kata_model::{Anchor, Column, SemanticPath};
use serde::Serialize;

use crate::Render;

#[derive(Clone, Debug)]
pub struct Surface {
    points: Column<[f32; 3]>,
    indices: Column<[u32; 3]>,
    point_ids: Column<u64>,
    triangle_face_ids: Column<u64>,
}

pub fn surfaces(scene: &crate::Scene) -> Vec<Surface> {
    scene
        .shown
        .iter()
        .map(|part| {
            let faces = part.mesh.face_keys();
            Surface {
                points: part.points.clone(),
                indices: part.mesh.indices.clone(),
                point_ids: part.mesh.point_keys().into(),
                triangle_face_ids: part
                    .mesh
                    .triangle_polygons()
                    .into_iter()
                    .map(|face| faces[face as usize])
                    .collect(),
            }
        })
        .collect()
}

#[derive(Debug, Serialize)]
pub struct SurfaceHit<'a> {
    pub path: &'a SemanticPath,
    pub anchor: Anchor,
    pub face_id: u64,
    pub point_ids: [u64; 3],
    pub point: [f32; 3],
    pub normal: [f32; 3],
}

impl Render {
    /// Local window coordinates. The point and normal are posed, the anchor also works at rest.
    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn surface_hit(&self, pixel: [u32; 2]) -> Option<SurfaceHit<'_>> {
        let [column, row] = pixel;
        if column >= self.size[0] || row >= self.size[1] {
            return None;
        }
        let index = row as usize * self.size[0] as usize + column as usize;
        let [part, face] = self.id[index];
        let part = usize::try_from(part).ok()?;
        let face = u32::try_from(face).ok()?;
        let surface = &self.surfaces[part];
        let corners = surface.indices[face as usize];
        let [a, b, c] = corners.map(|v| Vec3::from(surface.points[v as usize]).as_dvec3());
        let point = self.camera.unproject(pixel.map(|v| v as f32 + 0.5), self.depth[index]);
        let sample = Vec3::from(point).as_dvec3();
        // Project along the camera ray onto the exact triangle, removing depth quantization.
        let ray = match self.camera.lens {
            crate::Lens::Perspective { .. } => sample - Vec3::from(self.camera.eye).as_dvec3(),
            crate::Lens::Orthographic { .. } => Vec3::from(self.camera.forward).as_dvec3(),
        };
        let axis = ray * (b - a).cross(c - a).dot(ray).signum();
        // Edge coverage is quantized by the rasterizer. Keep the anchor inside its ID triangle.
        let weights = [(b, c), (c, a), (a, b)].map(|(u, v)| (u - sample).cross(v - sample).dot(axis).max(0.));
        let sum = weights.iter().sum::<f64>();
        if sum <= 0. || !sum.is_finite() {
            return None;
        }
        #[allow(clippy::cast_possible_truncation)]
        let barycentric = weights.map(|w| (w / sum) as f32);
        Some(SurfaceHit {
            path: &self.parts[part],
            anchor: Anchor { face, barycentric },
            face_id: surface.triangle_face_ids[face as usize],
            point_ids: corners.map(|v| surface.point_ids[v as usize]),
            point: ((a * weights[0] + b * weights[1] + c * weights[2]) / sum)
                .as_vec3()
                .to_array(),
            normal: self.normal[index],
        })
    }
}
