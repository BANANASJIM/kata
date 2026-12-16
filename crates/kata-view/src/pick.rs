//! Resolve visible pixels on the triangles actually drawn, including posed and cropped views.
use glam::{DVec3, Vec3};
use kata_model::{Anchor, Column, SemanticPath};
use rayon::prelude::*;
use serde::Serialize;

use crate::{Camera, Render};

#[derive(Clone, Debug)]
pub struct Surface {
    points: Column<[f32; 3]>,
    pub(crate) indices: Column<[u32; 3]>,
    point_ids: Column<u64>,
    face_ids: Column<u64>,
    triangle_polygons: Option<Column<u32>>,
}

impl Surface {
    /// Where a ray meets a triangle that covers its pixel, as weights of the corners and a point. The rasterizer rounds
    /// edges to a fraction of a pixel, so a ray just outside meets the nearest edge.
    fn meet(&self, face: u32, start: DVec3, ray: DVec3) -> Option<([f64; 3], DVec3)> {
        let [a, b, c] = self.indices[face as usize].map(|v| Vec3::from(self.points[v as usize]).as_dvec3());
        let axis = ray * (b - a).cross(c - a).dot(ray).signum();
        let sample = start + ray * ((a - start).dot(ray) / ray.length_squared());
        let weights = [(b, c), (c, a), (a, b)].map(|(u, v)| (u - sample).cross(v - sample).dot(axis).max(0.));
        let sum = weights.iter().sum::<f64>();
        (sum > 0. && sum.is_finite()).then(|| {
            let weights = weights.map(|weight| weight / sum);
            (weights, a * weights[0] + b * weights[1] + c * weights[2])
        })
    }
}

/// The depth of every pixel where its own ray meets the triangle it shows, in metres along the forward axis. This
/// holds on any adapter, while what a GPU interpolates is off by its rounding of edges.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn depths(camera: &Camera, size: [u32; 2], surfaces: &[Surface], id: &[[i32; 2]]) -> Vec<f32> {
    let eye = camera.eye();
    let [.., forward] = camera.axes();
    id.par_iter()
        .enumerate()
        .map(|(index, &[part, face])| {
            if part < 0 {
                return f32::INFINITY;
            }
            let surface = &surfaces[part as usize];
            let [start, ray] = camera.ray(size, centre(at(size, index)));
            let point = surface.meet(face.cast_unsigned(), start, ray).map_or_else(
                || Vec3::from(surface.points[surface.indices[face as usize][0] as usize]).as_dvec3(),
                |(_, point)| point,
            );
            (point - eye).dot(forward) as f32
        })
        .collect()
}

#[allow(clippy::cast_possible_truncation)]
const fn at([width, _]: [u32; 2], index: usize) -> [u32; 2] {
    [(index % width as usize) as u32, (index / width as usize) as u32]
}

pub fn surfaces(scene: &crate::Scene) -> Vec<Surface> {
    scene
        .shown
        .iter()
        .map(|part| Surface {
            points: part.points.clone(),
            indices: part.mesh.indices.clone(),
            point_ids: part.mesh.point_keys().into(),
            face_ids: part.mesh.face_keys().into(),
            triangle_polygons: part
                .mesh
                .polygon_sizes
                .as_ref()
                .map(|_| part.mesh.triangle_polygons().into()),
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
    #[must_use]
    pub fn anchor_point(&self, part: usize, anchor: Anchor) -> [f32; 3] {
        let surface = &self.surfaces[part];
        surface.indices[anchor.face as usize]
            .into_iter()
            .zip(anchor.barycentric)
            .map(|(v, w)| Vec3::from(surface.points[v as usize]) * w)
            .sum::<Vec3>()
            .to_array()
    }

    /// Polygon index, stable face ID and stable point IDs in triangle corner order.
    /// Use the same lookup for the ID pass and for deeper ray intersections.
    #[must_use]
    pub fn element_ids(&self, part: usize, face: u32) -> Option<(u32, u64, [u64; 3])> {
        let surface = self.surfaces.get(part)?;
        let corners = surface.indices.get(face as usize)?;
        let polygon = surface
            .triangle_polygons
            .as_ref()
            .map_or(face, |polys| polys[face as usize]);
        Some((
            polygon,
            surface.face_ids[polygon as usize],
            corners.map(|v| surface.point_ids[v as usize]),
        ))
    }

    #[must_use]
    pub const fn pixel(&self, index: usize) -> [u32; 2] {
        at(self.size, index)
    }

    #[must_use]
    pub fn pixel_point(&self, index: usize) -> [f32; 3] {
        self.camera
            .unproject(self.size, centre(self.pixel(index)), f64::from(self.depth[index]))
            .as_vec3()
            .to_array()
    }

    /// Local window coordinates. The point and normal are posed, the anchor also works at rest.
    #[must_use]
    pub fn surface_hit(&self, pixel: [u32; 2]) -> Option<SurfaceHit<'_>> {
        let [column, row] = pixel;
        if column >= self.size[0] || row >= self.size[1] {
            return None;
        }
        let index = row as usize * self.size[0] as usize + column as usize;
        let [part, face] = self.id[index];
        let part = usize::try_from(part).ok()?;
        let face = u32::try_from(face).ok()?;
        let [start, ray] = self.camera.ray(self.size, centre(pixel));
        let (barycentric, point) = self.surfaces[part].meet(face, start, ray)?;
        let (_, face_id, point_ids) = self.element_ids(part, face)?;
        Some(SurfaceHit {
            path: &self.parts[part],
            anchor: Anchor {
                face,
                #[allow(clippy::cast_possible_truncation)]
                barycentric: barycentric.map(|weight| weight as f32),
            },
            face_id,
            point_ids,
            point: point.as_vec3().to_array(),
            normal: self.normal[index],
        })
    }
}

/// One geometric intersection behind the ID pass. Shading, alpha and outlines are not sampled.
#[derive(Clone, Copy, Debug)]
pub struct Crossing {
    pub part: usize,
    pub anchor: Anchor,
    pub point: [f32; 3],
    pub depth: f32,
    pub front: bool,
}

const TILE: usize = 16;
// Merge shared-edge hits on a single surface within one micrometre.
const SAME: f32 = 1e-6;

fn centre(pixel: [u32; 2]) -> [f64; 2] {
    pixel.map(|side| f64::from(side) + 0.5)
}

struct Ray {
    origin: DVec3,
    direction: DVec3,
}

impl Ray {
    #[allow(clippy::cast_possible_truncation, clippy::many_single_char_names)]
    fn intersect(&self, surface: &Surface, part: usize, face: u32) -> Option<Crossing> {
        let [a, b, c] = surface.indices[face as usize].map(|v| Vec3::from(surface.points[v as usize]).as_dvec3());
        let (ab, ac) = (b - a, c - a);
        let p = self.direction.cross(ac);
        let det = ab.dot(p);
        if det.abs() <= f64::EPSILON * ab.length() * ac.length() * self.direction.length() {
            return None;
        }
        let s = self.origin - a;
        let u = s.dot(p) / det;
        let q = s.cross(ab);
        let v = self.direction.dot(q) / det;
        if !(0.0..=1.0).contains(&u) || v < 0.0 || u + v > 1.0 {
            return None;
        }
        // The direction is one metre along the depth axis.
        let depth = ac.dot(q) / det;
        Some(Crossing {
            part,
            anchor: Anchor {
                face,
                barycentric: [1.0 - u - v, u, v].map(|w| w as f32),
            },
            point: (self.origin + self.direction * depth).as_vec3().to_array(),
            depth: depth as f32,
            front: det > 0.,
        })
    }
}

impl Render {
    /// Visit selected window offsets once in input order. Keep only candidates for occupied tiles.
    /// The actual ID pass decides the first surface even at subpixel edges and cutouts.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    pub fn behind(&self, offsets: &[usize], limit: usize, mut visit: impl FnMut(usize, &[Crossing])) {
        let [width, height] = self.size.map(|n| n as usize);
        let columns = width.div_ceil(TILE);
        let tile = |i: usize| i / width / TILE * columns + i % width / TILE;
        let mut tiles = vec![None; columns * height.div_ceil(TILE)];
        if limit > 0 && offsets.iter().any(|&i| self.id.get(i).is_some_and(|id| id[0] >= 0)) {
            for &i in offsets {
                if self.id.get(i).is_some_and(|id| id[0] >= 0) {
                    tiles[tile(i)] = Some(Vec::new());
                }
            }
            let perspective = self.camera.is_perspective();
            for (part, surface) in self.surfaces.iter().enumerate() {
                let projected = self.project(&surface.points);
                for (face, triangle) in surface.indices.iter().enumerate() {
                    let corners = triangle.map(|v| projected[v as usize]);
                    if perspective && corners.iter().all(|p| p[2] <= 0.) {
                        continue;
                    }
                    let span = |axis: usize, size: usize| {
                        // A perspective triangle crossing the eye plane has an unbounded projection.
                        if corners
                            .iter()
                            .any(|p| (perspective && p[2] <= 0.) || !p[axis].is_finite())
                        {
                            return 0..size.div_ceil(TILE);
                        }
                        let low = corners.iter().map(|p| p[axis]).fold(f32::INFINITY, f32::min);
                        let high = corners.iter().map(|p| p[axis]).fold(f32::NEG_INFINITY, f32::max);
                        let end = (high.ceil() as usize).min(size);
                        low as usize / TILE..end.div_ceil(TILE)
                    };
                    let xs = span(0, width);
                    for y in span(1, height) {
                        for x in xs.clone() {
                            if let Some(list) = &mut tiles[y * columns + x] {
                                list.push((part, face as u32));
                            }
                        }
                    }
                }
            }
        }
        let mut found = Vec::new();
        for &i in offsets {
            let Some(&[part, face]) = self.id.get(i) else { continue };
            if limit == 0 || part < 0 {
                visit(i, &[]);
                continue;
            }
            let [origin, direction] = self.camera.ray(self.size, centre(self.pixel(i)));
            let ray = Ray { origin, direction };
            found.clear();
            for &(p, f) in tiles[tile(i)].as_deref().unwrap_or_default() {
                if (p, f) != (part as usize, face as u32)
                    && let Some(hit) = ray.intersect(&self.surfaces[p], p, f)
                    && hit.depth > self.depth[i] + SAME
                {
                    found.push(hit);
                }
            }
            found.sort_unstable_by(|a, b| {
                a.depth
                    .total_cmp(&b.depth)
                    .then((a.part, a.anchor.face).cmp(&(b.part, b.anchor.face)))
            });
            found.dedup_by(|b, a| a.part == b.part && b.depth - a.depth <= SAME);
            visit(i, &found[..found.len().min(limit)]);
        }
    }
}
