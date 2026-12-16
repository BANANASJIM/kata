//! Resolve visible pixels on the triangles actually drawn, including posed and cropped views.
use glam::Vec3;
use kata_model::{Anchor, Column, SemanticPath};
use serde::Serialize;

use crate::Render;

#[derive(Clone, Debug)]
pub struct Surface {
    points: Column<[f32; 3]>,
    pub(crate) indices: Column<[u32; 3]>,
    point_ids: Column<u64>,
    face_ids: Column<u64>,
    triangle_polygons: Option<Column<u32>>,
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
    #[allow(clippy::cast_possible_truncation)]
    pub const fn pixel(&self, index: usize) -> [u32; 2] {
        let width = self.size[0] as usize;
        [(index % width) as u32, (index / width) as u32]
    }

    #[must_use]
    #[allow(clippy::cast_precision_loss)]
    pub fn pixel_point(&self, index: usize) -> [f32; 3] {
        self.camera
            .unproject(self.pixel(index).map(|v| v as f32 + 0.5), self.depth[index])
    }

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
        let point = self.pixel_point(index);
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
        let (_, face_id, point_ids) = self.element_ids(part, face)?;
        Some(SurfaceHit {
            path: &self.parts[part],
            anchor: Anchor { face, barycentric },
            face_id,
            point_ids,
            point: ((a * weights[0] + b * weights[1] + c * weights[2]) / sum)
                .as_vec3()
                .to_array(),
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
pub const SAME: f32 = 1e-6;

struct Ray {
    origin: glam::DVec3,
    direction: glam::DVec3,
}

impl Ray {
    #[allow(clippy::cast_possible_truncation, clippy::many_single_char_names)]
    fn intersect(&self, surface: &Surface, part: usize, face: u32, camera: &crate::Camera) -> Option<Crossing> {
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
        let point = self.origin + self.direction * (ac.dot(q) / det);
        let depth = (point - Vec3::from(camera.eye).as_dvec3()).dot(Vec3::from(camera.forward).as_dvec3()) as f32;
        (camera.near..=camera.far).contains(&depth).then_some(Crossing {
            part,
            anchor: Anchor {
                face,
                barycentric: [1.0 - u - v, u, v].map(|w| w as f32),
            },
            point: point.as_vec3().to_array(),
            depth,
            front: det > 0.,
        })
    }
}

impl Render {
    /// Visit selected window offsets once in input order. Keep only candidates for occupied tiles.
    /// The actual ID pass decides the first surface even at subpixel edges and cutouts.
    #[allow(clippy::cast_sign_loss)]
    pub fn behind(&self, offsets: &[usize], limit: usize, mut visit: impl FnMut(usize, &[Crossing])) {
        if limit == 0 {
            for &i in offsets {
                visit(i, &[]);
            }
            return;
        }
        let mut deeper = Vec::new();
        self.layers(offsets, |i, crossings| {
            let [part, face] = self.id[i];
            deeper.clear();
            if part >= 0 {
                let drawn = (part as usize, face.cast_unsigned());
                deeper.extend(
                    crossings
                        .iter()
                        .filter(|hit| (hit.part, hit.anchor.face) != drawn && hit.depth > self.depth[i] + SAME)
                        .take(limit),
                );
            }
            visit(i, &deeper);
        });
    }

    /// Every surface along the ray of each window offset, nearest first, drawn there or not: a texel the alpha test
    /// cut away still has its crossing. Visits the offsets once in input order.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    pub fn layers(&self, offsets: &[usize], mut visit: impl FnMut(usize, &[Crossing])) {
        if offsets.is_empty() {
            return;
        }
        let [width, height] = self.size.map(|n| n as usize);
        let columns = width.div_ceil(TILE);
        let tile = |i: usize| i / width / TILE * columns + i % width / TILE;
        let mut tiles = vec![None; columns * height.div_ceil(TILE)];
        for &i in offsets {
            tiles[tile(i)] = Some(Vec::new());
        }
        for (part, surface) in self.surfaces.iter().enumerate() {
            let projected = self.camera.project(&surface.points);
            for (face, triangle) in surface.indices.iter().enumerate() {
                let corners = triangle.map(|v| projected[v as usize]);
                if corners.iter().all(|p| p[2] < self.camera.near) {
                    continue;
                }
                let span = |axis: usize, size: usize| {
                    // A perspective triangle crossing the eye plane has an unbounded projection.
                    if !self.camera.orthographic() && corners.iter().any(|p| p[2] <= 0. || !p[axis].is_finite()) {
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
        let eye = Vec3::from(self.camera.eye).as_dvec3();
        let forward = Vec3::from(self.camera.forward).as_dvec3();
        let mut found = Vec::new();
        for &i in offsets {
            let center = [(i % width) as f32 + 0.5, (i / width) as f32 + 0.5];
            let sample = Vec3::from(self.camera.unproject(center, 1.)).as_dvec3();
            let ray = match self.camera.lens {
                crate::Lens::Perspective { .. } => Ray {
                    origin: eye,
                    direction: sample - eye,
                },
                crate::Lens::Orthographic { .. } => Ray {
                    origin: sample,
                    direction: forward,
                },
            };
            found.clear();
            for &(part, face) in tiles[tile(i)].as_deref().unwrap_or_default() {
                found.extend(ray.intersect(&self.surfaces[part], part, face, &self.camera));
            }
            found.sort_unstable_by(|a, b| {
                a.depth
                    .total_cmp(&b.depth)
                    .then((a.part, a.anchor.face).cmp(&(b.part, b.anchor.face)))
            });
            found.dedup_by(|b, a| a.part == b.part && b.depth - a.depth <= SAME);
            visit(i, &found);
        }
    }

    /// How squarely the surface drawn at a window offset turns its back on the viewer, by its winding: the cosine
    /// between the face normal and the viewing ray, negative on a front side. None on the background.
    #[must_use]
    pub fn away(&self, index: usize) -> Option<f32> {
        let [part, face] = self.id[index];
        let surface = self.surfaces.get(usize::try_from(part).ok()?)?;
        let [a, b, c] = surface.indices[face.cast_unsigned() as usize].map(|v| Vec3::from(surface.points[v as usize]));
        let ray = match self.camera.lens {
            crate::Lens::Orthographic { .. } => Vec3::from(self.camera.forward),
            crate::Lens::Perspective { .. } => {
                (Vec3::from(self.pixel_point(index)) - Vec3::from(self.camera.eye)).normalize_or_zero()
            }
        };
        Some((b - a).cross(c - a).normalize_or_zero().dot(ray))
    }
}

/// Connected groups of window offsets that carry the same label, largest first; None joins no group.
#[must_use]
pub fn patches<T: PartialEq>(labels: &[Option<T>], width: usize) -> Vec<Vec<usize>> {
    let mut seen = vec![false; labels.len()];
    let mut groups = Vec::new();
    for start in 0..labels.len() {
        if labels[start].is_none() || std::mem::replace(&mut seen[start], true) {
            continue;
        }
        let (mut stack, mut group) = (vec![start], Vec::new());
        while let Some(at) = stack.pop() {
            group.push(at);
            for next in beside(at, width, labels.len()) {
                if !seen[next] && labels[next] == labels[start] {
                    seen[next] = true;
                    stack.push(next);
                }
            }
        }
        groups.push(group);
    }
    groups.sort_by_key(|group| std::cmp::Reverse(group.len()));
    groups
}

/// The window offsets that share a side with one.
pub fn beside(at: usize, width: usize, count: usize) -> impl Iterator<Item = usize> {
    let x = at % width;
    [
        (x > 0).then(|| at - 1),
        (x + 1 < width).then(|| at + 1),
        at.checked_sub(width),
        Some(at + width).filter(|&next| next < count),
    ]
    .into_iter()
    .flatten()
}
