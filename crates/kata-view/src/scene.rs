use std::collections::BTreeMap;

use glam::Vec3;
use kata_model::{Column, Mesh, PartTree, SemanticPath};
use rayon::prelude::*;

use crate::Error;
use crate::raster::Triangle;
use crate::recipe::{Camera, Lens, Recipe, Target};

pub struct Scene<'a> {
    pub shown: Vec<Shown<'a>>,
    pub bounds: [Vec3; 2],
}

pub struct Shown<'a> {
    pub path: &'a SemanticPath,
    pub mesh: &'a Mesh,
    pub points: &'a Column<[f32; 3]>,
    pub start: usize,
}

pub struct Face {
    pub normal: Vec3,
    pub triangle: Option<Triangle>,
}

impl<'a> Scene<'a> {
    pub fn new(
        tree: &'a PartTree,
        positions: &'a BTreeMap<SemanticPath, Column<[f32; 3]>>,
        recipe: &Recipe,
    ) -> Result<Self, Error> {
        let prefix = match &recipe.target {
            Target::Part(path) => Some(path),
            Target::Whole | Target::Point { .. } => None,
        };
        let within = |path: &SemanticPath| prefix.is_none_or(|prefix| path.is_within(prefix));
        let framed: Vec<_> = positions.iter().filter(|(path, _)| within(path)).collect();
        if framed.is_empty() {
            return Err(Error::Target {
                target: prefix.map_or_else(String::new, ToString::to_string),
                known: positions
                    .keys()
                    .map(SemanticPath::as_str)
                    .collect::<Vec<_>>()
                    .join(", "),
            });
        }
        let bounds = match recipe.target {
            Target::Point { at, radius } => [Vec3::from(at) - radius, Vec3::from(at) + radius],
            _ => framed
                .iter()
                .flat_map(|(_, points)| points.iter().copied().map(Vec3::from))
                .fold([Vec3::INFINITY, Vec3::NEG_INFINITY], |[low, high], point| {
                    [low.min(point), high.max(point)]
                }),
        };
        let mut start = 0;
        let shown = tree
            .parts
            .iter()
            .filter(|(path, _)| !recipe.isolate || within(path))
            .map(|(path, mesh)| {
                let part = Shown {
                    path,
                    mesh,
                    points: &positions[path],
                    start,
                };
                start += mesh.indices.len();
                part
            })
            .collect();
        Ok(Self { shown, bounds })
    }

    pub fn part_of(&self, face: usize) -> usize {
        self.shown.partition_point(|part| part.start <= face) - 1
    }

    pub fn faces(&self, camera: &Camera, size: [u32; 2]) -> Vec<Face> {
        let perspective = matches!(camera.lens, Lens::Perspective { .. });
        let near = match camera.lens {
            Lens::Perspective { near, .. } => near,
            Lens::Orthographic { .. } => f32::NEG_INFINITY,
        };
        #[allow(clippy::cast_precision_loss)]
        let (width, height) = (size[0] as f32, size[1] as f32);
        self.shown
            .iter()
            .flat_map(|part| {
                part.mesh
                    .indices
                    .par_iter()
                    .enumerate()
                    .map(|(face, corners)| {
                        let world = corners.map(|corner| Vec3::from(part.points[corner as usize]));
                        let normal = (world[1] - world[0]).cross(world[2] - world[0]).normalize_or_zero();
                        let projected = world.map(|point| camera.project(point));
                        let triangle = projected.iter().all(|point| point[2] > near).then(|| Triangle {
                            id: u32::try_from(part.start + face).expect("faces fit"),
                            xy: projected.map(|[x, y, _]| [x.mul_add(0.5, 0.5) * width, y.mul_add(-0.5, 0.5) * height]),
                            value: projected.map(|point| if perspective { point[2].recip() } else { point[2] }),
                        });
                        Face { normal, triangle }
                    })
                    .collect::<Vec<_>>()
            })
            .collect()
    }
}
