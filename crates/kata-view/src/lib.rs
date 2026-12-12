mod image;
mod raster;
mod recipe;
mod scene;
mod shade;

use std::collections::BTreeMap;
use std::str::FromStr;

use glam::Vec3;
use kata_model::{Column, PartTree, SemanticPath};
use rayon::prelude::*;

use serde::Serialize;

pub use recipe::{Camera, Lens, Options, Projection, Recipe, Shading, Target, Toon};

use raster::{NONE, Window};
use scene::Scene;
use shade::{Shader, srgb};

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("target {target:?} matches no part; parts: {known}")]
    Target { target: String, known: String },
    #[error("size {0:?} and crop {1:?} must give a non-empty window inside the frame")]
    Window([u32; 2], Option<[u32; 4]>),
    #[error("unknown channel {0}; use color, depth, normal or id")]
    Channel(String),
    #[error("{0}")]
    Png(#[from] png::EncodingError),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Channel {
    Color,
    Depth,
    Normal,
    Id,
}

impl FromStr for Channel {
    type Err = Error;

    fn from_str(name: &str) -> Result<Self, Error> {
        match name {
            "color" => Ok(Self::Color),
            "depth" => Ok(Self::Depth),
            "normal" => Ok(Self::Normal),
            "id" => Ok(Self::Id),
            other => Err(Error::Channel(other.to_owned())),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Render {
    pub size: [u32; 2],
    pub camera: Camera,
    pub parts: Vec<SemanticPath>,
    pub pixels: Vec<usize>,
    pub color: Vec<[u8; 4]>,
    pub depth: Vec<f32>,
    pub normal: Vec<[f32; 3]>,
    pub id: Vec<[i32; 2]>,
}

pub fn render(
    tree: &PartTree,
    positions: &BTreeMap<SemanticPath, Column<[f32; 3]>>,
    recipe: &Recipe,
    options: &Options,
) -> Result<Render, Error> {
    let [width, height] = options.size;
    let [x, y, crop_width, crop_height] = options.crop.unwrap_or([0, 0, width, height]);
    if crop_width == 0 || crop_height == 0 || x + crop_width > width || y + crop_height > height {
        return Err(Error::Window(options.size, options.crop));
    }
    let scene = Scene::new(tree, positions, recipe)?;
    #[allow(clippy::cast_precision_loss)]
    let camera = Camera::fit(recipe, scene.bounds, width as f32 / height as f32);
    let faces = scene.faces(&camera, options.size);
    let triangles: Vec<_> = faces.iter().filter_map(|face| face.triangle).collect();
    let window = Window {
        x,
        y,
        width: crop_width,
        height: crop_height,
    };
    let buffers = raster::rasterize(&triangles, window, matches!(camera.lens, Lens::Perspective { .. }));
    let shader = Shader::new(
        tree,
        scene.shown.iter().map(|part| part.mesh),
        &camera,
        &options.shading,
    );
    let hits: Vec<Option<(usize, usize, Vec3)>> = buffers
        .id
        .par_iter()
        .map(|&id| {
            (id != NONE).then(|| {
                let global = id as usize;
                let part = scene.part_of(global);
                let normal = faces[global].normal;
                let facing = if normal.dot(camera.forward.into()) > 0.0 {
                    -normal
                } else {
                    normal
                };
                (part, global - scene.shown[part].start, facing)
            })
        })
        .collect();
    let background = options.shading.background.map(srgb);
    let mut pixels = vec![0; scene.shown.len()];
    hits.iter().flatten().for_each(|&(part, _, _)| pixels[part] += 1);
    let index = |value: usize| i32::try_from(value).expect("indices fit");
    Ok(Render {
        size: [crop_width, crop_height],
        camera,
        parts: scene.shown.iter().map(|part| part.path.clone()).collect(),
        pixels,
        color: hits
            .par_iter()
            .map(|hit| {
                hit.map_or([background[0], background[1], background[2], 0], |(part, _, normal)| {
                    shader.color(part, normal)
                })
            })
            .collect(),
        depth: buffers.depth,
        normal: hits
            .iter()
            .map(|hit| hit.map_or([0.0; 3], |(_, _, normal)| normal.to_array()))
            .collect(),
        id: hits
            .iter()
            .map(|hit| hit.map_or([-1, -1], |(part, face, _)| [index(part), index(face)]))
            .collect(),
    })
}

#[derive(Debug, Serialize)]
pub struct Summary<'a> {
    pub size: [u32; 2],
    pub camera: &'a Camera,
    pub parts: Vec<PartPixels<'a>>,
}

#[derive(Debug, Serialize)]
pub struct PartPixels<'a> {
    pub path: &'a SemanticPath,
    pub pixels: usize,
}

impl Render {
    #[must_use]
    pub fn summary(&self) -> Summary<'_> {
        Summary {
            size: self.size,
            camera: &self.camera,
            parts: self
                .parts
                .iter()
                .zip(&self.pixels)
                .map(|(path, &pixels)| PartPixels { path, pixels })
                .collect(),
        }
    }
}
