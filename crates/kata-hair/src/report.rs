//! Reports returned next to the swept meshes.

use serde::Serialize;

/// Report returned by [`cards`](crate::cards).
#[derive(Clone, Debug, Serialize)]
pub struct CardsReport {
    pub strands: usize,
    pub segments: usize,
    pub splits: usize,
    pub section: String,
    pub tip: String,
    pub uv_layout: String,
    pub uv_density: String,
    pub polygons: usize,
    pub outer_faces: usize,
    pub inner_faces: usize,
    pub min_uv_width_px_at_1k: f64,
    pub min_uv1_width_px_at_1k: f64,
    pub max_aspect_distortion: f64,
}

/// Report returned by [`canopy`](crate::canopy()).
#[derive(Clone, Debug, Serialize)]
pub struct CanopyReport {
    pub strands: usize,
    pub seams_welded: usize,
    pub splits: usize,
    pub wrap: bool,
    pub parted: bool,
    pub section: String,
    pub tip: String,
    pub uv_layout: String,
    pub uv_density: String,
    pub polygons: usize,
    pub outer_faces: usize,
    pub inner_faces: usize,
    pub min_uv_width_px_at_1k: f64,
    pub min_uv1_width_px_at_1k: f64,
    pub warnings: Vec<String>,
}
