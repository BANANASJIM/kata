//! Facades over mature geometry and file format libraries, plus the geometry algorithms no library provides yet. No domain rules.
pub mod bake;
pub mod bulk;
pub mod bvh;
pub mod cage;
pub mod clearance;
pub mod curve;
pub mod dirichlet;
pub mod distance;
pub mod facets;
mod fbx;
pub mod gltf;
pub mod import;
pub mod intersect;
pub mod json;
pub mod laplacian;
pub mod linalg;
pub mod loft;
pub mod mesh;
pub mod noise;
pub mod outline;
pub mod panels;
pub mod patch_sculpt;
pub mod paths;
mod pmx;
pub mod polyline;
pub mod project;
pub mod proximity;
pub mod rays;
pub mod rings;
pub mod scatter;
pub mod sdf_bake;
pub mod seat;
pub mod section;
pub mod signed_surface;
pub mod strip;
pub mod subd;
pub mod svg;
pub mod threshold_map;
pub mod topology;
pub mod trace;
pub mod uv_raster;
pub mod vrm;

/// A probe.
#[must_use]
pub fn probe(x: f64) -> f64 {
    let x = x.sin();
    x.mul_add(2.0, 1.0)
}
