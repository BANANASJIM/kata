//! Geometry helpers several domains build on: closest points on a part.
use kata_lib::project::{Projection, Projector};
use kata_model::{Mesh, PartTree};

use crate::{Error, part};

pub fn projector(mesh: &Mesh, path: &str, region: Option<&str>) -> Result<Projector, Error> {
    Projector::new(mesh, region).map_err(|e| Error::Input(format!("{path}: {e}")))
}

pub fn closest_points(
    tree: &PartTree,
    path: &str,
    points: &[[f32; 3]],
    region: Option<&str>,
) -> Result<Vec<Projection>, Error> {
    project_points(part(tree, path)?, path, points, region)
}

pub fn project_points(
    mesh: &Mesh,
    path: &str,
    points: &[[f32; 3]],
    region: Option<&str>,
) -> Result<Vec<Projection>, Error> {
    let surface = projector(mesh, path, region)?;
    Ok(points.iter().map(|&p| surface.closest(p)).collect())
}
