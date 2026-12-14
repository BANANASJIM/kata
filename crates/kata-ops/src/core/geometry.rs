//! Geometry helpers several domains build on: UV strips and closest points on a part.
use kata_lib::project::{Projection, Projector};
use kata_lib::strip::Strip;
use kata_model::{Mesh, PartTree};

use crate::{Error, part};

/// The op of a strip's recipe step.
pub const STRIP: &str = "strip";

pub fn strip(rows: &[Vec<[f32; 3]>], v: &[f32]) -> Result<Mesh, Error> {
    if rows.len() < 2 || v.len() != rows.len() {
        return Err(Error::Input("give at least two rows and one v per row".into()));
    }
    let mut strip = Strip::default();
    for (i, (points, &v)) in rows.iter().zip(v).enumerate() {
        strip
            .row(points, v, i == 0)
            .map_err(|e| Error::Input(format!("row {i}: {e}")))?;
    }
    let mut mesh = strip.finish();
    crate::recipe::stamp(&mut mesh, STRIP, serde_json::json!({"rows":rows,"v":v}));
    Ok(mesh)
}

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
