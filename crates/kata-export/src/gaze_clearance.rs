//! Sample the linear combinations a viewer applies, including moving eyelids.
use kata_kernel::{morphed, skin_points, skinning};
use kata_lib::project::Projector;
use kata_model::{Level, MM_PER_M, Mesh, PartTree, SemanticPath, Values, protocol::protocol};

use crate::{Error, Kind, Manifest, entry};

fn region(mesh: &Mesh, name: &str) -> Vec<u32> {
    let Some(column) = mesh.column(Level::Face, name) else {
        return Vec::new();
    };
    let Values::I32(mask) = &column.values else {
        return Vec::new();
    };
    (0..)
        .zip(mesh.triangle_polygons())
        .filter(|&(_, polygon)| mask[polygon as usize] != 0)
        .map(|(index, _)| index)
        .collect()
}

pub fn check(
    tree: &PartTree,
    [up, down, left, right]: [&str; 4],
    lids: &[SemanticPath],
    manifest: &mut Manifest,
) -> Result<(), Error> {
    let mut samples = Vec::new();
    let mut surfaces = Vec::new();
    for (path, mesh) in &tree.parts {
        for side in protocol().skeleton.sides.keys() {
            let iris = region(mesh, &format!("region/eye.{side}.iris"));
            if !iris.is_empty() {
                samples.push((side, path, mesh.face_vertices(&iris)));
            }
            let white = region(mesh, &format!("region/eye.{side}.sclera"));
            if !white.is_empty() {
                surfaces.push((path, Some((side, white))));
            }
        }
        // Only the outer skin must cover the iris. The inner wall extends behind it.
        if lids.contains(path) {
            surfaces.push((path, None));
        }
    }
    if samples.is_empty() || surfaces.is_empty() {
        return Ok(());
    }
    let rest = skinning(tree);
    let mut worst = 0.0;
    let mut note = String::new();
    let present = |name: &&str| tree.mapping.expressions.contains_key(*name);
    for x in [left, right].into_iter().filter(present).map(Some).chain([None]) {
        for y in [up, down].into_iter().filter(present).map(Some).chain([None]) {
            let names: Vec<_> = [x, y].into_iter().flatten().collect();
            if names.is_empty() {
                continue;
            }
            let binds: Vec<_> = names
                .iter()
                .flat_map(|&name| tree.mapping.expressions[name].iter().cloned())
                .map(|mut bind| {
                    bind.weight *= 0.5;
                    bind
                })
                .collect();
            let points = |path: &SemanticPath| skin_points(&morphed(path, &tree.parts[path], &binds)?, &rest);
            let mut iris = Vec::new();
            for (side, path, vertices) in &samples {
                let positions = points(path)?;
                iris.extend(vertices.iter().map(|&i| (*side, positions[i as usize])));
            }
            for (path, white) in &surfaces {
                let mesh = &tree.parts[*path];
                let (surface, samples, sign) = if let Some((side, rows)) = white {
                    let indices = rows.iter().map(|&i| mesh.indices[i as usize]).collect();
                    let surface = Projector::from_triangles(&points(path)?, indices, Some(rows.clone().into()));
                    let samples: Vec<_> = iris.iter().filter_map(|(s, p)| (s == side).then_some(*p)).collect();
                    (surface, samples, 1.0)
                } else {
                    let surface = Projector::from_triangles(&points(path)?, mesh.indices.to_vec(), None);
                    (surface, iris.iter().map(|(_, p)| *p).collect(), -1.0)
                };
                let surface = surface.map_err(Error::Input)?.with_sides(&mesh.triangle_polygons());
                let gap = surface
                    .closest_to_all(&samples)
                    .iter()
                    .filter_map(|hit| hit.signed_distance)
                    .map(|d| d * sign)
                    .fold(0.0_f32, f32::min);
                if gap < worst {
                    worst = gap;
                    note = format!(
                        "iris clips {path} at {} (w = 0.5), signed clearance {:.4} mm",
                        names.join(" + "),
                        gap * MM_PER_M
                    );
                }
            }
        }
    }
    if worst < 0.0 {
        entry(manifest, Kind::Suspect, "lookAt mid-gaze clearance", note);
    }
    Ok(())
}
