use super::{Fold, Mesh, Named, Point, Strip, Vec3, station};
use kata_kernel::field::{Similarity, displace_mesh};
use kata_model::element_id;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

pub fn align(mesh: &Mesh, pairs: &[[Point; 2]]) -> Result<(Mesh, Value), String> {
    let samples: Vec<_> = pairs
        .iter()
        .map(|&[p, q]| (Vec3::from(p), Vec3::from(q) - Vec3::from(p)))
        .collect();
    let fit = Similarity::fit(&samples).map_err(|e| e.to_string())?;
    let matrix = fit.matrix();
    let scale = matrix.x_axis.length();
    let residual = samples
        .iter()
        .map(|&(p, d)| fit.shift(p).distance(d))
        .fold(0., f32::max);
    let report = json!({
        "scale": scale,
        "rotation": (matrix/scale).transpose().to_cols_array_2d(),
        "translation": fit.shift(Vec3::ZERO).to_array(),
        "residual_m": residual
    });
    Ok((
        displace_mesh(mesh, &|_, p| fit.shift(p)).unwrap_or_else(|| mesh.clone()),
        report,
    ))
}

pub fn apply_folds(mesh: &Mesh, folds: &Named<Fold>, pinned: &BTreeSet<u64>) -> Result<Mesh, String> {
    let uv = mesh.uvs.as_ref().ok_or("folds need panel UVs")?;
    let normals = mesh.normals.as_ref().ok_or("folds need normals")?;
    let ids = mesh.point_keys();
    let mut shifts = BTreeMap::<u64, Vec3>::new();
    for (name, fold) in folds {
        fold.validate(name)?;
        let faces = mesh
            .regions
            .get(fold.panel.as_str())
            .ok_or_else(|| format!("unknown panel {}", fold.panel))?;
        let mut seen = BTreeSet::new();
        for &face in faces.iter() {
            for row in mesh.indices[face as usize] {
                let i = row as usize;
                if !pinned.contains(&ids[i]) && seen.insert(ids[i]) {
                    *shifts.entry(ids[i]).or_default() +=
                        Vec3::from(normals[i]) * fold.weight(uv[i]) * (fold.depth + fold.post);
                }
            }
        }
    }
    Ok(displace_mesh(mesh, &|i, _| shifts.get(&ids[i]).copied().unwrap_or_default()).unwrap_or_else(|| mesh.clone()))
}

pub fn shell(mesh: &Mesh, thickness: f32) -> Result<Mesh, String> {
    let mut strip = Strip::default();
    strip.positions = mesh.positions.to_vec();
    strip.indices = mesh.indices.to_vec();
    strip.uvs = mesh.uvs.as_ref().ok_or("shell needs panel UVs")?.to_vec();
    let mut result = kata_lib::panels::finish(strip, mesh.regions.clone(), thickness)?;
    let ids = mesh.point_keys();
    if thickness > 0. {
        station::identify(
            &mut result,
            ids.iter().map(|&id| element_id(&[id])).chain(ids.iter().copied()),
        );
    } else {
        result.point_ids.clone_from(&mesh.point_ids);
    }
    Ok(result)
}
