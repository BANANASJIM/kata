use super::{Fold, Mesh, Named, Point, Vec3};
use kata_kernel::field::{Centres, Similarity, displace_mesh};
use kata_model::area_sums;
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
    if !scale.is_finite() || scale <= 0. {
        return Err("alignment needs a positive finite scale; check for coincident targets".into());
    }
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
        displace_mesh(mesh, Centres::Move, &|_, p| fit.shift(p)).unwrap_or_else(|| mesh.clone()),
        report,
    ))
}

pub fn apply_folds(mesh: &Mesh, folds: &Named<Fold>, pinned: &BTreeSet<u64>) -> Result<Mesh, String> {
    let uv = mesh.uvs.as_ref().ok_or("folds need panel UVs")?;
    let ids = mesh.point_keys();
    let rows: BTreeMap<_, _> = ids.iter().copied().zip(0..).collect();
    let normals = area_sums(
        &mesh.indices,
        ids.len(),
        |i| mesh.positions[i as usize].into(),
        |i| rows[&ids[i as usize]],
    );
    let mut shifts = vec![Vec3::ZERO; ids.len()];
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
                    let slot = rows[&ids[i]];
                    shifts[slot] += normals[slot].normalize_or_zero() * fold.weight(uv[i]) * (fold.depth + fold.post);
                }
            }
        }
    }
    Ok(displace_mesh(mesh, Centres::Stay, &|i, _| shifts[rows[&ids[i]]]).unwrap_or_else(|| mesh.clone()))
}
