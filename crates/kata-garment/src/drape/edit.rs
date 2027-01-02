use super::{Mesh, Point, Vec3};
use kata_kernel::field::{Centres, Similarity, displace_mesh};
use serde_json::{Value, json};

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
