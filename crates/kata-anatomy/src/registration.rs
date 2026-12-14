//! Dense thin-plate registration and its analytic volume change on CUDA.
use crate::cuda::{floats, ids, run};
use glam::DVec3;
use kata_kernel::registration::Spline;
use std::io::Write;

pub struct Samples {
    pub device: String,
    pub mapped: Vec<(DVec3, f64)>,
}

pub fn map_points(spline: &Spline, points: &[[f32; 3]]) -> Result<Samples, String> {
    let result = run("register", |out| {
        ids(out, [points.len(), spline.sites.len()])?;
        floats(out, spline.center.to_array())?;
        floats(out, [spline.radius])?;
        floats(out, spline.linear.to_cols_array())?;
        floats(out, spline.offset.to_array())?;
        floats(out, spline.sites.iter().flat_map(DVec3::to_array))?;
        floats(out, spline.weights.iter().flat_map(DVec3::to_array))?;
        floats(out, points.iter().flatten().copied().map(f64::from))?;
        out.flush()
    })?;
    let (device, data) = response(&result)?;
    let (values, rest) = data.as_chunks::<32>();
    if !rest.is_empty() || values.len() != points.len() {
        return Err("invalid CUDA atlas size".into());
    }
    let mapped = values
        .iter()
        .map(|row| {
            let [x, y, z, det] = std::array::from_fn(|i| f64::from_le_bytes(row.as_chunks::<8>().0[i]));
            let p = DVec3::new(x, y, z);
            if !p.is_finite() || !det.is_finite() {
                return Err("nonfinite CUDA atlas".into());
            }
            Ok((p, det))
        })
        .collect::<Result<_, String>>()?;
    Ok(Samples { device, mapped })
}

pub fn basis(model: &kata_kernel::registration::Basis, points: &[[f32; 3]]) -> Result<(String, Vec<f32>), String> {
    let columns = model.coefficients.ncols();
    let result = run("basis", |out| {
        ids(out, [points.len(), model.sites.len(), columns])?;
        floats(out, model.center.to_array())?;
        floats(out, [model.radius])?;
        floats(out, model.sites.iter().flat_map(DVec3::to_array))?;
        floats(out, model.coefficients.iter().copied())?;
        floats(out, points.iter().flatten().copied().map(f64::from))?;
        out.flush()
    })?;
    let (device, data) = response(&result)?;
    let (values, rest) = data.as_chunks::<4>();
    if !rest.is_empty() || values.len() != columns * points.len() {
        return Err("invalid CUDA basis size".into());
    }
    let rows: Vec<_> = values.iter().copied().map(f32::from_le_bytes).collect();
    if rows.iter().any(|x| !x.is_finite()) {
        return Err("nonfinite CUDA registration basis".into());
    }
    Ok((device, rows))
}

fn response(result: &[u8]) -> Result<(String, &[u8]), String> {
    let mut rows = result.splitn(2, |b| *b == b'\n');
    let device = String::from_utf8_lossy(rows.next().expect("first split")).into_owned();
    Ok((device, rows.next().ok_or("missing CUDA response")?))
}
