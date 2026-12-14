//! Radial landmark registration and its analytic volume change on CUDA.
mod spline;

pub use spline::{Basis, Pair, Spline};

use crate::cuda::{floats, ids, run};
use glam::DVec3;
use std::io::Write;

fn job(name: &str, compact: bool) -> String {
    if compact { format!("local_{name}") } else { name.into() }
}

pub struct Samples {
    pub device: String,
    pub mapped: Vec<(DVec3, f64)>,
}

pub fn map_points(spline: &Spline, points: &[[f32; 3]]) -> Result<Samples, String> {
    let result = run(&job("register", spline.compact), |out| {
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

pub fn basis(model: &Basis, points: &[[f32; 3]]) -> Result<(String, Vec<f32>), String> {
    let columns = model.columns();
    let result = run(&job("basis", model.compact), |out| {
        send_basis(out, model, points)?;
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

fn doubles(data: &[u8], count: usize) -> Result<Vec<f64>, String> {
    let (values, rest) = data.as_chunks::<8>();
    if !rest.is_empty() || values.len() != count {
        return Err("invalid CUDA registration response size".into());
    }
    let rows: Vec<_> = values.iter().copied().map(f64::from_le_bytes).collect();
    if rows.iter().any(|x| !x.is_finite()) {
        return Err("nonfinite registration solution".into());
    }
    Ok(rows)
}

fn send_basis(out: &mut impl Write, model: &Basis, points: &[[f32; 3]]) -> std::io::Result<()> {
    let columns = model.columns();
    ids(out, [points.len(), model.sites.len(), columns])?;
    floats(out, model.center.to_array())?;
    floats(out, [model.radius])?;
    floats(out, model.sites.iter().flat_map(DVec3::to_array))?;
    floats(out, model.coefficients.iter().copied())?;
    floats(out, points.iter().flatten().copied().map(f64::from))?;
    Ok(())
}

pub struct Estimate {
    pub device: String,
    pub delta: Vec<f64>,
    pub residual: Vec<f64>,
}

pub fn estimate(
    model: &Basis,
    points: &[[f32; 3]],
    targets: &[[f32; 3]],
    directions: Option<&[[f32; 3]]>,
    penalties: &[f64],
) -> Result<Estimate, String> {
    if targets.len() != points.len() || directions.is_some_and(|p| p.len() != points.len()) {
        return Err("supply one target and, if projecting, one direction per rest point".into());
    }
    if penalties.is_empty()
        || penalties.iter().any(|&p| !p.is_finite() || p <= 0.)
        || model.columns() != 3 * (penalties.len() + 1)
    {
        return Err("select controls with positive penalties".into());
    }
    let result = run(&job("estimate", model.compact), |out| {
        send_basis(out, model, points)?;
        ids(out, [usize::from(directions.is_some())])?;
        for rows in [targets, directions.unwrap_or_default()] {
            floats(out, rows.iter().flatten().copied().map(f64::from))?;
        }
        floats(out, penalties.iter().copied())?;
        out.flush()
    })?;
    let (device, data) = response(&result)?;
    let mut delta = doubles(data, penalties.len() + points.len())?;
    let residual = delta.split_off(penalties.len());
    Ok(Estimate {
        device,
        delta,
        residual,
    })
}
