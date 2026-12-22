use kata_connections::uv_unwrap::{PackRotation, UnwrapMethod, UvUnwrapOptions, uv_unwrap};
use kata_lib::{noise, svg, uv_raster};
use numpy::{PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::prelude::*;

use super::super::{array, column, owned, to_python};
use super::input;

fn check_dimensions(width: u32, height: u32) -> PyResult<()> {
    if width == 0 || height == 0 {
        return Err(input("width and height must be positive"));
    }
    Ok(())
}

fn check_indices(name: &str, vertex_count: usize, indices: &[u32]) -> PyResult<()> {
    indices
        .iter()
        .find(|&&vertex| vertex as usize >= vertex_count)
        .map_or(Ok(()), |vertex| {
            Err(input(format!(
                "{name} reference vertex {vertex}; valid vertices are 0..{vertex_count}"
            )))
        })
}

fn extract_mask(value: &Bound<'_, PyAny>, name: &str, height: usize, width: usize) -> PyResult<Vec<u8>> {
    let numpy = value.py().import("numpy")?;
    let given = numpy.call_method1("asarray", (value,))?;
    let shape: Vec<usize> = given.getattr("shape")?.extract()?;
    match shape.as_slice() {
        [h, w] | [h, w, 1] if *h == height && *w == width => {}
        _ => {
            return Err(input(format!(
                "{name} needs shape ({height}, {width}) or ({height}, {width}, 1); got {shape:?}"
            )));
        }
    }
    let nonzero = numpy.call_method1("not_equal", (&given, 0))?;
    let contiguous = numpy.call_method1("ascontiguousarray", (nonzero, "uint8"))?;
    let typed: PyReadonlyArrayDyn<'_, u8> = contiguous.extract()?;
    Ok(typed.as_slice()?.to_vec())
}

#[pyfunction(signature=(svg, width, height, *, background=None))]
pub(super) fn kernel_svg_raster<'py>(
    py: Python<'py>,
    svg: &str,
    width: u32,
    height: u32,
    background: Option<[u8; 4]>,
) -> PyResult<Bound<'py, PyAny>> {
    let rgba = py
        .detach(|| svg::raster_svg(svg, width, height, background))
        .map_err(input)?;
    owned(py, &rgba, &[height as usize, width as usize, 4])
}

#[pyfunction(signature=(width, height, *, kind="simplex", seed=0, frequency=4.0, octaves=1, lacunarity=2.0, gain=0.5, scale=None, offset=None))]
#[allow(clippy::too_many_arguments)]
pub(super) fn kernel_noise_2d<'py>(
    py: Python<'py>,
    width: u32,
    height: u32,
    kind: &str,
    seed: i32,
    frequency: f32,
    octaves: i32,
    lacunarity: f32,
    gain: f32,
    scale: Option<[f32; 2]>,
    offset: Option<[f32; 2]>,
) -> PyResult<Bound<'py, PyAny>> {
    let [scale_x, scale_y] = scale.unwrap_or([1.0, 1.0]);
    let [offset_x, offset_y] = offset.unwrap_or([0.0, 0.0]);
    let values = py
        .detach(|| {
            noise::noise_2d(
                width, height, kind, seed, frequency, octaves, lacunarity, gain, scale_x, scale_y, offset_x, offset_y,
            )
        })
        .map_err(input)?;
    owned(py, &values, &[height as usize, width as usize])
}

#[pyfunction]
pub(super) fn kernel_uv_mask<'py>(
    py: Python<'py>,
    uvs: &Bound<'py, PyAny>,
    triangles: &Bound<'py, PyAny>,
    width: u32,
    height: u32,
) -> PyResult<Bound<'py, PyAny>> {
    check_dimensions(width, height)?;
    let uvs = column::<f32, 2>(uvs, "uvs", "float32")?;
    let triangles = column::<u32, 3>(triangles, "triangles", "uint32")?;
    check_indices("triangles", uvs.len(), triangles.as_flattened())?;
    let mask = py.detach(|| uv_raster::uv_mask(&uvs, &triangles, width, height));
    owned(py, &mask, &[height as usize, width as usize])
}

#[pyfunction(signature=(pixels, mask, *, radius=16))]
pub(super) fn kernel_uv_bleed<'py>(
    py: Python<'py>,
    pixels: &Bound<'py, PyAny>,
    mask: &Bound<'py, PyAny>,
    radius: u32,
) -> PyResult<Bound<'py, PyAny>> {
    let numpy = py.import("numpy")?;
    let contiguous = numpy.call_method1("ascontiguousarray", (pixels, "float32"))?;
    let typed: PyReadonlyArrayDyn<'_, f32> = contiguous.extract()?;
    let shape = typed.shape().to_vec();
    let (height, width, channels) = match shape.as_slice() {
        [h, w] if *h > 0 && *w > 0 => (*h, *w, 1),
        [h, w, c] if *h > 0 && *w > 0 && *c > 0 => (*h, *w, *c),
        _ => {
            return Err(input(format!(
                "pixels needs shape (H, W) or (H, W, C) with positive dimensions; got {shape:?}"
            )));
        }
    };
    let width_u32 = u32::try_from(width).map_err(input)?;
    let height_u32 = u32::try_from(height).map_err(input)?;
    let mask_vec = extract_mask(mask, "mask", height, width)?;
    let pixel_vec = typed.as_slice()?.to_vec();
    let bled = py.detach(|| uv_raster::uv_bleed(&pixel_vec, channels, &mask_vec, width_u32, height_u32, radius));
    owned(py, &bled, &shape)
}

#[pyfunction(signature=(uvs, edges, width, height, *, line_color=None, background=None, fill_mask=None, fill_color=None))]
#[allow(clippy::too_many_arguments)]
pub(super) fn kernel_uv_wireframe<'py>(
    py: Python<'py>,
    uvs: &Bound<'py, PyAny>,
    edges: &Bound<'py, PyAny>,
    width: u32,
    height: u32,
    line_color: Option<[u8; 4]>,
    background: Option<[u8; 4]>,
    fill_mask: Option<&Bound<'py, PyAny>>,
    fill_color: Option<[u8; 4]>,
) -> PyResult<Bound<'py, PyAny>> {
    check_dimensions(width, height)?;
    let uvs = column::<f32, 2>(uvs, "uvs", "float32")?;
    let edges = column::<u32, 2>(edges, "edges", "uint32")?;
    check_indices("edges", uvs.len(), edges.as_flattened())?;
    let mask_vec = fill_mask
        .map(|mask| extract_mask(mask, "fill_mask", height as usize, width as usize))
        .transpose()?;
    let line = line_color.unwrap_or([26, 26, 26, 255]);
    let bg = background.unwrap_or([0, 0, 0, 0]);
    let rgba =
        py.detach(|| uv_raster::uv_wireframe(&uvs, &edges, width, height, line, bg, mask_vec.as_deref(), fill_color));
    owned(py, &rgba, &[height as usize, width as usize, 4])
}

#[pyfunction(signature=(uvs, values, triangles, width, height, *, bleed_radius=8, background=None))]
#[allow(clippy::too_many_arguments)]
pub(super) fn kernel_uv_bake_attribute<'py>(
    py: Python<'py>,
    uvs: &Bound<'py, PyAny>,
    values: &Bound<'py, PyAny>,
    triangles: &Bound<'py, PyAny>,
    width: u32,
    height: u32,
    bleed_radius: u32,
    background: Option<Vec<f32>>,
) -> PyResult<Bound<'py, PyAny>> {
    check_dimensions(width, height)?;
    let uvs = column::<f32, 2>(uvs, "uvs", "float32")?;
    let triangles = column::<u32, 3>(triangles, "triangles", "uint32")?;
    check_indices("triangles", uvs.len(), triangles.as_flattened())?;

    let numpy = py.import("numpy")?;
    let contiguous = numpy.call_method1("ascontiguousarray", (values, "float32"))?;
    let typed: PyReadonlyArrayDyn<'_, f32> = contiguous.extract()?;
    let shape = typed.shape().to_vec();
    let (n_rows, channels, squeeze_1d) = match shape.as_slice() {
        [n] => (*n, 1_usize, true),
        [n, c] if *c > 0 => (*n, *c, false),
        _ => {
            return Err(input(format!(
                "values needs shape (N,) or (N, C) with C > 0; got {shape:?}"
            )));
        }
    };
    if n_rows != uvs.len() {
        return Err(input(format!(
            "values length ({n_rows}) does not match uvs length ({})",
            uvs.len()
        )));
    }
    let val_vec = typed.as_slice()?.to_vec();
    let bg = match background {
        Some(bg) if bg.len() == channels => bg,
        Some(bg) if bg.len() == 1 => vec![bg[0]; channels],
        Some(bg) => {
            return Err(input(format!(
                "background length ({}) must be 1 or match channel count ({channels})",
                bg.len()
            )));
        }
        None => vec![0.0_f32; channels],
    };
    let baked = py.detach(|| {
        let (raw, mask) = uv_raster::uv_bake_attribute(&uvs, &val_vec, channels, &triangles, width, height, &bg);
        if bleed_radius > 0 {
            uv_raster::uv_bleed(&raw, channels, &mask, width, height, bleed_radius)
        } else {
            raw
        }
    });
    let out_shape: Vec<usize> = if squeeze_1d {
        vec![height as usize, width as usize]
    } else {
        vec![height as usize, width as usize, channels]
    };
    owned(py, &baked, &out_shape)
}

#[pyfunction(signature=(positions, face_sizes, corners, *, seam_edges=None, method="slim", margin=0.004, rotation="cardinal", equalize_scale=true, iterations=20))]
#[allow(clippy::too_many_arguments)]
pub(super) fn kernel_uv_unwrap<'py>(
    py: Python<'py>,
    positions: &Bound<'py, PyAny>,
    face_sizes: &Bound<'py, PyAny>,
    corners: &Bound<'py, PyAny>,
    seam_edges: Option<&Bound<'py, PyAny>>,
    method: &str,
    margin: f32,
    rotation: &str,
    equalize_scale: bool,
    iterations: usize,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let parsed_method = match method {
        "bff" => UnwrapMethod::Bff,
        "lscm" => UnwrapMethod::Lscm,
        "slim" => UnwrapMethod::Slim,
        _ => {
            return Err(input(format!(
                "unknown unwrap method {method:?}; expected 'slim', 'bff', or 'lscm'"
            )));
        }
    };
    let parsed_rotation = match rotation {
        "none" => PackRotation::None,
        "cardinal" => PackRotation::Cardinal,
        "free" => PackRotation::Free,
        _ => {
            return Err(input(format!(
                "unknown pack rotation {rotation:?}; expected 'none', 'cardinal', or 'free'"
            )));
        }
    };
    let pos = column::<f32, 3>(positions, "positions", "float32")?;
    let sizes = array::<u32>(face_sizes, "face_sizes", "uint32", &[])?;
    let corner_pts = array::<u32>(corners, "corners", "uint32", &[])?;
    let seams = seam_edges
        .filter(|v| !v.is_none())
        .map(|v| column::<u32, 2>(v, "seam_edges", "uint32"))
        .transpose()?
        .unwrap_or_default();
    let options = UvUnwrapOptions {
        method: parsed_method,
        margin,
        rotation: parsed_rotation,
        equalize_scale,
        iterations,
    };
    let out = py
        .detach(|| uv_unwrap(&pos, &sizes, &corner_pts, &seams, options))
        .map_err(input)?;
    let uvs = owned(py, out.corner_uvs.as_flattened(), &[out.corner_uvs.len(), 2])?;
    let report = to_python(py, &out.report)?;
    Ok((uvs, report))
}
