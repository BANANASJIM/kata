use std::collections::BTreeMap;

use kata_connections::uv_unwrap::{
    PackAlign, PackBoxItemSpec, PackRotation, PinIslandSpec, RectifyAxis, RectifySpacing, UnwrapMethod,
    UvPackBoxesOptions, UvPackOptions, UvRectifyOptions, UvUnwrapOptions, uv_inspect, uv_pack, uv_pack_boxes,
    uv_rectify, uv_unwrap,
};
use kata_lib::{
    bake::{self, BakeMapKind, BakeOptions, HighMesh, LowMesh, OccluderMesh},
    noise,
    sdf_bake::{self, KeyframeMask, KeyframeMode, ReferenceFrame, SdfMesh, SdfOccluder, ShadowSdfOptions},
    svg,
    threshold_map::{self, MonotonicMode},
    uv_raster,
};
use numpy::{PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyMapping};

use super::super::{array, column, owned, to_python};
use super::{from_python, from_python_opt, input};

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

fn check_finite(numpy: &Bound<'_, PyModule>, array: &Bound<'_, PyAny>, name: &str) -> PyResult<()> {
    let kind: String = array.getattr("dtype")?.getattr("kind")?.extract()?;
    if kind == "f" {
        let all_finite: bool = numpy
            .call_method1("isfinite", (array,))?
            .call_method0("all")?
            .extract()?;
        if !all_finite {
            return Err(input(format!("{name} must contain only finite values")));
        }
    }
    Ok(())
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
    check_finite(&numpy, &given, name)?;
    let nonzero = numpy.call_method1("not_equal", (&given, 0))?;
    let contiguous = numpy.call_method1("ascontiguousarray", (nonzero, "uint8"))?;
    let typed: PyReadonlyArrayDyn<'_, u8> = contiguous.extract()?;
    Ok(typed.as_slice()?.to_vec())
}

fn extract_bool_array(value: &Bound<'_, PyAny>, name: &str) -> PyResult<Vec<bool>> {
    let numpy = value.py().import("numpy")?;
    let contiguous = numpy.call_method1("ascontiguousarray", (value, "bool"))?;
    let typed: PyReadonlyArrayDyn<'_, bool> = contiguous.extract()?;
    if typed.ndim() != 1 {
        return Err(input(format!("{name} must be 1D, got shape {:?}", typed.shape())));
    }
    Ok(typed.as_slice()?.to_vec())
}

fn extract_regions(regions: Option<&Bound<'_, PyAny>>) -> PyResult<BTreeMap<String, Vec<bool>>> {
    let Some(obj) = regions.filter(|v| !v.is_none()) else {
        return Ok(BTreeMap::new());
    };
    let mapping = obj.cast::<PyMapping>()?;
    let mut out = BTreeMap::new();
    for item in mapping.items()?.iter() {
        let (k, v): (String, Bound<'_, PyAny>) = item.extract()?;
        let mask = extract_bool_array(&v, &format!("regions[{k:?}]"))?;
        out.insert(k, mask);
    }
    Ok(out)
}

fn extract_region_weights(weights: Option<&Bound<'_, PyAny>>) -> PyResult<BTreeMap<String, f64>> {
    let Some(obj) = weights.filter(|v| !v.is_none()) else {
        return Ok(BTreeMap::new());
    };
    let mapping = obj.cast::<PyMapping>()?;
    let mut out = BTreeMap::new();
    for item in mapping.items()?.iter() {
        let (k, v): (String, f64) = item.extract()?;
        out.insert(k, v);
    }
    Ok(out)
}

fn parse_rotation(rotation: &str) -> PyResult<PackRotation> {
    match rotation {
        "none" => Ok(PackRotation::None),
        "cardinal" => Ok(PackRotation::Cardinal),
        "free" => Ok(PackRotation::Free),
        _ => Err(input(format!(
            "unknown pack rotation {rotation:?}; expected 'none', 'cardinal', or 'free'"
        ))),
    }
}

fn parse_align(align: &str) -> PyResult<PackAlign> {
    match align {
        "upright_y" => Ok(PackAlign::UprightY),
        "min_bbox" => Ok(PackAlign::MinBbox),
        "keep" => Ok(PackAlign::Keep),
        _ => Err(input(format!(
            "unknown align {align:?}; expected 'upright_y', 'min_bbox', or 'keep'"
        ))),
    }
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

#[pyfunction(signature=(masks, thresholds, *, monotonic="first_shadow", uv_mask=None, bleed_radius=0))]
pub(super) fn kernel_bake_threshold_map<'py>(
    py: Python<'py>,
    masks: &Bound<'py, PyAny>,
    thresholds: Vec<f64>,
    monotonic: &str,
    uv_mask: Option<&Bound<'py, PyAny>>,
    bleed_radius: u32,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let mode = match monotonic {
        "first_shadow" => MonotonicMode::FirstShadow,
        "last_lit" => MonotonicMode::LastLit,
        _ => {
            return Err(input(format!(
                "unknown monotonic mode {monotonic:?}; expected 'first_shadow' or 'last_lit'"
            )));
        }
    };
    let numpy = py.import("numpy")?;
    let stacked = numpy.call_method1("asarray", (masks,))?;
    let shape: Vec<usize> = stacked.getattr("shape")?.extract()?;
    let (count, height, width) = match shape.as_slice() {
        [n, h, w] if *n >= 2 && *h > 0 && *w > 0 => (*n, *h, *w),
        _ => {
            return Err(input(format!(
                "masks needs shape (N, H, W) with N >= 2 and positive H, W; got {shape:?}"
            )));
        }
    };
    check_finite(&numpy, &stacked, "masks")?;
    let nonzero = numpy.call_method1("not_equal", (&stacked, 0))?;
    let contiguous = numpy.call_method1("ascontiguousarray", (nonzero, "uint8"))?;
    let typed: PyReadonlyArrayDyn<'_, u8> = contiguous.extract()?;
    let flat = typed.as_slice()?.to_vec();
    let width_u32 = u32::try_from(width).map_err(input)?;
    let height_u32 = u32::try_from(height).map_err(input)?;
    let island = uv_mask
        .filter(|v| !v.is_none())
        .map(|v| extract_mask(v, "uv_mask", height, width))
        .transpose()?;
    let frame_size = height
        .checked_mul(width)
        .ok_or_else(|| input("image dimensions overflow"))?;
    let (baked, report) = py
        .detach(|| {
            let slices: Vec<&[u8]> = (0..count)
                .map(|i| &flat[i * frame_size..(i + 1) * frame_size])
                .collect();
            threshold_map::bake_threshold_map(
                &slices,
                width_u32,
                height_u32,
                &thresholds,
                mode,
                island.as_deref(),
                bleed_radius,
            )
        })
        .map_err(input)?;
    let image = owned(py, &baked, &[height, width])?;
    let report_py = to_python(py, &report)?;
    Ok((image, report_py))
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

#[pyfunction(signature=(positions, face_sizes, corners, *, seam_edges=None, method="slim", margin=0.004, rotation="cardinal", align="min_bbox", equalize_scale=true, iterations=20, grid_size=512, pack=true))]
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
    align: &str,
    equalize_scale: bool,
    iterations: usize,
    grid_size: usize,
    pack: bool,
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
    let parsed_rotation = parse_rotation(rotation)?;
    let parsed_align = parse_align(align)?;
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
        align: parsed_align,
        equalize_scale,
        iterations,
        grid_size,
        pack,
    };
    let out = py
        .detach(|| uv_unwrap(&pos, &sizes, &corner_pts, &seams, options))
        .map_err(input)?;
    let uvs = owned(py, out.corner_uvs.as_flattened(), &[out.corner_uvs.len(), 2])?;
    let report = to_python(py, &out.report)?;
    Ok((uvs, report))
}

#[pyfunction(signature=(positions, face_sizes, corners, corner_uvs, *, regions=None, region_weights=None, margin=0.004, rotation="cardinal", align="keep", target_texel_density=None, grid_size=512, udim=false, stack_mirrors=false, stack_groups=None, stack_offset_u=0.0))]
#[allow(clippy::too_many_arguments)]
pub(super) fn kernel_uv_pack<'py>(
    py: Python<'py>,
    positions: &Bound<'py, PyAny>,
    face_sizes: &Bound<'py, PyAny>,
    corners: &Bound<'py, PyAny>,
    corner_uvs: &Bound<'py, PyAny>,
    regions: Option<&Bound<'py, PyAny>>,
    region_weights: Option<&Bound<'py, PyAny>>,
    margin: f32,
    rotation: &str,
    align: &str,
    target_texel_density: Option<f64>,
    grid_size: usize,
    udim: bool,
    stack_mirrors: bool,
    stack_groups: Option<&Bound<'py, PyAny>>,
    stack_offset_u: f64,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let pos = column::<f32, 3>(positions, "positions", "float32")?;
    let sizes = array::<u32>(face_sizes, "face_sizes", "uint32", &[])?;
    let corner_pts = array::<u32>(corners, "corners", "uint32", &[])?;
    let uvs_in = column::<f32, 2>(corner_uvs, "corner_uvs", "float32")?;
    let parsed_regions = extract_regions(regions)?;
    let parsed_weights = extract_region_weights(region_weights)?;
    let parsed_stack_groups: Vec<Vec<String>> = from_python_opt(stack_groups, "stack_groups")?.unwrap_or_default();
    let options = UvPackOptions {
        margin,
        rotation: parse_rotation(rotation)?,
        align: parse_align(align)?,
        target_texel_density,
        grid_size,
        udim,
        region_weights: parsed_weights,
        stack_mirrors,
        stack_groups: parsed_stack_groups,
        stack_offset_u,
    };
    let out = py
        .detach(|| uv_pack(&pos, &sizes, &corner_pts, &uvs_in, &parsed_regions, &options))
        .map_err(input)?;
    let uvs = owned(py, out.corner_uvs.as_flattened(), &[out.corner_uvs.len(), 2])?;
    let report = to_python(py, &out.report)?;
    Ok((uvs, report))
}

#[pyfunction(signature=(uvs, triangles, items, *, pins=None, bounds=[0.0, 0.0, 1.0, 1.0], margin=0.004, rotation="none", grid_size=512, stack_offset_u=0.0))]
#[allow(clippy::too_many_arguments)]
pub(super) fn kernel_uv_pack_boxes<'py>(
    py: Python<'py>,
    uvs: &Bound<'py, PyAny>,
    triangles: &Bound<'py, PyAny>,
    items: &Bound<'py, PyAny>,
    pins: Option<&Bound<'py, PyAny>>,
    bounds: [f64; 4],
    margin: f32,
    rotation: &str,
    grid_size: usize,
    stack_offset_u: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let uv_vec = column::<f64, 2>(uvs, "uvs", "float64")?;
    let tri_vec = column::<u32, 3>(triangles, "triangles", "uint32")?;
    let parsed_items: Vec<PackBoxItemSpec> = from_python(items, "items")?;
    let parsed_pins: Vec<PinIslandSpec> = from_python_opt(pins, "pins")?.unwrap_or_default();
    let options = UvPackBoxesOptions {
        bounds,
        margin,
        rotation: parse_rotation(rotation)?,
        grid_size,
        stack_offset_u,
    };
    let packed = py
        .detach(|| uv_pack_boxes(&uv_vec, &tri_vec, &parsed_items, &parsed_pins, &options))
        .map_err(input)?;
    owned(py, packed.as_flattened(), &[packed.len(), 2])
}

#[pyfunction(signature=(positions, face_sizes, corners, *, existing_uvs=None, selected_faces=None, seam_edges=None, axis="longest", spacing="arc_length", preserve_aspect=true, handle_tri_tips=true))]
#[allow(clippy::too_many_arguments)]
pub(super) fn kernel_uv_rectify<'py>(
    py: Python<'py>,
    positions: &Bound<'py, PyAny>,
    face_sizes: &Bound<'py, PyAny>,
    corners: &Bound<'py, PyAny>,
    existing_uvs: Option<&Bound<'py, PyAny>>,
    selected_faces: Option<&Bound<'py, PyAny>>,
    seam_edges: Option<&Bound<'py, PyAny>>,
    axis: &str,
    spacing: &str,
    preserve_aspect: bool,
    handle_tri_tips: bool,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let parsed_axis = match axis {
        "longest" => RectifyAxis::Longest,
        "3d_y" => RectifyAxis::WorldY,
        "edge_loop" => RectifyAxis::EdgeLoop,
        _ => {
            return Err(input(format!(
                "unknown axis {axis:?}; expected 'longest', '3d_y', or 'edge_loop'"
            )));
        }
    };
    let parsed_spacing = match spacing {
        "arc_length" => RectifySpacing::ArcLength,
        "uniform" => RectifySpacing::Uniform,
        _ => {
            return Err(input(format!(
                "unknown spacing {spacing:?}; expected 'arc_length' or 'uniform'"
            )));
        }
    };
    let pos = column::<f32, 3>(positions, "positions", "float32")?;
    let sizes = array::<u32>(face_sizes, "face_sizes", "uint32", &[])?;
    let corner_pts = array::<u32>(corners, "corners", "uint32", &[])?;
    let prev_uvs = existing_uvs
        .filter(|v| !v.is_none())
        .map(|v| column::<f32, 2>(v, "existing_uvs", "float32"))
        .transpose()?;
    let sel_mask = selected_faces
        .filter(|v| !v.is_none())
        .map(|v| extract_bool_array(v, "selected_faces"))
        .transpose()?;
    let seams = seam_edges
        .filter(|v| !v.is_none())
        .map(|v| column::<u32, 2>(v, "seam_edges", "uint32"))
        .transpose()?
        .unwrap_or_default();
    let options = UvRectifyOptions {
        axis: parsed_axis,
        spacing: parsed_spacing,
        preserve_aspect,
        handle_tri_tips,
    };
    let out = py
        .detach(|| {
            uv_rectify(
                &pos,
                &sizes,
                &corner_pts,
                prev_uvs.as_deref(),
                sel_mask.as_deref(),
                &seams,
                options,
            )
        })
        .map_err(input)?;
    let uvs = owned(py, out.corner_uvs.as_flattened(), &[out.corner_uvs.len(), 2])?;
    let report = to_python(py, &out.report)?;
    Ok((uvs, report))
}

#[pyfunction(signature=(positions, face_sizes, corners, corner_uvs, *, regions=None, face_mask=None, resolution=2048))]
#[allow(clippy::too_many_arguments)]
pub(super) fn kernel_uv_inspect<'py>(
    py: Python<'py>,
    positions: &Bound<'py, PyAny>,
    face_sizes: &Bound<'py, PyAny>,
    corners: &Bound<'py, PyAny>,
    corner_uvs: &Bound<'py, PyAny>,
    regions: Option<&Bound<'py, PyAny>>,
    face_mask: Option<&Bound<'py, PyAny>>,
    resolution: u32,
) -> PyResult<Bound<'py, PyAny>> {
    let pos = column::<f32, 3>(positions, "positions", "float32")?;
    let sizes = array::<u32>(face_sizes, "face_sizes", "uint32", &[])?;
    let corner_pts = array::<u32>(corners, "corners", "uint32", &[])?;
    let uvs = column::<f32, 2>(corner_uvs, "corner_uvs", "float32")?;
    let parsed_regions = extract_regions(regions)?;
    let mask = face_mask
        .filter(|v| !v.is_none())
        .map(|v| extract_bool_array(v, "face_mask"))
        .transpose()?;
    let report = py
        .detach(|| {
            uv_inspect(
                &pos,
                &sizes,
                &corner_pts,
                &uvs,
                &parsed_regions,
                mask.as_deref(),
                resolution,
            )
        })
        .map_err(input)?;
    to_python(py, &report)
}

struct OwnedHighMesh {
    positions: kata_model::Column<[f32; 3]>,
    triangles: kata_model::Column<[u32; 3]>,
    corner_normals: Option<kata_model::Column<[f32; 3]>>,
}

struct OwnedOccluderMesh {
    positions: kata_model::Column<[f32; 3]>,
    triangles: kata_model::Column<[u32; 3]>,
}

fn extract_high_mesh(
    high_positions: Option<&Bound<'_, PyAny>>,
    high_triangles: Option<&Bound<'_, PyAny>>,
    high_corner_normals: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<OwnedHighMesh>> {
    match (
        high_positions.filter(|v| !v.is_none()),
        high_triangles.filter(|v| !v.is_none()),
    ) {
        (Some(hp), Some(ht)) => Ok(Some(OwnedHighMesh {
            positions: column::<f32, 3>(hp, "high_positions", "float32")?,
            triangles: column::<u32, 3>(ht, "high_triangles", "uint32")?,
            corner_normals: high_corner_normals
                .filter(|v| !v.is_none())
                .map(|v| column::<f32, 3>(v, "high_corner_normals", "float32"))
                .transpose()?,
        })),
        (None, None) => Ok(None),
        _ => Err(input("high_positions and high_triangles must both be provided")),
    }
}

fn extract_occluder_mesh(
    occluder_positions: Option<&Bound<'_, PyAny>>,
    occluder_triangles: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<OwnedOccluderMesh>> {
    match (
        occluder_positions.filter(|v| !v.is_none()),
        occluder_triangles.filter(|v| !v.is_none()),
    ) {
        (Some(occ_pos), Some(occ_tris)) => Ok(Some(OwnedOccluderMesh {
            positions: column::<f32, 3>(occ_pos, "occluder_positions", "float32")?,
            triangles: column::<u32, 3>(occ_tris, "occluder_triangles", "uint32")?,
        })),
        (None, None) => Ok(None),
        _ => Err(input("occluder_positions and occluder_triangles must both be provided")),
    }
}

#[pyfunction(signature=(
    positions,
    corner_points,
    corner_uvs,
    corner_triangles,
    maps,
    width,
    height,
    *,
    corner_normals=None,
    corner_tangents=None,
    high_positions=None,
    high_triangles=None,
    high_corner_normals=None,
    occluder_positions=None,
    occluder_triangles=None,
    samples=32,
    max_distance_m=0.25,
    ray_distance_m=0.05,
    cage_distance_m=None,
    bias_m=None,
    supersample=1,
    bleed_px=0,
    seed=0,
))]
#[allow(clippy::too_many_arguments)]
pub(super) fn kernel_uv_bake_maps<'py>(
    py: Python<'py>,
    positions: &Bound<'py, PyAny>,
    corner_points: &Bound<'py, PyAny>,
    corner_uvs: &Bound<'py, PyAny>,
    corner_triangles: &Bound<'py, PyAny>,
    maps: Vec<String>,
    width: u32,
    height: u32,
    corner_normals: Option<&Bound<'py, PyAny>>,
    corner_tangents: Option<&Bound<'py, PyAny>>,
    high_positions: Option<&Bound<'py, PyAny>>,
    high_triangles: Option<&Bound<'py, PyAny>>,
    high_corner_normals: Option<&Bound<'py, PyAny>>,
    occluder_positions: Option<&Bound<'py, PyAny>>,
    occluder_triangles: Option<&Bound<'py, PyAny>>,
    samples: usize,
    max_distance_m: f64,
    ray_distance_m: f64,
    cage_distance_m: Option<f64>,
    bias_m: Option<f64>,
    supersample: u32,
    bleed_px: u32,
    seed: u64,
) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    check_dimensions(width, height)?;
    let mut parsed_maps = Vec::with_capacity(maps.len());
    for name in &maps {
        let kind = BakeMapKind::parse(name).map_err(input)?;
        if !parsed_maps.contains(&kind) {
            parsed_maps.push(kind);
        }
    }
    if parsed_maps.is_empty() {
        return Err(input("maps must contain at least one map name"));
    }

    let pos = column::<f32, 3>(positions, "positions", "float32")?;
    let cpts = array::<u32>(corner_points, "corner_points", "uint32", &[])?;
    let cuvs = column::<f32, 2>(corner_uvs, "corner_uvs", "float32")?;
    let ctris = column::<u32, 3>(corner_triangles, "corner_triangles", "uint32")?;
    let cnorms = corner_normals
        .filter(|v| !v.is_none())
        .map(|v| column::<f32, 3>(v, "corner_normals", "float32"))
        .transpose()?;
    let ctans = corner_tangents
        .filter(|v| !v.is_none())
        .map(|v| column::<f32, 4>(v, "corner_tangents", "float32"))
        .transpose()?;
    let high_owned = extract_high_mesh(high_positions, high_triangles, high_corner_normals)?;
    let occ_owned = extract_occluder_mesh(occluder_positions, occluder_triangles)?;

    let options = BakeOptions {
        width,
        height,
        maps: parsed_maps,
        samples,
        max_distance_m,
        ray_distance_m,
        cage_distance_m,
        bias_m,
        supersample,
        bleed_px,
        seed,
    };

    let out = py
        .detach(|| {
            let low = LowMesh {
                positions: &pos,
                corner_points: &cpts,
                corner_uvs: &cuvs,
                corner_triangles: &ctris,
                corner_normals: cnorms.as_deref(),
                corner_tangents: ctans.as_deref(),
            };
            let high = high_owned.as_ref().map(|h| HighMesh {
                positions: &h.positions,
                triangles: &h.triangles,
                corner_normals: h.corner_normals.as_deref(),
            });
            let occ = occ_owned.as_ref().map(|o| OccluderMesh {
                positions: &o.positions,
                triangles: &o.triangles,
            });
            bake::bake_maps(&low, high.as_ref(), occ.as_ref(), &options)
        })
        .map_err(input)?;

    let maps_dict = PyDict::new(py);
    let (h, w) = (height as usize, width as usize);
    for (kind, buf) in &out.maps {
        let arr = if kind.channels() == 1 {
            owned(py, buf, &[h, w])?
        } else {
            owned(py, buf, &[h, w, kind.channels()])?
        };
        maps_dict.set_item(kind.as_str(), arr)?;
    }
    Ok((maps_dict, owned(py, &out.mask, &[h, w])?, to_python(py, &out.report)?))
}

fn extract_keyframe_masks(
    py: Python<'_>,
    keyframe_angles: Option<Vec<f64>>,
    keyframe_masks: Option<&Bound<'_, PyAny>>,
    height: usize,
    width: usize,
) -> PyResult<(Vec<f64>, Vec<u8>)> {
    match (keyframe_angles, keyframe_masks.filter(|v| !v.is_none())) {
        (Some(angs), Some(masks_obj)) => {
            let numpy = py.import("numpy")?;
            let stacked = numpy.call_method1("asarray", (masks_obj,))?;
            let shape: Vec<usize> = stacked.getattr("shape")?.extract()?;
            match shape.as_slice() {
                [k, mh, mw] if *k == angs.len() && *mh == height && *mw == width => {}
                _ => {
                    return Err(input(format!(
                        "keyframe_masks needs shape ({}, {height}, {width}); got {shape:?}",
                        angs.len()
                    )));
                }
            }
            check_finite(&numpy, &stacked, "keyframe_masks")?;
            let nonzero = numpy.call_method1("not_equal", (&stacked, 0))?;
            let contiguous = numpy.call_method1("ascontiguousarray", (nonzero, "uint8"))?;
            let typed: PyReadonlyArrayDyn<'_, u8> = contiguous.extract()?;
            Ok((angs, typed.as_slice()?.to_vec()))
        }
        (None, None) => Ok((Vec::new(), Vec::new())),
        _ => Err(input("keyframe_angles and keyframe_masks must both be provided")),
    }
}

#[pyfunction(signature=(
    positions,
    corner_points,
    corner_uvs,
    corner_triangles,
    width,
    height,
    angles_deg,
    *,
    corner_normals=None,
    use_geometric_normals=false,
    corner_bias=None,
    occluder_positions=None,
    occluder_triangles=None,
    keyframe_angles=None,
    keyframe_masks=None,
    keyframe_mode="replace",
    keyframe_blend=1.0,
    elevation_deg=0.0,
    frame_right=None,
    frame_up=None,
    frame_forward=None,
    self_shadow=false,
    shadow_bias_m=1e-3,
    smooth_sigma_px=1.5,
    monotonic="first_shadow",
    mirror_u=true,
    bleed_px=0,
))]
#[allow(clippy::too_many_arguments)]
pub(super) fn kernel_bake_shadow_sdf<'py>(
    py: Python<'py>,
    positions: &Bound<'py, PyAny>,
    corner_points: &Bound<'py, PyAny>,
    corner_uvs: &Bound<'py, PyAny>,
    corner_triangles: &Bound<'py, PyAny>,
    width: u32,
    height: u32,
    angles_deg: Vec<f64>,
    corner_normals: Option<&Bound<'py, PyAny>>,
    use_geometric_normals: bool,
    corner_bias: Option<&Bound<'py, PyAny>>,
    occluder_positions: Option<&Bound<'py, PyAny>>,
    occluder_triangles: Option<&Bound<'py, PyAny>>,
    keyframe_angles: Option<Vec<f64>>,
    keyframe_masks: Option<&Bound<'py, PyAny>>,
    keyframe_mode: &str,
    keyframe_blend: f64,
    elevation_deg: f64,
    frame_right: Option<[f64; 3]>,
    frame_up: Option<[f64; 3]>,
    frame_forward: Option<[f64; 3]>,
    self_shadow: bool,
    shadow_bias_m: f64,
    smooth_sigma_px: f64,
    monotonic: &str,
    mirror_u: bool,
    bleed_px: u32,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    check_dimensions(width, height)?;
    let parsed_mode = KeyframeMode::parse(keyframe_mode).map_err(input)?;
    let parsed_monotonic = match monotonic {
        "first_shadow" => MonotonicMode::FirstShadow,
        "last_lit" => MonotonicMode::LastLit,
        _ => {
            return Err(input(format!(
                "unknown monotonic mode {monotonic:?}; expected 'first_shadow' or 'last_lit'"
            )));
        }
    };

    let pos = column::<f32, 3>(positions, "positions", "float32")?;
    let cpts = array::<u32>(corner_points, "corner_points", "uint32", &[])?;
    let cuvs = column::<f32, 2>(corner_uvs, "corner_uvs", "float32")?;
    let ctris = column::<u32, 3>(corner_triangles, "corner_triangles", "uint32")?;
    let cnorms = corner_normals
        .filter(|v| !v.is_none())
        .map(|v| column::<f32, 3>(v, "corner_normals", "float32"))
        .transpose()?;
    let cbias = corner_bias
        .filter(|v| !v.is_none())
        .map(|v| array::<f32>(v, "corner_bias", "float32", &[]))
        .transpose()?;
    let occ_owned = extract_occluder_mesh(occluder_positions, occluder_triangles)?;

    let (h, w) = (height as usize, width as usize);
    let frame_size = h.checked_mul(w).ok_or_else(|| input("image dimensions overflow"))?;
    let (kf_angles_vec, kf_flat) = extract_keyframe_masks(py, keyframe_angles, keyframe_masks, h, w)?;

    let default_frame = ReferenceFrame::default();
    let options = ShadowSdfOptions {
        width,
        height,
        angles_deg,
        elevation_deg,
        frame: ReferenceFrame {
            right: frame_right.unwrap_or(default_frame.right),
            up: frame_up.unwrap_or(default_frame.up),
            forward: frame_forward.unwrap_or(default_frame.forward),
        },
        self_shadow,
        shadow_bias_m,
        keyframe_mode: parsed_mode,
        keyframe_blend,
        smooth_sigma_px,
        monotonic: parsed_monotonic,
        mirror_u,
        bleed_px,
    };

    let out = py
        .detach(|| {
            let mesh = SdfMesh {
                positions: &pos,
                corner_points: &cpts,
                corner_uvs: &cuvs,
                corner_triangles: &ctris,
                corner_normals: cnorms.as_deref(),
                use_geometric_normals,
                corner_bias: cbias.as_deref(),
            };
            let occ = occ_owned.as_ref().map(|o| SdfOccluder {
                positions: &o.positions,
                triangles: &o.triangles,
            });
            let kfs: Vec<KeyframeMask<'_>> = kf_angles_vec
                .iter()
                .enumerate()
                .map(|(i, &ang)| KeyframeMask {
                    angle_deg: ang,
                    mask: &kf_flat[i * frame_size..(i + 1) * frame_size],
                })
                .collect();
            sdf_bake::bake_shadow_sdf(&mesh, occ.as_ref(), &kfs, &options)
        })
        .map_err(input)?;

    Ok((
        owned(py, &out.thresholds, &[h, w])?,
        owned(py, &out.mask, &[h, w])?,
        to_python(py, &out.report)?,
    ))
}
