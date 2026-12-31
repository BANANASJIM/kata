//! Value-based rendering kernel: plain mesh arrays, materials, images, camera and look straight to `kata-view`.
use std::collections::BTreeMap;

use kata_model::{Attribute, ColorSpace, Column, Level, Mesh};
use kata_view::{
    Backend, CullFace, Error as ViewError, Frames, LightingChoice, Normals, Options, OutlineScale, Output, PartInput,
    Present, Recipe, SceneInput, ShadingChoice, Shadows, TextureData, png_rgba,
};
use numpy::PyReadonlyArrayDyn;
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict, PyTuple};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::super::{array, column, columns, ids, optional, owned, to_python};
use super::{from_python_opt, input, vectors};

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
struct Look {
    only: Option<Vec<String>>,
    hide: Vec<String>,
    cull: Option<CullFace>,
    clip: Option<[f32; 4]>,
    shader: Option<ShadingChoice>,
    uv_set: Option<String>,
    checker_tiles: Option<f32>,
    normals: Option<Normals>,
    lighting: Option<LightingChoice>,
    outline: Option<OutlineScale>,
    shadows: Option<Shadows>,
    msaa: bool,
    present: Option<Present>,
    frames: Frames,
    base: Option<[f32; 3]>,
    background: Option<[f32; 3]>,
    backend: Option<Backend>,
}

#[derive(Serialize)]
struct EffectiveLook<'a> {
    shader: &'a ShadingChoice,
    #[serde(skip_serializing_if = "Option::is_none")]
    uv_set: Option<&'a str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    checker_tiles: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    normals: Option<Normals>,
    lighting: &'a LightingChoice,
    msaa: bool,
    shadows: &'a Shadows,
    base: [f32; 3],
    background: [f32; 3],
    backend: Backend,
    #[serde(skip_serializing_if = "Option::is_none")]
    only: Option<&'a [String]>,
    #[serde(skip_serializing_if = "<[_]>::is_empty")]
    hide: &'a [String],
    #[serde(skip_serializing_if = "Option::is_none")]
    cull: Option<CullFace>,
    #[serde(skip_serializing_if = "Option::is_none")]
    outline: Option<OutlineScale>,
    #[serde(skip_serializing_if = "Option::is_none")]
    present: Option<Present>,
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    frames: &'a Frames,
}

fn view_error(error: ViewError) -> PyErr {
    match error {
        ViewError::Gpu(_) | ViewError::Png(_) | ViewError::Pipeline(_) => PyRuntimeError::new_err(error.to_string()),
        other => PyValueError::new_err(other.to_string()),
    }
}

struct ExtractedPart {
    mesh: Mesh,
    slots: Vec<String>,
    assignments: Vec<usize>,
    edges: Column<[u32; 2]>,
    triangle_colors: Column<[f32; 4]>,
    edge_colors: Column<[f32; 4]>,
}

fn extract_mesh(name: &str, value: &Bound<'_, PyAny>) -> PyResult<ExtractedPart> {
    let dict = value
        .cast::<PyDict>()
        .map_err(|_| input(format!("meshes[{name:?}] must be a dict")))?;
    let label = |key: &str| format!("meshes[{name:?}][{key:?}]");
    let req = |key: &str| {
        dict.get_item(key)?
            .ok_or_else(|| input(format!("meshes[{name:?}] is missing {key:?}")))
    };
    let opt = |key: &str| -> PyResult<Option<Bound<'_, PyAny>>> { Ok(dict.get_item(key)?.filter(|v| !v.is_none())) };
    let mut mesh = Mesh {
        positions: column(&req("positions")?, &label("positions"), "float32")?,
        indices: column(&req("indices")?, &label("indices"), "uint32")?,
        polygon_sizes: opt("polygon_sizes")?
            .map(|v| ids(&v, &label("polygon_sizes"), "uint32"))
            .transpose()?
            .flatten(),
        point_ids: opt("point_ids")?
            .map(|v| ids(&v, &label("point_ids"), "uint64"))
            .transpose()?
            .flatten(),
        face_ids: opt("face_ids")?
            .map(|v| ids(&v, &label("face_ids"), "uint64"))
            .transpose()?
            .flatten(),
        normals: opt("normals")?
            .map(|v| optional(&v, &label("normals"), "float32"))
            .transpose()?
            .flatten(),
        uvs: opt("uvs")?
            .map(|v| optional(&v, &label("uvs"), "float32"))
            .transpose()?
            .flatten(),
        smooth_grazing: opt("smooth_grazing")?.map(|v| v.extract::<bool>()).transpose()?,
        ..Mesh::default()
    };
    if let Some(attrs) = opt("attributes")? {
        let attrs = attrs
            .cast::<PyDict>()
            .map_err(|_| input(format!("meshes[{name:?}]['attributes'] must be a dict")))?;
        let corners = opt("corner_attributes")?;
        for (attr_name, attr_val) in attrs.iter() {
            let key: String = attr_name.extract()?;
            let attr_label = format!("meshes[{name:?}]['attributes'][{key:?}]");
            let given = attr_val.py().import("numpy")?.call_method1("asarray", (&attr_val,))?;
            let shape: Vec<usize> = given.getattr("shape")?.extract()?;
            let width = match shape.as_slice() {
                [_] => 1,
                [_, w] if *w > 0 => *w,
                _ => {
                    return Err(input(format!("{attr_label} needs shape (N,) or (N, W); got {shape:?}")));
                }
            };
            let values = array::<f32>(&given, &attr_label, "float32", &shape[1..])?;
            let mut attribute = Attribute::floats(width, values);
            if let Some(names) = &corners
                && names.contains(&attr_name)?
            {
                attribute.level = Level::Corner;
            }
            mesh.attributes.insert(key, attribute);
        }
    }
    mesh.validate()
        .map_err(|err| input(format!("meshes[{name:?}]: {err}")))?;
    let slots = opt("materials")?.map(|v| v.extract()).transpose()?.unwrap_or_default();
    let assignments = opt("triangle_materials")?
        .map(|v| v.extract())
        .transpose()?
        .unwrap_or_default();
    let edges = opt("edges")?
        .map(|v| column::<u32, 2>(&v, &label("edges"), "uint32"))
        .transpose()?
        .unwrap_or_default();
    let triangle_colors = opt("triangle_colors")?
        .map(|v| column::<f32, 4>(&v, &label("triangle_colors"), "float32"))
        .transpose()?
        .unwrap_or_default();
    let edge_colors = opt("edge_colors")?
        .map(|v| column::<f32, 4>(&v, &label("edge_colors"), "float32"))
        .transpose()?
        .unwrap_or_default();
    Ok(ExtractedPart {
        mesh,
        slots,
        assignments,
        edges,
        triangle_colors,
        edge_colors,
    })
}

fn expand_rgba<T: Copy>(src: &[T], channels: usize, alpha: T) -> Vec<T> {
    let pixels = src.len() / channels;
    let mut out = Vec::with_capacity(pixels * 4);
    match channels {
        1 => {
            for &v in src {
                out.extend_from_slice(&[v, v, v, alpha]);
            }
        }
        3 => {
            for &[r, g, b] in src.as_chunks::<3>().0 {
                out.extend_from_slice(&[r, g, b, alpha]);
            }
        }
        4 => out.extend_from_slice(src),
        _ => unreachable!("checked channel count"),
    }
    out
}

fn parse_color_space(name: &str, value: &str) -> PyResult<ColorSpace> {
    match value {
        "srgb" => Ok(ColorSpace::Srgb),
        "linear" => Ok(ColorSpace::Linear),
        other => Err(input(format!(
            "images[{name:?}] has unknown colorspace {other:?}; give 'srgb' or 'linear'"
        ))),
    }
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn extract_texture(name: &str, value: &Bound<'_, PyAny>) -> PyResult<TextureData> {
    let (pixels_obj, explicit_space) = if let Ok(pair) = value.cast::<PyTuple>() {
        if pair.len() != 2 {
            return Err(input(format!("images[{name:?}] tuple must be (pixels, colorspace)")));
        }
        let space: String = pair.get_item(1)?.extract()?;
        (pair.get_item(0)?, Some(parse_color_space(name, &space)?))
    } else {
        (value.clone(), None)
    };
    let numpy = value.py().import("numpy")?;
    let given = numpy.call_method1("ascontiguousarray", (pixels_obj,))?;
    let shape: Vec<usize> = given.getattr("shape")?.extract()?;
    let (height, width, channels) = match shape.as_slice() {
        [h, w] => (*h, *w, 1),
        [h, w, c] if matches!(c, 1 | 3 | 4) => (*h, *w, *c),
        _ => {
            return Err(input(format!(
                "images[{name:?}] needs shape (H, W) or (H, W, 1|3|4); got {shape:?}"
            )));
        }
    };
    let size = [
        u32::try_from(width).map_err(input)?,
        u32::try_from(height).map_err(input)?,
    ];
    if size.contains(&0) {
        return Err(input(format!("images[{name:?}] must have positive width and height")));
    }
    let dtype = given.getattr("dtype")?.str()?.extract::<String>()?;
    match dtype.as_str() {
        "uint8" => {
            let typed: PyReadonlyArrayDyn<'_, u8> = given.extract()?;
            Ok(TextureData::Rgba8 {
                size,
                pixels: expand_rgba(typed.as_slice()?, channels, u8::MAX),
                color_space: explicit_space.unwrap_or(ColorSpace::Srgb),
            })
        }
        "uint16" => {
            let typed: PyReadonlyArrayDyn<'_, u16> = given.extract()?;
            Ok(TextureData::Rgba16 {
                size,
                pixels: expand_rgba(typed.as_slice()?, channels, u16::MAX),
                color_space: explicit_space.unwrap_or(ColorSpace::Linear),
            })
        }
        "float32" | "float64" => {
            let f32_arr = numpy.call_method1("ascontiguousarray", (given, "float32"))?;
            let typed: PyReadonlyArrayDyn<'_, f32> = f32_arr.extract()?;
            let slice = typed.as_slice()?;
            if let Some(&bad) = slice.iter().find(|value| !value.is_finite()) {
                return Err(input(format!("images[{name:?}] contains non-finite value {bad}")));
            }
            let scaled: Vec<u16> = slice
                .iter()
                .map(|&v| (v.clamp(0.0, 1.0) * f32::from(u16::MAX)).round() as u16)
                .collect();
            Ok(TextureData::Rgba16 {
                size,
                pixels: expand_rgba(&scaled, channels, u16::MAX),
                color_space: explicit_space.unwrap_or(ColorSpace::Linear),
            })
        }
        other => Err(input(format!(
            "images[{name:?}] has dtype {other}; give uint8, uint16 or float32"
        ))),
    }
}

fn pack_output<'py>(
    py: Python<'py>,
    output: &Output,
    position: &[[f32; 3]],
    present_pixels: Option<&[[u8; 4]]>,
    png: &[u8],
    frames: &Frames,
) -> PyResult<Bound<'py, PyDict>> {
    let [width, height] = output.size.map(|side| side as usize);
    let cam = output.camera.values();
    let camera_out = json!({
        "view": cam.view,
        "projection": cam.projection,
        "aspect": cam.aspect,
        "look_at": cam.look_at,
    });
    let recipe = &output.recipe;
    let options = &output.options;
    let shader = recipe
        .shading
        .clone()
        .unwrap_or_else(|| ShadingChoice::Named(options.shading.program.clone()));
    let lighting = recipe
        .lighting
        .clone()
        .unwrap_or_else(|| LightingChoice::Named(options.shading.lighting.clone()));
    let effective_look = EffectiveLook {
        shader: &shader,
        uv_set: recipe.uv_set.as_deref(),
        checker_tiles: recipe.checker_tiles,
        normals: recipe.normals,
        lighting: &lighting,
        msaa: recipe.msaa,
        shadows: &recipe.shadows,
        base: options.shading.base,
        background: options.shading.background,
        backend: options.backend,
        only: recipe.only.as_deref(),
        hide: &recipe.hide,
        cull: recipe.cull,
        outline: recipe.outline,
        present: recipe.present,
        frames,
    };
    let report = json!({
        "warnings": output.warnings,
        "defaults": output.defaults,
        "losses": output.losses,
        "missing": output.missing,
    });

    let result = PyDict::new(py);
    result.set_item("parts", &output.parts)?;
    result.set_item("camera", to_python(py, &camera_out)?)?;
    result.set_item("look", to_python(py, &effective_look)?)?;
    result.set_item("report", to_python(py, &report)?)?;
    result.set_item("png", PyBytes::new(py, png))?;
    result.set_item("color", owned(py, output.color.as_flattened(), &[height, width, 4])?)?;
    result.set_item("depth", owned(py, &output.depth, &[height, width])?)?;
    result.set_item("normal", owned(py, output.normal.as_flattened(), &[height, width, 3])?)?;
    result.set_item("position", owned(py, position.as_flattened(), &[height, width, 3])?)?;
    result.set_item("id", owned(py, output.id.as_flattened(), &[height, width, 2])?)?;
    if let Some(present) = present_pixels {
        result.set_item("present", owned(py, present.as_flattened(), &[height, width, 4])?)?;
    }
    Ok(result)
}

#[pyfunction]
pub(super) fn kernel_clipped_points<'py>(
    py: Python<'py>,
    positions: &Bound<'py, PyAny>,
    elements: &Bound<'py, PyAny>,
    plane: [f32; 4],
) -> PyResult<Bound<'py, PyAny>> {
    let points = column::<f32, 3>(positions, "positions", "float32")?;
    let kept = match columns(elements)? {
        Some(2) => {
            let edges = column::<u32, 2>(elements, "edges", "uint32")?;
            py.detach(|| kata_view::clipped_points(&points, &edges, plane))
        }
        Some(3) => {
            let faces = column::<u32, 3>(elements, "triangles", "uint32")?;
            py.detach(|| kata_view::clipped_points(&points, &faces, plane))
        }
        _ => return Err(input("elements must be pairs or triples of point indices")),
    }
    .map_err(view_error)?;
    vectors(py, &kept)
}

#[pyfunction(signature=(meshes, camera=None, *, look=None, materials=None, images=None, size=None))]
pub(super) fn kernel_render<'py>(
    py: Python<'py>,
    meshes: &Bound<'py, PyDict>,
    camera: Option<&Bound<'py, PyAny>>,
    look: Option<&Bound<'py, PyAny>>,
    materials: Option<&Bound<'py, PyAny>>,
    images: Option<&Bound<'py, PyDict>>,
    size: Option<[u32; 2]>,
) -> PyResult<Bound<'py, PyDict>> {
    let mut parsed_meshes = Vec::with_capacity(meshes.len());
    for (key, value) in meshes.iter() {
        let name: String = key.extract()?;
        parsed_meshes.push((name.clone(), extract_mesh(&name, &value)?));
    }
    let materials: BTreeMap<String, Value> = from_python_opt(materials, "materials")?.unwrap_or_default();
    let mut parsed_images: BTreeMap<String, TextureData> = BTreeMap::new();
    if let Some(images) = images {
        for (key, value) in images.iter() {
            let name: String = key.extract()?;
            parsed_images.insert(name.clone(), extract_texture(&name, &value)?);
        }
    }
    let look: Look = from_python_opt(look, "look")?.unwrap_or_default();
    let camera_json: Value = from_python_opt(camera, "camera")?.unwrap_or(Value::Null);

    let mut options = Options::bundled().map_err(view_error)?;
    if let Some(size) = size {
        options.size = size;
    }
    if let Some(backend) = look.backend {
        options.backend = backend;
    }
    if let Some(base) = look.base {
        options.shading.base = base;
    }
    if let Some(background) = look.background {
        options.shading.background = background;
    }
    let recipe = Recipe {
        hide: look.hide,
        only: look.only,
        cull: look.cull,
        clip: look.clip,
        shading: look.shader,
        uv_set: look.uv_set,
        checker_tiles: look.checker_tiles,
        normals: look.normals,
        lighting: look.lighting,
        outline: look.outline,
        msaa: look.msaa,
        shadows: look.shadows.unwrap_or_default(),
        present: look.present,
    };
    let frames = look.frames;

    let (output, position, present_pixels, png) = py
        .detach(|| {
            let parts: Vec<PartInput<'_>> = parsed_meshes
                .iter()
                .map(|(name, part)| PartInput {
                    slots: &part.slots,
                    assignments: &part.assignments,
                    name: name.as_str(),
                    mesh: &part.mesh,
                    positions: &part.mesh.positions,
                    normals: part.mesh.normals.clone(),
                    edges: &part.edges,
                    triangle_colors: &part.triangle_colors,
                    edge_colors: &part.edge_colors,
                })
                .collect();
            let input = SceneInput {
                parts,
                materials: &materials,
                images: &parsed_images,
            };
            let output = kata_view::render_values(&input, &camera_json, &recipe, &options, &frames)?;
            let position = output.position();
            let present = recipe.present.map(|_| output.present().into_owned());
            let png = png_rgba(output.size, present.as_deref().unwrap_or(&output.color))?;
            Ok::<_, ViewError>((output, position, present, png))
        })
        .map_err(view_error)?;

    pack_output(py, &output, &position, present_pixels.as_deref(), &png, &frames)
}
