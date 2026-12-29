use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use kata_image::{DecodedImage, DecodedPixels, decode_image, decode_rgba, encode_image};
use kata_lib::import::{Options, image_colorspaces};
use kata_model::{PartTree, Report};
use numpy::PyReadonlyArrayDyn;
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};
use serde_json::{Map, Value, json};

use super::super::{Part, Skeleton, owned, to_python};
use super::input;

enum ReadError {
    Io { file: PathBuf, source: std::io::Error },
    Import(String),
}

impl From<ReadError> for PyErr {
    fn from(error: ReadError) -> Self {
        match error {
            ReadError::Io { file, source } => PyOSError::new_err(format!("{}: {source}", file.display())),
            ReadError::Import(message) => PyValueError::new_err(message),
        }
    }
}

struct Loaded {
    tree: PartTree,
    images: BTreeMap<String, (DecodedImage, &'static str)>,
    report: Report,
}

fn read(bytes: &[u8], base: Option<&Path>, mmd_unit_meters: Option<f32>) -> Result<Loaded, ReadError> {
    let options = mmd_unit_meters.map_or_else(Options::default, |mmd_unit_meters| Options { mmd_unit_meters });
    let (tree, mut report) =
        kata_lib::import::read(bytes, base, options).map_err(|err| ReadError::Import(err.to_string()))?;
    if let Some(skeleton) = &tree.skeleton {
        skeleton.validate().map_err(ReadError::Import)?;
    }
    let colorspaces = image_colorspaces(&tree, &mut report);
    let mut images = BTreeMap::new();
    for (name, image) in &tree.images {
        let decoded = decode_rgba(&image.data).map_err(|err| ReadError::Import(format!("image {name:?}: {err}")))?;
        images.insert(name.clone(), (decoded, colorspaces[name]));
    }
    for (path, mesh) in &tree.parts {
        let morph_normals = mesh.morphs.iter().filter(|(_, morph)| morph.normals.is_some()).count();
        if morph_normals > 0 {
            report.losses.push(format!(
                "part {path}: dropped morph normal deltas on {morph_normals} morphs"
            ));
        }
    }
    Ok(Loaded { tree, images, report })
}

#[pyfunction(signature = (file, *, mmd_unit_meters = None))]
pub(super) fn kernel_import<'py>(
    py: Python<'py>,
    file: &Bound<'py, PyAny>,
    mmd_unit_meters: Option<f32>,
) -> PyResult<Bound<'py, PyDict>> {
    let loaded = if let Ok(data) = file.cast::<PyBytes>() {
        let bytes = data.as_bytes();
        py.detach(|| read(bytes, None, mmd_unit_meters))?
    } else {
        let path: PathBuf = file.extract()?;
        py.detach(|| {
            let bytes = std::fs::read(&path).map_err(|source| ReadError::Io {
                file: path.clone(),
                source,
            })?;
            read(&bytes, path.parent(), mmd_unit_meters)
        })?
    };
    let parts = PyDict::new(py);
    for (path, mesh) in loaded.tree.parts {
        parts.set_item(path.as_str(), Part(mesh))?;
    }
    let materials = PyDict::new(py);
    for (name, material) in &loaded.tree.materials {
        materials.set_item(name, to_python(py, &material.to_json())?)?;
    }
    let images = PyDict::new(py);
    for (name, (decoded, colorspace)) in &loaded.images {
        let pixels = owned(py, &decoded.rgba, &[decoded.height as usize, decoded.width as usize, 4])?;
        images.set_item(name, (pixels, *colorspace))?;
    }
    let mapping = (!loaded.tree.mapping.is_empty() || !loaded.tree.expression_options.is_empty())
        .then(|| {
            let mut root = Map::new();
            if !loaded.tree.mapping.bones.is_empty() {
                root.insert("bones".into(), json!(&loaded.tree.mapping.bones));
            }
            let expr_names: BTreeSet<&String> = loaded
                .tree
                .mapping
                .expressions
                .keys()
                .chain(loaded.tree.expression_options.keys())
                .collect();
            if !expr_names.is_empty() {
                let mut exprs = Map::new();
                for name in expr_names {
                    let binds = loaded.tree.mapping.expressions.get(name);
                    let opts = loaded.tree.expression_options.get(name).filter(|o| !o.is_empty());
                    if let Some(opts) = opts {
                        let mut obj = serde_json::to_value(opts)
                            .expect("expression options serialize")
                            .as_object()
                            .cloned()
                            .unwrap_or_default();
                        if let Some(binds) = binds
                            && !binds.is_empty()
                        {
                            obj.insert("morphs".into(), json!(binds));
                        }
                        exprs.insert(name.clone(), Value::Object(obj));
                    } else if let Some(binds) = binds {
                        exprs.insert(name.clone(), json!(binds));
                    }
                }
                root.insert("expressions".into(), Value::Object(exprs));
            }
            to_python(py, &Value::Object(root))
        })
        .transpose()?;
    let drivers = (!loaded.tree.drivers.is_empty())
        .then(|| to_python(py, &loaded.tree.drivers))
        .transpose()?;
    let spring_bones = (!loaded.tree.spring_bones.is_empty())
        .then(|| to_python(py, &loaded.tree.spring_bones))
        .transpose()?;
    let report = PyDict::new(py);
    report.set_item("losses", loaded.report.losses)?;
    report.set_item("defaults", loaded.report.defaults)?;
    report.set_item("warnings", loaded.report.warnings)?;
    let out = PyDict::new(py);
    out.set_item("parts", parts)?;
    out.set_item("skeleton", loaded.tree.skeleton.map(Skeleton::from_model))?;
    out.set_item("materials", materials)?;
    out.set_item("images", images)?;
    out.set_item("mapping", mapping)?;
    out.set_item("meta", to_python(py, &loaded.tree.vrm_meta)?)?;
    out.set_item("look_at", to_python(py, &loaded.tree.look_at)?)?;
    out.set_item("first_person", to_python(py, &loaded.tree.first_person)?)?;
    out.set_item("drivers", drivers)?;
    out.set_item("spring_bones", spring_bones)?;
    out.set_item("report", report)?;
    Ok(out)
}

#[pyfunction]
pub(super) fn kernel_decode_image<'py>(py: Python<'py>, data: &[u8]) -> PyResult<Bound<'py, PyAny>> {
    let raw = data.to_vec();
    let decoded = py.detach(|| decode_image(&raw)).map_err(input)?;
    let (h, w, c) = (decoded.height as usize, decoded.width as usize, decoded.channels);
    match decoded.pixels {
        DecodedPixels::U8(buf) => {
            if c == 1 {
                owned(py, &buf, &[h, w])
            } else {
                owned(py, &buf, &[h, w, c])
            }
        }
        DecodedPixels::U16(buf) => {
            if c == 1 {
                owned(py, &buf, &[h, w])
            } else {
                owned(py, &buf, &[h, w, c])
            }
        }
    }
}

#[pyfunction]
pub(super) fn kernel_encode_image<'py>(
    py: Python<'py>,
    pixels: &Bound<'py, PyAny>,
    fmt: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    let numpy = py.import("numpy")?;
    let given = numpy.call_method1("asarray", (pixels,))?;
    let dtype: String = given.getattr("dtype")?.str()?.extract()?;
    let contiguous = numpy.call_method1("ascontiguousarray", (&given,))?;
    let shape: Vec<usize> = contiguous.getattr("shape")?.extract()?;
    let (height, width, channels) = match shape.as_slice() {
        [h, w] if *h > 0 && *w > 0 => (*h, *w, 1),
        [h, w, c] if *h > 0 && *w > 0 && matches!(*c, 1..=4) => (*h, *w, *c),
        _ => {
            return Err(input(format!(
                "pixels needs shape (H, W) or (H, W, 1|2|3|4) with positive dimensions; got {shape:?}"
            )));
        }
    };
    let width_u32 = u32::try_from(width).map_err(input)?;
    let height_u32 = u32::try_from(height).map_err(input)?;
    let buf = match dtype.as_str() {
        "uint8" => {
            let typed: PyReadonlyArrayDyn<'_, u8> = contiguous.extract()?;
            DecodedPixels::U8(typed.as_slice()?.to_vec())
        }
        "uint16" => {
            let typed: PyReadonlyArrayDyn<'_, u16> = contiguous.extract()?;
            DecodedPixels::U16(typed.as_slice()?.to_vec())
        }
        other => {
            return Err(input(format!(
                "kernel_encode_image expects uint8 or uint16 pixels; got {other}"
            )));
        }
    };
    let fmt_owned = fmt.to_owned();
    let encoded = py
        .detach(|| encode_image(width_u32, height_u32, channels, &buf, &fmt_owned))
        .map_err(input)?;
    Ok(PyBytes::new(py, &encoded))
}
