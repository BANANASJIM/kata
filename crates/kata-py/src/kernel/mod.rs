#![allow(clippy::needless_pass_by_value)] // PyO3 extracts owned arguments.
mod body;
mod connect;
mod deform;
mod expression;
mod import;
mod layer;
mod mesh;
mod render;
mod sculpt;

use std::collections::BTreeMap;

use kata_connections::Rows;
use kata_model::Mesh;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::{Part, owned, to_python};

type Parts = BTreeMap<String, Geometry>;

struct Geometry(Mesh);

impl FromPyObject<'_, '_> for Geometry {
    type Error = PyErr;

    fn extract(obj: Borrowed<'_, '_, PyAny>) -> PyResult<Self> {
        let part = obj.cast::<Part>()?.get();
        Ok(Self(Mesh {
            recipe: Vec::new(),
            ..part.0.clone()
        }))
    }
}

fn input(message: impl ToString) -> PyErr {
    PyValueError::new_err(message.to_string())
}

#[pyfunction]
fn plain<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let py = value.py();
    let mapping = py.import("collections.abc")?.getattr("Mapping")?;
    if value.is_instance(&mapping)? {
        return py.import("builtins")?.getattr("dict")?.call1((value,));
    }
    value.call_method0("tolist")
}

fn dumps(value: &Bound<'_, PyAny>, what: &str) -> PyResult<String> {
    let py = value.py();
    let kwargs = PyDict::new(py);
    kwargs.set_item("default", wrap_pyfunction!(plain, py)?)?;
    kwargs.set_item("allow_nan", false)?;
    py.import("json")?
        .call_method("dumps", (value,), Some(&kwargs))
        .map_err(|cause| PyValueError::new_err(format!("{what}: {cause}")))?
        .extract()
}

fn from_python<T: serde::de::DeserializeOwned>(value: &Bound<'_, PyAny>, what: &str) -> PyResult<T> {
    let text = dumps(value, what)?;
    let mut de = serde_json::Deserializer::from_str(&text);
    serde_path_to_error::deserialize(&mut de).map_err(|err| {
        let path = err.path().to_string();
        let location = if path == "." {
            what.to_owned()
        } else {
            format!("{what}.{path}")
        };
        PyValueError::new_err(format!("{location}: {}", err.into_inner()))
    })
}

fn from_python_opt<T: serde::de::DeserializeOwned>(
    value: Option<&Bound<'_, PyAny>>,
    what: &str,
) -> PyResult<Option<T>> {
    value.filter(|v| !v.is_none()).map(|v| from_python(v, what)).transpose()
}

fn lookup(mesh: &Mesh) -> Rows {
    let mut rows = Rows::new();
    for (row, id) in mesh.point_keys().iter().enumerate() {
        rows.entry(*id).or_default().push(row);
    }
    rows
}

fn vectors<'py>(py: Python<'py>, values: &[[f32; 3]]) -> PyResult<Bound<'py, PyAny>> {
    owned(py, values.as_flattened(), &[values.len(), 3])
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    // Attach without __all__ so kata.legacy's star-import stays on the legacy op contract.
    for (name, function) in [
        (
            "kernel_layer_strip",
            wrap_pyfunction!(layer::kernel_layer_strip, module)?,
        ),
        (
            "kernel_layer_transfer",
            wrap_pyfunction!(layer::kernel_layer_transfer, module)?,
        ),
        ("kernel_layer_seat", wrap_pyfunction!(layer::kernel_layer_seat, module)?),
        (
            "kernel_reversals",
            wrap_pyfunction!(expression::kernel_reversals, module)?,
        ),
        (
            "kernel_expression_bind",
            wrap_pyfunction!(expression::kernel_expression_bind, module)?,
        ),
        (
            "kernel_connect_bind",
            wrap_pyfunction!(connect::kernel_connect_bind, module)?,
        ),
        (
            "kernel_connect_follow",
            wrap_pyfunction!(connect::kernel_connect_follow, module)?,
        ),
        (
            "kernel_measure_rest",
            wrap_pyfunction!(body::kernel_measure_rest, module)?,
        ),
        (
            "kernel_structure_align",
            wrap_pyfunction!(body::kernel_structure_align, module)?,
        ),
        (
            "kernel_body_proportion",
            wrap_pyfunction!(body::kernel_body_proportion, module)?,
        ),
        (
            "kernel_soft_material",
            wrap_pyfunction!(body::kernel_soft_material, module)?,
        ),
        ("kernel_soft_solve", wrap_pyfunction!(body::kernel_soft_solve, module)?),
        ("kernel_render", wrap_pyfunction!(render::kernel_render, module)?),
        ("kernel_import", wrap_pyfunction!(import::kernel_import, module)?),
        (
            "kernel_vertex_normals",
            wrap_pyfunction!(mesh::kernel_vertex_normals, module)?,
        ),
        (
            "kernel_position_remap",
            wrap_pyfunction!(mesh::kernel_position_remap, module)?,
        ),
        ("kernel_flip_caps", wrap_pyfunction!(mesh::kernel_flip_caps, module)?),
        (
            "kernel_boundary_loops",
            wrap_pyfunction!(mesh::kernel_boundary_loops, module)?,
        ),
        (
            "kernel_intersecting_faces",
            wrap_pyfunction!(mesh::kernel_intersecting_faces, module)?,
        ),
        ("kernel_ray_hits", wrap_pyfunction!(mesh::kernel_ray_hits, module)?),
        ("kernel_sheets", wrap_pyfunction!(mesh::kernel_sheets, module)?),
        (
            "kernel_soft_select",
            wrap_pyfunction!(sculpt::kernel_soft_select, module)?,
        ),
        (
            "kernel_sculpt_brush",
            wrap_pyfunction!(sculpt::kernel_sculpt_brush, module)?,
        ),
        (
            "kernel_displace_mesh",
            wrap_pyfunction!(sculpt::kernel_displace_mesh, module)?,
        ),
        ("kernel_folds", wrap_pyfunction!(sculpt::kernel_folds, module)?),
        (
            "kernel_deform_apply",
            wrap_pyfunction!(deform::kernel_deform_apply, module)?,
        ),
        (
            "kernel_deform_residual",
            wrap_pyfunction!(deform::kernel_deform_residual, module)?,
        ),
        (
            "kernel_deform_displace",
            wrap_pyfunction!(deform::kernel_deform_displace, module)?,
        ),
        (
            "kernel_deform_points",
            wrap_pyfunction!(deform::kernel_deform_points, module)?,
        ),
        (
            "kernel_deform_skeleton",
            wrap_pyfunction!(deform::kernel_deform_skeleton, module)?,
        ),
    ] {
        module.setattr(name, function)?;
    }
    Ok(())
}
