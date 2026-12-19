#![allow(clippy::needless_pass_by_value)] // PyO3 extracts owned arguments.
mod connect;
mod import;
mod render;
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

fn dumps(value: &Bound<'_, PyAny>, what: &str) -> PyResult<String> {
    let py = value.py();
    let kwargs = PyDict::new(py);
    let tolist = py.eval(c"lambda value: value.tolist()", None, None)?;
    kwargs.set_item("default", tolist)?;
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

#[pyfunction]
fn kernel_soft_solve<'py>(py: Python<'py>, settings: &Bound<'py, PyAny>, meshes: Parts) -> PyResult<Bound<'py, PyAny>> {
    let settings: kata_anatomy::objects::Settings = from_python(settings, "settings")?;
    let parts = meshes.iter().map(|(k, v)| (k.clone(), &v.0)).collect();
    to_python(py, &py.detach(|| settings.solve(&parts)).map_err(input)?)
}

#[pyfunction]
fn kernel_normals<'py>(py: Python<'py>, mesh: &Part) -> PyResult<Bound<'py, PyAny>> {
    let mesh = &mesh.0;
    let Some(ids) = &mesh.point_ids else {
        return vectors(py, &kata_model::area_normals(&mesh.positions, &mesh.indices));
    };
    let mut points = std::collections::HashMap::new();
    let slots: Vec<_> = ids
        .iter()
        .map(|id| {
            let next = points.len();
            *points.entry(id).or_insert(next)
        })
        .collect();
    let sums = kata_model::area_sums(
        &mesh.indices,
        points.len(),
        |i| mesh.positions[i as usize].into(),
        |i| slots[i as usize],
    );
    let normals: Vec<_> = slots
        .into_iter()
        .map(|i| sums[i].normalize_or_zero().to_array())
        .collect();
    vectors(py, &normals)
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    // Attach without __all__ so kata.legacy's star-import stays on the legacy op contract.
    module.setattr(
        "kernel_connect_bind",
        wrap_pyfunction!(connect::kernel_connect_bind, module)?,
    )?;
    module.setattr(
        "kernel_connect_follow",
        wrap_pyfunction!(connect::kernel_connect_follow, module)?,
    )?;
    module.setattr("kernel_soft_solve", wrap_pyfunction!(kernel_soft_solve, module)?)?;
    module.setattr("kernel_normals", wrap_pyfunction!(kernel_normals, module)?)?;
    module.setattr("kernel_render", wrap_pyfunction!(render::kernel_render, module)?)?;
    module.setattr("kernel_import", wrap_pyfunction!(import::kernel_import, module)?)?;
    Ok(())
}
