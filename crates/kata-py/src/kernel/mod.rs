#![allow(clippy::needless_pass_by_value)] // PyO3 extracts owned arguments.
mod connect;
mod deform;
mod expression;
mod import;
mod layer;
mod mesh;
mod render;
mod rig;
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

#[pyfunction]
fn kernel_soft_solve<'py>(py: Python<'py>, settings: &Bound<'py, PyAny>, meshes: Parts) -> PyResult<Bound<'py, PyAny>> {
    let settings: kata_anatomy::objects::Settings = from_python(settings, "settings")?;
    let parts = meshes.iter().map(|(k, v)| (k.clone(), &v.0)).collect();
    to_python(py, &py.detach(|| settings.solve(&parts)).map_err(input)?)
}

macro_rules! attach {
    ($module:expr, $( $path:ident :: $name:ident ),+ $(,)?) => {{
        $( $module.setattr(stringify!($name), wrap_pyfunction!($path::$name, $module)?)?; )+
    }};
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    // Attach without __all__ so kata.legacy's star-import stays on the legacy op contract.
    module.setattr("kernel_soft_solve", wrap_pyfunction!(kernel_soft_solve, module)?)?;
    attach!(
        module,
        layer::kernel_layer_strip,
        layer::kernel_layer_transfer,
        layer::kernel_layer_seat,
        expression::kernel_reversals,
        expression::kernel_expression_bind,
        connect::kernel_connect_bind,
        connect::kernel_connect_follow,
        render::kernel_render,
        import::kernel_import,
        mesh::kernel_vertex_normals,
        mesh::kernel_position_remap,
        mesh::kernel_flip_caps,
        mesh::kernel_boundary_loops,
        mesh::kernel_intersecting_faces,
        mesh::kernel_ray_hits,
        mesh::kernel_sheets,
        sculpt::kernel_soft_select,
        sculpt::kernel_sculpt_brush,
        sculpt::kernel_displace_mesh,
        sculpt::kernel_folds,
        deform::kernel_deform_apply,
        deform::kernel_deform_residual,
        deform::kernel_deform_displace,
        deform::kernel_deform_points,
        deform::kernel_deform_skeleton,
        rig::kernel_world,
        rig::kernel_frames,
        rig::kernel_coupling,
        rig::kernel_chains,
        rig::kernel_prune,
        rig::kernel_refit,
        rig::kernel_retarget,
        rig::kernel_pose,
    );
    Ok(())
}
