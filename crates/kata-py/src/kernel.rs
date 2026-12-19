#![allow(clippy::needless_pass_by_value)] // PyO3 extracts owned arguments.
mod connect;
mod mesh;
use super::{Part, Render, camera_value, error, from_python, from_python_opt, owned, render_value, to_python};
use kata_connections::Rows;
use kata_model::{Mesh, PartTree};
use kata_ops::Error;
use pyo3::prelude::*;
use std::collections::BTreeMap;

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
    error(Error::Input(message.to_string()))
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

#[pyfunction(signature=(meshes,camera=None,*,size=None,channels=None,recipe=None,lighting=None,shading=None))]
#[allow(clippy::too_many_arguments)]
fn kernel_render(
    py: Python<'_>,
    meshes: Parts,
    camera: Option<&Bound<'_, PyAny>>,
    size: Option<[u32; 2]>,
    channels: Option<Vec<String>>,
    recipe: Option<&Bound<'_, PyAny>>,
    lighting: Option<&Bound<'_, PyAny>>,
    shading: Option<&Bound<'_, PyAny>>,
) -> PyResult<Render> {
    let mut tree = PartTree::default();
    for (path, part) in meshes {
        tree.parts.insert(path.parse().map_err(input)?, part.0);
    }
    let view = camera_value(camera)?.unwrap_or_default();
    let recipe = from_python_opt(recipe, "recipe")?.unwrap_or_default();
    let overrides = kata_ops::Overrides {
        size,
        lighting: from_python_opt(lighting, "lighting")?,
        shading: from_python_opt(shading, "shading")?,
        ..Default::default()
    };
    let channels = channels.map_or_else(
        || Ok(kata_ops::Channel::DEFAULT.to_vec()),
        |names| {
            names
                .iter()
                .map(|name| name.parse::<kata_ops::Channel>().map_err(|e| error(e.into())))
                .collect::<PyResult<_>>()
        },
    )?;
    let render = py
        .detach(|| kata_ops::render(&tree, &view, recipe, &overrides, None))
        .map_err(|e| super::kata_error(&e))?;
    render_value(
        py,
        kata_ops::Frame {
            sources: BTreeMap::new(),
            render,
            tree,
            overrides,
            pose: None,
            channels,
        },
    )
}

pub fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    for function in [
        wrap_pyfunction!(connect::kernel_connect_bind, module)?,
        wrap_pyfunction!(connect::kernel_connect_follow, module)?,
        wrap_pyfunction!(kernel_soft_solve, module)?,
        wrap_pyfunction!(kernel_render, module)?,
        wrap_pyfunction!(mesh::kernel_vertex_normals, module)?,
        wrap_pyfunction!(mesh::kernel_position_remap, module)?,
        wrap_pyfunction!(mesh::kernel_flip_caps, module)?,
        wrap_pyfunction!(mesh::kernel_boundary_loops, module)?,
        wrap_pyfunction!(mesh::kernel_intersecting_faces, module)?,
        wrap_pyfunction!(mesh::kernel_ray_hits, module)?,
        wrap_pyfunction!(mesh::kernel_sheets, module)?,
    ] {
        module.setattr(function.getattr("__name__")?.extract::<String>()?, function)?;
    }
    Ok(())
}
