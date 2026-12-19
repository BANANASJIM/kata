#![allow(clippy::needless_pass_by_value)] // PyO3 extracts owned arguments.
mod connect;
use super::{Part, Render, camera_value, error, from_python, from_python_opt, owned, render_value, to_python};
use kata_connections::{Rows, bind_patches, follow_patches};
use kata_model::{Mesh, PartTree};
use kata_ops::Error;
use pyo3::prelude::*;
use std::collections::BTreeMap;

type Parts<'py> = BTreeMap<String, Bound<'py, Part>>;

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
fn meshes<'a>(parts: &'a [Bound<'_, Part>]) -> Vec<&'a Mesh> {
    parts.iter().map(|p| &p.get().0).collect()
}
fn vectors<'py>(py: Python<'py>, values: &[[f32; 3]]) -> PyResult<Bound<'py, PyAny>> {
    owned(py, values.as_flattened(), &[values.len(), 3])
}

#[pyfunction]
fn kernel_bind<'py>(
    py: Python<'py>,
    driven: &Part,
    supports: Vec<Bound<'py, Part>>,
    patches: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let patches: Vec<_> = from_python(patches, "patches")?;
    if patches.len() != supports.len() {
        return Err(input("provide one support per patch"));
    }
    let links = bind_patches(&patches, &driven.0, &meshes(&supports), &lookup(&driven.0)).map_err(input)?;
    to_python(py, &links)
}

#[pyfunction(signature=(driven,supports,links,fixed=Vec::new()))]
fn kernel_follow<'py>(
    py: Python<'py>,
    driven: &Part,
    supports: Vec<Bound<'py, Part>>,
    links: &Bound<'py, PyAny>,
    fixed: Vec<u64>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let links: Vec<_> = from_python(links, "links")?;
    let (out, report) =
        follow_patches(&driven.0, &meshes(&supports), &links, &lookup(&driven.0), &fixed).map_err(input)?;
    Ok((vectors(py, &out.positions)?, to_python(py, &report)?))
}

#[pyfunction]
fn kernel_soft_solve<'py>(
    py: Python<'py>,
    settings: &Bound<'py, PyAny>,
    meshes: Parts<'py>,
) -> PyResult<Bound<'py, PyAny>> {
    let settings: kata_anatomy::objects::Settings = from_python(settings, "settings")?;
    let parts = meshes.iter().map(|(k, v)| (k.clone(), &v.get().0)).collect();
    to_python(py, &py.detach(|| settings.solve(&parts)).map_err(input)?)
}

#[pyfunction]
fn kernel_normals<'py>(py: Python<'py>, mesh: &Part) -> PyResult<Bound<'py, PyAny>> {
    vectors(py, &kata_model::area_normals(&mesh.0.positions, &mesh.0.indices))
}

#[pyfunction(signature=(meshes,camera=None,*,size=None,channels=None,recipe=None,lighting=None,shading=None))]
#[allow(clippy::too_many_arguments)]
fn kernel_render(
    py: Python<'_>,
    meshes: Parts<'_>,
    camera: Option<&Bound<'_, PyAny>>,
    size: Option<[u32; 2]>,
    channels: Option<Vec<String>>,
    recipe: Option<&Bound<'_, PyAny>>,
    lighting: Option<&Bound<'_, PyAny>>,
    shading: Option<&Bound<'_, PyAny>>,
) -> PyResult<Render> {
    let mut tree = PartTree::default();
    for (path, part) in meshes {
        tree.parts.insert(path.parse().map_err(input)?, part.get().0.clone());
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
                .map(|name| name.parse::<kata_ops::Channel>().map_err(input))
                .collect::<PyResult<_>>()
        },
    )?;
    let render = py
        .detach(|| kata_ops::render(&tree, &view, recipe, &overrides, None))
        .map_err(input)?;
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
    module.add_function(wrap_pyfunction!(connect::kernel_connect_bind, module)?)?;
    module.add_function(wrap_pyfunction!(connect::kernel_connect_follow, module)?)?;
    module.add_function(wrap_pyfunction!(kernel_bind, module)?)?;
    module.add_function(wrap_pyfunction!(kernel_follow, module)?)?;
    module.add_function(wrap_pyfunction!(kernel_soft_solve, module)?)?;
    module.add_function(wrap_pyfunction!(kernel_normals, module)?)?;
    module.add_function(wrap_pyfunction!(kernel_render, module)?)?;
    Ok(())
}
