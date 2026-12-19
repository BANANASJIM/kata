use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use kata_lib::import::{DecodedImage, Options, decode_rgba, image_colorspaces};
use kata_model::{Level, PartTree, Report};
use pyo3::exceptions::{PyOSError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;

use super::super::{Part, Skeleton, owned, to_python};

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

fn record_dropped(tree: &PartTree, report: &mut Report) {
    for (path, mesh) in &tree.parts {
        if !mesh.recipe.is_empty() {
            report.losses.push(format!(
                "part {path}: dropped legacy recipe ({} steps)",
                mesh.recipe.len()
            ));
        }
        if !mesh.regions.is_empty() {
            let names: Vec<&str> = mesh.regions.keys().map(String::as_str).collect();
            report
                .losses
                .push(format!("part {path}: dropped legacy regions ({})", names.join(", ")));
        }
        if !mesh.landmarks.is_empty() {
            let names: Vec<&str> = mesh.landmarks.keys().map(String::as_str).collect();
            report
                .losses
                .push(format!("part {path}: dropped legacy landmarks ({})", names.join(", ")));
        }
        if mesh.layer.is_some() {
            report.losses.push(format!("part {path}: dropped legacy layer"));
        }
        if mesh.smooth_grazing.is_some() {
            report
                .losses
                .push(format!("part {path}: dropped legacy smooth_grazing"));
        }
        let part_attrs: Vec<&str> = mesh
            .attributes
            .iter()
            .filter(|(_, attr)| attr.level == Level::Part)
            .map(|(name, _)| name.as_str())
            .collect();
        if !part_attrs.is_empty() {
            report.losses.push(format!(
                "part {path}: dropped legacy part-level attributes ({})",
                part_attrs.join(", ")
            ));
        }
        let morph_normals = mesh.morphs.iter().filter(|(_, morph)| morph.normals.is_some()).count();
        if morph_normals > 0 {
            report.losses.push(format!(
                "part {path}: dropped morph normal deltas on {morph_normals} morphs"
            ));
        }
    }
    if tree
        .skeleton
        .as_ref()
        .is_some_and(|skeleton| skeleton.bind_reference.is_some())
    {
        report.losses.push("skeleton: dropped legacy bind_reference".into());
    }
    for (count, what) in [
        (tree.relations.couplings.len(), "legacy couplings"),
        (tree.relations.allowed_contacts.len(), "legacy allowed_contacts"),
        (tree.relations.rigid_attachments.len(), "legacy rigid_attachments"),
        (tree.relations.attachments.len(), "legacy attachments"),
    ] {
        if count > 0 {
            report.losses.push(format!("dropped {count} {what}"));
        }
    }
    if tree.standard.is_some() {
        report.losses.push("dropped legacy standard version".into());
    }
}

fn read_file(file: &Path, mmd_unit_meters: Option<f32>) -> Result<Loaded, ReadError> {
    let bytes = std::fs::read(file).map_err(|source| ReadError::Io {
        file: file.to_path_buf(),
        source,
    })?;
    let options = mmd_unit_meters.map_or_else(Options::default, |mmd_unit_meters| Options { mmd_unit_meters });
    let (tree, mut report) =
        kata_lib::import::read(&bytes, file.parent(), options).map_err(|err| ReadError::Import(err.to_string()))?;
    if let Some(skeleton) = &tree.skeleton {
        skeleton.validate().map_err(ReadError::Import)?;
    }
    let colorspaces = image_colorspaces(&tree, &mut report);
    let mut images = BTreeMap::new();
    for (name, image) in &tree.images {
        let decoded = decode_rgba(&image.data).map_err(|err| ReadError::Import(format!("image {name:?}: {err}")))?;
        images.insert(name.clone(), (decoded, colorspaces[name]));
    }
    record_dropped(&tree, &mut report);
    Ok(Loaded { tree, images, report })
}

#[pyfunction(signature = (file, *, mmd_unit_meters = None))]
pub(super) fn kernel_import(
    py: Python<'_>,
    file: PathBuf,
    mmd_unit_meters: Option<f32>,
) -> PyResult<Bound<'_, PyDict>> {
    let loaded = py.detach(|| read_file(&file, mmd_unit_meters))?;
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
    let mapping = (!loaded.tree.mapping.is_empty())
        .then(|| to_python(py, &loaded.tree.mapping))
        .transpose()?;
    let drivers = (!loaded.tree.relations.drivers.is_empty())
        .then(|| to_python(py, &loaded.tree.relations.drivers))
        .transpose()?;
    let report = PyDict::new(py);
    report.set_item("losses", loaded.report.losses)?;
    report.set_item("defaults", loaded.report.defaults)?;
    report.set_item("warnings", loaded.report.warnings)?;
    let out = PyDict::new(py);
    out.set_item("parts", parts)?;
    out.set_item("skeleton", loaded.tree.skeleton.map(Skeleton))?;
    out.set_item("materials", materials)?;
    out.set_item("images", images)?;
    out.set_item("mapping", mapping)?;
    out.set_item("drivers", drivers)?;
    out.set_item("report", report)?;
    Ok(out)
}
