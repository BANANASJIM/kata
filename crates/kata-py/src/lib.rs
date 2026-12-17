mod receipt;
mod record;
use receipt::Receipt;

use std::collections::BTreeMap;
use std::ffi::CString;
use std::path::PathBuf;

use kata_model::{Anchor, Attribute, Carry, Column, Image, Material, Mesh, PartTree, Ty, Values};
use kata_ops::Error;
use numpy::ndarray::{ArrayView, IxDyn};
use numpy::{Element, PyArray, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyIndexError, PyOSError, PyRuntimeError, PyTypeError, PyUserWarning, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyBytes, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};
use serde_json::json;

pyo3::create_exception!(
    kata,
    KataError,
    PyValueError,
    "A call Kata could not carry out as given: code, target, expected, actual and suggestion say why and what to try."
);

fn raised(py: Python<'_>, problem: &kata_ops::Problem) -> PyResult<PyErr> {
    let raised = PyErr::new::<KataError, _>(problem.message.clone());
    let value = raised.value(py);
    value.setattr("code", problem.code)?;
    value.setattr("target", problem.target.as_deref())?;
    value.setattr(
        "expected",
        problem.expected.as_ref().map(|e| to_python(py, e)).transpose()?,
    )?;
    value.setattr("actual", problem.actual.as_ref().map(|a| to_python(py, a)).transpose()?)?;
    value.setattr("suggestion", problem.suggestion.as_deref())?;
    Ok(raised)
}

fn kata_error(error: &Error) -> PyErr {
    Python::attach(|py| raised(py, &error.problem()).unwrap_or_else(|failed| failed))
}

fn error(error: Error) -> PyErr {
    match error {
        Error::Input(_) | Error::Problem(_) => kata_error(&error),
        error @ Error::Gltf(_) => PyValueError::new_err(error.to_string()),
        error @ Error::Io { .. } => PyOSError::new_err(error.to_string()),
        Error::Render(message) | Error::Bundled(message) => PyRuntimeError::new_err(message),
    }
}

#[allow(unsafe_code)]
fn view<'py, T: Element>(owner: &Bound<'py, PyAny>, flat: &[T], shape: &[usize]) -> PyResult<Bound<'py, PyAny>> {
    let values = ArrayView::from_shape(IxDyn(shape), flat).expect("shape matches the column");
    // SAFETY: `owner` is a frozen pyclass holding the Arc behind `flat`; numpy keeps it alive as the array's base.
    let array = unsafe { PyArray::borrow_from_array(&values, owner.clone()) };
    array.getattr("flags")?.setattr("writeable", false)?;
    Ok(array.into_any())
}

fn rows<'py, T: Element, const N: usize>(owner: &Bound<'py, PyAny>, column: &[[T; N]]) -> PyResult<Bound<'py, PyAny>> {
    view(owner, column.as_flattened(), &[column.len(), N])
}

fn array<T: Element + Copy>(value: &Bound<'_, PyAny>, name: &str, dtype: &str, tail: &[usize]) -> PyResult<Vec<T>> {
    let numpy = value.py().import("numpy")?;
    let given = numpy.call_method1("asarray", (value,))?;
    let target = numpy.call_method1("dtype", (dtype,))?;
    let kind = |dtype: &Bound<'_, PyAny>| dtype.getattr("kind")?.extract::<String>();
    let casting = if dtype == "bool" {
        "unsafe" // A mask selects every nonzero entry.
    } else if kind(&target)? == "f" {
        "same_kind"
    } else {
        if !matches!(kind(&given.getattr("dtype")?)?.as_str(), "i" | "u") {
            return Err(PyValueError::new_err(format!(
                "{name} needs integers; got {}",
                given.getattr("dtype")?
            )));
        }
        if given.getattr("size")?.extract::<usize>()? > 0 {
            let limit = numpy.call_method1("iinfo", (&target,))?;
            let (low, high) = (
                limit.getattr("min")?.extract::<i128>()?,
                limit.getattr("max")?.extract::<i128>()?,
            );
            for value in [
                given.call_method0("min")?.extract::<i128>()?,
                given.call_method0("max")?.extract::<i128>()?,
            ] {
                if !(low..=high).contains(&value) {
                    return Err(PyValueError::new_err(format!(
                        "{name} has {value}; {dtype} holds {low}..={high}"
                    )));
                }
            }
        }
        "unsafe"
    };
    let kwargs = PyDict::new(value.py());
    kwargs.set_item("casting", casting)?;
    let converted = given
        .call_method("astype", (target,), Some(&kwargs))
        .map_err(|cause| PyValueError::new_err(format!("{name}: {cause}")))?;
    let converted = numpy.call_method1("ascontiguousarray", (converted,))?;
    let typed: PyReadonlyArrayDyn<'_, T> = converted.extract()?;
    let shape = typed.shape();
    if shape.len() != tail.len() + 1 || shape[1..] != *tail {
        let want: Vec<String> = std::iter::once("N".to_owned())
            .chain(tail.iter().map(ToString::to_string))
            .collect();
        return Err(PyValueError::new_err(format!(
            "{name} needs shape ({}); got {shape:?}",
            want.join(", ")
        )));
    }
    Ok(typed.as_slice()?.to_vec())
}

fn column<T: Element + Copy, const N: usize>(
    value: &Bound<'_, PyAny>,
    name: &str,
    dtype: &str,
) -> PyResult<Column<[T; N]>> {
    Ok(array::<T>(value, name, dtype, &[N])?.as_chunks().0.into())
}

fn columns(array: &Bound<'_, PyAny>) -> PyResult<Option<usize>> {
    Ok(array.getattr("shape")?.extract::<Vec<usize>>()?.get(1).copied())
}

fn skin_rows<T: Element + Copy>(
    value: &Bound<'_, PyAny>,
    name: &str,
    dtype: &str,
) -> PyResult<Option<kata_model::SkinRows<T>>> {
    if value.is_none() {
        return Ok(None);
    }
    let given = value.py().import("numpy")?.call_method1("asarray", (value,))?;
    let width = columns(&given)?
        .filter(|&n| n > 0)
        .ok_or_else(|| PyValueError::new_err(format!("{name} needs shape (N, K), K positive")))?;
    Ok(Some(kata_model::SkinRows {
        width,
        values: array(&given, name, dtype, &[width])?.into(),
    }))
}

fn optional<T: Element + Copy, const N: usize>(
    value: &Bound<'_, PyAny>,
    name: &str,
    dtype: &str,
) -> PyResult<Option<Column<[T; N]>>> {
    (!value.is_none()).then(|| column(value, name, dtype)).transpose()
}

fn ids<T: Element + Copy>(value: &Bound<'_, PyAny>, name: &str, dtype: &str) -> PyResult<Option<Column<T>>> {
    (!value.is_none())
        .then(|| Ok(array(value, name, dtype, &[])?.into()))
        .transpose()
}

/// Bare rows replace the values of an existing column. A dict defines its schema afresh.
fn attribute(name: &str, item: &Bound<'_, PyAny>, prior: Option<&Attribute>) -> PyResult<Attribute> {
    let label = format!("attributes[{name:?}]");
    let spec = item.cast::<PyDict>().ok();
    let given = |key: &str| spec.map(|spec| spec.get_item(key)).transpose().map(Option::flatten);
    let values = match spec {
        Some(_) => given("values")?.ok_or_else(|| PyValueError::new_err(format!("{label} needs values")))?,
        None => item.clone(),
    };
    let values = item.py().import("numpy")?.call_method1("asarray", (values,))?;
    let shape = values.getattr("shape")?.extract::<Vec<usize>>()?;
    let width = match shape.as_slice() {
        [_] => 1,
        [_, width] if *width > 0 => *width,
        _ => {
            return Err(PyValueError::new_err(format!(
                "{label} needs shape (N,) or (N, width) with width >= 1; got {shape:?}"
            )));
        }
    };
    let ints = if spec.is_some() {
        matches!(
            values.getattr("dtype")?.getattr("kind")?.extract::<String>()?.as_str(),
            "i" | "u"
        )
    } else {
        prior.is_some_and(|a| matches!(a.values, Values::I32(_)))
    };
    let values = if ints {
        Values::I32(array(&values, &label, "int32", &shape[1..])?.into())
    } else {
        Values::F32(array(&values, &label, "float32", &shape[1..])?.into())
    };
    if spec.is_none()
        && let Some(previous) = prior
    {
        return Ok(Attribute {
            width,
            values,
            ..previous.clone()
        });
    }
    let level = given("level")?
        .map(|level| from_python(&level, "level"))
        .transpose()?
        .unwrap_or_default();
    let carry = given("carry")?
        .map(|carry| from_python(&carry, "carry"))
        .transpose()?
        .unwrap_or(if ints { Carry::Majority } else { Carry::Linear });
    let edges = given("edges")?
        .filter(|edges| !edges.is_none())
        .map(|edges| column(&edges, "edges", "uint64"))
        .transpose()?;
    Ok(Attribute {
        level,
        carry,
        width,
        values,
        edges,
    })
}

fn entries<'py>(value: &Bound<'py, PyAny>) -> PyResult<Vec<(String, Bound<'py, PyAny>)>> {
    if value.is_none() {
        return Ok(Vec::new());
    }
    value
        .cast::<PyDict>()?
        .iter()
        .map(|(key, item)| Ok((key.extract()?, item)))
        .collect()
}

const PART_FIELDS: [&str; 17] = [
    "positions",
    "indices",
    "polygon_sizes",
    "point_ids",
    "face_ids",
    "normals",
    "uvs",
    "joints",
    "weights",
    "attributes",
    "morphs",
    "regions",
    "landmarks",
    "material",
    "layer",
    "smooth_grazing",
    "recipe",
];

fn set(mesh: &mut Mesh, field: &str, value: &Bound<'_, PyAny>) -> PyResult<()> {
    match field {
        "positions" => mesh.positions = column(value, field, "float32")?,
        "indices" => mesh.indices = column(value, field, "uint32")?,
        "polygon_sizes" => mesh.polygon_sizes = ids(value, field, "uint32")?,
        "point_ids" => mesh.point_ids = ids(value, field, "uint64")?,
        "face_ids" => mesh.face_ids = ids(value, field, "uint64")?,
        "normals" => mesh.normals = optional(value, field, "float32")?,
        "uvs" => mesh.uvs = optional(value, field, "float32")?,
        "joints" => mesh.joints = skin_rows(value, field, "uint16")?,
        "weights" => mesh.weights = skin_rows(value, field, "float32")?,
        "attributes" => {
            mesh.attributes = entries(value)?
                .into_iter()
                .map(|(name, item)| {
                    let column = attribute(&name, &item, mesh.attributes.get(&name))?;
                    Ok((name, column))
                })
                .collect::<PyResult<_>>()?;
        }
        "morphs" => {
            mesh.morphs = entries(value)?
                .into_iter()
                .map(|(name, item)| Ok((name, item.cast::<Morph>()?.get().0.clone())))
                .collect::<PyResult<_>>()?;
        }
        "regions" => {
            mesh.regions = entries(value)?
                .into_iter()
                .map(|(name, item)| {
                    let faces = array(&item, &format!("regions[{name:?}]"), "uint32", &[])?;
                    Ok((name, faces.into()))
                })
                .collect::<PyResult<_>>()?;
        }
        "landmarks" => {
            mesh.landmarks = entries(value)?
                .into_iter()
                .map(|(name, item)| {
                    let (face, barycentric) = item.extract::<(u32, [f32; 3])>()?;
                    Ok((name, Anchor { face, barycentric }))
                })
                .collect::<PyResult<_>>()?;
        }
        "material" => mesh.material = value.extract()?,
        "layer" => mesh.layer = value.extract()?,
        "smooth_grazing" => mesh.smooth_grazing = value.extract()?,
        "recipe" => {
            mesh.recipe = kata_model::recipe::parse(&from_python(value, "recipe")?)
                .map_err(kata_ops::input)
                .map_err(error)?;
        }
        _ => {
            return Err(PyTypeError::new_err(format!(
                "Part has no field {field}; fields: {}",
                PART_FIELDS.join(", ")
            )));
        }
    }
    Ok(())
}

#[pyclass(frozen, module = "kata")]
struct Part(Mesh);

#[pymethods]
impl Part {
    #[new]
    #[pyo3(signature = (positions, indices, *, polygon_sizes=None, point_ids=None, face_ids=None, normals=None, uvs=None, joints=None, weights=None, attributes=None, morphs=None, regions=None, landmarks=None, material=None, layer=None, smooth_grazing=None, recipe=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        positions: &Bound<'_, PyAny>,
        indices: &Bound<'_, PyAny>,
        polygon_sizes: Option<&Bound<'_, PyAny>>,
        point_ids: Option<&Bound<'_, PyAny>>,
        face_ids: Option<&Bound<'_, PyAny>>,
        normals: Option<&Bound<'_, PyAny>>,
        uvs: Option<&Bound<'_, PyAny>>,
        joints: Option<&Bound<'_, PyAny>>,
        weights: Option<&Bound<'_, PyAny>>,
        attributes: Option<&Bound<'_, PyAny>>,
        morphs: Option<&Bound<'_, PyAny>>,
        regions: Option<&Bound<'_, PyAny>>,
        landmarks: Option<&Bound<'_, PyAny>>,
        material: Option<&Bound<'_, PyAny>>,
        layer: Option<&Bound<'_, PyAny>>,
        smooth_grazing: Option<&Bound<'_, PyAny>>,
        recipe: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut mesh = Mesh::default();
        kata_ops::mark_edited(&mut mesh);
        let values = [
            Some(positions),
            Some(indices),
            polygon_sizes,
            point_ids,
            face_ids,
            normals,
            uvs,
            joints,
            weights,
            attributes,
            morphs,
            regions,
            landmarks,
            material,
            layer,
            smooth_grazing,
            recipe,
        ];
        for (field, value) in PART_FIELDS.iter().zip(values) {
            if let Some(value) = value {
                set(&mut mesh, field, value)?;
            }
        }
        mesh.validate().map_err(kata_ops::input).map_err(error)?;
        Ok(Self(mesh))
    }

    #[pyo3(signature = (**changes))]
    fn replace(&self, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut mesh = self.0.clone();
        for (field, value) in changes.into_iter().flatten() {
            set(&mut mesh, &field.extract::<String>()?, &value)?;
        }
        let given = |field: &str| changes.map_or(Ok(false), |fields| fields.contains(field));
        let ids = (mesh.point_ids.clone(), mesh.face_ids.clone());
        mesh.drop_stale_ids();
        if given("point_ids")? {
            mesh.point_ids = ids.0;
        }
        if given("face_ids")? {
            mesh.face_ids = ids.1;
        }
        if !given("recipe")? {
            kata_ops::invalidate(&self.0, &mut mesh);
        }
        mesh.validate().map_err(kata_ops::input).map_err(error)?;
        Ok(Self(mesh))
    }

    #[getter]
    fn positions<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        rows(slf.as_any(), &slf.get().0.positions)
    }

    #[getter]
    fn indices<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        rows(slf.as_any(), &slf.get().0.indices)
    }

    #[getter]
    fn polygon_sizes<'py>(slf: &Bound<'py, Self>) -> PyResult<Option<Bound<'py, PyAny>>> {
        let sizes = slf.get().0.polygon_sizes.as_ref();
        sizes.map(|c| view(slf.as_any(), c, &[c.len()])).transpose()
    }

    #[getter]
    fn point_ids<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let ids = self.0.point_keys();
        owned(py, &ids, &[ids.len()])
    }

    #[getter]
    fn face_ids<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let ids = self.0.face_keys();
        owned(py, &ids, &[ids.len()])
    }

    #[getter]
    fn polygon_corners<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let corners: Vec<u32> = self
            .0
            .polygons()
            .into_iter()
            .flat_map(|polygon| polygon.corners)
            .collect();
        owned(py, &corners, &[corners.len()])
    }

    #[getter]
    fn normals<'py>(slf: &Bound<'py, Self>) -> PyResult<Option<Bound<'py, PyAny>>> {
        slf.get().0.normals.as_ref().map(|c| rows(slf.as_any(), c)).transpose()
    }

    #[getter]
    fn uvs<'py>(slf: &Bound<'py, Self>) -> PyResult<Option<Bound<'py, PyAny>>> {
        slf.get().0.uvs.as_ref().map(|c| rows(slf.as_any(), c)).transpose()
    }

    #[getter]
    fn joints<'py>(slf: &Bound<'py, Self>) -> PyResult<Option<Bound<'py, PyAny>>> {
        slf.get()
            .0
            .joints
            .as_ref()
            .map(|c| view(slf.as_any(), &c.values, &[c.len(), c.width]))
            .transpose()
    }

    #[getter]
    fn weights<'py>(slf: &Bound<'py, Self>) -> PyResult<Option<Bound<'py, PyAny>>> {
        slf.get()
            .0
            .weights
            .as_ref()
            .map(|c| view(slf.as_any(), &c.values, &[c.len(), c.width]))
            .transpose()
    }

    #[getter]
    fn attributes<'py>(slf: &Bound<'py, Self>) -> PyResult<BTreeMap<String, Bound<'py, PyAny>>> {
        let rows = |a: &Attribute| match &a.values {
            Values::F32(values) => view(slf.as_any(), values, &[a.rows(), a.width]),
            Values::I32(values) => view(slf.as_any(), values, &[a.rows(), a.width]),
        };
        slf.get()
            .0
            .attributes
            .iter()
            .map(|(name, a)| Ok((name.clone(), rows(a)?)))
            .collect()
    }

    /// Level, carry, value type and width of each attribute, and the edges of edge attributes.
    #[getter]
    fn attribute_specs<'py>(slf: &Bound<'py, Self>) -> PyResult<BTreeMap<String, Bound<'py, PyDict>>> {
        let py = slf.py();
        slf.get()
            .0
            .attributes
            .iter()
            .map(|(name, a)| {
                let spec = PyDict::new(py);
                spec.set_item("level", to_python(py, &a.level)?)?;
                spec.set_item("carry", to_python(py, &a.carry)?)?;
                spec.set_item("type", a.values.type_name())?;
                spec.set_item("width", a.width)?;
                spec.set_item(
                    "edges",
                    a.edges.as_ref().map(|edges| rows(slf.as_any(), edges)).transpose()?,
                )?;
                Ok((name.clone(), spec))
            })
            .collect()
    }

    #[getter]
    fn morphs<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let morphs = PyDict::new(py);
        for (name, morph) in &self.0.morphs {
            morphs.set_item(name, Morph(morph.clone()))?;
        }
        Ok(morphs)
    }

    #[getter]
    fn regions<'py>(slf: &Bound<'py, Self>) -> PyResult<BTreeMap<String, Bound<'py, PyAny>>> {
        let regions = &slf.get().0.regions;
        regions
            .iter()
            .map(|(name, faces)| Ok((name.clone(), view(slf.as_any(), faces, &[faces.len()])?)))
            .collect()
    }

    #[getter]
    fn landmarks(&self) -> BTreeMap<String, (u32, (f32, f32, f32))> {
        self.0
            .landmarks
            .iter()
            .map(|(name, anchor)| (name.clone(), (anchor.face, anchor.barycentric.into())))
            .collect()
    }

    #[getter]
    fn material(&self) -> Option<String> {
        self.0.material.clone()
    }

    #[getter]
    const fn layer(&self) -> Option<i32> {
        self.0.layer
    }

    /// Keeps shading continuous where smoothed normals pass grazing, as on a head. Otherwise they flip toward the viewer.
    #[getter]
    const fn smooth_grazing(&self) -> Option<bool> {
        self.0.smooth_grazing
    }

    #[getter]
    fn recipe<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_python(py, &kata_model::recipe::describe(&self.0.recipe))
    }

    fn __repr__(&self) -> String {
        let mesh = &self.0;
        let morphs: Vec<&str> = mesh.morphs.iter().map(|(name, _)| name.as_str()).collect();
        let skinned = if mesh.joints.is_some() { "True" } else { "False" };
        format!(
            "Part(vertices={}, faces={}, skinned={skinned}, morphs={morphs:?})",
            mesh.positions.len(),
            mesh.indices.len()
        )
    }
}

#[pyclass(frozen, module = "kata")]
struct Morph(kata_model::Morph);

#[pymethods]
impl Morph {
    #[new]
    #[pyo3(signature = (positions, normals=None))]
    fn new(positions: &Bound<'_, PyAny>, normals: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        Ok(Self(kata_model::Morph {
            positions: column(positions, "positions", "float32")?,
            normals: normals
                .map(|normals| optional(normals, "normals", "float32"))
                .transpose()?
                .flatten(),
        }))
    }

    #[getter]
    fn positions<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        rows(slf.as_any(), &slf.get().0.positions)
    }

    #[getter]
    fn normals<'py>(slf: &Bound<'py, Self>) -> PyResult<Option<Bound<'py, PyAny>>> {
        slf.get().0.normals.as_ref().map(|c| rows(slf.as_any(), c)).transpose()
    }
}

const SKELETON_FIELDS: [&str; 6] = [
    "names",
    "parents",
    "translations",
    "rotations",
    "scales",
    "inverse_binds",
];

fn set_skeleton(skeleton: &mut kata_model::Skeleton, field: &str, value: &Bound<'_, PyAny>) -> PyResult<()> {
    match field {
        "names" => {
            skeleton.names = value.extract::<Vec<String>>()?.into();
        }
        "parents" => skeleton.parents = array(value, field, "int32", &[])?.into(),
        "translations" => skeleton.translations = column(value, field, "float32")?,
        "rotations" => skeleton.rotations = column(value, field, "float32")?,
        "scales" => skeleton.scales = column(value, field, "float32")?,
        "inverse_binds" => {
            let flat = array::<f32>(value, field, "float32", &[4, 4])?;
            skeleton.inverse_binds = flat.as_chunks::<4>().0.as_chunks::<4>().0.into();
        }
        _ => {
            let fields = SKELETON_FIELDS.join(", ");
            return Err(PyTypeError::new_err(format!(
                "Skeleton has no field {field}; fields: {fields}"
            )));
        }
    }
    Ok(())
}

#[pyclass(frozen, module = "kata")]
struct Skeleton(kata_model::Skeleton);

#[pymethods]
impl Skeleton {
    #[new]
    fn new(
        names: &Bound<'_, PyAny>,
        parents: &Bound<'_, PyAny>,
        translations: &Bound<'_, PyAny>,
        rotations: &Bound<'_, PyAny>,
        scales: &Bound<'_, PyAny>,
        inverse_binds: &Bound<'_, PyAny>,
    ) -> PyResult<Self> {
        let mut skeleton = kata_model::Skeleton::default();
        let values = [names, parents, translations, rotations, scales, inverse_binds];
        for (field, value) in SKELETON_FIELDS.iter().zip(values) {
            set_skeleton(&mut skeleton, field, value)?;
        }
        skeleton.validate().map_err(kata_ops::input).map_err(error)?;
        Ok(Self(skeleton))
    }

    #[pyo3(signature = (**changes))]
    fn replace(&self, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut skeleton = self.0.clone();
        for (field, value) in changes.into_iter().flatten() {
            skeleton.bind_reference = None;
            set_skeleton(&mut skeleton, &field.extract::<String>()?, &value)?;
        }
        skeleton.validate().map_err(kata_ops::input).map_err(error)?;
        Ok(Self(skeleton))
    }

    #[getter]
    fn names(&self) -> Vec<String> {
        self.0.names.to_vec()
    }

    #[getter]
    fn parents<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let parents = &slf.get().0.parents;
        view(slf.as_any(), parents, &[parents.len()])
    }

    #[getter]
    fn translations<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        rows(slf.as_any(), &slf.get().0.translations)
    }

    #[getter]
    fn rotations<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        rows(slf.as_any(), &slf.get().0.rotations)
    }

    #[getter]
    fn scales<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        rows(slf.as_any(), &slf.get().0.scales)
    }

    #[getter]
    fn inverse_binds<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let binds = &slf.get().0.inverse_binds;
        view(slf.as_any(), binds.as_flattened().as_flattened(), &[binds.len(), 4, 4])
    }
}

#[pyclass(frozen, subclass, module = "kata")]
struct Character(PartTree);

#[pymethods]
impl Character {
    #[new]
    fn new() -> Self {
        Self(PartTree::default())
    }

    #[pyo3(signature = (prefix=None))]
    fn parts(&self, prefix: Option<&str>) -> PyResult<Vec<String>> {
        Ok(kata_ops::parts(&self.0, prefix)
            .map_err(error)?
            .into_iter()
            .map(ToString::to_string)
            .collect())
    }

    fn part(&self, path: &str) -> PyResult<Part> {
        Ok(Part(kata_ops::part(&self.0, path).map_err(error)?.clone()))
    }

    fn with_part(&self, path: &str, part: &Part) -> PyResult<Self> {
        record::made_by("with_part", &self.0, json!({"path": path}), Some(path), || {
            kata_ops::with_part(&self.0, path, part.0.clone())
        })
        .map(Self)
        .map_err(error)
    }

    fn without_part(&self, py: Python<'_>, path: &str) -> PyResult<Self> {
        let made = record::made_by("without_part", &self.0, json!({"path": path}), Some(path), || {
            kata_ops::without_part(&self.0, path)
        })
        .map_err(error)?;
        for note in kata_ops::removal_warnings(&self.0, &made, path) {
            PyErr::warn(py, &py.get_type::<PyUserWarning>(), &CString::new(note)?, 1)?;
        }
        Ok(Self(made))
    }

    #[pyo3(signature = (skeleton, parts=None))]
    fn with_skeleton(
        &self,
        skeleton: Option<&Skeleton>,
        parts: Option<BTreeMap<String, PyRef<'_, Part>>>,
    ) -> PyResult<Self> {
        let parts = parts.into_iter().flatten().map(|(path, part)| (path, part.0.clone()));
        record::made_by("with_skeleton", &self.0, json!({}), None, || {
            kata_ops::with_skeleton(&self.0, skeleton.map(|s| s.0.clone()), parts)
        })
        .map(Self)
        .map_err(error)
    }

    fn with_material(&self, py: Python<'_>, name: &str, material: &Bound<'_, PyAny>) -> PyResult<Self> {
        let material: Material = kata_ops::from_json(&format!("material {name}"), &dumps(material, "material")?)
            .map_err(|cause| error(cause.suggest("kata.spec('with_material')")))?;
        let outside: Vec<_> = material
            .toon
            .iter()
            .flat_map(|toon| kata_model::registry().outside(name, toon))
            .collect();
        let made = record::made_by("with_material", &self.0, json!({"name": name}), None, || {
            kata_ops::with_material(&self.0, name, material)
        })
        .map_err(error)?;
        for note in outside {
            PyErr::warn(py, &py.get_type::<PyUserWarning>(), &CString::new(note)?, 1)?;
        }
        Ok(Self(made))
    }

    fn without_material(&self, name: &str) -> PyResult<Self> {
        record::made_by("without_material", &self.0, json!({"name": name}), None, || {
            kata_ops::without_material(&self.0, name)
        })
        .map(Self)
        .map_err(error)
    }

    fn with_image(&self, name: &str, data: &[u8], mime_type: &str) -> PyResult<Self> {
        let image = Image {
            mime_type: mime_type.to_owned(),
            data: data.into(),
        };
        record::made_by("with_image", &self.0, json!({"name": name}), None, || {
            kata_ops::with_image(&self.0, name, image)
        })
        .map(Self)
        .map_err(error)
    }

    fn without_image(&self, name: &str) -> PyResult<Self> {
        record::made_by("without_image", &self.0, json!({"name": name}), None, || {
            kata_ops::without_image(&self.0, name)
        })
        .map(Self)
        .map_err(error)
    }

    #[getter]
    fn materials<'py>(&self, py: Python<'py>) -> PyResult<BTreeMap<String, Bound<'py, PyAny>>> {
        self.0
            .materials
            .iter()
            .map(|(name, material)| Ok((name.clone(), loads(py, &material.to_json().to_string())?)))
            .collect()
    }

    #[getter]
    fn images<'py>(&self, py: Python<'py>) -> BTreeMap<String, (String, Bound<'py, PyBytes>)> {
        self.0
            .images
            .iter()
            .map(|(name, image)| (name.clone(), (image.mime_type.clone(), PyBytes::new(py, &image.data))))
            .collect()
    }

    #[getter]
    fn skeleton(&self) -> Option<Skeleton> {
        self.0.skeleton.clone().map(Skeleton)
    }

    fn with_relations(&self, relations: &Bound<'_, PyAny>) -> PyResult<Self> {
        let relations = from_python(relations, "relations")?;
        Ok(Self(kata_ops::with_relations(&self.0, relations)))
    }

    #[getter]
    fn relations<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_python(py, &self.0.relations)
    }

    #[getter]
    fn mapping<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_python(py, &self.0.mapping)
    }

    fn with_mapping(&self, mapping: &Bound<'_, PyAny>) -> PyResult<Self> {
        let mapping = from_python(mapping, "mapping")?;
        kata_ops::with_mapping(&self.0, mapping).map(Self).map_err(error)
    }

    #[getter]
    const fn standard(&self) -> Option<u32> {
        self.0.standard
    }

    fn save(&self, py: Python<'_>, file: PathBuf) -> PyResult<()> {
        py.detach(move || record::save(&self.0, &file)).map_err(error)
    }

    fn __repr__(&self) -> String {
        let joints = self.0.skeleton.as_ref().map_or(0, |skeleton| skeleton.names.len());
        format!("Character(parts={}, joints={joints})", self.0.parts.len())
    }
}

#[pyclass(frozen, module = "kata", get_all)]
struct Report {
    warnings: Vec<String>,
    defaults: Vec<String>,
    losses: Vec<String>,
}

#[pymethods]
impl Report {
    fn __repr__(&self) -> String {
        format!(
            "Report(defaults={:?}, losses={:?}, warnings={:?})",
            self.defaults, self.losses, self.warnings
        )
    }
}

#[pyclass(frozen, module = "kata", get_all)]
struct Diff {
    created: Vec<String>,
    changed: Vec<String>,
    removed: Vec<String>,
}

#[pymethods]
impl Diff {
    fn __repr__(&self) -> String {
        format!(
            "Diff(created={:?}, changed={:?}, removed={:?})",
            self.created, self.changed, self.removed
        )
    }
}

/// A new character and the receipt of the op that made it. It is the character itself, so it passes wherever a
/// Character does; value is that character alone; `value, receipt = edit` unpacks it.
/// value and receipt.
const EDIT_FIELDS: usize = 2;

#[pyclass(frozen, extends = Character, module = "kata")]
struct Edit {
    receipt: Py<Receipt>,
}

#[pymethods]
impl Edit {
    #[getter]
    fn value(slf: &Bound<'_, Self>) -> Character {
        Character(slf.as_super().get().0.clone())
    }

    #[getter]
    fn receipt(&self, py: Python<'_>) -> Py<Receipt> {
        self.receipt.clone_ref(py)
    }

    const fn __len__(_slf: &Bound<'_, Self>) -> usize {
        EDIT_FIELDS
    }

    fn __getitem__<'py>(slf: &Bound<'py, Self>, index: isize) -> PyResult<Bound<'py, PyAny>> {
        let py = slf.py();
        match index {
            0 | -2 => Ok(Bound::new(py, Self::value(slf))?.into_any()),
            1 | -1 => Ok(slf.get().receipt.bind(py).clone().into_any()),
            _ => Err(PyIndexError::new_err("an edit holds value (0) and receipt (1)")),
        }
    }

    fn __iter__<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let pair = (Self::__getitem__(slf, 0)?, Self::__getitem__(slf, 1)?);
        pair.into_pyobject(slf.py())?.into_any().try_iter().map(Bound::into_any)
    }

    fn __repr__(slf: &Bound<'_, Self>) -> String {
        let tree = &slf.as_super().get().0;
        format!(
            "Edit(op={:?}, parts={})",
            slf.get().receipt.get().0.op,
            tree.parts.len()
        )
    }
}

fn edited(py: Python<'_>, edit: kata_ops::Edit) -> PyResult<Bound<'_, Edit>> {
    let receipt = Py::new(py, Receipt(edit.receipt))?;
    Bound::new(
        py,
        PyClassInitializer::from(Character(edit.value)).add_subclass(Edit { receipt }),
    )
}

impl From<kata_model::Diff> for Diff {
    fn from(diff: kata_model::Diff) -> Self {
        Self {
            created: diff.created,
            changed: diff.changed,
            removed: diff.removed,
        }
    }
}

/// What JSON carries for a value it has no type for: a camera, a render's camera, or an array's rows.
#[pyfunction]
fn plain<'py>(value: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    if let Ok(camera) = value.cast::<Camera>() {
        return to_python(value.py(), &camera.get().inner);
    }
    value.cast::<Render>().map_or_else(
        |_| value.call_method0("tolist"),
        |render| to_python(value.py(), &render.get().frame.render.camera),
    )
}

fn dumps(value: &Bound<'_, PyAny>, what: &str) -> PyResult<String> {
    let py = value.py();
    let kwargs = PyDict::new(py);
    kwargs.set_item("default", wrap_pyfunction!(plain, py)?)?;
    kwargs.set_item("allow_nan", false)?;
    py.import("json")?
        .call_method("dumps", (value,), Some(&kwargs))
        .map_err(|raised| {
            if raised.is_instance_of::<PyValueError>(py) {
                error(Error::Input(format!("{what}: {}", raised.value(py))))
            } else {
                raised
            }
        })?
        .extract()
}

fn loads<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyAny>> {
    py.import("json")?.call_method1("loads", (text,))
}

fn from_python_opt<T: serde::de::DeserializeOwned>(
    value: Option<&Bound<'_, PyAny>>,
    what: &str,
) -> PyResult<Option<T>> {
    value.map(|value| from_python(value, what)).transpose()
}

fn from_python<T: serde::de::DeserializeOwned>(value: &Bound<'_, PyAny>, what: &str) -> PyResult<T> {
    kata_ops::from_json(what, &dumps(value, what)?).map_err(error)
}

fn to_python<'py>(py: Python<'py>, value: &impl serde::Serialize) -> PyResult<Bound<'py, PyAny>> {
    loads(py, &serde_json::to_string(value).expect("values serialize"))
}

fn owned<'py, T: Element + Copy>(py: Python<'py>, flat: &[T], shape: &[usize]) -> PyResult<Bound<'py, PyAny>> {
    Ok(PyArray::from_slice(py, flat).reshape(shape)?.into_any())
}

#[pyclass(frozen, module = "kata")]
struct Camera {
    inner: kata_ops::Camera,
    #[pyo3(get)]
    position: [f64; 3],
    #[pyo3(get)]
    look_at: Option<[f64; 3]>,
    #[pyo3(get)]
    direction: [f64; 2],
    #[pyo3(get)]
    up: [f64; 3],
    #[pyo3(get)]
    fov: Option<f64>,
    #[pyo3(get)]
    height: Option<f64>,
    #[pyo3(get)]
    offset: [f64; 2],
    #[pyo3(get)]
    near: Option<f64>,
    #[pyo3(get)]
    far: Option<f64>,
    #[pyo3(get)]
    near_plane: [f64; 4],
    #[pyo3(get)]
    aspect: f64,
    #[pyo3(get)]
    notes: Vec<String>,
}

impl From<kata_ops::Camera> for Camera {
    fn from(camera: kata_ops::Camera) -> Self {
        let values = camera.values();
        let derived = values.derived;
        Self {
            inner: camera,
            position: derived.position,
            look_at: values.look_at,
            direction: derived.direction,
            up: derived.up,
            fov: derived.fov,
            height: derived.height,
            offset: derived.offset,
            near: derived.near,
            far: derived.far,
            near_plane: derived.near_plane,
            aspect: values.aspect,
            notes: derived.notes,
        }
    }
}

#[pymethods]
impl Camera {
    #[getter]
    fn view<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        owned(py, self.inner.values().view.as_flattened(), &[4, 4])
    }

    #[getter]
    fn projection<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        owned(py, self.inner.values().projection.as_flattened(), &[4, 4])
    }

    #[getter]
    fn matrix<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        owned(py, &self.inner.matrix().transpose().to_cols_array(), &[4, 4])
    }

    #[pyo3(signature = (**fields))]
    fn replace(&self, fields: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let fields = fields.map_or_else(|| Ok(json!({})), |fields| from_python(fields, "camera"))?;
        let changed = self.inner.replace(&fields).map_err(|cause| error(cause.into()))?;
        Ok(changed.into())
    }

    /// What the camera is, as JSON values to keep, change and pass wherever a camera goes.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let fields = to_python(py, &self.inner)?;
        fields.del_item("derived")?;
        Ok(fields)
    }

    fn __eq__(&self, other: &Self) -> bool {
        self.inner == other.inner
    }

    fn __repr__(&self) -> String {
        let [x, y, z] = self.position;
        let [yaw, pitch] = self.direction;
        let lens = match (self.fov, self.height) {
            (Some(fov), _) => format!("fov={fov:.4}"),
            (_, Some(height)) => format!("height={height:.4}"),
            _ => "projection=...".to_owned(),
        };
        let notes = if self.notes.is_empty() {
            String::new()
        } else {
            format!(", notes={:?}", self.notes)
        };
        format!(
            "Camera(position=[{x:.4}, {y:.4}, {z:.4}], direction=[{yaw:.2}, {pitch:.2}], {lens}, aspect={:.4}{notes})",
            self.aspect
        )
    }
}

#[pyclass(frozen, module = "kata")]
struct Render {
    frame: kata_ops::Frame,
    #[pyo3(get)]
    channels: Py<PyDict>,
}

impl Render {
    fn channel<'py>(&self, py: Python<'py>, channel: kata_ops::Channel) -> PyResult<Bound<'py, PyAny>> {
        let drawn = self.channels.bind(py).get_item(channel.name())?;
        drawn.map_or_else(|| channel_array(py, &self.frame.render, channel), Ok)
    }
}

#[pymethods]
impl Render {
    #[getter]
    fn warnings(&self) -> Vec<String> {
        self.frame.render.warnings.clone()
    }

    #[getter]
    const fn size(&self) -> [u32; 2] {
        self.frame.render.size
    }

    /// The exact camera of this picture.
    #[getter]
    fn camera(&self) -> Camera {
        self.frame.render.camera.into()
    }

    #[getter]
    fn color<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.channel(py, kata_ops::Channel::Color)
    }

    #[getter]
    fn linear<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.channel(py, kata_ops::Channel::Linear)
    }

    #[getter]
    fn depth<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.channel(py, kata_ops::Channel::Depth)
    }

    #[getter]
    fn position<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.channel(py, kata_ops::Channel::Position)
    }

    #[getter]
    fn normal<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.channel(py, kata_ops::Channel::Normal)
    }

    #[getter]
    fn id<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.channel(py, kata_ops::Channel::Id)
    }

    #[getter]
    fn present<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.channel(py, kata_ops::Channel::Present)
    }

    #[getter]
    fn parts(&self) -> Vec<String> {
        self.frame.render.parts.iter().map(ToString::to_string).collect()
    }

    #[getter]
    fn summary<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_python(py, &self.frame.render.summary())
    }

    fn project<'py>(&self, py: Python<'py>, points: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let points = array::<f32>(points, "points", "float32", &[3])?;
        let pixels = self.frame.render.project(points.as_chunks().0);
        owned(py, pixels.as_flattened(), &[pixels.len(), 3])
    }

    fn png<'py>(&self, py: Python<'py>, channel: &str) -> PyResult<Bound<'py, PyBytes>> {
        let channel = channel.parse::<kata_ops::Channel>().map_err(|e| error(e.into()))?;
        let bytes = py
            .detach(|| self.frame.render.png(channel))
            .map_err(|e| error(e.into()))?;
        Ok(PyBytes::new(py, &bytes))
    }

    #[pyo3(signature = (file, channel="color"))]
    fn save(&self, py: Python<'_>, file: PathBuf, channel: &str) -> PyResult<()> {
        if !file
            .extension()
            .is_some_and(|extension| extension.eq_ignore_ascii_case("png"))
        {
            return Err(error(Error::Input(format!(
                "{}: a picture is saved as .png",
                file.display()
            ))));
        }
        let channel = channel.parse::<kata_ops::Channel>().map_err(|e| error(e.into()))?;
        py.detach(move || {
            let png = self.frame.render.png(channel)?;
            std::fs::write(&file, png).map_err(|source| Error::Io {
                file: file.display().to_string(),
                source,
            })
        })
        .map_err(error)
    }
}

#[pyfunction]
#[pyo3(signature = (character, camera=None, *, recipe=None, pose=None, size=None, backend=None, mapping=None, channels=None, lighting=None, shading=None))]
#[allow(clippy::too_many_arguments)]
fn render(
    py: Python<'_>,
    character: &Character,
    camera: Option<&Bound<'_, PyAny>>,
    recipe: Option<&Bound<'_, PyAny>>,
    pose: Option<&Bound<'_, PyAny>>,
    size: Option<[u32; 2]>,
    backend: Option<&str>,
    mapping: Option<&Bound<'_, PyAny>>,
    channels: Option<Vec<String>>,
    lighting: Option<&Bound<'_, PyAny>>,
    shading: Option<&Bound<'_, PyAny>>,
) -> PyResult<Render> {
    let given = camera.and_then(|camera| camera.extract::<[f64; 2]>().ok());
    let view = camera_value(camera)?.unwrap_or_default();
    let recipe: kata_ops::Recipe = from_python_opt(recipe, "recipe")?.unwrap_or_default();
    let pose: Option<kata_ops::Pose> = from_python_opt(pose, "pose")?;
    let args = json!({"camera": given, "size": size});
    let overrides = kata_ops::Overrides {
        size,
        backend: backend_value(backend)?,
        mapping: from_python_opt(mapping, "mapping")?,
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
        .detach(|| {
            record::render(&character.0, args, || {
                kata_ops::render(&character.0, &view, recipe, &overrides, pose.as_ref())
            })
        })
        .map_err(error)?;
    render_value(
        py,
        kata_ops::Frame {
            sources: BTreeMap::new(),
            render,
            tree: character.0.clone(),
            overrides,
            pose,
            channels,
        },
    )
}

fn channel_array<'py>(
    py: Python<'py>,
    render: &kata_ops::Render,
    channel: kata_ops::Channel,
) -> PyResult<Bound<'py, PyAny>> {
    let [width, height] = render.size.map(|side| side as usize);
    match channel {
        kata_ops::Channel::Present => owned(py, render.present().as_flattened(), &[height, width, 4]),
        kata_ops::Channel::Color => owned(py, render.color.as_flattened(), &[height, width, 4]),
        kata_ops::Channel::Linear => owned(py, render.linear.as_flattened(), &[height, width, 4]),
        kata_ops::Channel::Depth => owned(py, &render.depth, &[height, width]),
        kata_ops::Channel::Position => owned(py, render.position().as_flattened(), &[height, width, 3]),
        kata_ops::Channel::Normal => owned(py, render.normal.as_flattened(), &[height, width, 3]),
        kata_ops::Channel::Id => owned(py, render.id.as_flattened(), &[height, width, 2]),
    }
}

fn render_value(py: Python<'_>, frame: kata_ops::Frame) -> PyResult<Render> {
    let arrays = PyDict::new(py);
    for &channel in &frame.channels {
        arrays.set_item(channel.name(), channel_array(py, &frame.render, channel)?)?;
    }
    Ok(Render {
        frame,
        channels: arrays.unbind(),
    })
}

type VideoCell = (String, Py<Character>, Option<kata_ops::View>, Option<kata_ops::Recipe>);

fn video_cell(index: usize, item: &Bound<'_, PyAny>) -> PyResult<VideoCell> {
    let bad = || {
        PyTypeError::new_err(
            "a cell is a Character, (label, Character[, camera]) or {label, character, camera, recipe}",
        )
    };
    let named = |label: Option<Bound<'_, PyAny>>,
                 character: Option<Bound<'_, PyAny>>,
                 camera: Option<Bound<'_, PyAny>>,
                 recipe: Option<Bound<'_, PyAny>>| {
        let label = label.map_or_else(|| Ok(index.to_string()), |label| label.extract())?;
        let character = character.ok_or_else(bad)?.extract().map_err(|_| bad())?;
        let recipe = from_python_opt(recipe.filter(|value| !value.is_none()).as_ref(), "recipe")?;
        Ok((
            label,
            character,
            camera_value(camera.filter(|value| !value.is_none()).as_ref())?,
            recipe,
        ))
    };
    if let Ok(character) = item.extract::<Py<Character>>() {
        return Ok((index.to_string(), character, None, None));
    }
    if let Ok(cell) = item.cast::<PyDict>() {
        return named(
            cell.get_item("label")?,
            cell.get_item("character")?,
            cell.get_item("camera")?,
            cell.get_item("recipe")?,
        );
    }
    let parts: Vec<Bound<'_, PyAny>> = item.try_iter().map_err(|_| bad())?.collect::<PyResult<_>>()?;
    match parts.as_slice() {
        [label, character] => named(Some(label.clone()), Some(character.clone()), None, None),
        [label, character, camera] => named(Some(label.clone()), Some(character.clone()), Some(camera.clone()), None),
        _ => Err(bad()),
    }
}

fn video_cells(value: &Bound<'_, PyAny>) -> PyResult<Vec<VideoCell>> {
    if let Ok(character) = value.extract::<Py<Character>>() {
        return Ok(vec![("0".to_owned(), character, None, None)]);
    }
    value
        .try_iter()?
        .enumerate()
        .map(|(index, item)| video_cell(index, &item?))
        .collect()
}

#[pyfunction]
#[pyo3(signature = (character, sequence, out, *, camera=None, recipe=None, fps=None, size=None, backend=None, mapping=None, channel=None, label=None, columns=None))]
#[allow(clippy::too_many_arguments)]
fn render_video<'py>(
    py: Python<'py>,
    character: &Bound<'py, PyAny>,
    sequence: &Bound<'py, PyAny>,
    out: PathBuf,
    camera: Option<&Bound<'py, PyAny>>,
    recipe: Option<&Bound<'py, PyAny>>,
    fps: Option<u32>,
    size: Option<[u32; 2]>,
    backend: Option<&str>,
    mapping: Option<&Bound<'py, PyAny>>,
    channel: Option<&str>,
    label: Option<bool>,
    columns: Option<u32>,
) -> PyResult<Bound<'py, PyAny>> {
    let sequence = from_python(sequence, "sequence")?;
    write_video(
        "render_video",
        py,
        character,
        sequence,
        out,
        camera,
        recipe,
        fps,
        size,
        backend,
        mapping,
        channel,
        label,
        columns,
    )
}

#[pyfunction]
#[pyo3(signature = (character, out, *, orbit=None, camera=None, recipe=None, fps=None, size=None, backend=None, mapping=None, channel=None, label=None, columns=None))]
#[allow(clippy::too_many_arguments)]
fn review_head<'py>(
    py: Python<'py>,
    character: &Bound<'py, PyAny>,
    out: PathBuf,
    orbit: Option<&Bound<'py, PyAny>>,
    camera: Option<&Bound<'py, PyAny>>,
    recipe: Option<&Bound<'py, PyAny>>,
    fps: Option<u32>,
    size: Option<[u32; 2]>,
    backend: Option<&str>,
    mapping: Option<&Bound<'py, PyAny>>,
    channel: Option<&str>,
    label: Option<bool>,
    columns: Option<u32>,
) -> PyResult<Bound<'py, PyAny>> {
    let sequence = kata_ops::domain::view::video::Sequence::Head(from_python_opt(orbit, "orbit")?.unwrap_or_default());
    write_video(
        "review_head",
        py,
        character,
        sequence,
        out,
        camera,
        recipe,
        fps,
        size,
        backend,
        mapping,
        channel,
        label,
        columns,
    )
}

#[allow(clippy::too_many_arguments)]
fn write_video<'py>(
    op: &str,
    py: Python<'py>,
    character: &Bound<'py, PyAny>,
    sequence: kata_ops::domain::view::video::Sequence,
    out: PathBuf,
    camera: Option<&Bound<'py, PyAny>>,
    recipe: Option<&Bound<'py, PyAny>>,
    fps: Option<u32>,
    size: Option<[u32; 2]>,
    backend: Option<&str>,
    mapping: Option<&Bound<'py, PyAny>>,
    channel: Option<&str>,
    label: Option<bool>,
    columns: Option<u32>,
) -> PyResult<Bound<'py, PyAny>> {
    let held = video_cells(character)?;
    let cells: Vec<_> = held
        .iter()
        .map(
            |(label, character, camera, recipe)| kata_ops::domain::view::video::Cell {
                label: label.clone(),
                tree: &character.get().0,
                camera: *camera,
                recipe: recipe.clone(),
            },
        )
        .collect();
    let options = kata_ops::domain::view::video::Options {
        camera: camera_value(camera)?,
        recipe: from_python_opt(recipe, "recipe")?.unwrap_or_default(),
        fps,
        size,
        backend: backend_value(backend)?,
        mapping: from_python_opt(mapping, "mapping")?,
        channel: channel
            .map(|name| name.parse::<kata_ops::Channel>().map_err(|e| error(e.into())))
            .transpose()?,
        label,
        columns,
    };
    let summary = py
        .detach(move || {
            let trees: Vec<_> = cells.iter().map(|cell| cell.tree).collect();
            let args = json!({"file": out.to_string_lossy()});
            record::recorded(
                op,
                &trees,
                args,
                |_| kata_record::Outcome::default(),
                || kata_ops::domain::view::video::render_video(&cells, &sequence, &options, &out),
            )
        })
        .map_err(error)?;
    to_python(py, &summary)
}

fn camera_value(value: Option<&Bound<'_, PyAny>>) -> PyResult<Option<kata_ops::View>> {
    let Some(value) = value else { return Ok(None) };
    let given = from_python(value, "camera")?;
    kata_ops::View::read(&given).map(Some).map_err(error)
}

fn backend_value(name: Option<&str>) -> PyResult<Option<kata_ops::Backend>> {
    name.map(|name| kata_ops::from_name("backend", name))
        .transpose()
        .map_err(error)
}

#[pyfunction]
#[pyo3(signature = (text, *, detail=None, images=None, ask=false, done=false))]
fn note(
    py: Python<'_>,
    text: String,
    detail: Option<String>,
    images: Option<Vec<PathBuf>>,
    ask: bool,
    done: bool,
) -> PyResult<()> {
    py.detach(|| record::note(text, detail, &images.unwrap_or_default(), ask, done))
        .map_err(error)
}

#[pyfunction]
#[pyo3(signature = (name=None))]
fn spec<'py>(py: Python<'py>, name: Option<&str>) -> PyResult<Bound<'py, PyAny>> {
    to_python(py, &kata_ops::spec(name).map_err(error)?)
}

fn fits(ty: &Ty, value: &Bound<'_, PyAny>) -> bool {
    let sequence = || value.is_instance_of::<PyList>() || value.is_instance_of::<PyTuple>();
    match ty {
        Ty::Value("Character") => value.is_instance_of::<Character>(),
        Ty::Value("Part") => value.is_instance_of::<Part>(),
        Ty::Value("Skeleton") => value.is_instance_of::<Skeleton>(),
        Ty::Value("Render") => value.is_instance_of::<Render>(),
        Ty::Value("Camera") => value.is_instance_of::<Camera>(),
        Ty::Str | Ty::Choice(_) => value.is_instance_of::<PyString>(),
        Ty::File => {
            value.is_instance_of::<PyString>()
                || value
                    .py()
                    .import("os")
                    .and_then(|os| value.is_instance(&os.getattr("PathLike")?))
                    .unwrap_or(false)
        }
        Ty::Bytes => value.is_instance_of::<PyBytes>(),
        Ty::Bool => value.is_instance_of::<PyBool>(),
        Ty::Int => value.is_instance_of::<PyInt>() && !value.is_instance_of::<PyBool>(),
        Ty::Float => value.is_instance_of::<PyFloat>() || value.is_instance_of::<PyInt>(),
        Ty::Object(_) | Ty::Map(_) => value.is_instance_of::<PyDict>(),
        Ty::List(_) | Ty::Tuple(_) => sequence(),
        Ty::Array(..) => sequence() || value.hasattr("__array__").unwrap_or(false),
        Ty::Union(options) => options.iter().any(|option| fits(option, value)),
        _ => false,
    }
}

/// The item type of a map or list whose values JSON cannot carry: value classes, or arrays kept as arrays.
fn native_items(ty: &Ty) -> Option<&'static Ty> {
    match ty {
        Ty::Map(item @ (Ty::Value(_) | Ty::Array(..))) | Ty::List(item @ Ty::Value(_)) => Some(item),
        Ty::Union(options) => options.iter().find_map(native_items),
        _ => None,
    }
}

/// A numeric array in its declared dtype and its own shape; one numpy cannot read whole, like ragged rows, as JSON.
fn numeric<'a>(name: &str, dtype: &str, value: &Bound<'_, PyAny>) -> PyResult<kata_ops::Arg<'a>> {
    use kata_ops::{Arg, Array};
    let Ok(given) = value.py().import("numpy")?.call_method1("asarray", (value,)) else {
        return Ok(Arg::Json(dumps(value, name)?));
    };
    let shape: Vec<usize> = given.getattr("shape")?.extract()?;
    let tail = shape.get(1..).unwrap_or_default();
    Ok(match dtype {
        "bool" => Arg::Bools(Array {
            values: array(&given, name, dtype, tail)?,
            shape,
        }),
        "float32" => Arg::F32(Array {
            values: array(&given, name, dtype, tail)?,
            shape,
        }),
        "float64" => Arg::F64(Array {
            values: array(&given, name, dtype, tail)?,
            shape,
        }),
        "uint32" => Arg::U32(Array {
            values: array(&given, name, dtype, tail)?,
            shape,
        }),
        "uint16" => Arg::U16(Array {
            values: array(&given, name, dtype, tail)?,
            shape,
        }),
        _ => Arg::Json(dumps(value, name)?),
    })
}

/// One argument converted by its parameter's type.
fn argument<'a>(name: &str, ty: &Ty, value: &'a Bound<'_, PyAny>) -> PyResult<kata_ops::Arg<'a>> {
    use kata_ops::Arg;
    if value.is_none() {
        return Ok(Arg::None);
    }
    match ty {
        Ty::Union(options) => {
            let some = || options.iter().find(|option| **option != Ty::Nothing);
            let option = options.iter().find(|option| fits(option, value)).or_else(some);
            option.map_or_else(
                || Ok(Arg::Json(dumps(value, name)?)),
                |option| argument(name, option, value),
            )
        }
        Ty::Array(dtype, _) => numeric(name, dtype, value),
        Ty::Value("Character") => value
            .cast::<Character>()
            .map(|character| Arg::Character(&character.get().0))
            .map_err(PyErr::from),
        Ty::Value("Part") => value
            .cast::<Part>()
            .map(|part| Arg::Part(&part.get().0))
            .map_err(PyErr::from),
        Ty::Value("Skeleton") => value
            .cast::<Skeleton>()
            .map(|skeleton| Arg::Skeleton(&skeleton.get().0))
            .map_err(PyErr::from),
        Ty::Value("Render") => value
            .cast::<Render>()
            .map(|render| Arg::Frame(&render.get().frame))
            .map_err(PyErr::from),
        Ty::Value("Camera") => value
            .cast::<Camera>()
            .map(|camera| Arg::Camera(&camera.get().inner))
            .map_err(PyErr::from),
        Ty::Str | Ty::Choice(_) => value.extract().map(Arg::Str),
        Ty::Bool => value.extract().map(Arg::Bool),
        Ty::Int => value.extract().map(Arg::Int),
        Ty::Float => value.extract().map(Arg::Float),
        Ty::File => value.extract().map(Arg::File),
        Ty::Bytes => value.extract().map(Arg::Bytes),
        _ => Ok(Arg::Json(dumps(value, name)?)),
    }
}

fn present(py: Python<'_>, out: kata_ops::Out) -> PyResult<Bound<'_, PyAny>> {
    use kata_ops::Out;
    let all = |outs: Vec<Out>| {
        outs.into_iter()
            .map(|out| present(py, out))
            .collect::<PyResult<Vec<_>>>()
    };
    Ok(match out {
        Out::None => py.None().into_bound(py),
        Out::Edit(edit) => edited(py, *edit)?.into_any(),
        Out::Json(text) => loads(py, &text)?,
        Out::Picture(png, report) => (PyBytes::new(py, &png), loads(py, &report)?)
            .into_pyobject(py)?
            .into_any(),
        Out::Bytes(bytes) => PyBytes::new(py, &bytes).into_any(),
        Out::Str(text) => PyString::new(py, &text).into_any(),
        Out::F32(array) => owned(py, &array.values, &array.shape)?,
        Out::U32(array) => owned(py, &array.values, &array.shape)?,
        Out::U16(array) => owned(py, &array.values, &array.shape)?,
        Out::Tuple(outs) => PyTuple::new(py, all(outs)?)?.into_any(),
        Out::List(outs) => PyList::new(py, all(outs)?)?.into_any(),
        Out::Map(entries) => {
            let dict = PyDict::new(py);
            for (key, out) in entries {
                dict.set_item(key, present(py, out)?)?;
            }
            dict.into_any()
        }
        Out::Render(frame) => Bound::new(py, render_value(py, *frame)?)?.into_any(),
        Out::Camera(camera) => Bound::new(py, Camera::from(*camera))?.into_any(),
        Out::Character(tree) => Bound::new(py, Character(*tree))?.into_any(),
        Out::Part(mesh) => Bound::new(py, Part(*mesh))?.into_any(),
        Out::Report(report) => Bound::new(
            py,
            Report {
                warnings: report.warnings,
                defaults: report.defaults,
                losses: report.losses,
            },
        )?
        .into_any(),
        Out::Receipt(receipt) => Bound::new(py, Receipt(*receipt))?.into_any(),
        Out::Diff(diff) => Bound::new(py, Diff::from(diff))?.into_any(),
    })
}

/// Call an op by name with its arguments by parameter name; kata's generated functions call this.
#[pyfunction]
#[pyo3(name = "_call", signature = (name, args, /))]
fn call<'py>(py: Python<'py>, name: &str, args: &Bound<'py, PyDict>) -> PyResult<Bound<'py, PyAny>> {
    let op = kata_ops::lookup(name).map_err(error)?;
    let values = op
        .spec
        .params
        .iter()
        .map(|param| Ok((param, args.get_item(param.name)?)))
        .collect::<PyResult<Vec<_>>>()?;
    let held = values
        .iter()
        .map(|(param, value)| match (native_items(&param.ty), value) {
            (Some(_), Some(value)) if value.is_instance_of::<PyDict>() => entries(value),
            (Some(_), Some(value)) if value.is_instance_of::<PyList>() || value.is_instance_of::<PyTuple>() => {
                let items = value.try_iter()?.enumerate();
                items.map(|(index, item)| Ok((index.to_string(), item?))).collect()
            }
            _ => Ok(Vec::new()),
        })
        .collect::<PyResult<Vec<_>>>()?;
    let mut converted = kata_ops::Args::default();
    for ((param, value), held) in values.iter().zip(&held) {
        let items = held.iter().filter_map(|(key, value)| {
            let item = native_items(&param.ty)?;
            Some(argument(&format!("{}[{key}]", param.name), item, value).map(|arg| (key.clone(), arg)))
        });
        let arg = match value {
            None => kata_ops::Arg::None,
            Some(_) if held.is_empty() => argument(param.name, &param.ty, value.as_ref().expect("given"))?,
            Some(value) if value.is_instance_of::<PyDict>() => kata_ops::Arg::Map(items.collect::<PyResult<_>>()?),
            Some(_) => kata_ops::Arg::List(items.map(|item| Ok(item?.1)).collect::<PyResult<_>>()?),
        };
        converted.push(param.name, arg);
    }
    let takes_character = converted
        .entries()
        .iter()
        .any(|(_, arg)| matches!(arg, kata_ops::Arg::Character(_)));
    let makes_character = matches!(op.spec.returns, Ty::Value("Edit" | "Character")) || name == "load";
    let recorded = (takes_character || makes_character)
        .then(|| record::began(name, converted.entries()))
        .flatten();
    let out = py.detach(|| op.call(&converted));
    if let Some(recorded) = recorded {
        recorded.ended(record::outcome(&out));
    }
    let out = out.map_err(error)?;
    present(py, out)
}

#[pymodule]
#[pyo3(name = "_kata")]
fn native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    let flush = pyo3::types::PyCFunction::new_closure(py, None, None, |_, _| kata_record::flush())?;
    py.import("atexit")?.call_method1("register", (flush,))?;
    module.add_class::<Character>()?;
    module.add_class::<Part>()?;
    module.add_class::<Morph>()?;
    module.add_class::<Skeleton>()?;
    module.add_class::<Report>()?;
    module.add_class::<Diff>()?;
    module.add_class::<Receipt>()?;
    module.add_class::<Edit>()?;
    let kata_error = module.py().get_type::<KataError>();
    kata_error.setattr("code", "invalid_input")?;
    for unset in ["target", "expected", "actual", "suggestion"] {
        kata_error.setattr(unset, module.py().None())?;
    }
    module.add("KataError", kata_error)?;
    module.setattr("_call", wrap_pyfunction!(call, module)?)?;
    functions(module)
}

fn functions(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<Render>()?;
    module.add_class::<Camera>()?;
    module.add_function(wrap_pyfunction!(spec, module)?)?;
    module.add_function(wrap_pyfunction!(note, module)?)?;
    module.add_function(wrap_pyfunction!(render, module)?)?;
    module.add_function(wrap_pyfunction!(render_video, module)?)?;
    module.add_function(wrap_pyfunction!(review_head, module)?)?;
    Ok(())
}
