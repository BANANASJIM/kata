//! Native values and numeric kernels for Python.
mod kernel;
use kata_model::{Anchor, Attribute, Carry, Column, Mesh, Values};
use kernel::{from_python, input};
use numpy::ndarray::{ArrayView, IxDyn};
use numpy::{Element, PyArray, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::BTreeMap;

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

const PART_FIELDS: [&str; 16] = [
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
    #[pyo3(signature = (positions, indices, *, polygon_sizes=None, point_ids=None, face_ids=None, normals=None, uvs=None, joints=None, weights=None, attributes=None, morphs=None, regions=None, landmarks=None, material=None, layer=None, smooth_grazing=None))]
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
    ) -> PyResult<Self> {
        let mut mesh = Mesh::default();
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
        ];
        for (field, value) in PART_FIELDS.iter().zip(values) {
            if let Some(value) = value {
                set(&mut mesh, field, value)?;
            }
        }
        mesh.validate().map_err(input)?;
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
        mesh.validate().map_err(input)?;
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
        skeleton.validate().map_err(input)?;
        Ok(Self(skeleton))
    }

    #[pyo3(signature = (**changes))]
    fn replace(&self, changes: Option<&Bound<'_, PyDict>>) -> PyResult<Self> {
        let mut skeleton = self.0.clone();
        for (field, value) in changes.into_iter().flatten() {
            skeleton.bind_reference = None;
            set_skeleton(&mut skeleton, &field.extract::<String>()?, &value)?;
        }
        skeleton.validate().map_err(input)?;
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

fn to_python<'py>(py: Python<'py>, value: &impl serde::Serialize) -> PyResult<Bound<'py, PyAny>> {
    let text = serde_json::to_string(value).expect("values serialize");
    py.import("json")?.call_method1("loads", (text,))
}

fn owned<'py, T: Element + Copy>(py: Python<'py>, flat: &[T], shape: &[usize]) -> PyResult<Bound<'py, PyAny>> {
    Ok(PyArray::from_slice(py, flat).reshape(shape)?.into_any())
}

#[pymodule]
#[pyo3(name = "_kata")]
fn native(module: &Bound<'_, PyModule>) -> PyResult<()> {
    let py = module.py();
    let flush = pyo3::types::PyCFunction::new_closure(py, None, None, |_, _| kata_record::flush())?;
    py.import("atexit")?.call_method1("register", (flush,))?;
    module.add_class::<Part>()?;
    module.add_class::<Morph>()?;
    module.add_class::<Skeleton>()?;
    kernel::register(module)?;
    // The private extension exposes every public name without a second export list in the stub.
    module.delattr("__all__")
}
