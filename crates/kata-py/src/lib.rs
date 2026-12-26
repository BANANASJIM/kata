//! Native values and numeric kernels for Python.
mod kernel;
use kata_model::{Anchor, Attribute, Carry, Column, Mesh, Values};
use kernel::{from_python, input};
use numpy::ndarray::{ArrayView, IxDyn};
use numpy::{Element, PyArray, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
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

fn validate_shape<T: Element>(typed: &PyReadonlyArrayDyn<'_, T>, name: &str, tail: &[usize]) -> PyResult<()> {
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
    Ok(())
}

fn copy_typed<T: Element + Copy>(typed: &PyReadonlyArrayDyn<'_, T>, name: &str, tail: &[usize]) -> PyResult<Vec<T>> {
    validate_shape(typed, name, tail)?;
    let view = typed.as_array();
    if let Some(slice) = view.as_slice() {
        return Ok(slice.to_vec());
    }
    Ok(view.iter().copied().collect())
}

fn array<T: Element + Copy>(value: &Bound<'_, PyAny>, name: &str, dtype: &str, tail: &[usize]) -> PyResult<Vec<T>> {
    if let Ok(typed) = value.extract::<PyReadonlyArrayDyn<'_, T>>() {
        return copy_typed(&typed, name, tail);
    }
    let py = value.py();
    let numpy = py.import("numpy")?;
    let given = numpy.call_method1("asarray", (value,))?;
    if let Ok(typed) = given.extract::<PyReadonlyArrayDyn<'_, T>>() {
        return copy_typed(&typed, name, tail);
    }
    let target = numpy.call_method1("dtype", (dtype,))?;
    let given_dtype = given.getattr("dtype")?;
    let kind = |dtype: &Bound<'_, PyAny>| dtype.getattr("kind")?.extract::<String>();
    let casting = if dtype == "bool" {
        "unsafe" // A mask selects every nonzero entry.
    } else if kind(&target)? == "f" {
        "same_kind"
    } else {
        if !matches!(kind(&given_dtype)?.as_str(), "i" | "u") {
            return Err(PyValueError::new_err(format!(
                "{name} needs integers; got {given_dtype}"
            )));
        }
        let safe = numpy
            .call_method(
                "can_cast",
                (&given_dtype, &target),
                Some(&{
                    let kw = PyDict::new(py);
                    kw.set_item("casting", "safe")?;
                    kw
                }),
            )?
            .extract::<bool>()?;
        if !safe && given.getattr("size")?.extract::<usize>()? > 0 {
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
    let kwargs = PyDict::new(py);
    kwargs.set_item("casting", casting)?;
    kwargs.set_item("copy", false)?;
    let converted = given
        .call_method("astype", (target,), Some(&kwargs))
        .map_err(|cause| PyValueError::new_err(format!("{name}: {cause}")))?;
    let typed: PyReadonlyArrayDyn<'_, T> = converted.extract()?;
    copy_typed(&typed, name, tail)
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

fn attribute(name: &str, item: &Bound<'_, PyAny>) -> PyResult<Attribute> {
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
    let dtype_kind = values.getattr("dtype")?.getattr("kind")?.extract::<String>()?;
    let is_bool = dtype_kind == "b";
    let ints = is_bool || (spec.is_some() && matches!(dtype_kind.as_str(), "i" | "u"));
    let values = if is_bool {
        let flags = array::<bool>(&values, &label, "bool", &shape[1..])?;
        Values::I32(flags.into_iter().map(i32::from).collect())
    } else if ints {
        Values::I32(array(&values, &label, "int32", &shape[1..])?.into())
    } else {
        Values::F32(array(&values, &label, "float32", &shape[1..])?.into())
    };
    let level = given("level")?
        .map(|level| from_python(&level, "level"))
        .transpose()?
        .unwrap_or_default();
    let carry = given("carry")?
        .map(|carry| from_python(&carry, &format!("{label} ({level:?}).carry")))
        .transpose()?
        .unwrap_or_else(|| {
            kata_model::standard::core_standard()
                .carry_spec(level, name)
                .map_or(if ints { Carry::Majority } else { Carry::Linear }, |spec| spec.carry)
        });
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

fn entries<'py>(value: Option<&Bound<'py, PyAny>>) -> PyResult<Vec<(String, Bound<'py, PyAny>)>> {
    let Some(value) = value else { return Ok(Vec::new()) };
    value
        .cast::<PyDict>()?
        .iter()
        .map(|(key, item)| Ok((key.extract()?, item)))
        .collect()
}

#[pyclass(frozen, module = "kata")]
struct Part(Mesh);

#[pymethods]
impl Part {
    #[new]
    #[pyo3(signature = (positions, indices, *, polygon_sizes=None, point_ids=None, face_ids=None, normals=None, uvs=None, joints=None, weights=None, attributes=None, morphs=None, regions=None, landmarks=None, material=None, smooth_grazing=None))]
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
        material: Option<String>,
        smooth_grazing: Option<bool>,
    ) -> PyResult<Self> {
        let mesh = Mesh {
            positions: column(positions, "positions", "float32")?,
            indices: column(indices, "indices", "uint32")?,
            polygon_sizes: polygon_sizes
                .map(|v| ids(v, "polygon_sizes", "uint32"))
                .transpose()?
                .flatten(),
            point_ids: point_ids.map(|v| ids(v, "point_ids", "uint64")).transpose()?.flatten(),
            face_ids: face_ids.map(|v| ids(v, "face_ids", "uint64")).transpose()?.flatten(),
            normals: normals.map(|v| column(v, "normals", "float32")).transpose()?,
            uvs: uvs.map(|v| column(v, "uvs", "float32")).transpose()?,
            joints: joints.map(|v| skin_rows(v, "joints", "uint16")).transpose()?.flatten(),
            weights: weights
                .map(|v| skin_rows(v, "weights", "float32"))
                .transpose()?
                .flatten(),
            attributes: entries(attributes)?
                .into_iter()
                .map(|(name, item)| {
                    let column = attribute(&name, &item)?;
                    Ok((name, column))
                })
                .collect::<PyResult<_>>()?,
            morphs: entries(morphs)?
                .into_iter()
                .map(|(name, item)| Ok((name, item.cast::<Morph>()?.get().0.clone())))
                .collect::<PyResult<_>>()?,
            regions: entries(regions)?
                .into_iter()
                .map(|(name, item)| {
                    let faces = array(&item, &format!("regions[{name:?}]"), "uint32", &[])?;
                    Ok((name, faces.into()))
                })
                .collect::<PyResult<_>>()?,
            landmarks: entries(landmarks)?
                .into_iter()
                .map(|(name, item)| {
                    let (face, barycentric) = item.extract::<(u32, [f32; 3])>()?;
                    Ok((name, Anchor { face, barycentric }))
                })
                .collect::<PyResult<_>>()?,
            material,
            smooth_grazing,
            ..Mesh::default()
        };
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
    fn point_ids<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        if let Some(ids) = &slf.get().0.point_ids {
            return view(slf.as_any(), ids, &[ids.len()]);
        }
        let ids = slf.get().0.point_keys();
        owned(slf.py(), &ids, &[ids.len()])
    }

    #[getter]
    fn face_ids<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        if let Some(ids) = &slf.get().0.face_ids {
            return view(slf.as_any(), ids, &[ids.len()]);
        }
        let ids = slf.get().0.face_keys();
        owned(slf.py(), &ids, &[ids.len()])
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

#[pyclass(frozen, module = "kata")]
struct Skeleton {
    inner: kata_model::Skeleton,
    inherit_scales: Option<Column<bool>>,
    follows: Option<Column<i32>>,
}

impl Skeleton {
    const fn from_model(inner: kata_model::Skeleton) -> Self {
        Self {
            inner,
            inherit_scales: None,
            follows: None,
        }
    }

    fn with_meta(inner: kata_model::Skeleton, source: Option<&Self>) -> Self {
        let (inherit_scales, follows) = source
            .filter(|s| s.inner.names == inner.names)
            .map_or((None, None), |s| (s.inherit_scales.clone(), s.follows.clone()));
        Self {
            inner,
            inherit_scales,
            follows,
        }
    }
}

#[pymethods]
impl Skeleton {
    #[new]
    #[pyo3(signature = (names, parents, translations, rotations, scales, inverse_binds, *, inherit_scales=None, follows=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        names: &Bound<'_, PyAny>,
        parents: &Bound<'_, PyAny>,
        translations: &Bound<'_, PyAny>,
        rotations: &Bound<'_, PyAny>,
        scales: &Bound<'_, PyAny>,
        inverse_binds: &Bound<'_, PyAny>,
        inherit_scales: Option<&Bound<'_, PyAny>>,
        follows: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let flat = array::<f32>(inverse_binds, "inverse_binds", "float32", &[4, 4])?;
        let skeleton = kata_model::Skeleton {
            names: names.extract::<Vec<String>>()?.into(),
            parents: array(parents, "parents", "int32", &[])?.into(),
            translations: column(translations, "translations", "float32")?,
            rotations: column(rotations, "rotations", "float32")?,
            scales: column(scales, "scales", "float32")?,
            inverse_binds: flat.as_chunks::<4>().0.as_chunks::<4>().0.into(),
            bind_reference: None,
        };
        skeleton.validate().map_err(input)?;
        let joints = skeleton.names.len();
        let inherit_scales = inherit_scales
            .map(|v| ids::<bool>(v, "inherit_scales", "bool"))
            .transpose()?
            .flatten();
        if let Some(flags) = &inherit_scales
            && flags.len() != joints
        {
            return Err(input(format!(
                "skeleton inherit_scales has {} rows; names has {joints}, so it needs {joints}",
                flags.len()
            )));
        }
        let follows = follows
            .map(|v| ids::<i32>(v, "follows", "int32"))
            .transpose()?
            .flatten();
        if let Some(rows) = &follows {
            if rows.len() != joints {
                return Err(input(format!(
                    "skeleton follows has {} rows; names has {joints}, so it needs {joints}",
                    rows.len()
                )));
            }
            if let Some((joint, &target)) = rows.iter().enumerate().find(|&(joint, &target)| {
                target < -1 || usize::try_from(target).is_ok_and(|target| target >= joints || target == joint)
            }) {
                return Err(input(format!(
                    "joint {joint} follows {target}; valid targets are -1 (none) or another joint 0..{joints}"
                )));
            }
        }
        Ok(Self {
            inner: skeleton,
            inherit_scales,
            follows,
        })
    }

    #[getter]
    fn names(&self) -> Vec<String> {
        self.inner.names.to_vec()
    }

    #[getter]
    fn parents<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let parents = &slf.get().inner.parents;
        view(slf.as_any(), parents, &[parents.len()])
    }

    #[getter]
    fn translations<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        rows(slf.as_any(), &slf.get().inner.translations)
    }

    #[getter]
    fn rotations<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        rows(slf.as_any(), &slf.get().inner.rotations)
    }

    #[getter]
    fn scales<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        rows(slf.as_any(), &slf.get().inner.scales)
    }

    #[getter]
    fn inverse_binds<'py>(slf: &Bound<'py, Self>) -> PyResult<Bound<'py, PyAny>> {
        let binds = &slf.get().inner.inverse_binds;
        view(slf.as_any(), binds.as_flattened().as_flattened(), &[binds.len(), 4, 4])
    }

    #[getter]
    fn inherit_scales<'py>(slf: &Bound<'py, Self>) -> PyResult<Option<Bound<'py, PyAny>>> {
        slf.get()
            .inherit_scales
            .as_ref()
            .map(|flags| view(slf.as_any(), flags, &[flags.len()]))
            .transpose()
    }

    #[getter]
    fn follows<'py>(slf: &Bound<'py, Self>) -> PyResult<Option<Bound<'py, PyAny>>> {
        slf.get()
            .follows
            .as_ref()
            .map(|rows| view(slf.as_any(), rows, &[rows.len()]))
            .transpose()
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
    module.add("ABI_FINGERPRINT", env!("ABI_FINGERPRINT"))?;
    module.add_class::<Part>()?;
    module.add_class::<Morph>()?;
    module.add_class::<Skeleton>()?;
    kernel::register(module)?;
    // The private extension exposes every public name without a second export list in the stub.
    module.delattr("__all__")
}
