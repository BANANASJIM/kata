use std::collections::BTreeMap;
use std::path::PathBuf;

use kata_model::{Anchor, Attribute, Column, Image, Material, Mesh, PartTree};
use kata_ops::Error;
use numpy::ndarray::{ArrayView, IxDyn};
use numpy::{Element, PyArray, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArrayMethods};
use pyo3::exceptions::{PyIndexError, PyKeyError, PyOSError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBytes, PyDict};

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
    let casting = if kind(&target)? == "f" {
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

fn optional<T: Element + Copy, const N: usize>(
    value: &Bound<'_, PyAny>,
    name: &str,
    dtype: &str,
) -> PyResult<Option<Column<[T; N]>>> {
    (!value.is_none()).then(|| column(value, name, dtype)).transpose()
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

const PART_FIELDS: [&str; 13] = [
    "positions",
    "indices",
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
    "source",
];

fn set(mesh: &mut Mesh, field: &str, value: &Bound<'_, PyAny>) -> PyResult<()> {
    match field {
        "positions" => mesh.positions = column(value, field, "float32")?,
        "indices" => mesh.indices = column(value, field, "uint32")?,
        "normals" => mesh.normals = optional(value, field, "float32")?,
        "uvs" => mesh.uvs = optional(value, field, "float32")?,
        "joints" => mesh.joints = optional(value, field, "uint16")?,
        "weights" => mesh.weights = optional(value, field, "float32")?,
        "attributes" => {
            let numpy = value.py().import("numpy")?;
            mesh.attributes = entries(value)?
                .into_iter()
                .map(|(name, item)| {
                    let item = numpy.call_method1("asarray", (item,))?;
                    let width = columns(&item)?.unwrap_or_default();
                    let values = array(&item, &format!("attributes[{name:?}]"), "float32", &[width])?;
                    Ok((
                        name,
                        Attribute {
                            width,
                            values: values.into(),
                        },
                    ))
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
        "source" => mesh.source = from_python(value, "source")?,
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
    #[pyo3(signature = (positions, indices, *, normals=None, uvs=None, joints=None, weights=None, attributes=None, morphs=None, regions=None, landmarks=None, material=None, layer=None, source=None))]
    #[allow(clippy::too_many_arguments)]
    fn new(
        positions: &Bound<'_, PyAny>,
        indices: &Bound<'_, PyAny>,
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
        source: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        let mut mesh = Mesh::default();
        kata_ops::mark_edited(&mut mesh);
        let values = [
            Some(positions),
            Some(indices),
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
            source,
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
        if changes.map_or(Ok(true), |fields| fields.contains("source").map(|given| !given))? {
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
    fn normals<'py>(slf: &Bound<'py, Self>) -> PyResult<Option<Bound<'py, PyAny>>> {
        slf.get().0.normals.as_ref().map(|c| rows(slf.as_any(), c)).transpose()
    }

    #[getter]
    fn uvs<'py>(slf: &Bound<'py, Self>) -> PyResult<Option<Bound<'py, PyAny>>> {
        slf.get().0.uvs.as_ref().map(|c| rows(slf.as_any(), c)).transpose()
    }

    #[getter]
    fn joints<'py>(slf: &Bound<'py, Self>) -> PyResult<Option<Bound<'py, PyAny>>> {
        slf.get().0.joints.as_ref().map(|c| rows(slf.as_any(), c)).transpose()
    }

    #[getter]
    fn weights<'py>(slf: &Bound<'py, Self>) -> PyResult<Option<Bound<'py, PyAny>>> {
        slf.get().0.weights.as_ref().map(|c| rows(slf.as_any(), c)).transpose()
    }

    #[getter]
    fn attributes<'py>(slf: &Bound<'py, Self>) -> PyResult<BTreeMap<String, Bound<'py, PyAny>>> {
        let rows = |a: &Attribute| view(slf.as_any(), &a.values, &[a.values.len() / a.width.max(1), a.width]);
        slf.get()
            .0
            .attributes
            .iter()
            .map(|(name, a)| Ok((name.clone(), rows(a)?)))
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

    #[getter]
    fn source<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_python(py, &self.0.source)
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
        kata_ops::with_part(&self.0, path, part.0.clone())
            .map(Self)
            .map_err(error)
    }

    fn without_part(&self, path: &str) -> PyResult<Self> {
        kata_ops::without_part(&self.0, path).map(Self).map_err(error)
    }

    #[pyo3(signature = (skeleton, parts=None))]
    fn with_skeleton(
        &self,
        skeleton: Option<&Skeleton>,
        parts: Option<BTreeMap<String, PyRef<'_, Part>>>,
    ) -> PyResult<Self> {
        let parts = parts.into_iter().flatten().map(|(path, part)| (path, part.0.clone()));
        kata_ops::with_skeleton(&self.0, skeleton.map(|s| s.0.clone()), parts)
            .map(Self)
            .map_err(error)
    }

    fn with_material(&self, name: &str, material: &Bound<'_, PyAny>) -> PyResult<Self> {
        let material: Material = serde_json::from_str(&dumps(material)?)
            .map_err(|cause| PyValueError::new_err(format!("material {name}: {cause}")))?;
        kata_ops::with_material(&self.0, name, material)
            .map(Self)
            .map_err(error)
    }

    fn without_material(&self, name: &str) -> PyResult<Self> {
        kata_ops::without_material(&self.0, name).map(Self).map_err(error)
    }

    fn with_image(&self, name: &str, data: &[u8], mime_type: &str) -> PyResult<Self> {
        let image = Image {
            mime_type: mime_type.to_owned(),
            data: data.into(),
        };
        kata_ops::with_image(&self.0, name, image).map(Self).map_err(error)
    }

    fn without_image(&self, name: &str) -> PyResult<Self> {
        kata_ops::without_image(&self.0, name).map(Self).map_err(error)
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
        py.detach(move || kata_ops::save(&self.0, &file)).map_err(error)
    }

    fn __repr__(&self) -> String {
        let joints = self.0.skeleton.as_ref().map_or(0, |skeleton| skeleton.names.len());
        format!("Character(parts={}, joints={joints})", self.0.parts.len())
    }
}

#[pyclass(frozen, module = "kata", get_all)]
struct Report {
    defaults: Vec<String>,
    losses: Vec<String>,
}

#[pymethods]
impl Report {
    fn __repr__(&self) -> String {
        format!("Report(defaults={:?}, losses={:?})", self.defaults, self.losses)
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

/// What one op did to a character: diff, defaults, losses, warnings, measures and the op's own details.
#[pyclass(frozen, module = "kata")]
struct Receipt(kata_ops::Receipt);

#[pymethods]
impl Receipt {
    #[getter]
    const fn op(&self) -> &str {
        self.0.op
    }

    #[getter]
    fn diff(&self) -> Diff {
        Diff::from(self.0.diff.clone())
    }

    #[getter]
    fn defaults(&self) -> Vec<String> {
        self.0.defaults.clone()
    }

    #[getter]
    fn losses(&self) -> Vec<String> {
        self.0.losses.clone()
    }

    #[getter]
    fn warnings(&self) -> Vec<String> {
        self.0.warnings.clone()
    }

    #[getter]
    fn measures<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_python(py, &self.0.measures)
    }

    #[getter]
    fn extras<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_python(py, &self.0.extras)
    }

    /// A few lines to read at a glance; the fields hold the rest.
    fn summary(&self) -> String {
        self.0.summary()
    }

    /// Every field as one dict, extras at the top level, as the CLI prints it.
    fn to_dict<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_python(py, &self.0)
    }

    fn keys<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.to_dict(py)?.call_method0("keys")
    }

    #[pyo3(signature = (key, default=None))]
    fn get<'py>(&self, py: Python<'py>, key: &str, default: Option<Bound<'py, PyAny>>) -> PyResult<Bound<'py, PyAny>> {
        let fallback = default.unwrap_or_else(|| py.None().into_bound(py));
        self.to_dict(py)?.call_method1("get", (key, fallback))
    }

    fn __getitem__<'py>(&self, py: Python<'py>, key: &str) -> PyResult<Bound<'py, PyAny>> {
        let dict = self.to_dict(py)?;
        if dict.contains(key)? {
            return dict.get_item(key);
        }
        let keys: Vec<String> = dict
            .call_method0("keys")?
            .try_iter()?
            .map(|key| key?.extract())
            .collect::<PyResult<_>>()?;
        Err(PyKeyError::new_err(format!(
            "receipt has no {key}; keys: {}",
            keys.join(", ")
        )))
    }

    fn __contains__(&self, py: Python<'_>, key: &str) -> PyResult<bool> {
        self.to_dict(py)?.contains(key)
    }

    fn __iter__<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.to_dict(py)?.try_iter().map(Bound::into_any)
    }

    fn __len__(&self, py: Python<'_>) -> PyResult<usize> {
        self.to_dict(py)?.len()
    }

    fn items<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.to_dict(py)?.call_method0("items")
    }

    fn values<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.to_dict(py)?.call_method0("values")
    }

    fn __eq__(&self, py: Python<'_>, other: &Bound<'_, PyAny>) -> PyResult<bool> {
        let other = match other.cast::<Self>() {
            Ok(receipt) => receipt.get().to_dict(py)?,
            Err(_) => other.clone(),
        };
        self.to_dict(py)?.eq(other)
    }

    fn __str__(&self) -> String {
        self.0.summary()
    }

    fn __repr__(&self) -> String {
        format!("Receipt(op={:?}, warnings={})", self.0.op, self.0.warnings.len())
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

#[pyfunction]
#[pyo3(signature = (file, *, mmd_unit_meters=None))]
fn load(py: Python<'_>, file: PathBuf, mmd_unit_meters: Option<f32>) -> PyResult<(Character, Report)> {
    let options = kata_ops::ImportOptions {
        mmd_unit_meters: mmd_unit_meters.unwrap_or(kata_ops::MMD_UNIT_METERS),
    };
    let (tree, report) = py.detach(move || kata_ops::load_with(&file, options)).map_err(error)?;
    Ok((
        Character(tree),
        Report {
            defaults: report.defaults,
            losses: report.losses,
        },
    ))
}

#[pyfunction]
fn diff(old: &Character, new: &Character) -> Diff {
    Diff::from(kata_ops::diff(&old.0, &new.0))
}

#[pyfunction]
#[pyo3(signature = (character, profile, mapping=None, meta=None))]
fn export<'py>(
    py: Python<'py>,
    character: &Character,
    profile: &str,
    mapping: Option<&Bound<'py, PyAny>>,
    meta: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyBytes>, Receipt)> {
    let mapping = mapping.map(dumps).transpose()?;
    let meta = meta.map(dumps).transpose()?;
    let (bytes, receipt) = py
        .detach(|| kata_ops::edits::export(&character.0, profile, mapping.as_deref(), meta.as_deref()))
        .map_err(error)?;
    Ok((PyBytes::new(py, &bytes), Receipt(receipt)))
}

fn dumps(value: &Bound<'_, PyAny>) -> PyResult<String> {
    let py = value.py();
    let kwargs = PyDict::new(py);
    kwargs.set_item(
        "default",
        py.import("operator")?.call_method1("methodcaller", ("tolist",))?,
    )?;
    py.import("json")?
        .call_method("dumps", (value,), Some(&kwargs))?
        .extract()
}

fn loads<'py>(py: Python<'py>, text: &str) -> PyResult<Bound<'py, PyAny>> {
    py.import("json")?.call_method1("loads", (text,))
}

fn columns(array: &Bound<'_, PyAny>) -> PyResult<Option<usize>> {
    Ok(array.getattr("shape")?.extract::<Vec<usize>>()?.get(1).copied())
}

fn from_python_opt<T: serde::de::DeserializeOwned>(
    value: Option<&Bound<'_, PyAny>>,
    what: &str,
) -> PyResult<Option<T>> {
    value.map(|value| from_python(value, what)).transpose()
}

fn from_python<T: serde::de::DeserializeOwned>(value: &Bound<'_, PyAny>, what: &str) -> PyResult<T> {
    kata_ops::from_json(what, &dumps(value)?).map_err(error)
}

fn to_python<'py>(py: Python<'py>, value: &impl serde::Serialize) -> PyResult<Bound<'py, PyAny>> {
    loads(py, &serde_json::to_string(value).expect("values serialize"))
}

#[pyfunction]
#[pyo3(signature = (character, poses=None, mapping=None, relations=None, touch=None, baseline=None, *, top=None, detail=false))]
#[allow(clippy::too_many_arguments)]
fn check<'py>(
    py: Python<'py>,
    character: &Character,
    poses: Option<&Bound<'py, PyAny>>,
    mapping: Option<&Bound<'py, PyAny>>,
    relations: Option<&Bound<'py, PyAny>>,
    touch: Option<f32>,
    baseline: Option<&Bound<'py, PyAny>>,
    top: Option<usize>,
    detail: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let poses: Option<kata_ops::PoseSet> = from_python_opt(poses, "poses")?;
    let mapping: Option<kata_model::Mapping> = from_python_opt(mapping, "mapping")?;
    let relations: Option<kata_model::Relations> = from_python_opt(relations, "relations")?;
    let earlier = baseline.and_then(|value| value.cast::<Character>().ok());
    let report: Option<kata_ops::CheckReport> = match earlier {
        Some(_) => None,
        None => from_python_opt(baseline, "baseline")?,
    };
    let baseline = earlier
        .map(|character| kata_ops::Baseline::Character(&character.get().0))
        .or_else(|| report.as_ref().map(kata_ops::Baseline::Report));
    let report = py
        .detach(|| {
            kata_ops::check(
                &character.0,
                poses.as_ref(),
                mapping.as_ref(),
                relations.as_ref(),
                touch,
                baseline,
                kata_ops::Show { top, detail },
            )
        })
        .map_err(error)?;
    to_python(py, &report)
}

#[pyfunction]
#[pyo3(signature = (character, report, *, poses=None, mapping=None, views=None, top=None, backend=None))]
#[allow(clippy::too_many_arguments, clippy::needless_pass_by_value)]
fn triage<'py>(
    py: Python<'py>,
    character: &Character,
    report: &Bound<'py, PyAny>,
    poses: Option<&Bound<'py, PyAny>>,
    mapping: Option<&Bound<'py, PyAny>>,
    views: Option<Vec<String>>,
    top: Option<usize>,
    backend: Option<&str>,
) -> PyResult<Bound<'py, PyAny>> {
    let report: kata_ops::CheckReport = from_python(report, "report")?;
    let poses: Option<kata_ops::PoseSet> = from_python_opt(poses, "poses")?;
    let mapping: Option<kata_model::Mapping> = from_python_opt(mapping, "mapping")?;
    let request = kata_ops::TriageRequest {
        poses: poses.as_ref(),
        mapping: mapping.as_ref(),
        views: views.as_deref(),
        top,
        backend: backend_value(backend)?,
    };
    let triaged = py
        .detach(|| kata_ops::triage(&character.0, &report, &request))
        .map_err(error)?;
    to_python(py, &triaged)
}

#[pyfunction]
#[pyo3(signature = (old, new, expect, check=None, control_set=None, *, detail=false))]
fn verify<'py>(
    py: Python<'py>,
    old: &Character,
    new: &Character,
    expect: &Bound<'py, PyAny>,
    check: Option<&Bound<'py, PyAny>>,
    control_set: Option<&Bound<'py, PyAny>>,
    detail: bool,
) -> PyResult<Bound<'py, PyAny>> {
    let expect: kata_ops::Expect = from_python(expect, "expect")?;
    let check: Option<kata_ops::CheckReport> = from_python_opt(check, "check")?;
    let set = set_value(control_set)?;
    let verdict = py
        .detach(|| kata_ops::verify(&old.0, &new.0, &expect, check.as_ref(), &set, detail))
        .map_err(error)?;
    to_python(py, &verdict)
}

fn owned<'py, T: Element + Copy>(py: Python<'py>, flat: &[T], shape: &[usize]) -> PyResult<Bound<'py, PyAny>> {
    Ok(PyArray::from_slice(py, flat).reshape(shape)?.into_any())
}

#[pyclass(frozen, module = "kata")]
struct Render {
    inner: kata_ops::Render,
    #[pyo3(get)]
    channels: Py<PyDict>,
}

#[pymethods]
impl Render {
    #[getter]
    const fn size(&self) -> [u32; 2] {
        self.inner.size
    }

    #[getter]
    fn parts(&self) -> Vec<String> {
        self.inner.parts.iter().map(ToString::to_string).collect()
    }

    #[getter]
    fn summary<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        to_python(py, &self.inner.summary())
    }

    fn project<'py>(&self, py: Python<'py>, points: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
        let points = array::<f32>(points, "points", "float32", &[3])?;
        let pixels = self.inner.project(points.as_chunks().0);
        owned(py, pixels.as_flattened(), &[pixels.len(), 3])
    }

    fn png<'py>(&self, py: Python<'py>, channel: &str) -> PyResult<Bound<'py, PyBytes>> {
        let channel = channel.parse::<kata_ops::Channel>().map_err(|e| error(e.into()))?;
        let bytes = py.detach(|| self.inner.png(channel)).map_err(|e| error(e.into()))?;
        Ok(PyBytes::new(py, &bytes))
    }
}

#[pyfunction]
#[pyo3(signature = (character, recipe, *, pose=None, part=None, at=None, radius=None, isolate=None, size=None, crop=None, backend=None, mapping=None, channels=None, lighting=None, shading=None))]
#[allow(clippy::too_many_arguments)]
fn render(
    py: Python<'_>,
    character: &Character,
    recipe: &Bound<'_, PyAny>,
    pose: Option<&Bound<'_, PyAny>>,
    part: Option<String>,
    at: Option<[f32; 3]>,
    radius: Option<f32>,
    isolate: Option<bool>,
    size: Option<[u32; 2]>,
    crop: Option<[u32; 4]>,
    backend: Option<&str>,
    mapping: Option<&Bound<'_, PyAny>>,
    channels: Option<Vec<String>>,
    lighting: Option<&Bound<'_, PyAny>>,
    shading: Option<&Bound<'_, PyAny>>,
) -> PyResult<Render> {
    let recipe = recipe_value(recipe)?;
    let pose: Option<kata_ops::Pose> = from_python_opt(pose, "pose")?;
    let overrides = kata_ops::Overrides {
        part,
        at,
        radius,
        isolate,
        size,
        crop,
        backend: backend_value(backend)?,
        mapping: from_python_opt(mapping, "mapping")?,
        lighting: from_python_opt(lighting, "lighting")?,
        shading: from_python_opt(shading, "shading")?,
    };
    let inner = py
        .detach(|| kata_ops::view(&character.0, recipe, &overrides, pose.as_ref()))
        .map_err(error)?;
    let [width, height] = inner.size.map(|side| side as usize);
    let wanted = channels.unwrap_or_else(|| {
        kata_ops::Channel::DEFAULT
            .map(|channel| channel.name().to_owned())
            .to_vec()
    });
    let arrays = PyDict::new(py);
    for name in wanted {
        let array = match name.parse::<kata_ops::Channel>().map_err(|e| error(e.into()))? {
            kata_ops::Channel::Present => owned(py, inner.present().as_flattened(), &[height, width, 4])?,
            kata_ops::Channel::Color => owned(py, inner.color.as_flattened(), &[height, width, 4])?,
            kata_ops::Channel::Linear => owned(py, inner.linear.as_flattened(), &[height, width, 4])?,
            kata_ops::Channel::Depth => owned(py, &inner.depth, &[height, width])?,
            kata_ops::Channel::Normal => owned(py, inner.normal.as_flattened(), &[height, width, 3])?,
            kata_ops::Channel::Id => owned(py, inner.id.as_flattened(), &[height, width, 2])?,
        };
        arrays.set_item(name, array)?;
    }
    Ok(Render {
        inner,
        channels: arrays.unbind(),
    })
}

#[pyfunction]
#[pyo3(signature = (render, pixels=None, *, rect=None))]
fn pick<'py>(
    py: Python<'py>,
    render: &Render,
    pixels: Option<Vec<[u32; 2]>>,
    rect: Option<[u32; 4]>,
) -> PyResult<Bound<'py, PyAny>> {
    let result = py
        .detach(|| kata_ops::pick::pick(&render.inner, &pixels.unwrap_or_default(), rect))
        .map_err(error)?;
    to_python(py, &result)
}

type VideoCell = (String, Py<Character>, Option<kata_ops::Recipe>);

fn video_cell(index: usize, item: &Bound<'_, PyAny>) -> PyResult<VideoCell> {
    let bad =
        || PyTypeError::new_err("a cell is a Character, (label, Character[, recipe]) or {label, character, recipe}");
    let named =
        |label: Option<Bound<'_, PyAny>>, character: Option<Bound<'_, PyAny>>, recipe: Option<Bound<'_, PyAny>>| {
            let label = label.map_or_else(|| Ok(index.to_string()), |label| label.extract())?;
            let character = character.ok_or_else(bad)?.extract().map_err(|_| bad())?;
            let recipe = recipe
                .filter(|recipe| !recipe.is_none())
                .map(|recipe| recipe_value(&recipe))
                .transpose()?;
            Ok((label, character, recipe))
        };
    if let Ok(character) = item.extract::<Py<Character>>() {
        return Ok((index.to_string(), character, None));
    }
    if let Ok(cell) = item.cast::<PyDict>() {
        return named(
            cell.get_item("label")?,
            cell.get_item("character")?,
            cell.get_item("recipe")?,
        );
    }
    let parts: Vec<Bound<'_, PyAny>> = item.try_iter().map_err(|_| bad())?.collect::<PyResult<_>>()?;
    match parts.as_slice() {
        [label, character] => named(Some(label.clone()), Some(character.clone()), None),
        [label, character, recipe] => named(Some(label.clone()), Some(character.clone()), Some(recipe.clone())),
        _ => Err(bad()),
    }
}

fn video_cells(value: &Bound<'_, PyAny>) -> PyResult<Vec<VideoCell>> {
    if let Ok(character) = value.extract::<Py<Character>>() {
        return Ok(vec![("0".to_owned(), character, None)]);
    }
    value
        .try_iter()?
        .enumerate()
        .map(|(index, item)| video_cell(index, &item?))
        .collect()
}

#[pyfunction]
#[pyo3(signature = (character, sequence, out, *, recipe=None, fps=None, size=None, backend=None, mapping=None, channel=None, label=None, columns=None))]
#[allow(clippy::too_many_arguments)]
fn render_video<'py>(
    py: Python<'py>,
    character: &Bound<'py, PyAny>,
    sequence: &Bound<'py, PyAny>,
    out: PathBuf,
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
        py, character, sequence, out, recipe, fps, size, backend, mapping, channel, label, columns,
    )
}

#[pyfunction]
#[pyo3(signature = (character, out, *, orbit=None, recipe=None, fps=None, size=None, backend=None, mapping=None, channel=None, label=None, columns=None))]
#[allow(clippy::too_many_arguments)]
fn review_head<'py>(
    py: Python<'py>,
    character: &Bound<'py, PyAny>,
    out: PathBuf,
    orbit: Option<&Bound<'py, PyAny>>,
    recipe: Option<&Bound<'py, PyAny>>,
    fps: Option<u32>,
    size: Option<[u32; 2]>,
    backend: Option<&str>,
    mapping: Option<&Bound<'py, PyAny>>,
    channel: Option<&str>,
    label: Option<bool>,
    columns: Option<u32>,
) -> PyResult<Bound<'py, PyAny>> {
    let sequence = kata_ops::video::Sequence::Head(from_python_opt(orbit, "orbit")?.unwrap_or_default());
    write_video(
        py, character, sequence, out, recipe, fps, size, backend, mapping, channel, label, columns,
    )
}

#[allow(clippy::too_many_arguments)]
fn write_video<'py>(
    py: Python<'py>,
    character: &Bound<'py, PyAny>,
    sequence: kata_ops::video::Sequence,
    out: PathBuf,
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
        .map(|(label, character, recipe)| kata_ops::video::Cell {
            label: label.clone(),
            tree: &character.get().0,
            recipe: recipe.clone(),
        })
        .collect();
    let options = kata_ops::video::Options {
        recipe: recipe.map(recipe_value).transpose()?,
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
        .detach(move || kata_ops::video::render_video(&cells, &sequence, &options, &out))
        .map_err(error)?;
    to_python(py, &summary)
}

fn recipe_value(value: &Bound<'_, PyAny>) -> PyResult<kata_ops::Recipe> {
    kata_ops::recipe_arg(&from_python(value, "recipe")?).map_err(error)
}

fn backend_value(name: Option<&str>) -> PyResult<Option<kata_ops::Backend>> {
    name.map(|name| kata_ops::from_name("backend", name))
        .transpose()
        .map_err(error)
}

fn rig_value(rig: Option<&Bound<'_, PyAny>>) -> PyResult<kata_ops::face::Rig> {
    kata_ops::face::rig(from_python_opt(rig, "rig")?).map_err(error)
}

#[pyfunction]
#[pyo3(signature = (character, guide=None))]
fn range_guide<'py>(
    py: Python<'py>,
    character: &Character,
    guide: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let guide = from_python_opt(guide, "guide")?.unwrap_or_default();
    let data = py
        .detach(|| kata_ops::ranges::ranges(&character.0, &guide))
        .map_err(error)?;
    to_python(py, &data)
}

#[pyfunction]
#[pyo3(signature = (character, path, profile=None))]
fn expression_bind<'py>(
    py: Python<'py>,
    character: &Character,
    path: &str,
    profile: Option<&Bound<'_, PyAny>>,
) -> PyResult<Bound<'py, Edit>> {
    let raw = from_python_opt(profile, "profile")?;
    let edit = py
        .detach(|| kata_ops::expression::bind(&character.0, path, raw.as_ref()))
        .map_err(error)?;
    edited(py, edit)
}

#[pyfunction]
#[pyo3(signature = (character, expressions=None))]
fn expression_check<'py>(
    py: Python<'py>,
    character: &Character,
    expressions: Option<&Bound<'_, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let raw = from_python_opt(expressions, "expressions")?;
    let report = py.detach(|| kata_ops::expression::check(&character.0, raw));
    to_python(py, &report)
}

#[pyfunction]
#[pyo3(signature = (character, recipe, *, guide=None))]
fn feature_recipe<'py>(
    py: Python<'py>,
    character: &Character,
    recipe: &Bound<'_, PyAny>,
    guide: Option<&Bound<'_, PyAny>>,
) -> PyResult<Bound<'py, Edit>> {
    let recipe = from_python(recipe, "recipe")?;
    let guide = from_python_opt(guide, "guide")?.unwrap_or_default();
    let edit = py
        .detach(|| kata_ops::features::apply(&character.0, &recipe, &guide))
        .map_err(error)?;
    edited(py, edit)
}

#[pyfunction]
fn face_rig(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    loads(py, kata_ops::face::RIG)
}

#[pyfunction]
#[pyo3(signature = (character, expressions=None, rig=None))]
fn face_measure<'py>(
    py: Python<'py>,
    character: &Character,
    expressions: Option<&Bound<'py, PyAny>>,
    rig: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let expressions: Option<BTreeMap<String, kata_ops::face::Expression>> =
        from_python_opt(expressions, "expressions")?;
    let rig = rig_value(rig)?;
    let report = py
        .detach(|| kata_ops::face::measure(&character.0, expressions.as_ref(), &rig))
        .map_err(error)?;
    to_python(py, &report)
}

#[pyfunction]
#[pyo3(signature = (character, edits=None, *, rows=None, views=None, size=None, backend=None, rig=None, control_set=None))]
#[allow(clippy::too_many_arguments)]
fn face_sheet<'py>(
    py: Python<'py>,
    character: &Character,
    edits: Option<&Bound<'py, PyAny>>,
    rows: Option<Vec<String>>,
    views: Option<Vec<Bound<'py, PyAny>>>,
    size: Option<[u32; 2]>,
    backend: Option<&str>,
    rig: Option<&Bound<'py, PyAny>>,
    control_set: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyAny>)> {
    let edits: Vec<BTreeMap<String, f64>> = from_python_opt(edits, "edits")?.unwrap_or_else(|| vec![BTreeMap::new()]);
    let set = set_value(control_set)?;
    let views = views
        .map(|views| views.iter().map(recipe_value).collect::<PyResult<Vec<_>>>())
        .transpose()?;
    let request = kata_ops::face::Sheet {
        edits: &edits,
        set: &set,
        rows,
        views: views.as_deref(),
        size,
        backend: backend_value(backend)?,
    };
    let rig = rig_value(rig)?;
    let (png, cells) = py
        .detach(|| kata_ops::face::sheet(&character.0, &request, &rig))
        .map_err(error)?;
    Ok((PyBytes::new(py, &png), to_python(py, &cells)?))
}

fn anatomy_standard_value(standard: Option<&Bound<'_, PyAny>>) -> PyResult<kata_ops::anatomy::Standard> {
    kata_ops::anatomy::standard(from_python_opt(standard, "standard")?).map_err(error)
}

#[pyfunction]
fn anatomy_standard(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    to_python(py, &kata_ops::anatomy::bundled().map_err(error)?)
}

#[pyfunction]
#[pyo3(signature = (character, target="head", parts=None, hints=None, standard=None))]
fn anatomy<'py>(
    py: Python<'py>,
    character: &Character,
    target: &str,
    parts: Option<Vec<String>>,
    hints: Option<&Bound<'py, PyAny>>,
    standard: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let hints: kata_ops::anatomy::Hints = from_python_opt(hints, "hints")?.unwrap_or_default();
    let standard = anatomy_standard_value(standard)?;
    let report = py
        .detach(|| kata_ops::anatomy::extract(&character.0, target, parts, &hints, &standard))
        .map_err(error)?;
    to_python(py, &report)
}

type Groups = BTreeMap<String, Vec<String>>;

/// The owned arguments of a review op, which a `kata_ops::review::Request` borrows.
struct ReviewArgs {
    views: Option<Vec<serde_json::Value>>,
    layers: Option<Groups>,
    features: Option<Groups>,
    hide: Option<Vec<String>>,
    size: Option<[u32; 2]>,
    backend: Option<kata_ops::Backend>,
    scale: Option<f32>,
}

impl ReviewArgs {
    fn request<'a>(&'a self, reference: Option<&'a Character>) -> kata_ops::review::Request<'a> {
        kata_ops::review::Request {
            guide: None,
            reference: reference.map(|character| &character.0),
            views: self.views.as_deref(),
            size: self.size,
            backend: self.backend,
            features: self.features.as_ref(),
            layers: self.layers.as_ref(),
            scale: self.scale,
            hide: self.hide.as_deref(),
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn review_args(
    views: Option<Vec<Bound<'_, PyAny>>>,
    layers: Option<&Bound<'_, PyAny>>,
    features: Option<&Bound<'_, PyAny>>,
    hide: Option<Vec<String>>,
    size: Option<[u32; 2]>,
    backend: Option<&str>,
    scale: Option<f32>,
) -> PyResult<ReviewArgs> {
    Ok(ReviewArgs {
        views: views
            .map(|views| {
                views
                    .iter()
                    .map(|view| from_python(view, "view"))
                    .collect::<PyResult<_>>()
            })
            .transpose()?,
        layers: from_python_opt(layers, "layers")?,
        features: from_python_opt(features, "features")?,
        hide,
        size,
        backend: backend_value(backend)?,
        scale,
    })
}

#[pyfunction]
#[pyo3(signature = (character, reference, *, view=None, size=None, backend=None, layers=None, scale=None))]
#[allow(clippy::too_many_arguments)]
fn review_depth<'py>(
    py: Python<'py>,
    character: &Character,
    reference: &Character,
    view: Option<&Bound<'py, PyAny>>,
    size: Option<[u32; 2]>,
    backend: Option<&str>,
    layers: Option<&Bound<'py, PyAny>>,
    scale: Option<f32>,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyAny>)> {
    let args = review_args(
        view.map(|view| vec![view.clone()]),
        layers,
        None,
        None,
        size,
        backend,
        scale,
    )?;
    let (png, data) = py
        .detach(|| kata_ops::review::depth(&character.0, &args.request(Some(reference))))
        .map_err(error)?;
    Ok((PyBytes::new(py, &png), to_python(py, &data)?))
}

#[pyfunction]
#[pyo3(signature = (character, reference, *, view=None, size=None, backend=None, layers=None, features=None))]
#[allow(clippy::too_many_arguments)]
fn review_overlay<'py>(
    py: Python<'py>,
    character: &Character,
    reference: &Character,
    view: Option<&Bound<'py, PyAny>>,
    size: Option<[u32; 2]>,
    backend: Option<&str>,
    layers: Option<&Bound<'py, PyAny>>,
    features: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyAny>)> {
    let args = review_args(
        view.map(|view| vec![view.clone()]),
        layers,
        features,
        None,
        size,
        backend,
        None,
    )?;
    let (png, data) = py
        .detach(|| kata_ops::review::overlay(&character.0, &args.request(Some(reference))))
        .map_err(error)?;
    Ok((PyBytes::new(py, &png), to_python(py, &data)?))
}

#[pyfunction]
#[pyo3(signature = (character, reference, *, views=None, size=None, backend=None, layers=None, features=None, scale=None))]
#[allow(clippy::too_many_arguments)]
fn review_metrics<'py>(
    py: Python<'py>,
    character: &Character,
    reference: &Character,
    views: Option<Vec<Bound<'py, PyAny>>>,
    size: Option<[u32; 2]>,
    backend: Option<&str>,
    layers: Option<&Bound<'py, PyAny>>,
    features: Option<&Bound<'py, PyAny>>,
    scale: Option<f32>,
) -> PyResult<Bound<'py, PyAny>> {
    let args = review_args(views, layers, features, None, size, backend, scale)?;
    let data = py
        .detach(|| kata_ops::review::metrics(&character.0, &args.request(Some(reference))))
        .map_err(error)?;
    to_python(py, &data)
}

#[pyfunction]
#[pyo3(signature = (character, *, view=None, size=None, backend=None, hide=None))]
fn review_relief<'py>(
    py: Python<'py>,
    character: &Character,
    view: Option<&Bound<'py, PyAny>>,
    size: Option<[u32; 2]>,
    backend: Option<&str>,
    hide: Option<Vec<String>>,
) -> PyResult<Bound<'py, PyBytes>> {
    let args = review_args(
        view.map(|view| vec![view.clone()]),
        None,
        None,
        hide,
        size,
        backend,
        None,
    )?;
    let png = py
        .detach(|| kata_ops::review::relief(&character.0, &args.request(None)))
        .map_err(error)?;
    Ok(PyBytes::new(py, &png))
}

#[pyfunction]
#[pyo3(signature = (character, *, views=None, size=None, backend=None, rules=None, poses=None, hide=None))]
#[allow(clippy::too_many_arguments)]
fn review_exposure<'py>(
    py: Python<'py>,
    character: &Character,
    views: Option<Vec<Bound<'py, PyAny>>>,
    size: Option<[u32; 2]>,
    backend: Option<&str>,
    rules: Option<&Bound<'py, PyAny>>,
    poses: Option<&Bound<'py, PyAny>>,
    hide: Option<Vec<String>>,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyAny>)> {
    let args = review_args(views, None, None, hide, size, backend, None)?;
    let rules: Option<BTreeMap<String, kata_ops::review::expose::Rule>> = from_python_opt(rules, "rules")?;
    let poses: Option<Vec<kata_ops::Pose>> = from_python_opt(poses, "poses")?;
    let (png, data) = py
        .detach(|| {
            kata_ops::review::expose::review(
                &character.0,
                &kata_ops::review::expose::Request {
                    views: args.views.as_deref(),
                    size: args.size,
                    backend: args.backend,
                    rules: rules.as_ref(),
                    poses: poses.as_deref(),
                    hide: args.hide.as_deref(),
                },
            )
        })
        .map_err(error)?;
    Ok((PyBytes::new(py, &png), to_python(py, &data)?))
}

#[pyfunction]
#[pyo3(signature = (character, reference=None, *, views=None, size=None, backend=None, layers=None, features=None, scale=None, hide=None, guide=None))]
#[allow(clippy::too_many_arguments)]
fn review<'py>(
    py: Python<'py>,
    character: &Character,
    reference: Option<&Character>,
    views: Option<Vec<Bound<'py, PyAny>>>,
    size: Option<[u32; 2]>,
    backend: Option<&str>,
    layers: Option<&Bound<'py, PyAny>>,
    features: Option<&Bound<'py, PyAny>>,
    scale: Option<f32>,
    hide: Option<Vec<String>>,
    guide: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyAny>)> {
    let guide = from_python_opt(guide, "guide")?;
    let args = review_args(views, layers, features, hide, size, backend, scale)?;
    let (png, data) = py
        .detach(|| {
            kata_ops::review::review(
                &character.0,
                &kata_ops::review::Request {
                    guide: guide.as_ref(),
                    ..args.request(reference)
                },
            )
        })
        .map_err(error)?;
    Ok((PyBytes::new(py, &png), to_python(py, &data)?))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (character, turnaround, *, views=None, backend=None, top=None, background=None, part_map=None, part=None))]
fn review_turnaround<'py>(
    py: Python<'py>,
    character: &Character,
    turnaround: PathBuf,
    views: Option<Vec<String>>,
    backend: Option<&str>,
    top: Option<&str>,
    background: Option<u8>,
    part_map: Option<&Bound<'py, PyAny>>,
    part: Option<String>,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyAny>)> {
    let backend = backend_value(backend)?;
    let part_map: Option<Groups> = from_python_opt(part_map, "part_map")?;
    let top = top
        .map(|name| kata_ops::from_name("top", name))
        .transpose()
        .map_err(error)?;
    let (png, data) = py
        .detach(move || {
            kata_ops::turnaround::review(
                &character.0,
                &kata_ops::turnaround::Request {
                    turnaround: &turnaround,
                    views: views.as_deref(),
                    backend,
                    top,
                    background,
                    part_map: part_map.as_ref(),
                    part: part.as_deref(),
                },
            )
        })
        .map_err(error)?;
    Ok((PyBytes::new(py, &png), to_python(py, &data)?))
}

#[pyfunction]
#[pyo3(signature = (character, report, views=None, size=None, backend=None, standard=None))]
fn anatomy_overlay<'py>(
    py: Python<'py>,
    character: &Character,
    report: &Bound<'py, PyAny>,
    views: Option<Vec<Bound<'py, PyAny>>>,
    size: Option<[u32; 2]>,
    backend: Option<&str>,
    standard: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyAny>)> {
    let report = from_python(report, "report")?;
    let views = views
        .map(|views| views.iter().map(recipe_value).collect::<PyResult<Vec<_>>>())
        .transpose()?;
    let request = kata_ops::anatomy::Overlay {
        views: views.as_deref(),
        size,
        backend: backend_value(backend)?,
    };
    let standard = anatomy_standard_value(standard)?;
    let (png, data) = py
        .detach(|| kata_ops::anatomy::overlay(&character.0, &report, &request, &standard))
        .map_err(error)?;
    Ok((PyBytes::new(py, &png), to_python(py, &data)?))
}

#[pyfunction]
#[pyo3(signature = (character, reference, *, view=None, expression=None, image=None, size=None, backend=None, rig=None))]
#[allow(clippy::too_many_arguments)]
fn face_compare<'py>(
    py: Python<'py>,
    character: &Character,
    reference: &Bound<'py, PyAny>,
    view: Option<&Bound<'py, PyAny>>,
    expression: Option<&str>,
    image: Option<&[u8]>,
    size: Option<[u32; 2]>,
    backend: Option<&str>,
    rig: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Option<Bound<'py, PyBytes>>, Bound<'py, PyAny>)> {
    let reference: BTreeMap<String, [f32; 2]> = from_python(reference, "reference")?;
    let request = kata_ops::face::Comparison {
        reference: &reference,
        view: view.map(recipe_value).transpose()?,
        expression,
        image,
        size,
        backend: backend_value(backend)?,
    };
    let rig = rig_value(rig)?;
    let (png, report) = py
        .detach(|| kata_ops::face::compare(&character.0, &request, &rig))
        .map_err(error)?;
    Ok((png.map(|png| PyBytes::new(py, &png)), to_python(py, &report)?))
}

fn set_value(set: Option<&Bound<'_, PyAny>>) -> PyResult<kata_ops::deform::ControlSet> {
    kata_ops::deform::control_set(from_python_opt(set, "control_set")?).map_err(error)
}

struct DeformArgs {
    field: Option<kata_ops::deform::FieldSpec>,
    controls: Option<BTreeMap<String, f64>>,
    set: kata_ops::deform::ControlSet,
    mapping: Option<kata_model::Mapping>,
}

impl DeformArgs {
    fn new(
        field: Option<&Bound<'_, PyAny>>,
        controls: Option<&Bound<'_, PyAny>>,
        set: Option<&Bound<'_, PyAny>>,
        mapping: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Self> {
        Ok(Self {
            field: from_python_opt(field, "field")?,
            controls: from_python_opt(controls, "controls")?,
            set: set_value(set)?,
            mapping: from_python_opt(mapping, "mapping")?,
        })
    }

    fn request(&self) -> kata_ops::deform::Request<'_> {
        kata_ops::deform::Request {
            field: self.field.as_ref(),
            controls: self.controls.as_ref(),
            mapping: self.mapping.as_ref(),
            ..kata_ops::deform::Request::default()
        }
    }
}

#[pyfunction]
#[pyo3(signature = (template, character=None))]
fn param_spec<'py>(py: Python<'py>, template: PathBuf, character: Option<&Character>) -> PyResult<Bound<'py, PyAny>> {
    let spec = py
        .detach(move || kata_ops::param::spec(&template, character.map(|c| &c.0)))
        .map_err(|e| kata_error(&e))?;
    to_python(py, &spec)
}

fn pose_samples(poses: Option<&Bound<'_, PyAny>>) -> PyResult<Vec<kata_ops::Pose>> {
    Ok(from_python_opt(poses, "poses")?.unwrap_or_default())
}

#[pyfunction]
#[pyo3(signature = (character, layers, *, poses=None))]
fn layer_check<'py>(
    py: Python<'py>,
    character: &Character,
    layers: &Bound<'py, PyAny>,
    poses: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let layers = from_python(layers, "layers")?;
    let poses = pose_samples(poses)?;
    to_python(
        py,
        &py.detach(|| kata_ops::param::layer_check(&character.0, &layers, &poses)),
    )
}

#[pyfunction]
#[pyo3(signature = (template, params=None, *, detail=true, poses=None))]
fn param_generate<'py>(
    py: Python<'py>,
    template: PathBuf,
    params: Option<&Bound<'py, PyAny>>,
    detail: bool,
    poses: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, Edit>> {
    let poses = pose_samples(poses)?;
    let params = from_python_opt(params, "params")?.unwrap_or_default();
    let edit = py
        .detach(move || kata_ops::param::generate(&template, &params, detail, &poses))
        .map_err(|e| kata_error(&e))?;
    edited(py, edit)
}

#[pyfunction]
#[pyo3(signature = (character, template, *, detail=true, poses=None))]
fn param_fit<'py>(
    py: Python<'py>,
    character: &Character,
    template: PathBuf,
    detail: bool,
    poses: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, Edit>> {
    let poses = pose_samples(poses)?;
    let edit = py
        .detach(move || kata_ops::param::fit(&character.0, &template, detail, &poses))
        .map_err(|e| kata_error(&e))?;
    edited(py, edit)
}

#[pyfunction]
#[pyo3(signature = (character, template, params=None, *, delta=None, poses=None))]
fn param_tune<'py>(
    py: Python<'py>,
    character: &Character,
    template: PathBuf,
    params: Option<&Bound<'py, PyAny>>,
    delta: Option<&Bound<'py, PyAny>>,
    poses: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, Edit>> {
    let poses = pose_samples(poses)?;
    let params = from_python_opt(params, "params")?.unwrap_or_default();
    let delta = from_python_opt(delta, "delta")?.unwrap_or_default();
    let edit = py
        .detach(move || kata_ops::param::tune(&character.0, &template, &params, &delta, &poses))
        .map_err(|e| kata_error(&e))?;
    edited(py, edit)
}

#[pyfunction]
#[pyo3(signature = (character, template, *, poses=None))]
fn param_check<'py>(
    py: Python<'py>,
    character: &Character,
    template: PathBuf,
    poses: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let poses = pose_samples(poses)?;
    let check = py
        .detach(move || kata_ops::param::check(&character.0, &template, &poses))
        .map_err(|e| kata_error(&e))?;
    to_python(py, &check)
}

#[pyfunction]
fn soft_select<'py>(
    py: Python<'py>,
    character: &Character,
    path: &str,
    selection: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let selection = from_python(selection, "selection")?;
    let weights = py
        .detach(|| kata_ops::sculpt::soft_select(&character.0, path, &selection))
        .map_err(error)?;
    owned(py, &weights, &[weights.len()])
}

#[pyfunction]
fn sculpt_layers<'py>(py: Python<'py>, character: &Character, path: &str) -> PyResult<Bound<'py, PyAny>> {
    to_python(py, &kata_ops::sculpt::layers(&character.0, path).map_err(error)?)
}

#[pyfunction]
#[pyo3(signature = (character, path, name, brush=None, selection=None, *, scale=None, enabled=None, remove=false))]
#[allow(clippy::too_many_arguments)]
fn sculpt<'py>(
    py: Python<'py>,
    character: &Character,
    path: &str,
    name: &str,
    brush: Option<&Bound<'_, PyAny>>,
    selection: Option<&Bound<'_, PyAny>>,
    scale: Option<f32>,
    enabled: Option<bool>,
    remove: bool,
) -> PyResult<Bound<'py, Edit>> {
    let change = kata_ops::sculpt::Change {
        brush: from_python_opt(brush, "brush")?,
        selection: from_python_opt(selection, "selection")?,
        scale,
        enabled,
        remove,
    };
    let result = py
        .detach(|| kata_ops::sculpt::sculpt(&character.0, path, name, change))
        .map_err(error)?;
    edited(py, result)
}

#[pyfunction]
fn deform_controls(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    loads(py, kata_ops::deform::SET)
}

#[pyfunction]
#[pyo3(signature = (character, field=None, controls=None, displacements=None, transport=None, control_set=None, mapping=None))]
#[allow(clippy::too_many_arguments)]
fn deform<'py>(
    py: Python<'py>,
    character: &Character,
    field: Option<&Bound<'py, PyAny>>,
    controls: Option<&Bound<'py, PyAny>>,
    displacements: Option<&Bound<'py, PyAny>>,
    transport: Option<&Bound<'py, PyAny>>,
    control_set: Option<&Bound<'py, PyAny>>,
    mapping: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, Edit>> {
    let args = DeformArgs::new(field, controls, control_set, mapping)?;
    let displacements: Option<kata_ops::deform::Displacements> = displacements
        .map(|value| {
            entries(value)?
                .into_iter()
                .map(|(path, rows)| {
                    let name = format!("displacements[{path}]");
                    Ok((
                        path,
                        array::<f32>(&rows, &name, "float32", &[3])?.as_chunks().0.to_vec(),
                    ))
                })
                .collect::<PyResult<_>>()
        })
        .transpose()?;
    let transport = from_python_opt(transport, "transport")?;
    let request = kata_ops::deform::Request {
        displacements: displacements.as_ref(),
        transport,
        ..args.request()
    };
    let edit = py
        .detach(|| kata_ops::deform::deform(&character.0, &request, &args.set))
        .map_err(error)?;
    edited(py, edit)
}

#[pyfunction]
#[pyo3(signature = (character, points, field=None, controls=None, path=None, control_set=None, mapping=None))]
#[allow(clippy::too_many_arguments)]
fn deform_displace<'py>(
    py: Python<'py>,
    character: &Character,
    points: &Bound<'py, PyAny>,
    field: Option<&Bound<'py, PyAny>>,
    controls: Option<&Bound<'py, PyAny>>,
    path: Option<&str>,
    control_set: Option<&Bound<'py, PyAny>>,
    mapping: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let args = DeformArgs::new(field, controls, control_set, mapping)?;
    let points = array::<f32>(points, "points", "float32", &[3])?;
    let request = args.request();
    let moved = py
        .detach(|| kata_ops::deform::displace(&character.0, points.as_chunks().0, &request, path, &args.set))
        .map_err(error)?;
    owned(py, moved.as_flattened(), &[moved.len(), 3])
}

#[pyfunction]
#[pyo3(signature = (character, path, surface, region=None))]
fn attach<'py>(
    py: Python<'py>,
    character: &Character,
    path: &str,
    surface: &str,
    region: Option<&str>,
) -> PyResult<Bound<'py, Edit>> {
    let edit = py
        .detach(|| kata_ops::deform::attach(&character.0, path, surface, region))
        .map_err(error)?;
    edited(py, edit)
}

#[pyfunction]
fn follow<'py>(py: Python<'py>, character: &Character, path: &str, was: &Character) -> PyResult<Bound<'py, Edit>> {
    let edit = py
        .detach(|| kata_ops::deform::follow(&character.0, path, &was.0))
        .map_err(error)?;
    edited(py, edit)
}

#[pyfunction]
#[pyo3(signature = (character, path, surface, clearance, region=None))]
fn clearance<'py>(
    py: Python<'py>,
    character: &Character,
    path: &str,
    surface: &str,
    clearance: &Bound<'py, PyAny>,
    region: Option<&str>,
) -> PyResult<Bound<'py, Edit>> {
    let clearance = from_python(clearance, "clearance")?;
    let edit = py
        .detach(|| kata_ops::deform::clearance(&character.0, path, surface, &clearance, region))
        .map_err(error)?;
    edited(py, edit)
}

#[pyfunction]
fn default_video(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    loads(py, kata_ops::video::VIDEO)
}

#[pyfunction]
#[pyo3(signature=(character,path,*,settings=None))]
fn face_threshold<'py>(
    py: Python<'py>,
    character: &Character,
    path: &str,
    settings: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, Edit>> {
    let options = from_python_opt(settings, "settings")?;
    edited(
        py,
        py.detach(|| kata_ops::shading::face_threshold(&character.0, path, options))
            .map_err(error)?,
    )
}

#[pyfunction]
#[pyo3(signature=(character,path,*,widths=None))]
fn outline_normals<'py>(
    py: Python<'py>,
    character: &Character,
    path: &str,
    widths: Option<std::collections::BTreeMap<String, f32>>,
) -> PyResult<Bound<'py, Edit>> {
    edited(
        py,
        py.detach(|| kata_ops::shading::outline_normals(&character.0, path, widths))
            .map_err(error)?,
    )
}

#[pyfunction]
#[pyo3(signature=(character,path,recipe,*,size=None,backend=None,mapping=None,settings=None))]
#[allow(clippy::too_many_arguments)]
fn light_sweep<'py>(
    py: Python<'py>,
    character: &Character,
    path: &str,
    recipe: &Bound<'py, PyAny>,
    size: Option<[u32; 2]>,
    backend: Option<&str>,
    mapping: Option<&Bound<'py, PyAny>>,
    settings: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyAny>)> {
    let recipe = recipe_value(recipe)?;
    let request = kata_ops::Overrides {
        size,
        backend: backend_value(backend)?,
        mapping: from_python_opt(mapping, "mapping")?,
        ..Default::default()
    };
    let options = from_python_opt(settings, "settings")?;
    let (png, report) = py
        .detach(|| kata_ops::shading::light_sweep(&character.0, path, &recipe, request, options))
        .map_err(error)?;
    Ok((PyBytes::new(py, &png), to_python(py, &report)?))
}

#[pyfunction]
#[pyo3(signature=(character,profile,recipe,*,size=None,backend=None,mapping=None,meta=None))]
#[allow(clippy::too_many_arguments)]
fn export_preview<'py>(
    py: Python<'py>,
    character: &Character,
    profile: &str,
    recipe: &Bound<'py, PyAny>,
    size: Option<[u32; 2]>,
    backend: Option<&str>,
    mapping: Option<&Bound<'py, PyAny>>,
    meta: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyAny>)> {
    let recipe = recipe_value(recipe)?;
    let request = kata_ops::Overrides {
        size,
        backend: backend_value(backend)?,
        mapping: from_python_opt(mapping, "mapping")?,
        ..Default::default()
    };
    let meta = meta.map(dumps).transpose()?;
    let (png, report) = py
        .detach(|| kata_ops::shading::export_preview(&character.0, profile, recipe, request, meta.as_deref()))
        .map_err(error)?;
    Ok((PyBytes::new(py, &png), to_python(py, &report)?))
}

#[pyfunction]
#[pyo3(signature=(character,reference,views,*,variants=None,size=None,backend=None,mapping=None,channel=None))]
#[allow(clippy::too_many_arguments)]
fn shading_sheet<'py>(
    py: Python<'py>,
    character: &Character,
    reference: &Character,
    views: &Bound<'py, PyAny>,
    variants: Option<BTreeMap<String, Py<Character>>>,
    size: Option<[u32; 2]>,
    backend: Option<&str>,
    mapping: Option<&Bound<'py, PyAny>>,
    channel: Option<&str>,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyAny>)> {
    let recipes = from_python::<Vec<serde_json::Value>>(views, "views")?;
    let request = kata_ops::Overrides {
        size,
        backend: backend_value(backend)?,
        mapping: from_python_opt(mapping, "mapping")?,
        ..Default::default()
    };
    let variants = variants.unwrap_or_default();
    let rows = variants
        .iter()
        .map(|(name, c)| (name.as_str(), &c.get().0))
        .collect::<Vec<_>>();
    let (png, report) = py
        .detach(|| {
            kata_ops::shading::shading_sheet(
                &character.0,
                &reference.0,
                &recipes,
                &rows,
                &request,
                channel.unwrap_or("color"),
            )
        })
        .map_err(error)?;
    Ok((PyBytes::new(py, &png), to_python(py, &report)?))
}

#[pyfunction]
fn default_shading(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    to_python(py, &kata_ops::shading::default_shading().map_err(error)?)
}

#[pyfunction]
#[pyo3(signature = (manifest, source=None))]
fn load_shading<'py>(
    py: Python<'py>,
    manifest: &Bound<'py, PyAny>,
    source: Option<String>,
) -> PyResult<Bound<'py, PyAny>> {
    let program = if let Ok(path) = manifest.extract::<PathBuf>() {
        py.detach(|| kata_ops::shading::load_file(&path))
    } else {
        let manifest: serde_json::Value = from_python(manifest, "manifest")?;
        let source = source.ok_or_else(|| PyTypeError::new_err("a manifest value needs source, the WGSL text"))?;
        py.detach(|| kata_ops::Program::load(&manifest, &source).map_err(Error::from))
    }
    .map_err(error)?;
    to_python(py, &program)
}

#[pyfunction]
fn default_recipes(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    loads(py, kata_ops::RECIPES)
}

type PoseOp = fn(&kata_model::PartTree, &kata_ops::Pose, Option<&kata_model::Mapping>) -> Result<kata_ops::Edit, Error>;

fn posed<'py>(
    py: Python<'py>,
    op: PoseOp,
    character: &Character,
    pose: &Bound<'_, PyAny>,
    mapping: Option<&Bound<'_, PyAny>>,
) -> PyResult<Bound<'py, Edit>> {
    let pose: kata_ops::Pose = from_python(pose, "pose")?;
    let mapping: Option<kata_model::Mapping> = from_python_opt(mapping, "mapping")?;
    let edit = py.detach(|| op(&character.0, &pose, mapping.as_ref())).map_err(error)?;
    edited(py, edit)
}

#[pyfunction]
#[pyo3(signature = (character, pose, mapping=None))]
fn pose<'py>(
    py: Python<'py>,
    character: &Character,
    pose: &Bound<'_, PyAny>,
    mapping: Option<&Bound<'_, PyAny>>,
) -> PyResult<Bound<'py, Edit>> {
    posed(py, kata_ops::edits::pose, character, pose, mapping)
}

#[pyfunction]
#[pyo3(signature = (character, pose, mapping=None))]
fn bake_rest_pose<'py>(
    py: Python<'py>,
    character: &Character,
    pose: &Bound<'_, PyAny>,
    mapping: Option<&Bound<'_, PyAny>>,
) -> PyResult<Bound<'py, Edit>> {
    posed(py, kata_ops::edits::bake_rest_pose, character, pose, mapping)
}

#[pyfunction]
fn evaluate<'py>(py: Python<'py>, character: &Character) -> PyResult<BTreeMap<String, Bound<'py, PyAny>>> {
    let positions = py.detach(|| kata_ops::evaluate(&character.0));
    positions
        .iter()
        .map(|(path, rows)| Ok((path.to_string(), owned(py, rows.as_flattened(), &[rows.len(), 3])?)))
        .collect()
}

#[pyfunction]
fn world_matrices<'py>(py: Python<'py>, character: &Character) -> PyResult<Bound<'py, PyAny>> {
    let matrices = kata_ops::world_matrices(&character.0);
    owned(py, matrices.as_flattened().as_flattened(), &[matrices.len(), 4, 4])
}

type Triangles = (Column<[f32; 3]>, Column<[u32; 3]>);

fn triangles(positions: &Bound<'_, PyAny>, faces: &Bound<'_, PyAny>, mesh: &str) -> PyResult<Triangles> {
    Ok((
        column(positions, &format!("{mesh}_positions"), "float32")?,
        column(faces, &format!("{mesh}_faces"), "uint32")?,
    ))
}

#[pyfunction]
#[pyo3(signature = (a_positions, a_faces, b_positions=None, b_faces=None, *, touch=None))]
fn intersecting_faces<'py>(
    py: Python<'py>,
    a_positions: &Bound<'py, PyAny>,
    a_faces: &Bound<'py, PyAny>,
    b_positions: Option<&Bound<'py, PyAny>>,
    b_faces: Option<&Bound<'py, PyAny>>,
    touch: Option<f32>,
) -> PyResult<BTreeMap<&'static str, Bound<'py, PyAny>>> {
    let a = triangles(a_positions, a_faces, "a")?;
    let b = match (b_positions, b_faces) {
        (Some(positions), Some(faces)) => Some(triangles(positions, faces, "b")?),
        (None, None) => None,
        _ => {
            return Err(PyValueError::new_err(
                "give b_positions and b_faces together, or neither",
            ));
        }
    };
    let hits = py
        .detach(|| kata_ops::intersecting_faces((&a.0, &a.1), b.as_ref().map(|(p, f)| (&p[..], &f[..])), touch))
        .map_err(error)?;
    let pairs = |pairs: &[[u32; 2]]| owned(py, pairs.as_flattened(), &[pairs.len(), 2]);
    Ok(BTreeMap::from([
        ("crossing", pairs(&hits.crossing)?),
        ("touching", pairs(&hits.touching)?),
    ]))
}

#[pyfunction]
#[pyo3(signature = (character, source=None, rest=true))]
fn annotate<'py>(
    py: Python<'py>,
    character: &Character,
    source: Option<&str>,
    rest: bool,
) -> PyResult<Bound<'py, Edit>> {
    let edit = py
        .detach(|| kata_ops::edits::annotate(&character.0, source, rest))
        .map_err(error)?;
    edited(py, edit)
}

#[pyfunction]
fn sources(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    to_python(py, &kata_ops::sources())
}

#[pyfunction]
fn part_path(name: &str) -> PyResult<String> {
    kata_ops::part_path(name).map(String::from).map_err(error)
}

#[pyfunction]
fn rig_refit<'py>(py: Python<'py>, character: &Character, anchors: &Bound<'_, PyAny>) -> PyResult<Bound<'py, Edit>> {
    let anchors = from_python(anchors, "anchors")?;
    let edit = py
        .detach(|| kata_ops::edits::rig_refit(&character.0, &anchors))
        .map_err(error)?;
    edited(py, edit)
}

#[pyfunction]
fn prune_joints<'py>(py: Python<'py>, character: &Character, keep: Vec<String>) -> PyResult<Bound<'py, Edit>> {
    let edit = py
        .detach(move || kata_ops::edits::prune_joints(&character.0, &keep))
        .map_err(error)?;
    edited(py, edit)
}

#[pyfunction]
fn rename_joints<'py>(
    py: Python<'py>,
    character: &Character,
    names: BTreeMap<String, String>,
) -> PyResult<Bound<'py, Edit>> {
    let edit = py
        .detach(move || kata_ops::edits::rename_joints(&character.0, &names))
        .map_err(error)?;
    edited(py, edit)
}

#[pyfunction]
fn surface_panels<'py>(
    py: Python<'py>,
    character: &Character,
    path: &str,
    pattern: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, Edit>> {
    let raw = from_python(pattern, "pattern")?;
    let output = py
        .detach(|| kata_ops::surface::surface_panels(&character.0, path, &raw))
        .map_err(error)?;
    edited(py, output)
}

#[pyfunction]
fn surface_section<'py>(
    py: Python<'py>,
    character: &Character,
    path: &str,
    plane: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let raw = from_python(plane, "plane")?;
    let output = py
        .detach(|| kata_ops::surface::surface_section(&character.0, path, &raw))
        .map_err(error)?;
    to_python(py, &output)
}

#[pyfunction]
fn surface_review<'py>(
    py: Python<'py>,
    character: &Character,
    path: &str,
    review: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let raw = from_python(review, "review")?;
    let output = py
        .detach(|| kata_ops::surface::surface_review(&character.0, path, &raw))
        .map_err(error)?;
    to_python(py, &output)
}

#[pyfunction]
fn surface_settle<'py>(
    py: Python<'py>,
    character: &Character,
    path: &str,
    settings: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, Edit>> {
    let raw = from_python(settings, "settings")?;
    let output = py
        .detach(|| kata_ops::surface::surface_settle(&character.0, path, &raw))
        .map_err(error)?;
    edited(py, output)
}

#[pyfunction]
#[pyo3(signature = (character, path, layer=None))]
fn layer_bind<'py>(
    py: Python<'py>,
    character: &Character,
    path: &str,
    layer: Option<&Bound<'_, PyAny>>,
) -> PyResult<Bound<'py, Edit>> {
    let raw = from_python_opt(layer, "layer")?;
    let edit = py
        .detach(|| kata_ops::layer::bind(&character.0, path, raw.as_ref()))
        .map_err(error)?;
    edited(py, edit)
}

#[pyfunction]
fn hair_layout<'py>(
    py: Python<'py>,
    character: &Character,
    path: &str,
    style: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, Edit>> {
    let style: serde_json::Value = from_python(style, "style")?;
    let edit = py
        .detach(|| kata_ops::hair::layout(&character.0, path, &style))
        .map_err(error)?;
    edited(py, edit)
}

#[pyfunction]
#[pyo3(signature = (character, path, reference=None, *, mode="color", views=None, size=None, backend=None, features=None))]
#[allow(clippy::too_many_arguments)]
fn hair_review<'py>(
    py: Python<'py>,
    character: &Character,
    path: &str,
    reference: Option<&Character>,
    mode: &str,
    views: Option<Vec<Bound<'py, PyAny>>>,
    size: Option<[u32; 2]>,
    backend: Option<&str>,
    features: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyBytes>, Bound<'py, PyAny>)> {
    let args = review_args(views, None, features, None, size, backend, None)?;
    let (png, data) = py
        .detach(|| kata_ops::review::hair::review(&character.0, path, mode, &args.request(reference)))
        .map_err(error)?;
    Ok((PyBytes::new(py, &png), to_python(py, &data)?))
}

#[pyfunction]
fn hair_edit<'py>(
    py: Python<'py>,
    character: &Character,
    path: &str,
    batch: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, Edit>> {
    let batch: serde_json::Value = from_python(batch, "batch")?;
    let edit = py
        .detach(|| kata_ops::hair::edit(&character.0, path, &batch))
        .map_err(error)?;
    edited(py, edit)
}

#[pyfunction]
fn hair_cards<'py>(
    py: Python<'py>,
    character: &Character,
    path: &str,
    group: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, Edit>> {
    let group: serde_json::Value = from_python(group, "group")?;
    let edit = py
        .detach(|| kata_ops::hair_cards(&character.0, path, &group))
        .map_err(error)?;
    edited(py, edit)
}

#[pyfunction]
#[pyo3(signature = (character, skeleton, joints=None))]
fn retarget<'py>(
    py: Python<'py>,
    character: &Character,
    skeleton: &Skeleton,
    joints: Option<BTreeMap<String, String>>,
) -> PyResult<Bound<'py, Edit>> {
    let edit = py
        .detach(move || kata_ops::edits::retarget(&character.0, &skeleton.0, joints.as_ref()))
        .map_err(error)?;
    edited(py, edit)
}

#[pyfunction]
fn cloth_motion<'py>(
    py: Python<'py>,
    positions: &Bound<'py, PyAny>,
    faces: &Bound<'py, PyAny>,
    body_positions: &Bound<'py, PyAny>,
    body_faces: &Bound<'py, PyAny>,
    settings: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let (x, f) = triangles(positions, faces, "cloth")?;
    let track = py.import("numpy")?.call_method1("asarray", (body_positions,))?;
    let shape = track.getattr("shape")?.extract::<Vec<usize>>()?;
    let &[_, vertices, 3] = shape.as_slice() else {
        return Err(PyValueError::new_err("body_positions needs shape (T, B, 3)"));
    };
    let points = array::<f32>(&track, "body_positions", "float32", &[vertices, 3])?;
    let body = column(body_faces, "body_faces", "uint32")?;
    let options = from_python(settings, "settings")?;
    let (cache, report) = py
        .detach(|| kata_ops::garment::cloth_motion((&x, &f), (points.as_chunks().0, &body), vertices, &options))
        .map_err(error)?;
    Ok((
        owned(py, cache.as_flattened(), &[cache.len() / x.len(), x.len(), 3])?,
        to_python(py, &report)?,
    ))
}

#[pyfunction]
fn vertex_normals<'py>(
    py: Python<'py>,
    positions: &Bound<'py, PyAny>,
    faces: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let positions = column(positions, "positions", "float32")?;
    let faces = column(faces, "faces", "uint32")?;
    let normals = py
        .detach(|| kata_ops::vertex_normals(&positions, &faces))
        .map_err(error)?;
    owned(py, normals.as_flattened(), &[normals.len(), 3])
}

#[pyfunction]
fn weld<'py>(py: Python<'py>, part: &Part) -> PyResult<(Part, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let (mesh, remap, report) = py.detach(|| kata_ops::weld(&part.0));
    Ok((Part(mesh), owned(py, &remap, &[remap.len()])?, to_python(py, &report)?))
}

#[pyfunction]
fn boundary_loops<'py>(
    py: Python<'py>,
    positions: &Bound<'py, PyAny>,
    faces: &Bound<'py, PyAny>,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let positions = column(positions, "positions", "float32")?;
    let faces = column(faces, "faces", "uint32")?;
    let loops = py
        .detach(|| kata_ops::boundary_loops(&positions, &faces))
        .map_err(error)?;
    loops
        .iter()
        .map(|vertices| owned(py, vertices, &[vertices.len()]))
        .collect()
}

fn skin<'py>(py: Python<'py>, (joints, weights): &kata_ops::Skin) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    Ok((
        owned(py, joints.as_flattened(), &[joints.len(), 4])?,
        owned(py, weights.as_flattened(), &[weights.len(), 4])?,
    ))
}

#[pyfunction]
#[pyo3(signature = (joints, weights, limit=4))]
fn limit_weights<'py>(
    py: Python<'py>,
    joints: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
    limit: usize,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let joints = column(joints, "joints", "uint16")?;
    let weights = column(weights, "weights", "float32")?;
    skin(py, &kata_ops::limit_weights(&joints, &weights, limit).map_err(error)?)
}

#[pyfunction]
#[pyo3(signature = (dense, limit=4))]
fn pack_weights<'py>(
    py: Python<'py>,
    dense: &Bound<'py, PyAny>,
    limit: usize,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let numpy = py.import("numpy")?;
    let dense = numpy.call_method1("asarray", (dense,))?;
    let width = columns(&dense)?
        .filter(|&width| width > 0)
        .ok_or_else(|| PyValueError::new_err("dense needs shape (N, J) with J >= 1, one column per joint"))?;
    let values = array::<f32>(&dense, "dense", "float32", &[width])?;
    skin(py, &kata_ops::pack_weights(&values, width, limit).map_err(error)?)
}

#[pyfunction]
fn garment_shell<'py>(
    py: Python<'py>,
    character: &Character,
    path: &str,
    shell: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, Edit>> {
    let shell: serde_json::Value = from_python(shell, "shell")?;
    let edit = py
        .detach(|| kata_ops::garment_shell(&character.0, path, &shell))
        .map_err(error)?;
    edited(py, edit)
}

#[pyfunction]
fn garment_drape<'py>(
    py: Python<'py>,
    character: &Character,
    path: &str,
    pattern: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, Edit>> {
    let raw = from_python(pattern, "pattern")?;
    let output = py
        .detach(|| kata_ops::garment::drape(&character.0, path, &raw))
        .map_err(error)?;
    edited(py, output)
}

#[pyfunction]
fn garment_edit<'py>(
    py: Python<'py>,
    character: &Character,
    path: &str,
    edit: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, Edit>> {
    let raw = from_python(edit, "edit")?;
    let output = py
        .detach(|| kata_ops::garment::edit(&character.0, path, &raw))
        .map_err(error)?;
    edited(py, output)
}

#[pyfunction]
fn garment_review<'py>(
    py: Python<'py>,
    character: &Character,
    path: &str,
    review: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let raw = from_python(review, "review")?;
    let output = py
        .detach(|| kata_ops::garment::review(&character.0, path, &raw))
        .map_err(error)?;
    to_python(py, &output)
}

fn matrix<T: Element + Copy, const N: usize>(
    py: Python<'_>,
    rows: impl Iterator<Item = [T; N]>,
) -> PyResult<Bound<'_, PyAny>> {
    let values: Vec<_> = rows.collect();
    owned(py, values.as_flattened(), &[values.len(), N])
}

fn vector<T: Element + Copy>(py: Python<'_>, values: impl Iterator<Item = T>) -> PyResult<Bound<'_, PyAny>> {
    let values: Vec<_> = values.collect();
    owned(py, &values, &[values.len()])
}

fn weight_columns<'py>(py: Python<'py>, rows: &[kata_ops::Weights]) -> PyResult<Bound<'py, PyDict>> {
    let result = PyDict::new(py);
    result.set_item("joints", matrix(py, rows.iter().map(|row| row.joints))?)?;
    result.set_item("weights", matrix(py, rows.iter().map(|row| row.weights))?)?;
    result.set_item("dropped", vector(py, rows.iter().map(|row| row.dropped))?)?;
    Ok(result)
}

#[pyfunction]
#[pyo3(signature=(character,path,points,region=None))]
fn closest_points<'py>(
    py: Python<'py>,
    character: &Bound<'py, PyAny>,
    path: &Bound<'py, PyAny>,
    points: &Bound<'py, PyAny>,
    region: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let points = column(points, "points", "float32")?;
    let hits = if let Ok(ch) = character.cast::<Character>() {
        let tree = &ch.get().0;
        let path = path.extract::<String>()?;
        py.detach(|| kata_ops::closest_points(tree, &path, &points, region))
    } else {
        let surface = Mesh {
            positions: column(character, "positions", "float32")?,
            indices: column(path, "faces", "uint32")?,
            ..Mesh::default()
        };
        py.detach(|| kata_ops::project_points(&surface, "surface", &points, region))
    }
    .map_err(error)?;
    let result = PyDict::new(py);
    result.set_item("point", matrix(py, hits.iter().map(|row| row.point))?)?;
    result.set_item("face", vector(py, hits.iter().map(|row| row.anchor.face))?)?;
    result.set_item(
        "barycentric",
        matrix(py, hits.iter().map(|row| row.anchor.barycentric))?,
    )?;
    result.set_item("distance", vector(py, hits.iter().map(|row| row.distance))?)?;
    result.set_item(
        "signed_distance",
        vector(py, hits.iter().map(|row| row.signed_distance.unwrap_or(f32::NAN)))?,
    )?;
    Ok(result)
}

#[pyfunction]
#[pyo3(signature=(character,path,points,region=None))]
fn transfer_weights<'py>(
    py: Python<'py>,
    character: &Character,
    path: &str,
    points: &Bound<'py, PyAny>,
    region: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let points = column(points, "points", "float32")?;
    let results = py
        .detach(|| kata_ops::transfer_weights(&character.0, path, &points, region))
        .map_err(error)?;
    weight_columns(py, &results)
}

#[pyfunction]
fn profile<'py>(py: Python<'py>, value: &Bound<'py, PyAny>, count: usize) -> PyResult<Bound<'py, PyAny>> {
    let values = kata_ops::profile(&from_python(value, "value")?, count).map_err(error)?;
    owned(py, &values, &[count])
}

#[pyfunction]
fn strip(rows: &Bound<'_, PyAny>, v: &Bound<'_, PyAny>) -> PyResult<Part> {
    let v = array(v, "v", "float32", &[])?;
    let points: Vec<_> = from_python(rows, "rows")?;
    kata_ops::strip(&points, &v).map(Part).map_err(error)
}

#[pyfunction]
fn append_chains<'py>(
    py: Python<'py>,
    character: &Character,
    parent: &str,
    chains: &Bound<'_, PyAny>,
) -> PyResult<Bound<'py, Edit>> {
    let chains: Vec<_> = from_python(chains, "chains")?;
    edited(
        py,
        kata_ops::edits::append_chains(&character.0, parent, &chains).map_err(error)?,
    )
}

#[pyfunction]
fn merge_weights<'py>(
    py: Python<'py>,
    joints: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let joints = column(joints, "joints", "uint16")?;
    let weights = column(weights, "weights", "float32")?;
    skin(py, &kata_ops::merge_weights(&joints, &weights).map_err(error)?)
}

#[pyfunction]
#[pyo3(signature=(joints, weights, limit=4))]
fn blend_weights<'py>(
    py: Python<'py>,
    joints: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
    limit: usize,
) -> PyResult<Bound<'py, PyDict>> {
    let joints: Vec<Vec<u16>> = joints.extract()?;
    let weights: Vec<Vec<f32>> = weights.extract()?;
    let result = py
        .detach(|| kata_ops::blend_weights(&joints, &weights, limit))
        .map_err(error)?;
    weight_columns(py, &result)
}

#[pyfunction]
fn default_poses(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    loads(py, kata_ops::DEFAULT_POSES)
}

#[pyfunction]
fn default_standard(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    loads(py, kata_ops::STANDARD)
}

#[pyfunction]
#[pyo3(signature = (character, profile, *, mapping=None))]
fn conform<'py>(
    py: Python<'py>,
    character: &Character,
    profile: &str,
    mapping: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let mapping: Option<kata_model::Mapping> = from_python_opt(mapping, "mapping")?;
    let report = py
        .detach(|| kata_ops::conform(&character.0, profile, mapping.as_ref()))
        .map_err(error)?;
    to_python(py, &report)
}

#[pyfunction]
fn default_thresholds(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    loads(py, kata_ops::THRESHOLDS)
}

#[pyfunction]
#[pyo3(signature = (kind=None, *, index=None))]
fn resources<'py>(py: Python<'py>, kind: Option<&str>, index: Option<PathBuf>) -> PyResult<Bound<'py, PyAny>> {
    let kind = kind.map(str::to_owned);
    let listed = py
        .detach(move || kata_ops::resources(kind.as_deref(), index.as_deref()))
        .map_err(|e| kata_error(&e))?;
    to_python(py, &listed)
}

#[pyfunction]
#[pyo3(signature = (name=None))]
fn spec<'py>(py: Python<'py>, name: Option<&str>) -> PyResult<Bound<'py, PyAny>> {
    to_python(py, &kata_ops::spec(name).map_err(error)?)
}

#[pymodule]
#[pyo3(name = "_kata")]
fn native(module: &Bound<'_, PyModule>) -> PyResult<()> {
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
    functions(module)
}

fn functions(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(append_chains, module)?)?;
    module.add_function(wrap_pyfunction!(blend_weights, module)?)?;
    module.add_function(wrap_pyfunction!(merge_weights, module)?)?;
    module.add_function(wrap_pyfunction!(profile, module)?)?;
    module.add_function(wrap_pyfunction!(strip, module)?)?;
    module.add_function(wrap_pyfunction!(closest_points, module)?)?;
    module.add_function(wrap_pyfunction!(garment_shell, module)?)?;
    module.add_function(wrap_pyfunction!(surface_panels, module)?)?;
    module.add_function(wrap_pyfunction!(surface_section, module)?)?;
    module.add_function(wrap_pyfunction!(surface_review, module)?)?;
    module.add_function(wrap_pyfunction!(garment_drape, module)?)?;
    module.add_function(wrap_pyfunction!(garment_edit, module)?)?;
    module.add_function(wrap_pyfunction!(garment_review, module)?)?;
    module.add_function(wrap_pyfunction!(surface_settle, module)?)?;
    module.add_function(wrap_pyfunction!(layer_bind, module)?)?;
    module.add_function(wrap_pyfunction!(hair_layout, module)?)?;
    module.add_function(wrap_pyfunction!(hair_edit, module)?)?;
    module.add_function(wrap_pyfunction!(hair_review, module)?)?;
    module.add_function(wrap_pyfunction!(hair_cards, module)?)?;
    module.add_function(wrap_pyfunction!(transfer_weights, module)?)?;
    module.add_function(wrap_pyfunction!(range_guide, module)?)?;
    module.add_function(wrap_pyfunction!(expression_bind, module)?)?;
    module.add_function(wrap_pyfunction!(expression_check, module)?)?;
    module.add_function(wrap_pyfunction!(feature_recipe, module)?)?;
    module.add_function(wrap_pyfunction!(face_rig, module)?)?;
    module.add_function(wrap_pyfunction!(face_measure, module)?)?;
    module.add_function(wrap_pyfunction!(face_sheet, module)?)?;
    module.add_function(wrap_pyfunction!(face_compare, module)?)?;
    module.add_function(wrap_pyfunction!(layer_check, module)?)?;
    module.add_function(wrap_pyfunction!(param_check, module)?)?;
    module.add_function(wrap_pyfunction!(param_fit, module)?)?;
    module.add_function(wrap_pyfunction!(param_generate, module)?)?;
    module.add_function(wrap_pyfunction!(param_spec, module)?)?;
    module.add_function(wrap_pyfunction!(param_tune, module)?)?;
    module.add_function(wrap_pyfunction!(soft_select, module)?)?;
    module.add_function(wrap_pyfunction!(sculpt_layers, module)?)?;
    module.add_function(wrap_pyfunction!(sculpt, module)?)?;
    module.add_function(wrap_pyfunction!(deform, module)?)?;
    module.add_function(wrap_pyfunction!(deform_displace, module)?)?;
    module.add_function(wrap_pyfunction!(deform_controls, module)?)?;
    module.add_function(wrap_pyfunction!(resources, module)?)?;
    module.add_function(wrap_pyfunction!(attach, module)?)?;
    module.add_function(wrap_pyfunction!(follow, module)?)?;
    module.add_function(wrap_pyfunction!(clearance, module)?)?;
    module.add_function(wrap_pyfunction!(anatomy, module)?)?;
    module.add_function(wrap_pyfunction!(anatomy_standard, module)?)?;
    module.add_function(wrap_pyfunction!(anatomy_overlay, module)?)?;
    module.add_function(wrap_pyfunction!(review_depth, module)?)?;
    module.add_function(wrap_pyfunction!(review_overlay, module)?)?;
    module.add_function(wrap_pyfunction!(review_metrics, module)?)?;
    module.add_function(wrap_pyfunction!(triage, module)?)?;
    module.add_function(wrap_pyfunction!(review_relief, module)?)?;
    module.add_function(wrap_pyfunction!(review, module)?)?;
    module.add_function(wrap_pyfunction!(review_exposure, module)?)?;
    module.add_function(wrap_pyfunction!(review_turnaround, module)?)?;
    module.add_class::<Render>()?;
    module.add_function(wrap_pyfunction!(load, module)?)?;
    module.add_function(wrap_pyfunction!(diff, module)?)?;
    module.add_function(wrap_pyfunction!(verify, module)?)?;
    module.add_function(wrap_pyfunction!(export, module)?)?;
    module.add_function(wrap_pyfunction!(spec, module)?)?;
    module.add_function(wrap_pyfunction!(check, module)?)?;
    module.add_function(wrap_pyfunction!(default_poses, module)?)?;
    module.add_function(wrap_pyfunction!(default_thresholds, module)?)?;
    module.add_function(wrap_pyfunction!(default_standard, module)?)?;
    module.add_function(wrap_pyfunction!(conform, module)?)?;
    module.add_function(wrap_pyfunction!(pose, module)?)?;
    module.add_function(wrap_pyfunction!(bake_rest_pose, module)?)?;
    module.add_function(wrap_pyfunction!(render, module)?)?;
    module.add_function(wrap_pyfunction!(pick, module)?)?;
    module.add_function(wrap_pyfunction!(render_video, module)?)?;
    module.add_function(wrap_pyfunction!(review_head, module)?)?;
    module.add_function(wrap_pyfunction!(default_recipes, module)?)?;
    module.add_function(wrap_pyfunction!(default_shading, module)?)?;
    module.add_function(wrap_pyfunction!(export_preview, module)?)?;
    module.add_function(wrap_pyfunction!(shading_sheet, module)?)?;
    module.add_function(wrap_pyfunction!(face_threshold, module)?)?;
    module.add_function(wrap_pyfunction!(outline_normals, module)?)?;
    module.add_function(wrap_pyfunction!(light_sweep, module)?)?;
    module.add_function(wrap_pyfunction!(load_shading, module)?)?;
    module.add_function(wrap_pyfunction!(default_video, module)?)?;
    module.add_function(wrap_pyfunction!(evaluate, module)?)?;
    module.add_function(wrap_pyfunction!(world_matrices, module)?)?;
    module.add_function(wrap_pyfunction!(intersecting_faces, module)?)?;
    module.add_function(wrap_pyfunction!(part_path, module)?)?;
    module.add_function(wrap_pyfunction!(annotate, module)?)?;
    module.add_function(wrap_pyfunction!(sources, module)?)?;
    module.add_function(wrap_pyfunction!(rig_refit, module)?)?;
    module.add_function(wrap_pyfunction!(prune_joints, module)?)?;
    module.add_function(wrap_pyfunction!(rename_joints, module)?)?;
    module.add_function(wrap_pyfunction!(retarget, module)?)?;
    module.add_function(wrap_pyfunction!(cloth_motion, module)?)?;
    module.add_function(wrap_pyfunction!(vertex_normals, module)?)?;
    module.add_function(wrap_pyfunction!(weld, module)?)?;
    module.add_function(wrap_pyfunction!(boundary_loops, module)?)?;
    module.add_function(wrap_pyfunction!(limit_weights, module)?)?;
    module.add_function(wrap_pyfunction!(pack_weights, module)?)?;
    Ok(())
}
