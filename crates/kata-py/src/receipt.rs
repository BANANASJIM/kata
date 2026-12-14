use pyo3::exceptions::PyKeyError;
use pyo3::prelude::*;

use super::{Diff, to_python};

/// Inspect mode, diff, scope, effects, checks, warnings, preview, next and repeat by key.
/// Only a candidate can be adopted. A review suggestion takes the candidate and original input.
#[pyclass(frozen, module = "kata")]
pub struct Receipt(pub kata_ops::Receipt);

impl Receipt {
    // Reading a preview or a check must not materialize a solver trace or the input arrays.
    fn field<'py>(&self, py: Python<'py>, key: &str) -> Option<PyResult<Bound<'py, PyAny>>> {
        let r = &self.0;
        Some(match key {
            "op" => to_python(py, &r.op),
            "mode" => to_python(py, &r.mode),
            "scope" => to_python(py, &r.scope),
            "checks" => to_python(py, &r.readings.checks),
            "effects" => to_python(py, &r.readings.effects),
            "diff" => to_python(py, &r.diff),
            "warnings" => to_python(py, &r.warnings),
            "defaults" => to_python(py, &r.defaults),
            "losses" => to_python(py, &r.losses),
            "measures" => to_python(py, &r.measures),
            "preview" => to_python(py, &r.preview),
            "repeat" => to_python(py, &r.repeat),
            "next" => to_python(py, &r.next),
            _ => to_python(py, r.extras.get(key)?),
        })
    }
}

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
        self.field(py, key)
            .unwrap_or_else(|| Ok(default.unwrap_or_else(|| py.None().into_bound(py))))
    }

    fn __getitem__<'py>(&self, py: Python<'py>, key: &str) -> PyResult<Bound<'py, PyAny>> {
        if let Some(value) = self.field(py, key) {
            return value;
        }
        let keys: Vec<String> = self
            .to_dict(py)?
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
