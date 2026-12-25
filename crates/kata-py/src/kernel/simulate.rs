use super::super::{Skeleton, to_python};
use super::{from_python, input};
use kata_model::SpringBones;
use kata_simulate::spring_settle::{self, SpringSettleSpec, SpringSwingSpec};
use pyo3::prelude::*;

#[pyfunction]
pub(super) fn kernel_spring_settle<'py>(
    py: Python<'py>,
    skeleton: &Skeleton,
    spring_bones: &Bound<'py, PyAny>,
    spec: &Bound<'py, PyAny>,
) -> PyResult<(Skeleton, Bound<'py, PyAny>)> {
    let sb: SpringBones = from_python(spring_bones, "spring_bones")?;
    let spec: SpringSettleSpec = from_python(spec, "spec")?;
    let skel = skeleton.inner.clone();
    let output = py
        .detach(|| spring_settle::settle_springs(&skel, &sb, &spec))
        .map_err(input)?;
    Ok((
        Skeleton::with_meta(output.skeleton, Some(skeleton)),
        to_python(py, &output.report)?,
    ))
}

#[pyfunction]
pub(super) fn kernel_spring_swing<'py>(
    py: Python<'py>,
    start: &Skeleton,
    skeleton: &Skeleton,
    spring_bones: &Bound<'py, PyAny>,
    spec: &Bound<'py, PyAny>,
) -> PyResult<(Skeleton, Bound<'py, PyAny>)> {
    let sb: SpringBones = from_python(spring_bones, "spring_bones")?;
    let spec: SpringSwingSpec = from_python(spec, "spec")?;
    let (first, last) = (start.inner.clone(), skeleton.inner.clone());
    let (pose, report) = py
        .detach(|| spring_settle::swing_springs(&first, &last, &sb, &spec))
        .map_err(input)?;
    Ok((Skeleton::with_meta(pose, Some(skeleton)), to_python(py, &report)?))
}
