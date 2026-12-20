use super::super::{Skeleton, owned, skin_rows, to_python};
use super::{from_python, from_python_opt, input};
use kata_kernel::{matrix, rows, world_matrices};
use pyo3::prelude::*;
use std::collections::BTreeMap;

fn rig(s: Option<&Skeleton>) -> kata_model::Skeleton {
    s.map_or_default(|v| v.inner.clone())
}

#[pyfunction]
pub(super) fn kernel_world(s: Option<&Skeleton>) -> Vec<[[f32; 4]; 4]> {
    world_matrices(&rig(s)).to_vec()
}

#[pyfunction]
pub(super) fn kernel_frames<'py>(
    py: Python<'py>,
    s: Option<&Skeleton>,
    joints: &Bound<'py, PyAny>,
    transforms: &Bound<'py, PyAny>,
    targets: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let frames = if joints.is_none() {
        kata_rig::posing::frames(&rig(s))
    } else {
        from_python(joints, "joints")?
    };
    let solution = kata_kernel::joints::solve(
        &frames,
        &from_python(transforms, "transforms")?,
        &from_python::<Vec<_>>(targets, "targets")?,
        &kata_kernel::joints::Turns::new(),
    )
    .map_err(input)?;
    to_python(py, &serde_json::json!({"joints":frames,"solution":solution}))
}

#[pyfunction]
pub(super) fn kernel_coupling<'py>(
    py: Python<'py>,
    s: Option<&Skeleton>,
    rules: &Bound<'py, PyAny>,
    controls: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let pose = kata_rig::coupling::pose(
        &rig(s),
        &from_python(rules, "couplings")?,
        &from_python(controls, "controls")?,
    )
    .map_err(input)?;
    to_python(py, &pose)
}

#[pyfunction]
pub(super) fn kernel_chains(
    s: Option<&Skeleton>,
    parent: Option<u16>,
    chains: &Bound<'_, PyAny>,
) -> PyResult<Skeleton> {
    let mut out = rig(s);
    kata_kernel::skeleton::append_chains(&mut out, parent, &from_python::<Vec<_>>(chains, "chains")?).map_err(input)?;
    Ok(Skeleton::from_model(out))
}

#[pyfunction]
pub(super) fn kernel_prune(s: Option<&Skeleton>, keep: Vec<String>) -> PyResult<Skeleton> {
    kata_rig::prune(&rig(s), &keep).map(Skeleton::from_model).map_err(input)
}

#[pyfunction]
pub(super) fn kernel_refit(s: Option<&Skeleton>, shifts: Vec<[f32; 3]>) -> PyResult<Skeleton> {
    let skeleton = rig(s);
    if shifts.len() != skeleton.names.len() {
        return Err(input("expected a shift per joint"));
    }
    Ok(Skeleton::with_meta(
        kata_kernel::field::move_joints(&skeleton, &shifts.into_iter().map(glam::Vec3::from).collect::<Vec<_>>()),
        s,
    ))
}

#[pyfunction]
pub(super) fn kernel_retarget<'py>(
    py: Python<'py>,
    source: Option<&Skeleton>,
    target: Option<&Skeleton>,
    names: Vec<String>,
    joints: &Bound<'py, PyAny>,
    indices: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let ids = skin_rows(indices, "indices", "uint16")?.ok_or_else(|| input("missing skin indices"))?;
    let weights = skin_rows(weights, "weights", "float32")?.ok_or_else(|| input("missing skin weights"))?;
    let (j, w) = kata_rig::remap(
        &rig(source),
        &rig(target),
        &names,
        from_python_opt(Some(joints), "joints")?.as_ref(),
        &ids,
        &weights,
    )
    .map_err(input)?;
    let shape = [j.len(), j.width];
    Ok((owned(py, &j.values, &shape)?, owned(py, &w.values, &shape)?))
}

#[pyfunction]
pub(super) fn kernel_pose(
    s: Option<&Skeleton>,
    turns: &Bound<'_, PyAny>,
    transforms: &Bound<'_, PyAny>,
    targets: &Bound<'_, PyAny>,
    drivers: &Bound<'_, PyAny>,
    bake: bool,
) -> PyResult<Skeleton> {
    let model = &rig(s);
    let turns: BTreeMap<String, kata_kernel::Turn> = from_python(turns, "turns")?;
    let drivers: BTreeMap<String, kata_model::driver::Driver> = from_python(drivers, "drivers")?;
    for (name, turn) in &turns {
        if model.index(name).is_none() || kata_kernel::rotation(turn).is_none() || drivers.contains_key(name) {
            return Err(input(format!("invalid or driven joint turn {name}")));
        }
    }
    let mut out = if transforms.is_none() && targets.is_none() {
        kata_kernel::turned(model, &turns)
    } else {
        kata_rig::posing::solve(
            model,
            &from_python_opt(Some(transforms), "transforms")?.unwrap_or_default(),
            &from_python_opt::<Vec<_>>(Some(targets), "targets")?.unwrap_or_default(),
        )
        .map_err(input)?
    };
    kata_kernel::driver::apply(model, &mut out, &drivers).map_err(input)?;
    if bake {
        out.inverse_binds = world_matrices(&out).iter().map(|m| rows(matrix(m).inverse())).collect();
    }
    Ok(Skeleton::with_meta(out, s))
}
