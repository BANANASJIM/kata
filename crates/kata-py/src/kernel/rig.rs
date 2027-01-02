use super::super::{Skeleton, array, column, owned, skin_rows, to_python};
use super::{from_python, from_python_opt, input};
use kata_kernel::{inverse_binds, world_matrices};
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

#[pyfunction(signature = (s, turns, transforms, targets, drivers, bake, space = "model"))]
pub(super) fn kernel_pose(
    s: Option<&Skeleton>,
    turns: &Bound<'_, PyAny>,
    transforms: &Bound<'_, PyAny>,
    targets: &Bound<'_, PyAny>,
    drivers: &Bound<'_, PyAny>,
    bake: bool,
    space: &str,
) -> PyResult<Skeleton> {
    let model = &rig(s);
    let turn_space = match space {
        "model" => kata_kernel::TurnSpace::Model,
        "local" => kata_kernel::TurnSpace::Local,
        other => {
            return Err(input(format!(
                "unknown turn space {other:?}; expected 'model' or 'local'"
            )));
        }
    };
    let turns: BTreeMap<String, kata_kernel::joints::Rotation> = from_python(turns, "turns")?;
    let drivers: BTreeMap<String, kata_model::driver::Driver> = from_python(drivers, "drivers")?;
    let mut rotations = BTreeMap::new();
    for (name, turn) in turns {
        if model.index(&name).is_none() || drivers.contains_key(&name) {
            return Err(input(format!("invalid or driven joint turn {name}")));
        }
        rotations.insert(name, turn.quat().map_err(input)?.as_quat());
    }
    let mut out = if transforms.is_none() && targets.is_none() {
        kata_kernel::turned_in(model, &rotations, turn_space)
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
        out.inverse_binds = inverse_binds(&out);
    }
    Ok(Skeleton::with_meta(out, s))
}

/// The undriven joints that stand for each driven one, with their shares.
#[pyfunction]
pub(super) fn kernel_carriers(
    s: Option<&Skeleton>,
    drivers: &Bound<'_, PyAny>,
) -> PyResult<BTreeMap<usize, Vec<(usize, f32)>>> {
    let drivers: BTreeMap<String, kata_model::driver::Driver> = from_python(drivers, "drivers")?;
    kata_kernel::driver::carriers(&rig(s), &drivers).map_err(input)
}

#[pyfunction(signature = (positions, widths, edges, skeleton, parent, count, *, joints_per_chain, name, symmetry_axis = None, start = 0.0, structures = None))]
#[allow(clippy::too_many_arguments)]
pub(super) fn kernel_cluster_chains<'py>(
    py: Python<'py>,
    positions: &Bound<'py, PyAny>,
    widths: Vec<f64>,
    edges: &Bound<'py, PyAny>,
    skeleton: &Skeleton,
    parent: &str,
    count: usize,
    joints_per_chain: usize,
    name: &str,
    symmetry_axis: Option<&str>,
    start: f64,
    structures: Option<Vec<i32>>,
) -> PyResult<(Skeleton, Bound<'py, PyAny>)> {
    let pts: Vec<[f32; 3]> = column::<f32, 3>(positions, "positions", "float32")?.to_vec();
    let edge_pairs: Vec<[u32; 2]> = column::<u32, 2>(edges, "edges", "uint32")?.to_vec();
    let sym = match symmetry_axis {
        None => None,
        Some(text) => {
            let mut chars = text.chars();
            match (chars.next(), chars.next()) {
                (Some(c), None) => Some(c),
                _ => return Err(input(format!("symmetry_axis must be 'x', 'y', or 'z'; got {text:?}"))),
            }
        }
    };
    let skel = skeleton.inner.clone();
    let parent_name = parent.to_owned();
    let chain_name = name.to_owned();
    let result = py
        .detach(|| {
            kata_rig::chains::cluster_chains(
                &pts,
                &widths,
                &edge_pairs,
                &skel,
                &parent_name,
                count,
                joints_per_chain,
                &chain_name,
                sym,
                start,
                structures.as_deref(),
            )
        })
        .map_err(input)?;
    Ok((Skeleton::from_model(result.skeleton), to_python(py, &result.chains)?))
}

#[pyfunction(signature = (positions, corner_points, face_sizes, skeleton, parent, *, chains = 8, bones_per_chain = 4, prefix = "spring.sheet", mirror = true, symmetry_axis = "x", start = 0.0, root_vertices = None))]
#[allow(clippy::too_many_arguments)]
pub(super) fn kernel_sheet_chains<'py>(
    py: Python<'py>,
    positions: &Bound<'py, PyAny>,
    corner_points: &Bound<'py, PyAny>,
    face_sizes: &Bound<'py, PyAny>,
    skeleton: &Skeleton,
    parent: &str,
    chains: usize,
    bones_per_chain: usize,
    prefix: &str,
    mirror: bool,
    symmetry_axis: &str,
    start: f64,
    root_vertices: Option<Vec<usize>>,
) -> PyResult<(Skeleton, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let pts: Vec<[f32; 3]> = column::<f32, 3>(positions, "positions", "float32")?.to_vec();
    let corners: Vec<u32> = array::<u32>(corner_points, "corner_points", "uint32", &[])?;
    let sizes: Vec<u32> = array::<u32>(face_sizes, "face_sizes", "uint32", &[])?;
    let mut chars = symmetry_axis.chars();
    let (Some(sym), None) = (chars.next(), chars.next()) else {
        return Err(input(format!(
            "symmetry_axis must be 'x', 'y', or 'z'; got {symmetry_axis:?}"
        )));
    };
    let skel = skeleton.inner.clone();
    let parent_name = parent.to_owned();
    let prefix_name = prefix.to_owned();
    let result = py
        .detach(|| {
            let spec = kata_rig::sheet_chains::SheetChainSpec {
                parent: &parent_name,
                chains,
                bones_per_chain,
                prefix: &prefix_name,
                mirror,
                symmetry_axis: sym,
                start,
                root_vertices: root_vertices.as_deref(),
            };
            kata_rig::sheet_chains::sheet_chains(&pts, &corners, &sizes, &skel, &spec)
        })
        .map_err(input)?;
    let meta = serde_json::json!({
        "symmetric": result.symmetric,
        "slit_count": result.slit_count,
        "root_vertex_count": result.root_vertex_count,
    });
    Ok((
        Skeleton::from_model(result.skeleton),
        to_python(py, &result.chains)?,
        to_python(py, &meta)?,
    ))
}

#[pyfunction(signature = (positions, skeleton, joint_subsets, *, kind = "auto", margin_m = 0.005, max_colliders_per_joint = 1, capsule_aspect = 1.35, groups = None))]
#[allow(clippy::too_many_arguments)]
pub(super) fn kernel_fit_colliders<'py>(
    py: Python<'py>,
    positions: &Bound<'py, PyAny>,
    skeleton: &Skeleton,
    joint_subsets: &Bound<'py, PyAny>,
    kind: &str,
    margin_m: f64,
    max_colliders_per_joint: usize,
    capsule_aspect: f64,
    groups: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let pts: Vec<[f32; 3]> = column::<f32, 3>(positions, "positions", "float32")?.to_vec();
    let subsets: BTreeMap<String, Vec<usize>> = from_python(joint_subsets, "joint_subsets")?;
    let fit_kind = kata_rig::colliders::FitKind::parse(kind).map_err(input)?;
    let parsed_groups: Option<BTreeMap<String, Vec<String>>> = from_python_opt(groups, "groups")?;
    let skel = skeleton.inner.clone();

    let output = py
        .detach(|| {
            kata_rig::colliders::fit_colliders(
                &pts,
                &skel,
                &subsets,
                fit_kind,
                margin_m,
                max_colliders_per_joint,
                capsule_aspect,
                parsed_groups.as_ref(),
            )
        })
        .map_err(input)?;

    let per_collider: BTreeMap<String, serde_json::Value> = output
        .per_collider
        .into_iter()
        .map(|(k, st)| {
            (
                k,
                serde_json::json!({
                    "joint": st.joint,
                    "kind": st.kind,
                    "points": st.points,
                    "radius_m": st.radius_m,
                    "length_m": st.length_m,
                    "max_slack_m": st.max_slack_m,
                }),
            )
        })
        .collect();
    let report = serde_json::json!({
        "collider_count": output.spring_bones.colliders.len(),
        "sphere_count": output.sphere_count,
        "capsule_count": output.capsule_count,
        "joints_fitted": output.joints_fitted,
        "per_collider": per_collider,
        "warnings": output.warnings,
    });
    Ok((to_python(py, &output.spring_bones)?, to_python(py, &report)?))
}
