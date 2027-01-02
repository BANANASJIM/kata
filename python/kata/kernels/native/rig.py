from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from kata import _kata
from kata.kernels.native.conversion import Mesh, _mesh, _optional_skeleton, _part, _rig, _skeleton

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    from numpy.typing import ArrayLike, NDArray


def world_matrices(rig: Mapping[str, Any]) -> NDArray[np.float32]:
    return np.asarray(_kata.kernel_world(_optional_skeleton(rig)), np.float32).reshape(-1, 4, 4)


def joint_frames(
    rig: Mapping[str, Any] | None,
    joints: Mapping[str, Any] | None,
    transforms: Mapping[str, Any],
    targets: Sequence[Any],
) -> dict[str, Any]:
    return _kata.kernel_frames(_optional_skeleton(rig), joints, transforms, targets)


def coupling(rig: Mapping[str, Any], rules: Mapping[str, Any], controls: Mapping[str, Any]) -> dict[str, Any]:
    return _kata.kernel_coupling(_optional_skeleton(rig), rules, controls)


def append_chains(rig: Mapping[str, Any] | None, parent: int | None, chains: Sequence[Any]) -> dict[str, Any]:
    return _rig(_kata.kernel_chains(_optional_skeleton(rig), parent, chains))


def cluster_chains(  # noqa: PLR0913
    positions: ArrayLike,
    widths: Sequence[float],
    edges: ArrayLike,
    rig: Mapping[str, Any],
    parent: str,
    *,
    count: int,
    joints_per_chain: int,
    name: str,
    symmetry_axis: str | None,
    start: float,
    structures: Sequence[int] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    skeleton, chains = _kata.kernel_cluster_chains(
        positions,
        widths,
        edges,
        _skeleton(rig),
        parent,
        count,
        joints_per_chain=joints_per_chain,
        name=name,
        symmetry_axis=symmetry_axis,
        start=start,
        structures=structures,
    )
    return _rig(skeleton), chains


def sheet_chains(  # noqa: PLR0913
    positions: ArrayLike,
    corner_points: ArrayLike,
    face_sizes: ArrayLike,
    rig: Mapping[str, Any],
    parent: str,
    *,
    chains: int = 8,
    bones_per_chain: int = 4,
    prefix: str = "spring.sheet",
    mirror: bool = True,
    symmetry_axis: str = "x",
    start: float = 0.0,
    root_vertices: Sequence[int] | None = None,
) -> tuple[dict[str, Any], list[dict[str, Any]], dict[str, Any]]:
    skeleton, chain_rows, meta = _kata.kernel_sheet_chains(
        positions,
        corner_points,
        face_sizes,
        _skeleton(rig),
        parent,
        chains=chains,
        bones_per_chain=bones_per_chain,
        prefix=prefix,
        mirror=mirror,
        symmetry_axis=symmetry_axis,
        start=start,
        root_vertices=root_vertices,
    )
    return _rig(skeleton), chain_rows, meta


def fit_colliders(  # noqa: PLR0913
    positions: ArrayLike,
    rig: Mapping[str, Any],
    joint_subsets: Mapping[str, Sequence[int]],
    *,
    kind: str = "auto",
    margin_m: float = 0.005,
    max_colliders_per_joint: int = 1,
    capsule_aspect: float = 1.35,
    groups: Mapping[str, Sequence[str]] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    return _kata.kernel_fit_colliders(
        positions,
        _skeleton(rig),
        joint_subsets,
        kind=kind,
        margin_m=margin_m,
        max_colliders_per_joint=max_colliders_per_joint,
        capsule_aspect=capsule_aspect,
        groups=groups,
    )


def bind_chains(  # noqa: PLR0913
    positions: ArrayLike,
    corner_points: ArrayLike,
    face_sizes: ArrayLike,
    rig: Mapping[str, Any],
    *,
    chains: Sequence[Sequence[str]],
    root_joint: str,
    falloff_m: float = 0.04,
    root_blend_m: float = 0.03,
    smooth_iters: int = 2,
    max_influences: int = 4,
    mask_weights: ArrayLike | None = None,
    existing_joints: ArrayLike | None = None,
    existing_weights: ArrayLike | None = None,
    point_groups: ArrayLike | None = None,
    chain_groups: Sequence[Sequence[int]] | None = None,
    metric: str = "euclidean",
    cut: Sequence[bool] | None = None,
    rings: ArrayLike | None = None,
) -> tuple[NDArray[np.uint16], NDArray[np.float32], dict[str, Any]]:
    return _kata.kernel_bind_chains(
        positions,
        corner_points,
        face_sizes,
        _skeleton(rig),
        chains,
        root_joint,
        falloff_m=falloff_m,
        root_blend_m=root_blend_m,
        smooth_iters=smooth_iters,
        max_influences=max_influences,
        mask_weights=mask_weights,
        existing_joints=existing_joints,
        existing_weights=existing_weights,
        point_groups=point_groups,
        chain_groups=chain_groups,
        metric=metric,
        cut=cut,
        rings=rings,
    )


def prune(rig: Mapping[str, Any], keep: Sequence[str]) -> dict[str, Any]:
    return _rig(_kata.kernel_prune(_optional_skeleton(rig), keep))


def refit(rig: Mapping[str, Any], shifts: ArrayLike) -> dict[str, Any]:
    return _rig(_kata.kernel_refit(_optional_skeleton(rig), np.asarray(shifts, dtype=np.float32).tolist()))


def retarget(
    point: Mapping[str, Any],
    source: Mapping[str, Any],
    target: Mapping[str, Any],
    names: Sequence[str],
    joints: Mapping[str, str] | None,
) -> dict[str, Any]:
    indices, weights = _kata.kernel_retarget(
        _optional_skeleton(source), _optional_skeleton(target), names, joints, point["skin_joint"], point["skin_weight"]
    )
    return {"skin_joint": indices, "skin_weight": weights}


def pose_skeleton(  # noqa: PLR0913
    rig: Mapping[str, Any],
    turns: Mapping[str, Any],
    transforms: Mapping[str, Any] | None,
    targets: Sequence[Any] | None,
    drivers: Mapping[str, Any],
    *,
    bake: bool,
    space: str = "model",
) -> dict[str, Any]:
    return _rig(_kata.kernel_pose(_optional_skeleton(rig), turns, transforms, targets, drivers, bake, space))


def carriers(rig: Mapping[str, Any], drivers: Mapping[str, Any]) -> dict[int, list[tuple[int, float]]]:
    """The joints that can be turned which stand for each driven one, with shares that sum to one."""
    return _kata.kernel_carriers(_optional_skeleton(rig), drivers)


def measure_rest(mesh: Mesh) -> dict[str, Any]:
    return _kata.kernel_measure_rest(_part(mesh))


def structure_align(
    skin: Mesh, layout: Mapping[str, Any], joints: Mapping[str, Any], meshes: Mapping[str, Mesh]
) -> tuple[dict[str, Mesh], dict[str, Any]]:
    moved, report = _kata.kernel_structure_align(_part(skin), layout, joints, {k: _part(v) for k, v in meshes.items()})
    return {k: _mesh(v) for k, v in moved.items()}, report


def body_proportion(
    layout: Mapping[str, Any],
    controls: Mapping[str, Any],
    meshes: Mapping[str, Mesh],
    skeleton: Mapping[str, Any] | None,
    *,
    respect_stiffness: bool = True,
) -> tuple[dict[str, Mesh], dict[str, Any], dict[str, Any]]:
    moved, rig, report = _kata.kernel_body_proportion(
        layout,
        controls,
        {k: _part(v) for k, v in meshes.items()},
        None if skeleton is None else _skeleton(skeleton),
        respect_stiffness=respect_stiffness,
    )
    joint = {} if rig is None else {"translation": rig.translations, "inverse_bind": rig.inverse_binds}
    return {k: _mesh(v) for k, v in moved.items()}, joint, report


def expression_bind(
    mesh: Mesh, iterations: int, controls: Mapping[str, Any]
) -> tuple[dict[str, NDArray[np.float32]], dict[str, float]]:
    return _kata.kernel_expression_bind(_part(mesh), iterations, controls)


def reversals(mesh: Mesh, positions: ArrayLike) -> list[tuple[int, float]]:
    return _kata.kernel_reversals(_part(mesh), _part({**mesh, "positions": positions}))


def pose_skin(mesh: Mesh, matrices: ArrayLike, morphs: Mapping[str, float], *, bake: bool) -> dict[str, Any]:
    return _mesh(_kata.kernel_pose_skin(_part(mesh), matrices, dict(morphs), bake))


def closest_points(  # noqa: PLR0913
    mesh: Mesh,
    points: ArrayLike,
    faces: ArrayLike,
    *,
    normals: ArrayLike | None = None,
    max_angle_deg: float | None = None,
    max_distance_m: float | None = None,
) -> dict[str, NDArray[Any]]:
    return _kata.kernel_closest_points(
        _part(mesh), points, faces, normals=normals, max_angle_deg=max_angle_deg, max_distance_m=max_distance_m
    )


def transfer_weights(mesh: Mesh, points: ArrayLike, faces: ArrayLike, limit: int) -> dict[str, Any]:
    return _kata.kernel_transfer_weights(_part(mesh), points, faces, limit)


def transfer_weights_robust(  # noqa: PLR0913
    mesh: Mesh,
    target_positions: ArrayLike,
    target_triangles: ArrayLike,
    source_faces: ArrayLike,
    limit: int,
    *,
    max_distance_ratio: float = 0.05,
    max_normal_angle_deg: float = 30.0,
) -> dict[str, Any]:
    return _kata.kernel_transfer_weights_robust(
        _part(mesh),
        target_positions,
        target_triangles,
        source_faces,
        limit,
        max_distance_ratio=max_distance_ratio,
        max_normal_angle_deg=max_normal_angle_deg,
    )


def skin_seams(
    positions: ArrayLike,
    topology: tuple[ArrayLike, ArrayLike],
    skin: tuple[ArrayLike, ArrayLike],
    cut: Sequence[bool] | None,
) -> tuple[NDArray[np.uint32], list[tuple[int, float]]]:
    return _kata.kernel_skin_seams(positions, *topology, *skin, cut)


def skin_compress(mesh: Mesh, limit: int, *, min_weight: float, cut: Sequence[bool] | None) -> dict[str, Any]:
    return _kata.kernel_skin_compress(_part(mesh), limit, min_weight, cut)


def skin_fit(mesh: Mesh, frames: Sequence[Any], settings: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    part, report = _kata.kernel_skin_fit(_part(mesh), frames, settings)
    return _mesh(part), report


def fit_bone_transforms(  # noqa: PLR0913
    rest_positions: ArrayLike,
    triangles: ArrayLike,
    *,
    frame_positions: ArrayLike,
    init_matrices: ArrayLike,
    skin_joints: ArrayLike,
    skin_weights: ArrayLike,
    lock_m: ArrayLike,
    lock_w: ArrayLike,
    settings: Mapping[str, Any],
) -> dict[str, Any]:
    return _kata.kernel_fit_bone_transforms(
        rest_positions,
        triangles,
        frame_positions,
        init_matrices,
        skin_joints,
        skin_weights,
        lock_m,
        lock_w,
        settings,
    )


def skin_correctives(
    mesh: Mesh,
    matrices: ArrayLike,
    positions: ArrayLike,
    mask: ArrayLike | None,
    base_morphs: Mapping[str, float] | None = None,
) -> NDArray[np.float32]:
    return _kata.kernel_skin_correctives(_part(mesh), matrices, positions, mask, base_morphs)


def skin_report(mesh: Mesh, positions: ArrayLike, reference: ArrayLike, faces: ArrayLike) -> dict[str, Any]:
    return _kata.kernel_skin_report(_part(mesh), positions, reference, faces)


def muscle_profile(mesh: Mesh, profile: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    part, report = _kata.kernel_muscle_profile(_part(mesh), profile)
    return _mesh(part), report


def muscle_shape(mesh: Mesh, shape: Mapping[str, Any]) -> tuple[dict[str, Any], dict[str, Any]]:
    part, report = _kata.kernel_muscle_shape(_part(mesh), shape)
    return _mesh(part), report
