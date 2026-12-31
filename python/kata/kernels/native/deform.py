from __future__ import annotations

from typing import TYPE_CHECKING, Any

from kata import _kata
from kata.kernels.native.conversion import Mesh, _mesh, _part, _rig, _skeleton

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import numpy as np
    from numpy.typing import ArrayLike, NDArray


def deform_apply(
    mesh: Mesh,
    terms: Sequence[Mapping[str, Any]],
    *,
    rigid_faces: ArrayLike | None = None,
    folds: Mapping[str, float] | None = None,
    gap: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply resolved field terms to a kernel mesh, returning the updated mesh and report."""
    part, report = _kata.kernel_deform_apply(_part(mesh), terms, rigid_faces=rigid_faces, folds=folds, gap=gap)
    return _mesh(part), report


def deform_residual(  # noqa: PLR0913
    current: Mesh,
    before: Mesh,
    now: Mesh,
    terms: Sequence[Mapping[str, Any]],
    *,
    rigid_faces: ArrayLike | None = None,
    folds: Mapping[str, float] | None = None,
    gap: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply only the field residual that support following did not already give."""
    part, report = _kata.kernel_deform_residual(
        _part(current), _part(before), _part(now), terms, rigid_faces=rigid_faces, folds=folds, gap=gap
    )
    return _mesh(part), report


def deform_displace(  # noqa: PLR0913
    mesh: Mesh,
    displacements: ArrayLike,
    *,
    transport: str = "surface",
    folds: Mapping[str, float] | None = None,
    gap: float | None = None,
    rotations: ArrayLike | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply per-vertex displacements to a kernel mesh with surface or vertex morph transport."""
    part, report = _kata.kernel_deform_displace(
        _part(mesh), displacements, transport=transport, folds=folds, gap=gap, rotations=rotations
    )
    return _mesh(part), report


def patch_sculpt_offsets(
    positions: ArrayLike, cols: int, external: ArrayLike, options: Mapping[str, Any], *, forward: bool
) -> tuple[NDArray[np.float32], list[list[float]]]:
    return _kata.kernel_patch_sculpt(positions, cols, external, forward, dict(options))


def deform_points(
    points: ArrayLike,
    terms: Sequence[Mapping[str, Any]],
    *,
    mesh: Mesh | None = None,
    rigid_faces: ArrayLike | None = None,
) -> NDArray[np.float32]:
    """Evaluate where free or mesh-bound points move under resolved field terms."""
    return _kata.kernel_deform_points(
        points, terms, mesh=None if mesh is None else _part(mesh), rigid_faces=rigid_faces
    )


def deform_skeleton(
    rig: Mapping[str, Any],
    pairs: Sequence[tuple[Mesh, Mesh]],
    *,
    joints: Sequence[str] | None = None,
    tolerance: float = 1e-5,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Move skeleton joints to follow skinned mesh changes and update inverse bind matrices."""
    moved, report = _kata.kernel_deform_skeleton(
        _skeleton(rig), [(_part(a), _part(b)) for a, b in pairs], joints=joints, tolerance=tolerance
    )
    return _rig(moved), report


def cage_bind(  # noqa: PLR0913
    targets: ArrayLike,
    cage_rest: ArrayLike,
    *,
    method: str,
    cage_tris: ArrayLike | None = None,
    cells: ArrayLike | None = None,
    exterior: str = "rigid",
) -> tuple[dict[str, NDArray[Any]], dict[str, Any]]:
    """Compute cage binding weights for target points against a tetrahedral or surface cage."""
    return _kata.kernel_cage_bind(
        targets, cage_rest, method=method, cage_tris=cage_tris, cells=cells, exterior=exterior
    )


def cage_deform(  # noqa: PLR0913
    mesh: Mesh,
    method: str,
    binding_arrays: Mapping[str, Any],
    cage_curr: ArrayLike,
    *,
    exterior: str = "rigid",
    carry: bool = True,
    update_rest: bool = False,
    folds: Mapping[str, float] | None = None,
    gap: float | None = None,
    weights: ArrayLike | None = None,
    allow_unbound: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Deform a kernel mesh from a cage binding and current cage node positions."""
    part, report = _kata.kernel_cage_deform(
        _part(mesh),
        method,
        dict(binding_arrays),
        cage_curr,
        exterior=exterior,
        carry=carry,
        update_rest=update_rest,
        folds=folds,
        gap=gap,
        weights=weights,
        allow_unbound=allow_unbound,
    )
    return _mesh(part), report


def resolve_clearance(  # noqa: PLR0913
    mesh: Mesh,
    obstacles: Sequence[Mesh],
    *,
    clearance_m: float = 0.002,
    falloff_m: float = 0.015,
    weights: ArrayLike | None = None,
    smooth_iters: int = 3,
    max_shift_m: float | None = None,
    update_rest: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Resolve clearance of a kernel mesh against one or more obstacle meshes with smooth falloff."""
    part, report = _kata.kernel_resolve_clearance(
        _part(mesh),
        [_part(obs) for obs in obstacles],
        clearance_m=clearance_m,
        falloff_m=falloff_m,
        weights=weights,
        smooth_iters=smooth_iters,
        max_shift_m=max_shift_m,
        update_rest=update_rest,
    )
    return _mesh(part), report


def envelope_relief(  # noqa: PLR0913
    mesh: Mesh,
    groups: Sequence[tuple[Sequence[Mesh], Mapping[str, Any]]],
    *,
    max_outward_m: float | None = None,
    max_inward_m: float | None = None,
    min_clearance_m: float | None = None,
    weights: ArrayLike | None = None,
    update_rest: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Transfer smooth band-passed envelope relief from grouped obstacles onto a kernel mesh."""
    packed_groups = [([_part(obs) for obs in obs_list], dict(cfg)) for obs_list, cfg in groups]
    part, report = _kata.kernel_envelope_relief(
        _part(mesh),
        packed_groups,
        max_outward_m=max_outward_m,
        max_inward_m=max_inward_m,
        min_clearance_m=min_clearance_m,
        weights=weights,
        update_rest=update_rest,
    )
    return _mesh(part), report


def surface_conform(  # noqa: PLR0913
    mesh: Mesh,
    support: Mesh,
    *,
    contact_ids: ArrayLike | None = None,
    support_region: str | None = None,
    offsets: ArrayLike | None = None,
    falloff: str = "arap",
    falloff_m: float | None = None,
    iterations: int = 8,
    enforce_clearance: bool = True,
    transport: str = "surface",
    update_rest: bool = True,
    folds: Mapping[str, float] | None = None,
    gap: float | None = None,
    respect_stiffness: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Conform a kernel mesh onto a support surface with ARAP, Poisson, or harmonic falloff."""
    part, report = _kata.kernel_surface_conform(
        _part(mesh),
        _part(support),
        contact_ids=contact_ids,
        support_region=support_region,
        offsets=offsets,
        falloff=falloff,
        falloff_m=falloff_m,
        iterations=iterations,
        enforce_clearance=enforce_clearance,
        transport=transport,
        update_rest=update_rest,
        folds=folds,
        gap=gap,
        respect_stiffness=respect_stiffness,
    )
    return _mesh(part), report


def surface_relax(  # noqa: PLR0913
    mesh: Mesh,
    target: Mesh,
    *,
    target_region: str | None = None,
    iterations: int = 10,
    step: float = 0.4,
    mode: str = "laplacian",
    mirror: bool = False,
    max_aspect: float = 3.5,
    fixed: ArrayLike | None = None,
    slides: Sequence[Mapping[str, Any]] | None = None,
    feature_edges: ArrayLike | None = None,
    corner_angle_deg: float = 45.0,
    boundary: str = "fix",
    max_slide_m: float | None = None,
    min_normal_dot: float = 0.2,
    weights: ArrayLike | None = None,
    transport: str = "surface",
    update_rest: bool = True,
    folds: Mapping[str, float] | None = None,
    gap: float | None = None,
    respect_stiffness: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Relax a kernel mesh tangentially along a target surface with optional plane/curve/feature locks."""
    part, report = _kata.kernel_surface_relax(
        _part(mesh),
        _part(target),
        target_region=target_region,
        iterations=iterations,
        step=step,
        mode=mode,
        mirror=mirror,
        max_aspect=max_aspect,
        fixed=fixed,
        slides=slides,
        feature_edges=feature_edges,
        corner_angle_deg=corner_angle_deg,
        boundary=boundary,
        max_slide_m=max_slide_m,
        min_normal_dot=min_normal_dot,
        weights=weights,
        transport=transport,
        update_rest=update_rest,
        folds=folds,
        gap=gap,
        respect_stiffness=respect_stiffness,
    )
    return _mesh(part), report


def connect_bind(driven: Mesh, supports: Mapping[str, Mesh], spec: Mapping[str, Any]) -> dict[str, Any]:
    """Capture how `driven` sits on named supports; the result goes back to `connect_follow` as it is."""
    return _kata.kernel_connect_bind(_part(driven), {name: _part(mesh) for name, mesh in supports.items()}, spec)


def connect_follow(
    driven: Mesh,
    supports: Mapping[str, Mesh],
    binding: Mapping[str, Any],
    cover: Mapping[str, Any] | None = None,
    *,
    respect_stiffness: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """`driven` where the supports now carry it, with the morphs it inherits from them."""
    part, report = _kata.kernel_connect_follow(
        _part(driven),
        {name: _part(mesh) for name, mesh in supports.items()},
        binding,
        cover,
        respect_stiffness=respect_stiffness,
    )
    return _mesh(part), report


def contact_gap(moving: Mesh, fixed: Mesh) -> float:
    """Check default solver point and self-contact limits and return the minimum triangle gap."""
    return _kata.kernel_contact_gap(_part(moving), _part(fixed))


def soft_rest_digest(mesh: Mesh) -> str | None:
    return _kata.kernel_soft_rest_digest(_part(mesh))


def oriented_hinges(mesh: Mesh, bending_nm: float, bending_regions: Mapping[str, float]) -> list[dict[str, Any]]:
    return _kata.kernel_oriented_hinges(_part(mesh), bending_nm, bending_regions)


def soft_material(material: Mapping[str, Any]) -> None:
    _kata.kernel_soft_material(material)


def soft_solve(
    settings: Mapping[str, Any],
    meshes: Mapping[str, Mesh],
    volumes: Mapping[str, Mapping[str, Any]] | None = None,
) -> Any:
    """Quasi-static equilibrium of soft and pinned bodies in contact."""
    vol_dict = None if volumes is None else {name: dict(vol) for name, vol in volumes.items()}
    return _kata.kernel_soft_solve(dict(settings), {name: _part(mesh) for name, mesh in meshes.items()}, vol_dict)


def spring_settle(
    rig: Mapping[str, Any],
    spring_bones: Mapping[str, Any],
    spec: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Deterministic damped Verlet/PBD spring-chain settling with collider repulsion."""
    settled, report = _kata.kernel_spring_settle(_skeleton(rig), spring_bones, spec)
    return _rig(settled), report


def spring_swing(
    start: Mapping[str, Any],
    rig: Mapping[str, Any],
    spring_bones: Mapping[str, Any],
    spec: Mapping[str, Any],
) -> tuple[dict[str, Any], dict[str, Any]]:
    """The pose on the way from `start` to `rig`, with the springs swinging behind."""
    swung, report = _kata.kernel_spring_swing(_skeleton(start), _skeleton(rig), spring_bones, spec)
    return _rig(swung), report


def transfer_morphs(  # noqa: PLR0913
    source_positions: ArrayLike,
    target_positions: ArrayLike,
    triangles: ArrayLike,
    source_morphs: Sequence[ArrayLike],
    *,
    anchor_rows: ArrayLike | None = None,
    contact_pairs: ArrayLike | None = None,
    regularization: float = 1e-6,
    zero_threshold: float = 1e-7,
) -> tuple[list[NDArray[np.float32]], dict[str, Any]]:
    """Transfer same-topology morph deltas via triangle deformation gradients and Poisson solve."""
    return _kata.kernel_transfer_morphs(
        source_positions,
        target_positions,
        triangles,
        list(source_morphs),
        anchor_rows=anchor_rows,
        contact_pairs=contact_pairs,
        regularization=regularization,
        zero_threshold=zero_threshold,
    )


def rbf_warp_mesh(  # noqa: PLR0913
    mesh: Mesh,
    source_points: ArrayLike,
    target_points: ArrayLike,
    *,
    kernel: str = "thin_plate",
    smoothing: float = 0.0,
    support_radius: float | None = None,
    carry_morphs: bool = True,
    update_rest: bool = True,
    respect_stiffness: bool = True,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Warp a kernel mesh with a 3D RBF + affine spatial warp and analytical Jacobian transport."""
    part, report = _kata.kernel_rbf_warp_mesh(
        _part(mesh),
        source_points,
        target_points,
        kernel=kernel,
        smoothing=smoothing,
        support_radius=support_radius,
        carry_morphs=carry_morphs,
        update_rest=update_rest,
        respect_stiffness=respect_stiffness,
    )
    return _mesh(part), report


def rbf_warp_skeleton(  # noqa: PLR0913
    rig: Mapping[str, Any],
    source_points: ArrayLike,
    target_points: ArrayLike,
    *,
    kernel: str = "thin_plate",
    smoothing: float = 0.0,
    support_radius: float | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Warp skeleton joint positions with a 3D RBF + affine warp and update inverse bind matrices."""
    moved, report = _kata.kernel_rbf_warp_skeleton(
        _skeleton(rig),
        source_points,
        target_points,
        kernel=kernel,
        smoothing=smoothing,
        support_radius=support_radius,
    )
    return _rig(moved), report


def geodesic_weights(
    mesh: Mesh, seeds: Sequence[tuple[str, list[int]]], *, weld: bool, geodesic_band_m: float | None
) -> tuple[NDArray[np.float32], list[str]]:
    """Harmonic weights for named point rows on the unsplit surface."""
    return _kata.kernel_geodesic_weights(_part(mesh), seeds, weld=weld, geodesic_band_m=geodesic_band_m)


def ring_rotations(before: ArrayLike, after: ArrayLike, triangles: ArrayLike) -> NDArray[np.float64]:
    """How the triangles around each point turned: a rotation for each, the identity where none of them did."""
    return _kata.kernel_ring_rotations(before, after, triangles)


def dqs_deform(
    positions: ArrayLike, transforms: Sequence[Mapping[str, Any]], weights: ArrayLike, *, update_normals: bool
) -> tuple[NDArray[np.float32], NDArray[np.float32], float]:
    """Moved points, optional local rotations, and largest displacement in metres."""
    return _kata.kernel_dqs_deform(positions, transforms, weights, update_normals=update_normals)
