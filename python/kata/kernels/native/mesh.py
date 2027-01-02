from __future__ import annotations

from typing import TYPE_CHECKING, Any

from kata import _kata
from kata.kernels.native.conversion import Mesh, _mesh, _part

if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence

    import numpy as np
    from numpy.typing import ArrayLike, NDArray


def vertex_normals(positions: ArrayLike, triangles: ArrayLike) -> NDArray[np.float32]:
    """Smooth unit vertex normals (meshoptimizer), averaged across equal-position seams."""
    return _kata.kernel_vertex_normals(positions, triangles)


def position_remap(positions: ArrayLike) -> NDArray[np.uint32]:
    """Index of the first vertex with the same position as each vertex."""
    return _kata.kernel_position_remap(positions)


def fair(  # noqa: PLR0913
    positions: ArrayLike,
    triangles: ArrayLike,
    weights: ArrayLike,
    *,
    radius_m: float = 0.0,
    mode: str = "cotangent",
    relax: float = 0.5,
    polygon_sizes: ArrayLike | None = None,
    preserve_volume: float = 0.6,
    iterations: int = 1,
    fix_boundary: bool = True,
) -> tuple[NDArray[np.float32], dict[str, Any]]:
    """Volume-preserving local mesh fairing or uniform 1-ring relaxation returning `(deltas, stats)`."""
    return _kata.kernel_fair(
        positions,
        triangles,
        weights,
        radius_m=radius_m,
        mode=mode,
        relax=relax,
        polygon_sizes=polygon_sizes,
        preserve_volume=preserve_volume,
        iterations=iterations,
        fix_boundary=fix_boundary,
    )


def flip_caps(
    positions: ArrayLike,
    triangles: ArrayLike,
    *,
    point_ids: ArrayLike | None = None,
    face_ids: ArrayLike | None = None,
) -> tuple[NDArray[np.uint32], dict[str, Any]]:
    """Open three-face interior caps by edge flips; returns updated triangles and raw flip report."""
    return _kata.kernel_flip_caps(positions, triangles, point_ids=point_ids, face_ids=face_ids)


def boundary_loops(positions: ArrayLike, triangles: ArrayLike) -> list[NDArray[np.uint32]]:
    """Closed loops of single-face edges after merging equal positions."""
    return _kata.kernel_boundary_loops(positions, triangles)


def intersecting_faces(
    a_positions: ArrayLike,
    a_triangles: ArrayLike,
    b_positions: ArrayLike | None = None,
    b_triangles: ArrayLike | None = None,
    *,
    touch: float | None = None,
) -> dict[str, NDArray[np.uint32]]:
    """Pairs of crossing and touching triangles within one mesh or between two meshes."""
    return _kata.kernel_intersecting_faces(a_positions, a_triangles, b_positions, b_triangles, touch=touch)


def intersecting_pairs(
    meshes: Sequence[tuple[ArrayLike, ArrayLike]],
    pairs: Sequence[tuple[int, int]],
    *,
    touch: float | None = None,
) -> list[tuple[int, int, dict[str, NDArray[np.uint32]]]]:
    """Batched crossing/touching triangle queries with reused BVHs and parallel pair evaluation."""
    return _kata.kernel_intersecting_pairs(meshes, pairs, touch=touch)


def intersecting_pairs_detailed(
    meshes: Sequence[tuple[ArrayLike, ArrayLike]],
    pairs: Sequence[tuple[int, int]],
    *,
    touch: float | None = None,
) -> tuple[list[tuple[int, int, dict[str, Any]]], float]:
    """Batched crossing/touching triangle queries with per-hit penetration depths and effective tolerance."""
    return _kata.kernel_intersecting_pairs_detailed(meshes, pairs, touch=touch)


def intersection_segments(
    meshes: Sequence[tuple[ArrayLike, ArrayLike]],
    parents: Sequence[ArrayLike],
    pairs: Sequence[tuple[int, int]],
) -> list[tuple[int, int, dict[str, Any]]]:
    """World-space segment endpoints and triangle provenance for distinct mesh pairs."""
    return _kata.kernel_intersection_segments(meshes, parents, pairs)


def ray_hits(  # noqa: PLR0913
    positions: ArrayLike,
    triangles: ArrayLike,
    origins: ArrayLike,
    directions: ArrayLike,
    *,
    subset: ArrayLike | None = None,
    all_hits: bool = False,
) -> dict[str, NDArray[Any]]:
    """Ray hits with triangle_row in the full triangle table, including for a subset."""
    return _kata.kernel_ray_hits(positions, triangles, origins, directions, subset=subset, all_hits=all_hits)


def bake_ao(  # noqa: PLR0913
    positions: ArrayLike,
    triangles: ArrayLike,
    *,
    occluder_positions: ArrayLike | None = None,
    occluder_triangles: ArrayLike | None = None,
    rays: int = 32,
    max_distance_m: float = 0.25,
    seed: int = 0,
) -> NDArray[np.float32]:
    """Deterministic cosine-weighted hemisphere ambient occlusion per vertex in `[0, 1]`."""
    return _kata.kernel_bake_ao(
        positions,
        triangles,
        occluder_positions=occluder_positions,
        occluder_faces=occluder_triangles,
        rays=rays,
        max_distance_m=max_distance_m,
        seed=seed,
    )


def coverage_raycast(  # noqa: PLR0913
    base_positions: ArrayLike,
    base_triangles: ArrayLike,
    cover_positions: ArrayLike,
    cover_triangles: ArrayLike,
    *,
    sample_vertices: ArrayLike | None = None,
    max_distance_m: float = 0.05,
) -> dict[str, Any]:
    """Read-only outward raycast coverage probe from base vertices onto cover triangles."""
    return _kata.kernel_coverage_raycast(
        base_positions,
        base_triangles,
        cover_positions,
        cover_triangles,
        sample_vertices=sample_vertices,
        max_distance_m=max_distance_m,
    )


def sheets(grids: Mapping[str, Any]) -> dict[str, Any]:
    """Triangulate grids with optional per-vertex `normals` and absolute `state_normals` keyed like `states`.

    The kernel duplicates the seam on closed grids and returns both position and normal morph deltas.
    """
    return _kata.kernel_sheets(grids)


def soft_select(mesh: Mesh, selection: Mapping[str, Any]) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Per-vertex `(weights, mirror_share)` in `[0, 1]` for a single-mesh sculpt selection."""
    return _kata.kernel_soft_select(_part(mesh), selection)


def proximity_weights(  # noqa: PLR0913
    mesh: Mesh,
    near_m: float,
    far_m: float,
    *,
    targets: Sequence[Mesh] | None,
    exclude_hops: int,
    facing: str,
    falloff: str,
    invert: bool,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    """Per-vertex `[0, 1]` proximity weights and raw distances in metres (or inf beyond `far_m`)."""
    packed_targets = None if targets is None else [_part(item) for item in targets]
    return _kata.kernel_proximity_weights(
        _part(mesh),
        near_m,
        far_m,
        targets=packed_targets,
        exclude_hops=exclude_hops,
        facing=facing,
        falloff=falloff,
        invert=invert,
    )


def sculpt_brush(
    mesh: Mesh,
    weights: ArrayLike,
    mirror_share: ArrayLike,
    brush: Mapping[str, Any],
    scale: float = 1.0,
) -> NDArray[np.float32]:
    """Per-vertex displacement of one sculpt brush over weighted vertices."""
    return _kata.kernel_sculpt_brush(_part(mesh), weights, mirror_share, brush, scale)


def sculpt_stroke(
    mesh: Mesh,
    spec: Mapping[str, Any],
    pin_free: ArrayLike,
    *,
    region_faces: ArrayLike | None = None,
) -> tuple[NDArray[np.float32], dict[str, Any]]:
    """Per-vertex displacement and stats for a curve-guided surface sculpt stroke."""
    return _kata.kernel_sculpt_stroke(_part(mesh), spec, pin_free, region_faces=region_faces)


def displace_mesh(
    mesh: Mesh, deltas: ArrayLike, *, transport: str = "surface"
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Apply vertex displacements, transport normals and morphs, and move a soft rest shape when present."""
    part, report = _kata.kernel_displace_mesh(_part(mesh), deltas, transport=transport)
    return _mesh(part), report


def folds(
    before: Mesh,
    after: Mesh,
    *,
    min_area_ratio: float | None = None,
    squashed: float | None = None,
) -> dict[str, Any]:
    """Inverted and collapsed triangles between two same-topology meshes across rest and each morph."""
    return _kata.kernel_folds(_part(before), _part(after), min_area_ratio=min_area_ratio, squashed=squashed)
