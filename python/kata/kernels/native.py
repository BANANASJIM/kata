"""Kata's own Rust: the one place the native module is called."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from kata import _kata

if TYPE_CHECKING:
    from collections.abc import Mapping

    import numpy as np
    from numpy.typing import ArrayLike, NDArray

type Mesh = Mapping[str, Any]
CHANNELS = ("color", "depth", "normal", "position")


def _part(mesh: Mesh) -> Any:
    """The native mesh of positions, triangles, and the optional polygon sizes and stable IDs."""
    return _kata.Part(**mesh)


def vertex_normals(positions: ArrayLike, triangles: ArrayLike) -> NDArray[np.float32]:
    """Smooth unit vertex normals (meshoptimizer), averaged across equal-position seams."""
    return _kata.kernel_vertex_normals(positions, triangles)


def position_remap(positions: ArrayLike) -> NDArray[np.uint32]:
    """Index of the first vertex with the same position as each vertex."""
    return _kata.kernel_position_remap(positions)


def flip_caps(positions: ArrayLike, triangles: ArrayLike) -> tuple[NDArray[np.uint32], dict[str, Any]]:
    """Open three-face interior caps by edge flips; returns updated triangles and raw flip report."""
    return _kata.kernel_flip_caps(positions, triangles)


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


def ray_hits(  # noqa: PLR0913
    positions: ArrayLike,
    triangles: ArrayLike,
    origins: ArrayLike,
    directions: ArrayLike,
    *,
    subset: ArrayLike | None = None,
    all_hits: bool = False,
) -> dict[str, NDArray[Any]]:
    """Intersections of rays with triangles (or a selected subset of face indices)."""
    return _kata.kernel_ray_hits(positions, triangles, origins, directions, subset=subset, all_hits=all_hits)


def sheets(grids: Mapping[str, Any]) -> dict[str, Any]:
    """Triangulate named sample grids into raw arrays, morph deltas, regions and chart metadata."""
    return _kata.kernel_sheets(grids)


def connect_bind(driven: Mesh, supports: Mapping[str, Mesh], spec: Mapping[str, Any]) -> dict[str, Any]:
    """Capture how `driven` sits on named supports; the result goes back to `connect_follow` as it is."""
    return _kata.kernel_connect_bind(_part(driven), {name: _part(mesh) for name, mesh in supports.items()}, spec)


def connect_follow(
    driven: Mesh, supports: Mapping[str, Mesh], binding: Mapping[str, Any]
) -> tuple[NDArray[Any], dict[str, Any]]:
    """Where the points of `driven` go, now that the supports are where they are."""
    part, report = _kata.kernel_connect_follow(
        _part(driven), {name: _part(mesh) for name, mesh in supports.items()}, binding
    )
    return part.positions, report


def soft_solve(settings: Mapping[str, Any], meshes: Mapping[str, Mesh]) -> Any:
    """Quasi-static equilibrium of soft and pinned bodies in contact, by Stark."""
    return _kata.kernel_soft_solve(dict(settings), {name: _part(mesh) for name, mesh in meshes.items()})


def render(meshes: Mapping[str, Mesh], camera: Any = None, size: tuple[int, int] | None = None) -> dict[str, Any]:
    """Draw meshes from a camera.

    Gives the channels `color`, `depth`, `normal`, `position` and `id` (row of `names`, triangle) as arrays, the
    camera as plain data, and the color picture as PNG bytes.
    """
    names = list(meshes)
    parts = {f"p{index:04}": _part(meshes[name]) for index, name in enumerate(names)}
    drawn = _kata.kernel_render(parts, camera, size=size, channels=[*CHANNELS, "id"])
    channels = {name: getattr(drawn, name) for name in (*CHANNELS, "id")}
    return {"names": names, "camera": drawn.camera.to_dict(), "png": drawn.png("color"), **channels}
